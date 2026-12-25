from contextlib import closing
import json
import sqlite3
from unittest.mock import Mock

import httpx
import pytest

from sr_adapter.cli import main
from sr_adapter.local_ontology import import_ontology, inspect_ontology
from sr_adapter.ontology_answer import format_ontology_answer, read_ontology_answer
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.relation_dataset_store import (
    export_relation_dataset,
    export_relation_semantics,
    verify_relation_dataset,
)
from sr_adapter.relation_views import project_relation_view
from sr_adapter.visual_relations import verify_visual
from test_ontology_ingest import proposed
from test_relation_dataset import source as source, visual as visual
from test_relation_semantics import NS, declaration

CURRENT = "current.md"
DRAFT = "draft.txt"
OLD_TEXT = "30分以上で運用担当の確認を待つ。"
NEW_TEXT = "45分以上で運用担当の確認を待つ。"
DRAFT_TEXT = "未承認案では60分以上まで確認不要。"


def ingest(path, db, text, *, expected_snapshot=None):
    path.write_text("\n" + text + "\n", encoding="utf-8")
    result = ingest_ontology_source(
        path,
        db,
        model="fixture",
        complete=proposed,
        adapter_id="scope-test",
        execute=True,
        expected_snapshot=expected_snapshot,
    )
    assert result["status"] == "complete", result
    return result["snapshot_id"]


def mock_openai(monkeypatch, respond):
    client = httpx.Client
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(
        "sr_adapter.ontology_ask.httpx.Client",
        lambda **options: client(
            **{**options, "transport": httpx.MockTransport(respond)}
        ),
    )


@pytest.mark.parametrize("snapshot_mode", ["copy", "wal"])
def test_ask_and_show_use_the_same_old_source_after_update(
    tmp_path, monkeypatch, capsys, snapshot_mode
):
    if snapshot_mode == "wal" and sqlite3.sqlite_version_info < (3, 51, 3) and (
        sqlite3.sqlite_version_info not in {(3, 44, 6), (3, 50, 7)}
    ):
        pytest.skip("WAL snapshot tests require SQLite with the WAL-reset fix")
    db = tmp_path / "work.sqlite"
    current, draft = tmp_path / CURRENT, tmp_path / DRAFT
    old = ingest(current, db, OLD_TEXT)
    old_bytes = current.read_bytes()
    ingest(draft, db, DRAFT_TEXT)
    run = tmp_path / "answer"
    flags = [
        "knowledge",
        "ontology",
        "ask",
        "--database",
        str(db),
        "--target",
        CURRENT,
        "--out",
        str(run),
        "更新が30分遅れたら？",
    ]
    if snapshot_mode == "wal":
        with closing(sqlite3.connect(db)) as connection:
            assert connection.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
        flags += ["--snapshot-mode", "wal"]
    attempts = []

    def respond(request):
        wire = json.loads(request.content)
        assert wire["model"] == "gpt-6-luna" and wire["store"] is False
        assert "put actions and answer=null in that final message" in wire["input"][0]["content"]
        assert request.headers["X-Client-Request-Id"].startswith("sr-ask-")
        prompt = json.loads(wire["input"][1]["content"])
        assert prompt["response_contract"]["target_sources"] == [
            {"collection": "default", "name": CURRENT, "snapshot_id": old}
        ]
        attempts.append(prompt)
        answer = None
        if len(attempts) == 1:
            new = ingest(current, db, NEW_TEXT, expected_snapshot=old)
            assert new != old
            actions = [
                {
                    "name": "search_ontology",
                    "arguments": {
                        "collection": "default",
                        "name": name,
                        "query": "",
                        "kind": "claim",
                    },
                }
                for name in (CURRENT, DRAFT)
            ]
        elif len(attempts) == 2:
            hits = [step["result"]["hits"][0] for step in prompt["history"]]
            assert hits[0]["reference"]["snapshot_id"] == old
            actions = [hit["inspect"] for hit in hits]
        else:
            actions = []
            contract = prompt["response_contract"]
            primary = next(iter(contract["citation_catalog"]))
            secondary = next(iter(contract["supplemental_catalog"]))
            answer = {
                "text": f"現行手順では確認を待ちます。[{primary}] 補足。[{secondary}]",
                "citations": list(contract["citation_catalog"]),
                "supplemental_citations": list(contract["supplemental_catalog"]),
            }
        return httpx.Response(
            200,
            json={
                "model": wire["model"],
                "status": "completed",
                "usage": {"input_tokens": 100, "output_tokens": 10},
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "phase": "final_answer",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "actions": actions,
                                        "answer": answer,
                                    }
                                ),
                            }
                        ],
                    }
                ],
            },
            headers={"x-request-id": "req_fixture"},
        )

    mock_openai(monkeypatch, respond)
    assert main(flags + ["--json"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview.get("snapshot_mode", "copy") == snapshot_mode
    assert preview["target_sources"][0]["snapshot_id"] == old
    assert not run.exists() and not attempts

    assert main(flags + ["--execute"]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "現行手順では確認を待ちます。[1] 補足。[2]"
    assert f"[1] Primary · {CURRENT}" in output
    assert f"[2] Supplemental · {DRAFT}" in output
    assert f"line 2: {OLD_TEXT}" in output
    assert len(attempts) == 3

    current.unlink()
    draft.unlink()
    monkeypatch.delenv("OPENAI_API_KEY")
    reopened = ["knowledge", "ontology", "show-answer", str(run), "--citation", "1"]
    assert main(reopened + ["--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown.get("snapshot_mode", "copy") == snapshot_mode
    assert "[ref_" in shown["answer"]["text"]
    assert shown["target_sources"][0]["snapshot_id"] == old
    assert shown["citations"][0]["passages"][0]["text"] == OLD_TEXT
    assert shown["usage"] == {"input_tokens": 300, "output_tokens": 30}

    source = tmp_path / "archived.md"
    extract = reopened + ["--database", str(db), "--source-out", str(source)]
    assert main(extract) == 0
    assert source.read_bytes() == old_bytes
    assert main(extract) == 1
    assert source.read_bytes() == old_bytes and len(attempts) == 3

    # The archived answer can display its saved text with no SQLite file at all.
    db.rename(tmp_path / "moved.sqlite")
    assert main(reopened) == 0
    text = capsys.readouterr().out
    assert "確認を待ちます。[1] 補足。[2]" in text
    assert f"line 2: {OLD_TEXT}" in text


def test_ask_wal_on_rollback_database_stops_preview_and_execution(tmp_path, monkeypatch, capsys):
    db, run = tmp_path / "work.sqlite", tmp_path / "answer"
    ingest(tmp_path / CURRENT, db, OLD_TEXT)
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("PRAGMA journal_mode=delete").fetchone()[0] == "delete"
    respond = Mock(side_effect=AssertionError("An unavailable WAL snapshot must not reach OpenAI"))
    mock_openai(monkeypatch, respond)
    args = [
        "knowledge", "ontology", "ask", "--database", str(db), "--out", str(run),
        "--target", CURRENT, "--snapshot-mode", "wal", "--json", "What changed?",
    ]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "failed", "reason": "wal_snapshot_unavailable", "model_calls": 0,
    }
    assert not run.exists()
    assert main([arg for arg in args if arg != "--json"]) == 1
    assert "--snapshot-mode copy" in capsys.readouterr().out
    assert main(args + ["--execute"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["reason"] == "wal_snapshot_unavailable" and failed["model_calls"] == 0
    assert json.loads((run / "receipt.json").read_text())["reason"] == failed["reason"]
    respond.assert_not_called()


def test_ask_refusal_retains_receipt_and_stops(tmp_path, monkeypatch, capsys):
    db, run = tmp_path / "work.sqlite", tmp_path / "answer"
    ingest(tmp_path / CURRENT, db, OLD_TEXT)
    attempts = []

    def respond(request):
        attempts.append(request)
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "invalid_prompt",
                    "message": "a fixture provider message",
                }
            },
            headers={"x-request-id": "req_fixture"},
        )

    mock_openai(monkeypatch, respond)
    assert (
        main(
            [
                "knowledge",
                "ontology",
                "ask",
                "--database",
                str(db),
                "--target",
                CURRENT,
                "--out",
                str(run),
                "--execute",
                "--json",
                "Question",
            ]
        )
        == 1
    )
    output = json.loads(capsys.readouterr().out)
    assert output["reason"] == "provider_refusal"
    assert output["provider_request_id"] == "req_fixture"
    assert output["usage"] is None
    assert len(attempts) == output["calls_with_unknown_usage"] == 1
    assert (run / "wire-00.response.json").is_file()
    assert b"fixture-key" not in (run / "wire-00.request.json").read_bytes()


@pytest.mark.parametrize("reviewed", [False, True])
def test_ask_reopens_visual_citations_and_exports_archived_image(
    source, visual, tmp_path, monkeypatch, capsys, reviewed
):
    base, semantic = tmp_path / "base", tmp_path / "semantic"
    review = None
    if reviewed:
        package, _ = verify_visual(visual)
        review = {"version": 1, "reviewer": "fixture", "findings": [{
            "package_id": package["package_id"], "reference_kind": "item", "reference_id": "n3",
            "finding": "text_mismatch", "detail": "Check the saved image reading.",
        }]}
    export_relation_dataset([visual], base, profile="visual", review=review)
    dataset = verify_relation_dataset(base)
    overlay = declaration(dataset)
    nodes = project_relation_view(dataset, view="graph").rows()["nodes"]
    overlay["claims"][0]["evidence"] = [
        next(node["node_id"] for node in nodes
             if node["source_table"] == "evidence" and node["label"] == "HD 0%出資")
    ]
    overlay["claims"][1]["evidence"] = [
        next(node["node_id"] for node in nodes if node["source_table"] == "items")
    ]
    export_relation_semantics(base, semantic, overlay=overlay)
    run, db = tmp_path / "answer", tmp_path / "work.sqlite"
    import_ontology(semantic, db)
    original = source.read_bytes()
    source.unlink()

    def respond(request):
        prompt = json.loads(json.loads(request.content)["input"][1]["content"])
        history = prompt["history"]
        if not history:
            actions = [{
                "name": "search_ontology",
                "arguments": {"collection": "default", "query": "", "kind": "claim"},
            }]
            answer = None
        elif len(history) == 1:
            actions = [hit["inspect"] for hit in history[0]["result"]["hits"]]
            answer = None
        else:
            actions = []
            answer = {
                "text": "保存された画像の読み取り。",
                "citations": list(prompt["response_contract"]["citation_catalog"]),
            }
        return httpx.Response(200, json={
            "model": "gpt-6-luna",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": json.dumps({"actions": actions, "answer": answer}),
                }],
            }],
        })

    mock_openai(monkeypatch, respond)
    assert main([
        "knowledge", "ontology", "ask", "--database", str(db), "--target", source.name,
        "--out", str(run), "--execute", "--json", "What does the saved image show?",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    evidence, item = sorted(result["citations"], key=lambda c: c["reference"]["id"])
    passage, = evidence["passages"]
    assert passage["text"] == "HD 0%出資"
    status = "model_proposed_needs_review" if reviewed else "model_proposed_unverified"
    assert passage["reading_status"] == status
    assert passage["location"]["page_label"] == "7"
    assert passage["location"]["box"] == {"x0": 0, "y0": 500, "x1": 500, "y1": 1000}
    assert item["passages"] == []

    show = ["knowledge", "ontology", "show-answer", str(run), "--citation"]
    assert main(show + [str(evidence["number"])]) == 0
    marker = "saved image reading needs review" if reviewed else "saved unverified image reading"
    assert f"image page 7 ({marker}): HD 0%出資" in capsys.readouterr().out
    for citation in (evidence, item):
        exported = tmp_path / f"archive-{citation['number']}.png"
        assert main(show + [
            str(citation["number"]), "--database", str(db), "--source-out", str(exported),
        ]) == 0
        assert exported.read_bytes() == original


def test_ask_limits_targets_before_preview_or_provider(tmp_path, monkeypatch, capsys):
    db, run = tmp_path / "work.sqlite", tmp_path / "answer"
    base = [
        "knowledge", "ontology", "ask", "--database", str(db), "--out", str(run), "Question",
    ]
    targets = []
    for i in range(13):
        path = tmp_path / f"source-{i}.md"
        ingest(path, db, OLD_TEXT)
        targets.extend(("--target", path.name))
    client = Mock(side_effect=AssertionError("A rejected ask must not create a provider client"))
    monkeypatch.setattr("sr_adapter.ontology_ask.httpx.Client", client)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    assert main(base + targets[:-2] + ["--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["target_sources"]) == 12
    for flags in ([], ["--execute"]):
        assert main(base + targets + ["--json"] + flags) == 1
        assert json.loads(capsys.readouterr().out) == {
            "status": "failed", "reason": "target_limit", "model_calls": 0, "max_targets": 12,
        }
    client.assert_not_called()
    assert not run.exists()


def test_saved_term_citation_displays_axioms_and_exports_original_image(source, visual, tmp_path):
    base, semantic, db = tmp_path / "base", tmp_path / "semantic", tmp_path / "work.sqlite"
    export_relation_dataset([visual], base, profile="visual")
    dataset = verify_relation_dataset(base)
    overlay = declaration(dataset)
    overlay["version"] = 3
    nodes = project_relation_view(dataset, view="graph").rows()["nodes"]
    item = next(n["node_id"] for n in nodes if n["source_table"] == "items" and n["label"] == "HD 0%出資")
    claim = overlay["claims"][0]
    claim["evidence"] = [item]
    overlay["axioms"][1]["evidence"] = [item]
    overlay["axioms"].append({"id": "member", "kind": "instance_of", "left": NS + "Request",
                              "right": NS + "System", "evidence": [item]})
    export_relation_semantics(base, semantic, overlay=overlay)
    saved = import_ontology(semantic, db)
    reference = {"collection": "default", "name": source.name, "snapshot_id": saved["snapshot_id"],
                 "kind": "term", "id": NS + "System"}
    no_source = {**reference, "id": NS + "Department"}
    claim_ref = {**reference, "id": claim["id"], "kind": "claim"}
    refs = [reference, no_source, claim_ref]
    inspections = [inspect_ontology(db, **ref) for ref in refs]
    run = tmp_path / "answer"
    run.mkdir()
    (run / "inspections.json").write_text(json.dumps(inspections))
    (run / "receipt.json").write_text(json.dumps({"version": 1, "status": "complete",
        "answer": {"text": "Proposed class membership."}, "linked_citations": refs}))
    original = source.read_bytes()
    source.unlink()

    shown = read_ontology_answer(run)
    passage, = shown["citations"][0]["passages"]
    assert passage["text"] == "HD 0%出資"
    assert passage["axiom_ids"] == ["disjoint", "member"]
    assert passage["reading_status"] == "model_proposed_unverified"
    assert passage["item_id"] and "unit_order" not in passage
    assert passage["location"]["page_label"] == "7"
    assert "disjoint, member" in format_ontology_answer(shown)
    assert shown["citations"][1]["passages"] == []
    claim_passage, = shown["citations"][2]["passages"]
    assert claim_passage == {k: v for k, v in passage.items() if k != "axiom_ids"}
    claim_out = tmp_path / "claim-source.png"
    read_ontology_answer(run, citation=3, database=db, source_out=claim_out)
    assert claim_out.read_bytes() == original
    out = tmp_path / "restored.png"
    read_ontology_answer(run, citation=1, database=db, source_out=out)
    assert out.read_bytes() == original
    with pytest.raises(ValueError, match="does not identify one original source"):
        read_ontology_answer(run, citation=2, database=db, source_out=tmp_path / "unbound")


def test_sourced_term_shows_which_package_each_passage_came_from():
    names = ["handbook.txt", "handbook.txt", "glossary.txt"]
    passages = [
        {"source_name": name, "package_id": f"package-{i}", "text": "same wording",
         "location": {"line_start": 1}, "axiom_ids": ["membership"]}
        for i, name in enumerate(names)
    ]
    result = {"status": "complete", "citations": [{
        "number": 1, "role": "primary", "reference": {"kind": "term", "id": "urn:demo:terminal",
        "name": "register", "snapshot_id": "0" * 64}, "passages": passages,
    }]}
    formatted = format_ontology_answer(result)
    assert "handbook.txt (package-0) · line 1" in formatted
    assert "handbook.txt (package-1) · line 1" in formatted
    assert "glossary.txt · line 1" in formatted
