import json

import httpx

from sr_adapter.cli import main
from sr_adapter.ontology_ingest import ingest_ontology_source
from test_ontology_ingest import proposed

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


def test_ask_and_show_use_the_same_old_source_after_update(
    tmp_path, monkeypatch, capsys
):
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
    attempts = []

    def respond(request):
        wire = json.loads(request.content)
        assert wire["model"] == "gpt-6-luna" and wire["store"] is False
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
