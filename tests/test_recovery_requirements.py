"""Grounding, replay, structural role checks and the explicit workflow boundary."""
from contextlib import closing
from copy import deepcopy
import json
import sqlite3

import httpx
import pytest

from sr_adapter.cli import main
from sr_adapter.recovery_requirements import (
    MODEL, RELATIONS, check_requirements, requirement_document, requirement_request,
)
from sr_adapter.relation_sources import read_source
from sr_adapter.requirement_archive import (
    compare_requirement_runs, inspect_requirement_archive, read_requirement_archive, write_requirement_archive,
)
from sr_adapter.requirement_binding import bind_requirement_work
from sr_adapter.requirement_runtime import propose_requirements


def fixture(layer="operations"):
    data = "補正時は確認が必要。甲と乙が代替可能。甲は台帳、乙は控えに影響。台帳は控えに波及。".encode()
    doc = requirement_document(read_source(data, "tasks.txt"), layer=layer, origin={"private": "LOCAL_ONLY"})
    spec = {"documents": [doc], "terms": dict(fix="補正", need="確認", a="甲", b="乙", book="台帳", copy="控え"),
            "relations": RELATIONS, "mode": "passage"}
    claims = [{"s": s, "p": p, "o": o, "unit": "U001"} for s, p, o in [
        ("fix", "requires", "need"), ("need", "option", "a"), ("need", "option", "b"),
        ("a", "affects", "book"), ("b", "affects", "copy"), ("book", "propagates", "copy"),
    ]]
    return {"spec": spec, "answer": {"claims": claims, "gaps": ["Who performs it?"]},
            "request_id": requirement_request(spec)["request_id"], "provenance": {"test": True}}


def test_quotes_are_bound_to_one_passage_and_exact_offsets(tmp_path):
    run = fixture()
    spec, answer = run["spec"], run["answer"]
    spec["mode"] = "quote"
    base = answer["claims"][3]
    answer["claims"] = [dict(base, quote=q) for q in ("甲は台帳", "台帳", "台 帳", "甲は台帳", "")]
    answer["claims"] += [dict(base, quote="甲は台帳", unit="U002"), dict(base, quote="甲は台帳", o="typo"), {}]
    with pytest.raises(ValueError, match="Mismatched"):
        check_requirements(spec, answer, request_id=run["request_id"])
    run["request_id"] = requirement_request(spec)["request_id"]
    db = tmp_path / "data.sqlite"
    pin = write_requirement_archive(db, {"one": run})
    assert read_requirement_archive(db, expected_id=pin)["runs"] == {"one": run}
    output = inspect_requirement_archive(db, expected_id=pin, run_id="one", term="book")
    assert output["total"] == 1 and output["semantic_review"] == "pending"
    row, = output["rows"]
    assert row["evidence"]["text"][row["start"]:row["end"]] == row["quote"] == "甲は台帳"
    assert row["origin"]["private"] == "LOCAL_ONLY"
    assert [x["error"] for x in output["issues"]] == [
        "missing_or_ambiguous_quote", "missing_or_ambiguous_quote", "duplicate",
        "missing_or_ambiguous_quote", "unbound", "unbound", "schema",
    ]
    with pytest.raises(FileExistsError):
        write_requirement_archive(db, {"one": run})
    with pytest.raises(ValueError, match="identifier"):
        read_requirement_archive(db, expected_id="b"*64)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE req_claim SET quote='altered'")
    with pytest.raises(ValueError, match="projection"):
        read_requirement_archive(db)


def test_same_value_disjoint_roles_and_no_scope_fallback():
    spec = fixture("primary")["spec"]
    spec["terms"] = {"a-1": "A1", "r-1": "R1", "a-2": "A2"}
    spec["identity"] = {"prefixes": {"award": "a-", "release": "r-"},
                        "roles": {"affects": {"s": "award", "o": "release"}}}
    doc = spec["documents"][0]
    doc["units"] = [{"locator": loc, "text": "same text"}
                    for loc in ({"award": 1, "release": "1"}, {"award": "2"}, {"award": True})]
    wire = requirement_request(spec)
    assert "LOCAL_ONLY" not in str(wire)
    claim = {"s": "a-1", "p": "affects", "o": "r-1", "unit": "U001"}
    answer = {"claims": [claim, dict(claim, s="r-1"), dict(claim, s="a-2"),
                         dict(claim, s="a-2", unit="U002"), dict(claim, unit="U003")], "gaps": []}
    output = check_requirements(spec, answer, request_id=wire["request_id"])
    assert len(output["claims"]) == 1
    assert [r["error"] for r in output["issues"]] == ["wrong_locator_role"] * 4
    from sr_adapter.requirement_review import checked_rubric

    valid = dict(s="a-1", p="affects", o="r-1", units=["U001"], cues=["same"])
    assert checked_rubric({"spec": spec}, output, [valid]) == [valid]
    for mismatch in (dict(s="a-2"), dict(o="a-1"), dict(units=["U001", "U002"]), dict(units=["U003"])):
        with pytest.raises(ValueError, match="role"):
            checked_rubric({"spec": spec}, output, [{**valid, **mismatch}])
    altered = deepcopy(spec)
    altered["documents"][0]["sha256"] = "1"*64
    changed = requirement_request(altered)
    assert changed["wire"] == wire["wire"] and changed["request_id"] != wire["request_id"]
    spec["identity"]["roles"]["affects"]["s"] = "unknown"
    with pytest.raises(ValueError, match="role"):
        requirement_request(spec)


def test_work_must_be_complete_authorized_and_separate(tmp_path):
    db = tmp_path / "work.sqlite"
    pin = write_requirement_archive(db, {"a": fixture(), "b": fixture("primary")})
    args = dict(expected_id=pin, run_id="a", accepted=list(range(1, 7)),
                active_guards=["fix"], offered=["a", "b"], complete=True)
    result = bind_requirement_work(db, **args)
    assert result["required"] == ["need"]
    assert result["planning"] == {"impact_edges": [["book", "copy"]], "requires_any": [["a", "b"]]}
    assert result["affects"] == {"a": ["book"], "b": ["copy"]}
    assert result["effects"] == {"a": ["need"], "b": ["need"]}
    for updates in (dict(complete=False), dict(complete=1), dict(active_guards=["typo"]), dict(accepted=[1, 1]),
                    dict(accepted=[1, 2, 3]), dict(accepted=[1, 4, 5]), dict(run_id="b"), dict(offered=["absent"])):
        with pytest.raises(ValueError):
            bind_requirement_work(db, **{**args, **updates})


def test_offline_cli_reopens_full_context(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("no network"))
    run = fixture()
    for key in ("spec", "answer"):
        (tmp_path / key).write_text(json.dumps(run[key]))
    args = ["knowledge", "ontology", "requirements", str(tmp_path/"spec"), "--out"]
    assert main(args + [str(tmp_path / "prep")]) == 0
    prep = json.loads(capsys.readouterr().out)
    assert prep["submitted_requests"] == 0 and prep["status"] == "prepared"
    root = tmp_path / "import"
    assert main(args + [str(root), "--answer", str(tmp_path/"answer"), "--request-id", prep["request_id"]]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "import" and report["submitted_requests"] == 0 and report["anchored"] == 6
    assert main(["knowledge", "ontology", "inspect-requirements", "--database", str(root/"requirements.sqlite"),
                 "--archive-id", report["archive_id"], "--term", "b", "--offset", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total"] == 2 and out["rows"][0]["o"] == "copy"


@pytest.mark.parametrize("mode", ["ok", "refusal", "mismatch", "partial", "duplicate"])
def test_provider_one_attempt_model_pin_and_rejections(tmp_path, mode):
    run = fixture()
    calls = []

    def server(request):
        calls.append(1)
        wire = json.loads(request.content)
        assert wire["model"] == MODEL == "gpt-6-luna" and not wire["store"]
        assert "LOCAL_ONLY" not in str(wire) and "Who performs" not in str(wire)
        if mode == "refusal":
            return httpx.Response(403, text="not permitted")
        if mode == "partial":
            run["answer"]["claims"].append({})
        text = json.dumps(run["answer"])
        if mode == "duplicate":
            text = '{"claims": [],' + text[1:]
        return httpx.Response(200, json={"status": "completed", "model": MODEL if mode != "mismatch" else "other",
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": text}]}]})

    root = tmp_path / "out"
    args = dict(transport=httpx.MockTransport(server), execute=True, api_key="SECRET_EXAMPLE")
    if mode in ("mismatch", "refusal", "duplicate"):
        with pytest.raises(ValueError):
            propose_requirements(run["spec"], root, **args)
        assert not (root/"requirements.sqlite").exists()
        assert json.loads((root/"receipt.json").read_bytes())["status"] == "failed"
    else:
        report = propose_requirements(run["spec"], root, **args)
        assert report["anchored"] == 6 and report["rejected"] == int(mode == "partial")
        assert report["status"] == ("needs_review" if mode == "partial" else "complete")
    assert calls == [1]
    assert all(b"SECRET_EXAMPLE" not in p.read_bytes() for p in root.iterdir())



def test_differences_preserve_edge_direction_quote_scope_and_request_pin(tmp_path, capsys):
    original, new = tmp_path / "first", tmp_path / "second"
    run = fixture()
    run["spec"]["mode"] = "quote"
    run["request_id"] = requirement_request(run["spec"])["request_id"]
    first, second, third = run["answer"]["claims"][:3]
    run["answer"]["claims"] = [dict(first, quote="補正時は確認が必要。"), dict(second, quote="甲と乙が代替可能。")]
    left = write_requirement_archive(original, {"a": run})
    next_run = deepcopy(run)
    next_run["answer"]["claims"] = [dict(third, quote="甲と乙が代替可能。"), dict(first, quote="補正時は確認")]
    changed = deepcopy(next_run)
    changed["spec"]["documents"][0]["sha256"] = "c" * 64
    changed["request_id"] = requirement_request(changed["spec"])["request_id"]
    run["answer"]["claims"].reverse()
    right = write_requirement_archive(new, {"a": next_run, "same": run, "changed": changed})
    kwargs = dict(left_id=left, right_id=right, run_id="a")
    delta = compare_requirement_runs(original, new, **kwargs)
    assert (delta["left_edges"], delta["right_edges"], delta["common_edges"]) == (2, 2, 1)
    assert [(c["o"], c["change"]) for c in delta["changes"]] == [
        ("need", "evidence_changed"), ("a", "missing"), ("b", "added")]
    assert compare_requirement_runs(original, new, **kwargs, right_run_id="same")["changes"] == []
    with pytest.raises(ValueError, match="identical"):
        compare_requirement_runs(original, new, **kwargs, right_run_id="changed")
    assert main(["knowledge", "ontology", "compare-requirements", str(original), str(new),
                 "--left-id", left, "--right-id", right, "--run-id", "a"]) == 0
    assert json.loads(capsys.readouterr().out) == delta


def test_only_quarantine_colliding_unconditional_choices_in_the_same_unit(tmp_path):
    run = fixture()
    spec = run["spec"]
    spec["scope"] = {"conditional": ["permits"], "unconditional": ["option"]}
    spec["relations"] = {**spec["relations"], "permits": "A conditional permission."}
    spec["documents"][0]["units"].append({"locator": {"different": True}, "text": "No fallback needed."})
    rows = run["answer"]["claims"]
    rows += [dict(rows[1], p="permits", s="fix"), dict(rows[1], unit="U002")]
    run["request_id"] = requirement_request(spec)["request_id"]
    db = tmp_path / "ledger"
    pin = write_requirement_archive(db, {"work": run})
    checked = read_requirement_archive(db, expected_id=pin)["checked"]["work"]
    assert checked["issues"] == [{"claim": 2, "error": "possible_scope_loss", "conditional_claims": [7]}]
    assert {c["claim"] for c in checked["claims"]} == {1, 3, 4, 5, 6, 7, 8}
    with pytest.raises(ValueError, match="distinct"):
        bind_requirement_work(db, expected_id=pin, run_id="work", accepted=[1, 2, 3, 4, 5, 6],
                              active_guards=["fix"], offered=["a", "b"], complete=True)
    for bad in ([], ["typo"], ["option"], ["permits", "permits"]):
        spec["scope"]["conditional"] = bad
        with pytest.raises(ValueError):
            requirement_request(spec)
