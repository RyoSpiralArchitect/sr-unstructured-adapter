"""Public experiment scripts must compose and retain adverse cases offline."""
import json
from pathlib import Path
import sys

import httpx
import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.recovery_requirements import MODEL, requirement_request
from sr_adapter.requirement_archive import write_requirement_archive
from sr_adapter.requirement_runtime import propose_requirements
from sr_adapter.tables import canonical_json
from test_recovery_requirements import fixture


@pytest.fixture(autouse=True)
def script_directory(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_cli_directory_scores_original_answer_and_rejects_ambiguous_exports(tmp_path):
    from score_requirements import read_submission

    run = fixture()
    request = requirement_request(run["spec"])
    usage = dict(input_tokens=8, output_tokens=12, total_tokens=20)

    def reply(message):
        assert message.content == canonical_json(request["wire"])
        return httpx.Response(200, json={"status": "completed", "model": MODEL, "usage": usage, "output": [
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": json.dumps(run["answer"])}]}]})

    root = tmp_path / "run"
    receipt = propose_requirements(run["spec"], root, transport=httpx.MockTransport(reply),
                                   execute=True, api_key="fixture")
    assert read_submission(tmp_path, "run", request) == (run["answer"], receipt)
    for changes in (dict(model="other"), dict(usage={}), dict(source="import"), dict(http_status=500),
                    dict(response_sha256="0" * 64), dict(usage={**usage, "total_tokens": 30})):
        (root/"receipt.json").write_bytes(canonical_json({**receipt, **changes}))
        with pytest.raises(ValueError):
            read_submission(tmp_path, "run", request)
    (root/"receipt.json").write_bytes(canonical_json(receipt))
    (tmp_path/"run.answer.json").write_bytes(canonical_json(run["answer"]))
    with pytest.raises(ValueError, match="Ambiguous"):
        read_submission(tmp_path, "run", request)


def test_saved_response_refuses_duplicate_keys_and_wrong_requested_model(tmp_path):
    from score_requirements import read_submission

    run = fixture()
    request = requirement_request(run["spec"])
    body = canonical_json(run["answer"])
    receipt = dict(status="complete", http=200, outcome="completed", tag="a", returned_model=MODEL,
                   model=MODEL, usage={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                   answer_sha256=sha256(body), request_id=request["request_id"], wire_sha256=request["wire_sha256"])
    (tmp_path/"a.answer.json").write_bytes(body)
    (tmp_path/"a.receipt.json").write_bytes(canonical_json(receipt))
    assert read_submission(tmp_path, "a", request) == (run["answer"], receipt)
    (tmp_path/"a.receipt.json").write_bytes(canonical_json(dict(receipt, model="other")))
    with pytest.raises(ValueError, match="incomplete"):
        read_submission(tmp_path, "a", request)
    (tmp_path/"a.receipt.json").write_bytes(b'{"model":"other",' + canonical_json(receipt)[1:])
    with pytest.raises(ValueError, match="once"):
        read_submission(tmp_path, "a", request)
    repeated = body[:-1] + b',"claims":[]}'
    (tmp_path/"a.answer.json").write_bytes(repeated)
    (tmp_path/"a.receipt.json").write_bytes(canonical_json(dict(receipt, answer_sha256=sha256(repeated))))
    with pytest.raises(ValueError, match="once"):
        read_submission(tmp_path, "a", request)


def test_only_eligible_quotes_enter_work_binding():
    from replay_requirements import _matched_work

    triple = dict(s="fix", p="requires", o="need")
    rubric = [dict(triple, units=["U001"], cues=["確認", "必要"])]
    rows = [dict(triple, unit="U001", claim=1, quote="確認が必要"),
            dict(triple, unit="U001", claim=2, quote="確認")]
    assert _matched_work(dict(claims=rows, issues=[], gaps=[]), rubric, "checked") == [1]


def test_all_cases_held_leave_a_report_without_empty_sqlite(tmp_path, monkeypatch):
    import replay_requirements as replay

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    run = dict(fixture(), answer={"claims": [], "gaps": ["no evidence"]})
    names = [mode+"."+name for mode in ("quote", "passage", "identity")
             for name in ("ja-source", "en-2025", "en-2026", "ja-work", "en-lot", "en-work")]
    pin = write_requirement_archive(evidence / "requirements.sqlite", dict.fromkeys(names, run))
    (evidence / "score.json").write_bytes(canonical_json(dict(archive_id=pin)))
    # Use the shipped reviewed snapshot without external files.
    read = replay.load_snapshot
    monkeypatch.setattr(replay, "load_snapshot", lambda _: read())
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["replay", str(tmp_path), str(out)])
    replay.main()
    report = json.loads((out / "replay.json").read_bytes())
    assert report["planning_id"] is None and not (out / "plans.sqlite").exists()
    for stage in report["stages"].values():
        assert len(stage["cases"]) == 24 and all(v["hold"] for v in stage["cases"].values())


@pytest.mark.parametrize("cohort", ["choices", "confirmation"])
@pytest.mark.parametrize("invalid", ["answer", "receipt", "model"])
def test_negative_controls_cannot_pass_on_ambiguous_or_misidentified_results(tmp_path, monkeypatch, cohort, invalid):
    import confirm_requirement_cases
    import public_rule_choices

    runner = public_rule_choices if cohort == "choices" else confirm_requirement_cases
    run = fixture()
    request = requirement_request(run["spec"])
    key = "test"
    frozen = {"controls.json": b'{"test":[]}', "rubric.json": b'{"test":[]}',
              "test.spec.json": canonical_json(run["spec"])}
    folder = tmp_path / "live" / cohort
    folder.mkdir(parents=True)
    monkeypatch.setattr(runner, "freeze", lambda *a, **kw: frozen)
    for name, data in frozen.items():
        (folder/name).write_bytes(data)
    answer = canonical_json(run["answer"])
    if invalid == "answer":
        answer = answer[:-1] + b',"claims":[]}'
    receipt = canonical_json(dict(tag=key, model="other" if invalid == "model" else MODEL, returned_model=MODEL,
                                  status="complete", http=200, outcome="completed",
                                  request_id=request["request_id"], wire_sha256=request["wire_sha256"],
                                  usage=dict(input_tokens=2, output_tokens=3, total_tokens=5),
                                  answer_sha256=sha256(answer)))
    if invalid == "receipt":
        receipt = b'{"model":"other",' + receipt[1:]
    (folder/"test.answer.json").write_bytes(answer)
    (folder/"test.receipt.json").write_bytes(receipt)
    with pytest.raises(ValueError, match="incomplete" if invalid == "model" else "once"):
        runner.assess(tmp_path, tmp_path)
    assert not (tmp_path/"requirements.sqlite").exists()
