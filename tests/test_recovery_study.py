"""A complete run with disjoint planning / comparison identities and real indexed joins."""
from contextlib import closing
from copy import deepcopy
import json
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.portable_database import export_database, open_replica
from sr_adapter.recovery_plans import plan_recovery
from sr_adapter.recovery_schedule import schedule_recovery
from sr_adapter.recovery_study import read_recovery_study, trace_recovery, write_recovery_study
from sr_adapter.requirement_archive import write_requirement_archive
from sr_adapter.requirement_binding import bind_requirement_work
from sr_adapter.requirement_review import review_requirement_run
from test_recovery_requirements import fixture
from test_recovery_schedule import at


def rubric(run):
    return [dict(s=r["s"], p=r["p"], o=r["o"], units=[r["unit"]], cues=["甲"]) for r in run["answer"]["claims"]]


@pytest.fixture
def study(tmp_path):
    parent = tmp_path/"req"
    runs = {"policy": fixture("primary"), "work": fixture()}
    req_id = write_requirement_archive(parent, runs)
    accepted = bind_requirement_work(parent, expected_id=req_id, run_id="work", complete=True,
                                     active_guards=["fix"], offered=["a", "b"], accepted=list(range(1, 7)))
    jobs = [dict(id="a", actor_id="x", minutes=5, affects=["book"]),
            dict(id="b", actor_id="x", minutes=8, affects=["copy"])]
    inputs = dict(source_run="policy", source_claims=[1], binding=accepted, guards=["fix"])
    times = dict(observed_at=at(0), as_of=at(60), planning=accepted["planning"])
    search = plan_recovery([dict(row, at=at(row["minutes"])) for row in jobs], **times,
                           evaluate=lambda ids, ready: {"outcome": "reachable" if ids else "blocked"})
    cases = {"example": dict(search=search, inputs=inputs, evidence=[])}
    result = schedule_recovery(jobs, **times, eligibility="reviewed", availability={"x": [[at(0), at(60)]]})
    comparison = fixture("primary")
    comparison["answer"]["claims"][0]["s"] = "book"
    return dict(runs=runs, cases=cases, evidence={}, schedules={"schedule": result}, schedule_cases={"schedule": "example"},
                comparisons={"repeat": comparison},
                expectations={k: rubric(runs["policy"]) for k in ("policy", "work", "repeat")})


@pytest.mark.parametrize("check_connected", [False, True])
def test_trace_reproduces_current_choices_and_source_links(tmp_path, study, capsys, check_connected):
    if check_connected:
        study["cases"]["example"]["inputs"]["binding"]["require_connected"] = True
    path = tmp_path/"study"
    pin = write_recovery_study(path, **study)
    assert write_recovery_study(tmp_path/"again", **study) == pin
    data = read_recovery_study(path, expected_id=pin)
    assert data["cases"] == 1 and data["runs"] == 3
    assert data["scores"]["repeat"]["strict"] == 5
    assert data["requirement_id"] != data["planning_input_id"]
    trace = trace_recovery(path, expected_id=pin, schedule="schedule", plan_no=1)
    assert trace["steps"][0]["action_id"] == "a" and trace["affected"] == ["book", "copy"]
    assert [c["claim_no"] for c in trace["instruction"]] == [1, 2, 4, 6]
    assert len(trace["source"]) == 1 and trace["source"][0]["layer"] == "primary"
    assert all(c["passage"][c["start_cp"]:c["end_cp"]] == c["quote"] for c in trace["instruction"])
    with pytest.raises(ValueError, match="plan number"):
        trace_recovery(path, expected_id=pin, schedule="schedule", plan_no=3)
    with pytest.raises(ValueError, match="identifier"):
        read_recovery_study(path, expected_id=data["requirement_id"])
    assert main(["knowledge", "ontology", "inspect-schedule", "--database", str(path),
                 "--archive-id", data["schedule_id"], "--schedule", "schedule"]) == 0
    assert json.loads(capsys.readouterr().out)["simulation"] == study["schedules"]["schedule"]
    pytest.importorskip("pyarrow")
    replica = tmp_path/"replica"
    receipt = export_database(path, replica)
    assert main(["knowledge", "ontology", "trace-recovery", "--database", str(replica),
                 "--replica-id", receipt["archive_id"], "--archive-id", pin, "--schedule", "schedule",
                 "--plan-no", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == trace
    with open_replica(replica, expected_id=receipt["archive_id"]) as local:
        assert read_recovery_study(local, expected_id=pin) == data


def test_wrong_subject_reopens_passage_without_repair(tmp_path, study, capsys):
    db = tmp_path/"study"
    pin = write_recovery_study(db, **study)
    req_id = read_recovery_study(db, expected_id=pin)["requirement_id"]
    ref = study["expectations"]["repeat"]
    dest = tmp_path/"rubric.json"
    dest.write_text(json.dumps(ref))
    assert main(["knowledge", "ontology", "review-requirements", str(dest), "--database", str(db),
                 "--archive-id", req_id, "--run-id", "repeat"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["score"]["strict"] == 5
    hit, = report["near_misses"]
    assert hit["field"] == "subject" and hit["expected"]["s"] == "fix" and hit["observed"]["s"] == "book"
    assert hit["evidence"]["text"] == hit["observed"]["quote"]
    assert review_requirement_run(db, expected_id=req_id, run_id="repeat", rubric=ref, offset=1)["near_misses"] == []
    for rows in (ref + [ref[0]], [dict(ref[0], cues=["not present"])], [dict(ref[0], units=["U002"])],
                 [dict(ref[0], s="unknown")], [dict(ref[0], cues=[""])], [dict(ref[0], cues=[])]):
        with pytest.raises(ValueError):
            review_requirement_run(db, expected_id=req_id, run_id="repeat", rubric=rows)


@pytest.mark.parametrize("change", ["comparison", "source", "gate", "work", "incomplete", "reference", "coverage"])
def test_sources_and_gates_must_match_the_reviewed_plan(tmp_path, study, change):
    inputs = study["cases"]["example"]["inputs"]
    if change == "comparison":
        inputs["source_run"] = "repeat"
    if change == "source":
        inputs["source_run"] = "work"
    if change == "work":
        inputs["binding"]["accepted"] = [1, 2, 3, 4, 5]
    if change == "incomplete":
        study["expectations"]["work"].pop()
    if change == "reference":
        inputs["source_claims"] = [True]
    if change in ("gate", "coverage"):
        request = deepcopy(study["schedules"]["schedule"]["request"])
        if change == "gate":
            request["eligibility"] = "undetermined"
        else:
            request["planning"]["requires_any"] = [["a"]]
        study["schedules"]["schedule"] = schedule_recovery(**request)
    with pytest.raises(ValueError):
        write_recovery_study(tmp_path/"bad", **study)
    assert not (tmp_path/"bad").exists()


@pytest.mark.parametrize("table", ["study_match", "study_case_claim", "study_difference", "study_schedule"])
def test_missing_link_is_not_a_new_search(tmp_path, study, table):
    path = tmp_path/"study"
    pin = write_recovery_study(path, **study)
    with closing(sqlite3.connect(path)) as con, con:
        assert con.execute(f"DELETE FROM {table}").rowcount
    with pytest.raises(ValueError, match="projection|identifier"):
        read_recovery_study(path, expected_id=pin)


def test_same_search_does_not_hide_a_difference_in_reference_needs(tmp_path, study):
    case = study["cases"]["example"]
    rules = dict(required=["need", "other"], effects={"a": ["need"], "b": ["need"]}, review=None, block=None)
    study["controls"] = {"example": dict(search=case["search"], context={"test": True}, assumptions=rules)}
    path = tmp_path / "study"
    pin = write_recovery_study(path, **study)
    result = trace_recovery(path, expected_id=pin, schedule="schedule")
    assert result["comparison"]["same_search"] == 1 and result["comparison"]["same_needs"] == 0
    assert result["differences"] == [
        {"subject": "case", "predicate": "requires", "object": "other", "expected": 1, "observed": 0}]
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("UPDATE study_condition SET observed=expected")
    with pytest.raises(ValueError, match="projection"):
        read_recovery_study(path, expected_id=pin)
    del rules["effects"]["b"]
    with pytest.raises(ValueError, match="coverage"):
        write_recovery_study(tmp_path/"bad", **study)


def _parent(study, *, slot=None, **limits):
    case = study["cases"]["example"]
    offers = [dict(v, id=k, **({"slot": slot} if slot else {})) for k, v in case["search"]["schedule"].items()]
    case["search"] = plan_recovery(offers, observed_at=at(0), as_of=at(60),
        planning={**case["inputs"]["binding"]["planning"], **limits},
        evaluate=lambda ids, ready: {"outcome": "reachable" if ids else "blocked"})
    return case


@pytest.mark.parametrize("gate", [{"not_before": at(50)}, {"deadline": at(3)}, {"unsupported": "x"}])
def test_unenforced_gate_must_not_appear_in_trace(tmp_path, study, gate):
    study["cases"]["example"]["inputs"]["gates"] = gate
    with pytest.raises(ValueError, match="gates|planning options"):
        write_recovery_study(tmp_path/"bad", **study)
    assert not (tmp_path/"bad").exists()


def test_link_preserves_the_reviewed_and_binding_coverage(tmp_path, study):
    case = _parent(study, requires_any=[["b"]])
    assert case["search"]["plans"] == [["b"]]
    assert study["schedules"]["schedule"]["plans"][0]["changes"] == ["a"]
    with pytest.raises(ValueError, match="Schedule differs"):
        write_recovery_study(tmp_path/"bad", **study)
    request = deepcopy(study["schedules"]["schedule"]["request"])
    request["planning"]["requires_any"].append(["b"])
    study["schedules"]["schedule"] = schedule_recovery(**request)
    assert write_recovery_study(tmp_path/"ok", **study)


def test_schedule_keeps_parent_slot_even_with_unchanged_coverage(tmp_path, study):
    _parent(study, slot="either")
    with pytest.raises(ValueError, match="Schedule differs"):
        write_recovery_study(tmp_path/"bad", **study)


def test_retiming_cannot_turn_two_exclusive_offers_into_one_solution(tmp_path, study):
    case = _parent(study, slot="either", requires_any=[["a"], ["b"]])
    assert case["search"]["status"] == "no_solution"
    request = deepcopy(study["schedules"]["schedule"]["request"])
    request["planning"]["requires_any"] += [["a"], ["b"]]
    study["schedules"]["schedule"] = schedule_recovery(**request)
    assert study["schedules"]["schedule"]["status"] == "minimum"
    with pytest.raises(ValueError, match="Schedule differs"):
        write_recovery_study(tmp_path/"bad", **study)
    for action in request["actions"]:
        action["slot"] = "either"
    study["schedules"]["schedule"] = schedule_recovery(**request)
    assert study["schedules"]["schedule"]["status"] == "no_solution"
    assert write_recovery_study(tmp_path/"ok", **study)


def test_schedule_cannot_drop_additional_host_protection(tmp_path, study):
    work = study["runs"]["work"]
    work["answer"]["claims"].append(dict(s="fix", p="protects", o="book", unit="U001"))
    study["expectations"]["work"] = rubric(work)
    parent = tmp_path/"protected"
    req_id = write_requirement_archive(parent, study["runs"])
    binding = bind_requirement_work(parent, expected_id=req_id, run_id="work", complete=True,
                                     active_guards=["fix"], offered=["a", "b"], accepted=list(range(1, 8)))
    study["cases"]["example"]["inputs"]["binding"] = binding
    case = _parent(study, protected=["book", "copy"])
    assert case["search"]["status"] == "no_solution"
    request = deepcopy(study["schedules"]["schedule"]["request"])
    request["planning"] = binding["planning"]
    study["schedules"]["schedule"] = schedule_recovery(**request)
    assert study["schedules"]["schedule"]["status"] == "minimum"
    with pytest.raises(ValueError, match="Schedule differs"):
        write_recovery_study(tmp_path/"bad", **study)
    request["planning"] = case["search"]["planning"]
    study["schedules"]["schedule"] = schedule_recovery(**request)
    assert study["schedules"]["schedule"]["status"] == "no_solution"
    assert write_recovery_study(tmp_path/"ok", **study)
