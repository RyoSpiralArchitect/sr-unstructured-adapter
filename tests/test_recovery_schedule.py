"""Minute-exact schedules for reviewed constraints. All timings are simulations."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from sr_adapter.recovery_schedule import office_windows, schedule_recovery, verify_schedule


def at(n):
    return (datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(minutes=n)).isoformat().replace("+00:00", "Z")


def job(key, minutes, actor="X", **opts):
    return dict(id=key, actor_id=actor, minutes=minutes, affects=[key], **opts)


def run(actions, *, guards=None, end=120, availability=None, eligibility="reviewed", max_orders=50, **limits):
    return schedule_recovery(
        actions, observed_at=at(0), as_of=at(end), planning={"requires_any": guards or [[r["id"]] for r in actions],
                                                             **limits},
        availability=availability if availability is not None else {r["actor_id"]: [[at(0), at(end)]] for r in actions},
        eligibility=eligibility, max_orders=max_orders,
    )


def test_conflict_resolved_without_defeating_protected_target():
    jobs = [job("rapid", 28, "P", earliest=at(2)), job("desk", 18, "D", earliest=at(77)),
            job("a", 12, earliest=at(26)), job("b", 10, earliest=at(35))]
    groups = [["rapid", "desk", "a"], ["rapid", "desk", "b"]]
    limits = dict(guards=groups, impact_edges=[["desk", "file"], ["rapid", "other"], ["other", "fwd"]])
    result = verify_schedule(run(jobs, **limits))
    pair = next(p for p in result["frontier"] if p["changes"] == ["a", "b"])
    assert pair["ready_at"] == at(48) and pair["timeline"][1]["start"] == at(38)
    assert pair["actor_minutes"]["nominal"] == {"X": 22}
    assert len(result["plans"]) == 2
    result = run(jobs, **limits, protected=["file", "fwd"])
    assert result["minimum_changes"] == 2
    assert run(jobs, **limits, protected=["file", "fwd"], deadline=at(47))["status"] == "no_solution"
    jobs[3]["actor_id"] = "Y"
    pair, = run(jobs, **limits, protected=["file", "fwd"])["plans"]
    assert pair["ready_at"] == at(45) and pair["cost"]["peak_minutes"] == 12


def test_later_approval_required_and_exact_expiry_fails():
    a = job("approval", 10, valid_for=10)
    b = job("issue", 5, "Y", after=["approval"])
    result = run([a, b], guards=[["issue"]], not_before=at(60))
    plan, = result["plans"]
    assert plan["timeline"][0]["start"] == at(41)
    assert plan["timeline"][0]["latest_finish"] == at(51)
    assert plan["ready_at"] == at(60)
    assert run([{**a, "finish_by": at(50)}, b], not_before=at(60))["status"] == "no_solution"
    assert run([{**a, "expires_at": at(60)}, b], not_before=at(60))["status"] == "no_solution"
    impossible = run([{**a, "valid_for": 5}, b])
    assert impossible["rejected_orders"] == {"lifetime": 1}
    assert run([{**a, "valid_for": 6}, b])["status"] == "minimum"


def test_shift_boundaries_delayed_for_a_break_and_precedence():
    # The first slot for a is useless because b cannot start before minute 45.
    windows = {"X": [[at(0), at(15)], [at(43), at(50)], [at(50), at(70)]], "Y": [[at(45), at(80)]]}
    a, b = job("a", 10, valid_for=7), job("b", 5, "Y", after=["a"])
    plan, = run([a, b], availability=windows)["frontier"]
    assert plan["ready_at"] == at(58)
    assert [j["start"] for j in plan["timeline"]] == [at(43), at(53)]
    assert run([dict(a, after=["b"]), b], availability=windows)["status"] == "no_solution"
    assert run([a, b], availability=dict(windows, Y=[]))["status"] == "no_solution"


def test_earliest_actor_order_and_partial_results_are_not_certified():
    a, b = job("a", 12), job("b", 10, finish_by=at(11))
    exact = run([a, b])
    assert [s["id"] for s in exact["plans"][0]["timeline"]] == ["b", "a"]
    assert exact["order_checks"] == 2
    partial = run([a, b], max_orders=1)
    assert (partial["status"], partial["plans"], partial["frontier"]) == ("limited", [], [])
    other = run([a, b], guards=[["a", "b"]], max_orders=1)
    assert other["status"] == "limited" and other["minimum_changes"] is None
    assert run([a, b], eligibility="undetermined")["status"] == "undetermined"
    assert run([a, b], eligibility="blocked")["order_checks"] == 0
    assert run([{**a, "slot": "one"}, {**b, "slot": "one"}])["status"] == "no_solution"
    exact["frontier"][0]["ready_at"] = at(0)
    with pytest.raises(ValueError, match="replay"):
        verify_schedule(exact)


def test_calendar_union_and_dst():
    data = json.loads((Path(__file__).resolve().parents[1]/"examples/public-recovery/facts.json").read_bytes())
    opts = dict(zone="Europe/London", opens="09:00", closes="17:00", holidays=data["uk-days.json"])
    assert office_windows("2027-01-01", "2027-01-05", **opts) == [
        ["2027-01-05T09:00:00Z", "2027-01-05T17:00:00Z"]]
    assert office_windows("2026-06-01", "2026-06-01", **opts)[0][0] == "2026-06-01T08:00:00Z"
    for day in ("2026-03-29", "2026-10-25"):
        with pytest.raises(ValueError, match="unambiguous"):
            office_windows(day, day, zone="Europe/London", opens="01:30", closes="03:00", weekdays=[6])
    with pytest.raises(ValueError, match="cover"):
        office_windows("1990-01-01", "1990-01-02", **opts)


def test_empty_plan_and_reject_partial_definitions():
    kwargs = dict(observed_at=at(0), as_of=at(30), availability={}, planning={"not_before": at(5)},
                  eligibility="reviewed")
    row, = schedule_recovery([], **kwargs)["frontier"]
    assert row["changes"] == [] and row["ready_at"] == at(5)
    assert schedule_recovery([], **{**kwargs, "planning": {"not_before": at(31)}})["status"] == "no_solution"
    for kw in ({"availability": {}}, {"availability": {"X": [[at(3), at(3)]]}}, {"capacity_minutes": {"Y": 2}},
               {"guards": [["b"]]}, {"eligibility": True}, {"max_orders": 0}):
        with pytest.raises(ValueError):
            run([job("a", 10)], **kw)
    for bad in (job("a", 0), job("a", 2, after=["a"]), job("a", 2, earliest=at(2).replace("00Z", "01Z"))):
        with pytest.raises(ValueError):
            run([bad])


def _robust(actions, scenarios, *, groups=None, select=None, **opts):
    return schedule_recovery(actions, observed_at=at(0), as_of=at(90),
                             availability={j["actor_id"]: [[at(0), at(90)]] for j in actions},
                             planning={"requires_any": groups or [[j["id"]] for j in actions], **opts},
                             eligibility="reviewed", scenarios=scenarios, select=select)


def test_shorter_approval_can_be_worse_than_its_longest_duration():
    tasks = [job("a", 30, valid_for=25), job("b", 5, "Y", after=["a"])]
    assert run(tasks)["status"] == "minimum"
    stressed = {"variable": {"minutes": {"a": [10, 30]}}}
    result = _robust(tasks, stressed)
    assert verify_schedule(result)["status"] == "no_solution"
    assert result["rejected_orders"] == {"lifetime": 1}
    tasks[0]["valid_for"] = 26
    plan, = _robust(tasks, stressed, not_before=at(60))["frontier"]
    assert plan["ready_at"] == at(60)
    first = plan["timeline"][0]
    assert first["start"] == at(25) and first["earliest_finish"] == at(35) and first["latest_finish"] == at(55)


def test_stress_compares_shared_and_scenario_specific_alternatives():
    tasks = [job("a", 10), job("b", 20, "Y")]
    scenario = {"X-away": {"availability": {"X": []}}, "Y-away": {"availability": {"Y": []}}}
    groups = [["a", "b"]]
    assert _robust(tasks, scenario, groups=groups)["status"] == "no_solution"
    for case, choice in (("X-away", "b"), ("Y-away", "a"), ("nominal", "a")):
        assert _robust(tasks, scenario, groups=groups, select=case)["frontier"][0]["changes"] == [choice]
    tasks.append(job("backup", 35, "Z"))
    groups[0].append("backup")
    only, = _robust(tasks, scenario, groups=groups)["plans"]
    assert only["changes"] == ["backup"]


def test_duration_calendars_correlate_with_load_and_occupancy():
    # No case needs 60 worker minutes. A fixed order still reserves a 60-minute horizon.
    tasks = [job("a", 10), job("b", 10)]
    stress = {"slow-a": {"minutes": {"a": [30, 30]}}, "slow-b": {"minutes": {"b": [30, 30]}}}
    plan, = _robust(tasks, stress, max_actor_minutes=40)["frontier"]
    assert plan["ready_at"] == at(60) and plan["cost"]["peak_minutes"] == 40
    assert _robust(tasks, stress, max_actor_minutes=39)["status"] == "no_solution"
    # Intersect feasible starting times. A shorter open window in a fast case need not exclude a common start.
    stress = {"short": {"minutes": {"a": [10, 10]}, "availability": {"X": [[at(0), at(10)]]}}}
    assert _robust([job("a", 30)], stress)["frontier"][0]["ready_at"] == at(30)


@pytest.mark.parametrize("scenario", [
    {}, {"nominal": {"minutes": {}}}, {"bad": {"minutes": {"b": [1, 2]}}},
    {"bad": {"availability": {"Z": []}}}, {"bad": {"minutes": {"a": [True, 5]}}},
    {"bad": {"minutes": {"a": [10, 5]}}}, {"bad": {"minutes": {"a": [1]}}},
])
def test_bad_stress_inputs(scenario):
    with pytest.raises(ValueError):
        _robust([job("a", 1)], scenario)


def test_archive_and_cli_connect_plan_to_timing_and_scenario_load(tmp_path, capsys):
    from contextlib import closing
    import sqlite3

    from sr_adapter.cli import main
    from sr_adapter.schedule_archive import read_schedule_archive

    sample = _robust([job("a", 15)], {"slow": {"minutes": {"a": [10, 30]}}})
    path, db = tmp_path/"request.json", tmp_path/"planned.sqlite"
    path.write_text(json.dumps(sample["request"]))
    assert main(["knowledge", "ontology", "schedule-recovery", str(path), "--database", str(db)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert sample == output["simulation"]
    assert read_schedule_archive(db, expected_id=output["archive_id"])["schedules"] == {"recovery": sample}
    with closing(sqlite3.connect(db)) as con, con:
        assert dict(con.execute("SELECT scenario,minutes FROM sched_load")) == {"nominal": 15, "slow": 30}
        con.execute("UPDATE sched_step SET latest_finish=earliest_finish")
    with pytest.raises(ValueError, match="mismatch"):
        read_schedule_archive(db)


def test_small_independent_oracle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_recovery_schedule import check

    result = check(n=100)
    assert result["differences"] == 0 and result["feasible"] and result["infeasible"]


def test_project_precedence_before_spending_the_actor_order_budget():
    keys = [f"a{i:02}" for i in range(10)]
    tasks = [job(k, 5, after=keys[i+1:i+2]) for i, k in enumerate(keys)]
    # Only one of 10! orders is possible. Do not spend the entire budget on cycles.
    for actors in ("X", "XY", "XYZZ"):
        case = [dict(t, actor_id=actors[i % len(actors)]) for i, t in enumerate(tasks)]
        result = run(case, guards=[[keys[0]]], max_orders=1)
        assert result["status"] == "minimum" and result["order_checks"] == 1
        plan, = result["plans"]
        assert plan["ready_at"] == at(50)
        assert [s["id"] for s in plan["timeline"]] == keys[::-1]
    tasks[-1]["after"] = [keys[0]]
    result = run(tasks, guards=[[keys[0]]], max_orders=1)
    assert result["status"] == "no_solution" and result["rejected_orders"] == {"cycle": 1}


def test_two_actors_cross_precedence_removes_only_the_cyclic_order():
    jobs = [job("a", 1, "X"), job("b", 1, "X", after=["c"]),
            job("c", 1, "Y"), job("d", 1, "Y", after=["a"])]
    result = run(jobs, max_orders=3)
    assert result["order_checks"] == 3 and result["status"] == "minimum"
    assert result["frontier"][0]["ready_at"] == at(2)
    assert run(jobs, max_orders=2)["status"] == "limited"


def test_office_hours_require_valid_boundaries_even_on_closed_days():
    with pytest.raises(ValueError, match="HH:MM"):
        office_windows("2026-06-07", "2026-06-07", zone="UTC", opens="08:70", closes="20:00")


def test_retiming_keeps_fixed_exclusivity_and_both_sets_of_protections(monkeypatch):
    from sr_adapter.recovery_plans import plan_recovery

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demo_requirement_schedules import request

    def run(key):
        return dict(id=key, actor_id=key, minutes=15, affects=[key], slot="single", at="2026-01-05T01:00:00Z")

    plan = plan_recovery(
        [run("a"), run("b")], observed_at="2026-01-05T00:00:00Z", as_of="2026-01-05T08:00:00Z",
        planning={"requires_any": [["a"]], "protected": ["ledger"]},
        evaluate=lambda ids, at: {"outcome": "blocked"})
    case = {"search": plan, "inputs": {"binding": {"planning": {"requires_any": [["b"]],
        "protected": ["notice"]}}, "block": None, "review": None}}
    req = request("jp-demo", case, None)
    assert req["planning"]["protected"] == ["ledger", "notice"]
    assert req["planning"]["requires_any"] == [["a"], ["b"]]
    assert all(job["slot"] == "single" for job in req["actions"])
    assert schedule_recovery(**req)["status"] == "no_solution"
    for job in req["actions"]:
        del job["slot"]
    assert schedule_recovery(**req)["status"] == "minimum"


def test_calendar_validation_matches_working_days():
    from sr_adapter.working_days import working_day_window

    day = "2026-01-05"
    base = {"valid_from": day, "valid_through": "2026-01-08", "holidays": {"east": []}}
    for bad in ({"source_sha256": "not-a-digest"}, {"holidays": {" ": []}},
                {"holidays": {"north": [day, day]}}, {"holidays": {str(i): [] for i in range(65)}}):
        with pytest.raises(ValueError):
            office_windows(day, day, zone="UTC", opens="09:00", closes="17:00", holidays={**base, **bad})
        with pytest.raises(ValueError):
            working_day_window(day, 1, **{**base, **bad})
