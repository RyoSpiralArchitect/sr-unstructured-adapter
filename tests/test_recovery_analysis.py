"""Capacity and named-impact constraints can bring dominated actions back."""
from copy import deepcopy

import pytest

from sr_adapter.recovery_analysis import constrain_recovery, explain_recovery
from sr_adapter.recovery_plans import plan_recovery
from test_recovery_plans import START, END, act


def _check(ids, at):
    return {"outcome": "reachable" if ids else "blocked"}


def _base():
    return plan_recovery([act("quick", "P", 30, 10, "core"), act("backup", "B", 45, 20, "alternate")],
                         observed_at=START, as_of=END, evaluate=_check,
                         planning={"protected": ["frozen"], "capacity_minutes": {"P": 15},
                                   "not_before": "2026-01-08T09:20:00.000001Z",
                                   "deadline": "2026-01-08T11:00:00Z", "max_actor_minutes": 30})


def test_add_constraints_can_admit_a_previously_dominated_option():
    base = _base()
    keep = deepcopy(base)
    assert [p["changes"] for p in base["frontier"]] == [["quick"]]
    explanation = explain_recovery(base, ["backup"])
    assert explanation["evaluated"] and not explanation["on_frontier"]
    assert explanation["alternatives"] == [{"changes": ["quick"], "dominates_cost": True, "delta": {
        "elapsed_us": -900_000_000, "peak_minutes": -10, "impact_count": 0, "changes": 0}}]
    for extra in ({"protected": ["core"]}, {"capacity_minutes": {"P": 0}}):
        revised = constrain_recovery(base, limits=extra, evaluate=_check)
        assert revised["plans"] == [["backup"]]
        assert "frozen" in revised["planning"]["protected"]
    assert constrain_recovery(base, limits={"not_before": START, "deadline": END, "max_actor_minutes": 100,
                                          "capacity_minutes": {"P": 100}}, evaluate=_check) == base == keep
    with pytest.raises(ValueError, match="impact model"):
        constrain_recovery(base, limits={"impact_edges": []}, evaluate=_check)
    assert constrain_recovery(base, limits={}, evaluate=_check, max_checks=1)["status"] == "limited"
    assert constrain_recovery(base, limits={"deadline": START}, evaluate=_check)["status"] == "no_solution"


def test_untested_set_has_costs_but_no_domain_outcome():
    base = _base()
    detail = explain_recovery(base, ["backup", "quick"])
    assert detail["trial"] is None and not detail["evaluated"] and not detail["on_frontier"]
    assert detail["alternatives"][0]["dominates_cost"]
    assert detail["timeline"]["backup"]["start"] == "2026-01-08T09:25:00Z"
    assert detail["peak_actors"] == ["B"] and not detail["overlaps"]
    assert explain_recovery(base, [])["release_wait_us"] == 1_200_000_001
    for invalid in ("P", ["P"], ["quick", "quick"], [None]):
        with pytest.raises(ValueError):
            explain_recovery(base, invalid)


def test_diagnostic_paths_shortest_with_cycles_and_overlapping_work():
    offers = [act("a", "P", 30, 15, "core", slot="one"), act("b", "P", 40, 30, "new"),
              act("c", "P", 42, 2, "shared", slot="one")]
    limits = {"impact_edges": [["core", "update"], ["update", "shared"], ["shared", "core"],
                               ["new", "shared"]], "protected": ["shared"]}
    result = plan_recovery(offers, observed_at=START, as_of=END, evaluate=_check, planning=limits)
    x = explain_recovery(result, ["a", "b"])
    assert x["protected_hits"] == ["shared"] and x["resource_conflict"] == "protected_target"
    assert x["impact_paths"]["shared"] == {"action": "b", "via": ["new", "shared"]}
    assert set(x["affected"]) == set(x["impact_paths"])
    assert x["overlaps"] == [{"actions": ["a", "b"], "actor_id": "P", "overlap_us": 900_000_000}]
    assert explain_recovery(result, ["c", "b"])["overlaps"] == []
    with pytest.raises(ValueError, match="exclusive"):
        explain_recovery(result, ["c", "a"])
    with pytest.raises(ValueError, match="outside"):
        plan_recovery([dict(offers[0], at="0001-01-01T00:00:01Z")], observed_at="0001-01-01T00:00:00Z",
                      as_of=END, evaluate=_check)
