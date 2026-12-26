"""Only the host-bound schedule may supply costs, roles, releases and scope."""

import pytest

from sr_adapter.recovery_context import pack_recovery_context, resolve_recovery_selection
from sr_adapter.recovery_plans import plan_recovery
from test_recovery_plans import START, END, act, run

SCOPE = "0" * 64


def test_context_pins_indistinguishable_searches_to_case_and_archive():
    search = run(
        [act("first", "A", 20, 10, "p"), act("second", "B", 45, 20, "p")], {frozenset(["first", "second"])}
    )
    packet = pack_recovery_context({"one": search, "two": search}, scope_id=SCOPE)
    assert packet["columns"][2] == "elapsed_minutes"
    one, two = (packet["cases"][k] for k in ("one", "two"))
    assert one["reference"] != two["reference"]
    assert one["frontier"] == [[["first", "second"], 2, 45, 20, 1]]
    selection = dict(scope_id=SCOPE, case_id="one", reference=one["reference"], changes=["second", "first"])
    result = resolve_recovery_selection(search, **selection)
    assert result["simulation_only"] and result["plan"] == search["frontier"][0]
    assert [offer["actor_id"] for offer in result["offers"]] == ["A", "B"]
    assert resolve_recovery_selection(search, **selection, reported_cost=result["plan"]["cost"]) == result
    for edit in (
        {"scope_id": "a" * 64},
        {"case_id": "two"},
        {"reference": two["reference"]},
        {"changes": []},
        {"changes": ["first", "second", "first"]},
        {"reported_cost": {"changes": 1}},
    ):
        with pytest.raises(ValueError):
            resolve_recovery_selection(search, **dict(selection, **edit))
    for opts in ({"max_plans": 0}, {"max_bytes": 100}, {"scope_id": "other"}):
        with pytest.raises(ValueError):
            pack_recovery_context({"a": search}, **dict({"scope_id": SCOPE}, **opts))


def test_unknown_status_ties_truncation_and_exact_subminute_units():
    offers = [act(k, k, 30, 10, slot="same") for k in "abc"]
    plans = run(offers, {frozenset(k) for k in "abc"})
    waiting = run([], {frozenset()}, planning={"not_before": "2026-01-08T09:00:00.000010Z"})
    unknown = plan_recovery([], observed_at=START, as_of=END, evaluate=lambda *_: {"outcome": "undetermined"})
    packet = pack_recovery_context(
        {"t": plans, "wait": waiting, "unknown": unknown}, scope_id=SCOPE, max_plans=1
    )
    assert packet["columns"][2] == "elapsed_us"
    ties = packet["cases"]["t"]
    assert ties["frontier_count"] == 3 and len(ties["frontier"]) == 1 and ties["truncated"]
    assert packet["cases"]["wait"]["frontier"] == [[[], 0, 10, 0, 0]]
    entry = packet["cases"]["unknown"]
    assert entry["status"] == "undetermined" and entry["frontier"] == []
    with pytest.raises(ValueError, match="certified"):
        resolve_recovery_selection(
            unknown, scope_id=SCOPE, case_id="unknown", reference=entry["reference"], changes=[]
        )
