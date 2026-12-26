"""A separate powerset oracle checks that bounded planning never invents a best plan."""
from copy import deepcopy
from itertools import combinations
import random

import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.recovery_plans import plan_recovery
from sr_adapter.tables import canonical_json

START = "2026-01-08T09:00:00Z"
END = "2026-01-08T12:00:00Z"


def act(key, who, minute, effort, *targets, **opts):
    return dict(id=key, actor_id=who, at=f"2026-01-08T{9+minute//60:02}:{minute%60:02}:00Z",
                minutes=effort, affects=list(targets), **opts)


def run(actions, feasible, **opts):
    def check(keys, ready):
        return {"outcome": "reachable" if frozenset(keys) in feasible else "blocked",
                "checked_time": ready}
    return plan_recovery(actions, observed_at=START, as_of=END, evaluate=check, **opts)


def test_frontier_across_cardinalities_exact_ties_and_exclusive_slots():
    offers = [
        act("standard", "R", 90, 20, "queue", slot="sign"),
        act("urgent", "L", 30, 30, "primary", slot="sign"),
        act("also", "M", 30, 30, "primary", slot="sign"),
        act("slow", "U", 120, 45, "primary", slot="sign"),
        act("first", "CA", 40, 8, "review"),
        act("second", "CB", 40, 8, "review"),
    ]
    originally = deepcopy(offers)
    limits = {"impact_edges": [["primary", "audit"], ["audit", "archive"], ["archive", "primary"]]}
    feasible = {frozenset([o["id"]]) for o in offers[:4]} | {frozenset(["first", "second"])}
    answer = run(offers, feasible, planning=limits)
    assert answer == run(list(reversed(offers)), feasible, planning={"impact_edges": limits["impact_edges"][::-1]})
    assert answer["status"] == "minimum" and answer["compatible_sets"] == 20
    assert answer["minimum_changes"] == 1 and len(answer["plans"]) == 4
    winners = {tuple(k["changes"]): k for k in answer["frontier"]}
    assert set(winners) == {("standard",), ("urgent",), ("also",), ("first", "second")}
    assert winners["urgent",]["affected"] == ["archive", "audit", "primary"]
    assert winners["first", "second"]["cost"] == dict(
        changes=2, elapsed_us=2400000000, peak_minutes=8, impact_count=1)
    assert winners["first", "second"]["total_minutes"] == 16
    assert all(t["ready_at"] == t["checked_time"] for t in answer["trials"])
    assert offers == originally
    assert answer["search_id"] == sha256(canonical_json({k: v for k, v in answer.items() if k != "search_id"}))
    assert answer["pruned"] and len(answer["trials"]) + answer["pruned"] == 20
    narrowed = run(offers, feasible, planning={**limits, "protected": ["archive"], "deadline": offers[-1]["at"]})
    assert narrowed["minimum_changes"] == 2 and narrowed["plans"] == [["first", "second"]]
    assert {t["reason"] for t in narrowed["trials"] if "reason" in t} >= {"protected_target", "deadline"}


def test_nonoverlap_real_load_wait_microseconds_and_exact_deadline():
    a = act("a", "A", 30, 30, "foo")
    b = act("b", "A", 60, 30, "foo", "bar")
    c = act("c", "B", 60, 40, "bar")
    feasible = {frozenset("abc")}
    opts = dict(not_before="2026-01-08T10:00:00.000001Z", deadline="2026-01-08T10:00:00.000001Z",
                capacity_minutes={"A": 60, "B": 40}, max_actor_minutes=60, max_impacts=2, max_changes=3)
    plan, = run([a, b, c], feasible, planning=opts)["frontier"]
    assert plan["cost"] == dict(changes=3, elapsed_us=3600000001, peak_minutes=60, impact_count=2)
    assert plan["load_minutes"] == {"A": 60, "B": 40}
    for field, value, why in [
        ("max_changes", 2, "change_limit"), ("deadline", b["at"], "deadline"),
        ("capacity_minutes", {"A": 59}, "capacity"), ("max_actor_minutes", 59, "actor_limit"),
        ("max_impacts", 1, "impact_limit"), ("protected", ["foo"], "protected_target"),
    ]:
        result = run([a, b, c], feasible, planning={field: value, "not_before": opts["not_before"]})
        assert result["status"] == "no_solution" and result["frontier"] == []
        assert any(t.get("reason") == why for t in result["trials"])
    for changed, why in [(dict(b, at="2026-01-08T09:59:59.999999Z"), "actor_overlap"),
                         (dict(b, minutes=61), "work_before_observation")]:
        result = run([a, changed, c], feasible)
        assert result["status"] == "no_solution"
        assert any(t.get("reason") == why for t in result["trials"])


def test_unknown_limit_and_no_changes_are_distinct():
    offers = [act("a", "A", 20, 5), act("b", "B", 10, 10)]
    partial = run(offers, {frozenset("b")}, max_checks=2)
    assert partial["status"] == "limited" and partial["unchecked"] == 1
    assert partial["frontier"] == partial["plans"] == [] and partial["minimum_changes"] is None
    uncertain = plan_recovery(offers, observed_at=START, as_of=END, evaluate=lambda ids, at: {
        "outcome": "undetermined" if not ids else "reachable"})
    assert uncertain["status"] == "undetermined" and uncertain["frontier"] == []
    wait = run([], {frozenset()}, planning={"not_before": "2026-01-08T19:00:00+09:00"})
    assert wait["minimum_changes"] == 0 and wait["frontier"][0]["ready_at"] == "2026-01-08T10:00:00Z"
    empty = run([act("a"+str(i), "A", i+1, 1) for i in range(32)], {frozenset()}, max_checks=1)
    assert empty["status"] == "minimum" and empty["pruned"] == (1 << 32) - 1
    assert empty["unchecked"] == 0 and len(empty["trials"]) == 1


def test_unknown_metadata_is_not_free_and_callback_cannot_write_costs():
    action = act("a", "R", 30, 10, "x")
    for values in ({"minutes": None}, {"minutes": True}, {"minutes": -1}, {"minutes": 0},
                   {"affects": None}, {"affects": ["x", "x"]}, {"affects": [None]}, {"scope": {}},
                   {"slot": ""}, {"id": "../a"}, {"at": START}, {"actor_id": 1}):
        with pytest.raises(ValueError):
            run([dict(action, **values)], set())
    for options in ({"cost": 0}, {"capacity_minutes": {"unknown": 2}}, {"protected": None},
                    {"impact_edges": [["x"]]}, {"impact_edges": [["x", "y"], ["x", "y"]]},
                    {"max_impacts": False}, {"max_changes": 2.5}, {"not_before": "2026-01-08"}):
        with pytest.raises(ValueError):
            run([action], set(), planning=options)
    for bad in [None, {}, {"outcome": "open"}, {"outcome": "reachable", "cost": {}}]:
        with pytest.raises(ValueError):
            plan_recovery([action], observed_at=START, as_of=END, evaluate=lambda ids, at: bad)
    with pytest.raises(ValueError, match="Duplicate"):
        run([action, action], set())
    with pytest.raises(ValueError):
        run([action], set(), max_checks=True)


@pytest.mark.parametrize("covered", [False, True])
def test_exhaustive_independent_oracle_with_nonmonotone_truth_table(covered):
    rng = random.Random(31349)
    requirements = random.Random(7928)
    for _ in range(60):
        # Alternatives in the same slot may be scheduled very far apart.
        slots = [0, 1, 2, 1, 3, 4, 5, 0]
        clauses = set()
        if covered:
            for _ in range(requirements.randint(1, 6)):
                clauses.add(tuple(sorted(requirements.sample("01234567", requirements.randint(1, 6)))))
        end = [rng.randint(5, 105) for _ in slots]
        actors = [rng.choice("ABC") for _ in slots]
        minutes = [rng.randint(1, 23) for _ in slots]
        seeds = [rng.choice("pqr") for _ in slots]
        offers = [act(str(i), actors[i], end[i], minutes[i], seeds[i], slot="slot"+str(slots[i]))
                  for i in range(len(slots))]
        feasible, vectors, compatible = set(), {}, 0
        for count in range(len(slots)+1):
            for indices in combinations(range(len(slots)), count):
                if len({slots[i] for i in indices}) != count:
                    continue
                compatible += 1
                if rng.random() >= (0.02 if count <= 1 else 0.37):
                    continue
                plan = frozenset(str(i) for i in indices)
                feasible.add(plan)
                if any(plan.isdisjoint(clause) for clause in clauses):
                    continue
                load = {k: 0 for k in "ABC"}
                busy, affected = set(), set()
                for i in indices:
                    load[actors[i]] += minutes[i]
                    interval = {(actors[i], m) for m in range(end[i]-minutes[i], end[i])}
                    if end[i] < minutes[i] or busy & interval or load[actors[i]] > 32:
                        break
                    busy |= interval
                    affected |= set({"p": "pq", "q": "q", "r": "pqr"}[seeds[i]])
                else:
                    vectors[plan] = (count, max([15] + [end[i] for i in indices]) * 60000000,
                                     max(load.values()), len(affected))

        def efficient(v):
            return not any(w != v and all(i <= j for i, j in zip(w, v)) for w in vectors.values())

        limits = {"max_actor_minutes": 32, "impact_edges": [["p", "q"], ["r", "p"]],
                  "not_before": "2026-01-08T09:15:00Z"}
        if covered:
            limits["requires_any"] = [list(c) for c in sorted(clauses)]
        result = run(offers, feasible, planning=limits)
        assert result["unchecked"] == 0 and result["compatible_sets"] == compatible
        assert len(result["trials"]) + result["pruned"] == compatible
        best = min(map(len, vectors), default=None)
        assert result["minimum_changes"] == best
        assert set(map(frozenset, result["plans"])) == {k for k in vectors if len(k) == best}
        output = {frozenset(r["changes"]): tuple(r["cost"][k] for k in result["objectives"])
                  for r in result["frontier"]}
        assert output == {p: v for p, v in vectors.items() if efficient(v)}
