"""Positive preconditions are explicit assumptions. All verdicts still need replay."""
from pathlib import Path

import pytest

from sr_adapter.recovery_analysis import constrain_recovery, explain_recovery
from sr_adapter.recovery_archive import read_recovery_archive, write_recovery_archive
from sr_adapter.recovery_plans import plan_recovery, verify_recovery
from test_recovery_plans import END, START, act, run


def test_overlapping_requirements_and_reordered_trials():
    # Shared offer 'z' alone meets every clause. Other selections may
    # spare one actor, so the two-job alternative also belongs here.
    offers = [act("a", "R", 50, 10, "a"), act("b", "S", 10, 10, "b"), act("z", "T", 30, 20, "z")]
    groups = [["z", "a"], ["b", "z"]]
    evaluated = []

    def accept(ids, ready):
        evaluated.append(ids)
        assert {"a", "z"}.intersection(ids) and {"b", "z"}.intersection(ids)
        return {"outcome": "reachable"}

    def search(rows, conditions):
        return plan_recovery(rows, observed_at=START, as_of=END, evaluate=accept,
                             planning={"requires_any": conditions})

    result = search(offers, groups)
    assert ("b", "a") in evaluated
    assert result["plans"] == [["z"]]
    assert {tuple(row["changes"]) for row in result["frontier"]} == {("z",), ("b", "a")}
    assert result == search(offers[::-1], [c[::-1] for c in groups[::-1]])
    missing = explain_recovery(result, ["a"])
    assert missing["missing_requirements"] == [["b", "z"]]
    assert missing["resource_conflict"] == "uncovered_requirement"
    assert not missing["evaluated"] and missing["trial"] is None
    narrowed = constrain_recovery(result, limits={"requires_any": [["a"], ["a", "z"]]}, evaluate=accept)
    assert narrowed["planning"]["requires_any"] == [["a"], ["a", "z"], ["b", "z"]]
    assert set(map(tuple, narrowed["plans"])) == {("b", "a"), ("z", "a")}


def test_larger_known_solution_must_yield_to_smaller_one_and_preserve_cost_ties():
    offers = [act(k, k, m, 5) for k, m in zip("zabc", [50, 10, 20, 60])]
    answer = run(offers, {frozenset("ab"), frozenset("z"), frozenset("c")},
                 planning={"requires_any": [["a", "z", "c"]]})
    first = next(t for t in answer["trials"] if t["outcome"] == "reachable")
    assert first["changes"] == ["a", "b"]
    assert answer["plans"] == [["z"], ["c"]]
    assert {tuple(t["changes"]) for t in answer["frontier"]} == {("a", "b"), ("z",)}
    assert len(answer["trials"]) + answer["pruned"] == 16


def test_coverage_contradiction_can_be_replayed_without_any_domain_calls(tmp_path):
    offers = [act(k, k, 10, 5, slot="slot") for k in "ab"]
    answer = run(offers, {frozenset("a")}, planning={"requires_any": [["a"], ["b"]]})
    assert answer["status"] == "no_solution" and not answer["trials"]
    assert answer["coverage"]["uncovered"] == answer["pruned"] == answer["compatible_sets"] == 3
    from sr_adapter.ontology_proof_tools import _compact_search

    view = _compact_search(dict(answer, operation="append_approval", candidates={}))
    assert not view["empty_set_trial"] and view["checks"] == view["trials_shown"] == 0
    baseline = run(offers, {frozenset()})
    assert _compact_search(dict(baseline, operation="append_approval", candidates={}))["empty_set_trial"]
    db = tmp_path / "results.sqlite"
    key = write_recovery_archive(db, cases={"c": dict(search=answer, inputs={}, evidence=[])}, evidence={})
    assert read_recovery_archive(db, expected_id=key)["cases"]["c"]["search"] == answer
    for bad in (None, 1, [], [[]], ["a"], [["a", "a"]], [["a"], ["a"]], [["a", "b"], ["b", "a"]],
                [["missing"]], [["a"]] * 65, [[None]]):
        with pytest.raises(ValueError):
            run(offers, set(), planning={"requires_any": bad})


def test_coverage_structural_budget_is_separate_and_conservative():
    # Many prefixes before the last two requirements conflict. There
    # must be a finite work bound even with zero calls to the evaluator.
    clauses = [[f"g{i}a", f"g{i}b"] for i in range(12)]
    offers = [act(k, k, 10, 1) for pair in clauses for k in pair]
    offers.extend(act(k, k, 30, 10, slot="late") for k in "yz")
    answer = run(offers, set(), planning={"requires_any": [*clauses, ["y"], ["z"]]})
    assert not answer["trials"] and answer["status"] == "limited"
    assert answer["coverage"]["visited"] == answer["coverage"]["state_limit"]
    assert answer["unchecked"] > 0 and answer["unchecked"] + answer["pruned"] == 3 * 2**24
    assert answer["minimum_changes"] is None and not answer["plans"] and not answer["frontier"]
    late = run(offers, set(), planning={"requires_any": [*clauses, ["y"], ["z"]],
                                        "deadline": START, "not_before": END}, max_checks=1)
    assert late["status"] == "no_solution" and len(late["trials"]) == 1
    assert late["trials"][0]["reason"] == "deadline" and late["coverage"]["visited"] == 1


def test_multi_lot_scale_against_analytic_frontiers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_recovery_coverage import check, simulate

    for n in (1, 3, 4, 8):
        answer = simulate(n, declare=True)
        check(n, answer)
        stats = answer["coverage"]
        assert answer["compatible_sets"] == len(answer["trials"]) + answer["pruned"] == 2**(4*n)
        assert answer["pruned"] == stats["uncovered"] + stats["dominated"] + sum(
            t.get("pruned", 0) for t in answer["trials"])
    assert len(answer["trials"]) == 257 and len(answer["plans"]) == 256
    assert verify_recovery(answer) == answer
    limited = simulate(8, declare=True, max_checks=256)
    assert limited["status"] == "limited" and limited["unchecked"] > 0
    assert limited["minimum_changes"] is None and limited["plans"] == limited["frontier"] == []
    assert simulate(4, declare=False)["status"] == "limited"
