"""Synthetic multi-lot growth test or public-record scenarios with hypothetical work."""

import argparse
from itertools import product
import json
from pathlib import Path

from sr_adapter.recovery_analysis import constrain_recovery
from sr_adapter.recovery_plans import plan_recovery


def simulate(n, *, declare, max_checks=1024):
    """Each independent lot needs both checks or a combined job."""
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("Use 1..8 synthetic lots")
    jobs, needs = [], []
    for i in range(1, n + 1):
        for action, finish, effort, target in [
            ("rapid", "09:30", 28, "shared-register"),
            ("first", "09:38", 12, f"record{i}"),
            ("second", "09:45", 10, f"check{i}"),
            ("desk", "10:35", 18, f"lot{i}"),
        ]:
            jobs.append(
                {
                    "id": f"l{i}-{action}",
                    "at": "2026-12-18T" + finish + ":00Z",
                    "actor_id": f"actor{i}-{action}",
                    "minutes": effort,
                    "affects": [target],
                }
            )
        for action in ("first", "second"):
            needs.append([f"l{i}-{key}" for key in ("rapid", "desk", action)])

    def assess(ids, ready):
        ok = all(set(ids).intersection(group) for group in needs)
        return {"outcome": "reachable" if ok else "blocked"}

    options = {"impact_edges": [["shared-register", "archive"], ["archive", "audit"], ["audit", "common"]]}
    if declare:
        options["requires_any"] = needs
    return plan_recovery(
        jobs,
        observed_at="2026-12-18T09:00:00Z",
        as_of="2026-12-18T12:00:00Z",
        planning=options,
        max_checks=max_checks,
        evaluate=assess,
    )


def check(n, result):
    """Independent closed forms for this fixture, including all count ties."""
    smallest = {
        frozenset(f"l{i}-{part}" for i, part in enumerate(parts, 1))
        for parts in product(("rapid", "desk"), repeat=n)
    }
    expected = {}
    for parts, cost in [
        (("rapid",), (n, 30, 28, 4)),
        (("desk",), (n, 95, 18, n)),
        (("first", "second"), (2 * n, 45, 12, 2 * n)),
    ]:
        expected[frozenset(f"l{i}-{part}" for i in range(1, n + 1) for part in parts)] = cost
    frontier = {
        frozenset(row["changes"]): (
            row["cost"]["changes"],
            row["cost"]["elapsed_us"] / 60000000,
            row["cost"]["peak_minutes"],
            row["cost"]["impact_count"],
        )
        for row in result["frontier"]
    }
    if (
        result["status"] != "minimum"
        or result["unchecked"]
        or result["minimum_changes"] != n
        or len(result["plans"]) != len(smallest)
        or set(map(frozenset, result["plans"])) != smallest
        or len(result["frontier"]) != 3
        or frontier != expected
    ):
        raise ValueError(f"Result differs from the analytic solutions for {n} lots")


def compare():
    rows = []
    for n in range(1, 9):
        for declare in (False, True):
            s = simulate(n, declare=declare)
            if declare or s["status"] != "limited":
                check(n, s)
            if len(s["trials"]) + s["pruned"] + s["unchecked"] != 2 ** (4 * n):
                raise ValueError("Search space accounting mismatch")
            rows.append(
                dict(
                    lots=n,
                    requirements=declare,
                    status=s["status"],
                    search_id=s["search_id"],
                    combinations=s["compatible_sets"],
                    checks=len(s["trials"]),
                    pruned=s["pruned"],
                    unchecked=s["unchecked"],
                    precheck=s.get("coverage"),
                    minimum_changes=s["minimum_changes"],
                    ties=len(s["plans"]),
                    frontier=len(s["frontier"]),
                )
            )
    return rows


def public_comparison(directory=None):
    """Declare only the necessary tasks already stated by the case author."""
    from public_recovery_cases import build_cases, checker
    from public_recovery_sources import load_snapshot

    def decision(s):
        return (
            s["status"],
            s["minimum_changes"],
            sorted(s["plans"]),
            sorted(s["frontier"], key=lambda plan: plan["changes"]),
        )

    rows = {}
    for name, case in build_cases(*load_snapshot(directory)).items():
        rules = case["inputs"]["assumptions"]
        original = case["search"]
        clauses = set()
        # A source gap or independent block takes precedence over work.
        # Such cases and pure waits stay on the unmodified search.
        if not (rules["review"] or rules["block"]):
            for need in rules["required"]:
                clauses.add(tuple(sorted(k for k, fixes in rules["effects"].items() if need in fixes)))
        limits = {"requires_any": [list(c) for c in sorted(clauses)]} if clauses else {}
        replay = constrain_recovery(original, limits=limits, evaluate=checker(case["inputs"]))
        if decision(replay) != decision(original) or replay["unchecked"] or original["unchecked"]:
            raise ValueError(f"Decision mismatch or incomplete search for {name}")
        rows[name] = dict(
            status=replay["status"],
            assumptions=limits,
            before=len(original["trials"]),
            after=len(replay["trials"]),
            before_id=original["search_id"],
            after_id=replay["search_id"],
            checks_before=sum(t["outcome"] != "infeasible" for t in original["trials"]),
            checks_after=sum(t["outcome"] != "infeasible" for t in replay["trials"]),
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="Compare the 24 public-record scenarios")
    parser.add_argument("--sources", type=Path, help="Local public source snapshot for --public")
    args = parser.parse_args()
    if args.sources and not args.public:
        parser.error("--sources needs --public")
    print(json.dumps(public_comparison(args.sources) if args.public else compare(), indent=2))
