"""Bind a reviewed, closed work instruction to the existing recovery planner.

This boundary does not infer applicability, resources, time estimates or legal
authority. A caller selects a verified run, the accepted statements and active
guards. Required work is AND across needs and OR within each need's options.
"""
from collections import defaultdict

from .recovery_plans import _id, _ids, validate_planning
from .requirement_archive import read_requirement_archive

_OPERATIONS = {"requires", "option", "affects", "propagates", "protects"}


def bind_requirement_work(database, *, expected_id, run_id, accepted, active_guards, offered, complete):
    """Return a coverage/impact projection with source references. Never execute a change.

    complete=True asserts that a reviewer has checked the completeness of
    this selected instruction, including impacts, offered options and guards.
    A missing option/seed still fails validation. An empty active list is an
    explicit caller decision, not a conclusion from the absence of claims.
    """
    if complete is not True or not expected_id:
        raise ValueError("Require the pinned archive and a reviewed complete work instruction")
    archive = read_requirement_archive(database, expected_id=expected_id)
    return _bind(archive["checked"], expected_id, run_id, accepted, active_guards, offered)


def _bind(checked, expected_id, run_id, accepted, active_guards, offered):
    if _id(run_id) not in checked:
        raise ValueError("Unknown extraction run")
    run = checked[run_id]
    by_id = {r["claim"]: r for r in run["claims"]}
    if (type(accepted) is not list or not accepted or any(type(n) is not int or n not in by_id for n in accepted)
            or len(set(accepted)) != len(accepted)):
        raise ValueError("Select distinct, anchored claim numbers")
    guards = _ids(active_guards, subject="guard")
    actions = _ids(offered, subject="action")
    if len(actions) > 32:
        raise ValueError("Offer at most 32 actions")
    index = defaultdict(set)
    edges = set()
    for n in accepted:
        row = by_id[n]
        s, p, o = row["s"], row["p"], row["o"]
        if run["units"][row["unit"]]["layer"] != "operations" or p not in _OPERATIONS:
            raise ValueError("Only accepted operation-layer work relations may be bound")
        index[s, p].add(o)
        if p == "propagates":
            edges.add((s, o))
    if any(not index[g, "requires"] and not index[g, "protects"] for g in guards):
        raise ValueError("Unbound work guard")
    needs = sorted({need for g in guards for need in index[g, "requires"]})
    groups = {need: sorted(index[need, "option"].intersection(actions)) for need in needs}
    if any(not v for v in groups.values()):
        raise ValueError("No reviewed offer for a required task")
    seeds = {a: sorted(index[a, "affects"]) for a in actions}
    if any(not v for v in seeds.values()):
        raise ValueError("Missing direct impact for an offered action")
    effects = {a: sorted(s for (s, p), targets in index.items() if p == "option" and a in targets)
               for a in actions}
    protected = sorted({v for g in guards for v in index[g, "protects"]})
    planning = {"impact_edges": [list(pair) for pair in sorted(edges)]}
    if groups:
        planning["requires_any"] = [list(group) for group in sorted({tuple(v) for v in groups.values()})]
    if protected:
        planning["protected"] = protected
    return {
        "archive_id": expected_id, "run_id": run_id, "accepted": sorted(accepted), "active_guards": guards,
        "required": needs, "alternatives": groups, "effects": effects, "affects": seeds,
        "planning": validate_planning(planning),
    }
