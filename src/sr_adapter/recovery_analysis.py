"""Inspect time conflicts and propagated impact, or rerun under tighter limits."""
from collections import defaultdict, deque
from datetime import timedelta
from itertools import combinations

from .approval_time import instant, utc
from .recovery_plans import OBJECTIVES, _assess, _reach, plan_recovery, validate_planning, verify_recovery


def constrain_recovery(search, *, limits, evaluate, max_checks=None):
    """Rerun a standalone search after intersecting it with new limits.

    Filtering just the saved frontier can drop valid alternatives. A plan
    with equal impact count may touch entirely different protected targets.
    Keep the same evaluator and estimates. For an ontology proof, rerun
    evaluate_ontology_route with the tighter planning options instead.
    """
    saved = verify_recovery(search)
    if "operation" in search:
        raise ValueError("Re-evaluate the ontology route with its original proof inputs")
    planning = dict(saved["planning"])
    for key, value in validate_planning(limits).items():
        if key == "impact_edges":
            raise ValueError("Do not change the impact model when tightening resource limits")
        if key == "protected":
            value = sorted(set(value).union(planning.get(key, [])))
        elif key == "requires_any":
            value = [list(c) for c in sorted({tuple(c) for c in planning.get(key, []) + value})]
        elif key == "capacity_minutes":
            old = planning.get(key, {})
            value = {**old, **{actor: min(limit, old.get(actor, limit)) for actor, limit in value.items()}}
        elif key in ("deadline", "not_before"):
            take = min if key == "deadline" else max
            value = take(value, planning.get(key, value), key=instant)
        else:
            value = min(value, planning.get(key, value))
        planning[key] = value
    return plan_recovery([dict(row, id=k) for k, row in saved["schedule"].items()],
                         observed_at=saved["observed_at"], as_of=saved["as_of"], evaluate=evaluate,
                         planning=planning, max_checks=saved["max_checks"] if max_checks is None else max_checks)


def _paths(ids, actions, limits):
    """One deterministic shortest declared cause per target."""
    outgoing, paths, queue = defaultdict(list), {}, deque()
    for src, dst in limits.get("impact_edges", []):
        outgoing[src].append(dst)
    for key in ids:
        for target in actions[key]["affects"]:
            if target not in paths:
                paths[target] = {"action": key, "via": [target]}
                queue.append(target)
    while queue:
        src = queue.popleft()
        for dst in outgoing[src]:
            if dst not in paths:
                paths[dst] = {"action": paths[src]["action"], "via": [*paths[src]["via"], dst]}
                queue.append(dst)
    return paths


def _timeline(ids, actions):
    timeline, overlaps = {}, []
    for key in ids:
        job = actions[key]
        finish = instant(job["at"])
        start = finish - timedelta(minutes=job["minutes"])
        timeline[key] = {"actor_id": job["actor_id"], "start": utc(start), "finish": utc(finish)}
    for a, b in combinations(ids, 2):
        x, y = timeline[a], timeline[b]
        if x["actor_id"] != y["actor_id"]:
            continue
        # Finish times are ordered, start times need not be.
        duration = instant(x["finish"]) - max(instant(x["start"]), instant(y["start"]))
        if duration > timedelta(0):
            overlaps.append({"actor_id": x["actor_id"], "actions": [a, b],
                             "overlap_us": duration // timedelta(microseconds=1)})
    return timeline, overlaps


def explain_recovery(search, changes):
    """Compare a compatible selection with certified alternatives without executing it.

    A physically valid but untested set has no domain verdict. Deltas are
    alternative cost minus selected cost. Negative coordinates are savings.
    """
    saved = verify_recovery(search)
    actions, limits = saved["schedule"], saved["planning"]
    if (type(changes) is not list or len(changes) > len(actions)
            or any(type(k) is not str or k not in actions for k in changes) or len(set(changes)) != len(changes)):
        raise ValueError("Select unique action IDs from this search")
    slots = [actions[key]["slot"] for key in changes if "slot" in actions[key]]
    if len(set(slots)) != len(slots):
        raise ValueError("Mutually exclusive offers")
    ids = sorted(changes, key=lambda k: (instant(actions[k]["at"]), k))
    start, end = instant(saved["observed_at"]), instant(saved["as_of"])
    latest = max((instant(actions[k]["at"]) for k in ids), default=start)
    if "deadline" in limits:
        end = min(end, instant(limits["deadline"]))
    release = max(start, instant(limits.get("not_before", saved["observed_at"])))
    row, conflict = _assess(ids, actions, _reach(actions, limits), start, release, end, limits)
    missing = [c for c in limits.get("requires_any", ()) if set(c).isdisjoint(ids)]
    if missing and conflict is None:
        conflict = "uncovered_requirement"
    trial = next((t for t in saved["trials"] if t["changes"] == ids), None)
    comparisons = []
    for plan in saved["frontier"]:
        if plan["changes"] == ids:
            continue
        delta = {k: plan["cost"][k] - row["cost"][k] for k in OBJECTIVES}
        comparisons.append({"changes": plan["changes"], "delta": delta,
                            "dominates_cost": any(delta.values()) and max(delta.values()) <= 0})
    timeline, overlaps = _timeline(ids, actions)
    return {**row, "search_id": saved["search_id"], "search_status": saved["status"],
            "evaluated": trial is not None, "trial": trial, "resource_conflict": conflict,
            "missing_requirements": missing,
            "on_frontier": any(plan["changes"] == ids for plan in saved["frontier"]),
            "timeline": timeline, "overlaps": overlaps,
            "release_wait_us": (instant(row["ready_at"]) - latest) // timedelta(microseconds=1),
            "peak_actors": sorted(k for k, v in row["load_minutes"].items() if v == row["cost"]["peak_minutes"]),
            "impact_paths": _paths(ids, actions, limits),
            "protected_hits": sorted(set(row["affected"]).intersection(limits.get("protected", []))),
            "alternatives": comparisons}
