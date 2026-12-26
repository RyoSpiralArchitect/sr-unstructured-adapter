"""Exact, bounded trade-offs between fixed, host-offered recovery actions.

The caller supplies the domain check. This module never infers rights, estimates
effort from a job title, or treats a dependency graph as measured service loss.
"""
from collections import defaultdict, deque
from datetime import timedelta
import json
import re

from .approval_time import instant, utc
from .knowledge import sha256
from .recovery_coverage import Coverage
from .tables import canonical_json

OBJECTIVES = ("changes", "elapsed_us", "peak_minutes", "impact_count")
_LIMITS = {"max_changes", "max_actor_minutes", "max_impacts", "protected", "capacity_minutes",
           "deadline", "not_before", "impact_edges", "requires_any"}
_MAX_ITEMS = 32
_MAX_NODES = 256
_MAX_MINUTES = 525600
_RESERVED = {"cost", "changes", "ready_at", "load_minutes", "total_minutes", "affected", "pruned"}


def _id(value):
    if type(value) is not str or not re.fullmatch(r"[\w][\w.:-]{0,95}", value):
        raise ValueError("Expected an exact identifier of 1..96 characters")
    return value


def _count(value, maximum, *, positive=False):
    if type(value) is not int or not int(positive) <= value <= maximum:
        raise ValueError(f"Expected an integer in {int(positive)}..{maximum}")
    return value


def _ids(items, *, subject="impact"):
    if type(items) is not list or len(items) > _MAX_NODES:
        raise ValueError(f"Supply a list of up to 256 {subject} IDs")
    unique = {_id(key) for key in items}
    if len(unique) != len(items):
        raise ValueError(f"Duplicate {subject} ID")
    return sorted(unique)


def validate_work(work):
    if type(work) is not dict or set(work) != {"minutes", "affects"}:
        raise ValueError("Supply explicit work minutes and affected target IDs")
    return {"minutes": _count(work["minutes"], _MAX_MINUTES, positive=True), "affects": _ids(work["affects"])}


def validate_planning(options):
    """Validate the closed JSON format even before binding a route to a database."""
    if type(options) is not dict or options.keys() - _LIMITS:
        raise ValueError("Invalid recovery planning options")
    result = {}
    for key in ("deadline", "not_before"):
        if key in options:
            result[key] = utc(instant(options[key]))
    for key, maximum in (("max_changes", _MAX_ITEMS), ("max_actor_minutes", _MAX_ITEMS * _MAX_MINUTES),
                         ("max_impacts", _MAX_NODES)):
        if key in options:
            result[key] = _count(options[key], maximum)
    if "capacity_minutes" in options:
        limits = options["capacity_minutes"]
        if type(limits) is not dict or len(limits) > _MAX_ITEMS:
            raise ValueError("Use actor IDs and available minutes")
        result["capacity_minutes"] = {_id(k): _count(v, _MAX_ITEMS * _MAX_MINUTES) for k, v in limits.items()}
    if "protected" in options:
        result["protected"] = _ids(options["protected"])
    if "requires_any" in options:
        clauses = options["requires_any"]
        if type(clauses) is not list or not 1 <= len(clauses) <= 64:
            raise ValueError("Require 1..64 coverage clauses")
        unique = {tuple(_ids(group, subject="action")) for group in clauses}
        if len(unique) != len(clauses) or () in unique or any(len(c) > _MAX_ITEMS for c in unique):
            raise ValueError("Coverage clauses must be distinct nonempty lists of 1..32 action IDs")
        result["requires_any"] = [list(c) for c in sorted(unique)]
    if "impact_edges" in options:
        edges = options["impact_edges"]
        if type(edges) is not list or len(edges) > 512:
            raise ValueError("Supply up to 512 directed impact pairs")
        pairs = set()
        for pair in edges:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("Each impact edge is [from, to]")
            pairs.add((_id(pair[0]), _id(pair[1])))
        if len(pairs) != len(edges):
            raise ValueError("Duplicate impact edge")
        result["impact_edges"] = [list(x) for x in sorted(pairs)]
    return result


def _actions(items, start, end):
    if type(items) is not list or len(items) > _MAX_ITEMS:
        raise ValueError("Supply a list of at most 32 recovery actions")
    records = {}
    for raw in items:
        if type(raw) is not dict or set(raw) - {"slot"} != {"id", "actor_id", "at", "minutes", "affects"}:
            raise ValueError("Supply id, actor_id, at, minutes, affects and optionally slot")
        key = _id(raw["id"])
        if key in records:
            raise ValueError("Duplicate recovery action ID")
        when = instant(raw["at"])
        if not start < when <= end:
            raise ValueError("Recovery actions must finish after observation and within the horizon")
        row = {"at": utc(when), "actor_id": _id(raw["actor_id"]),
               **validate_work({k: raw[k] for k in ("minutes", "affects")})}
        try:
            when - timedelta(minutes=row["minutes"])
        except OverflowError as exc:
            raise ValueError("Work starts outside the supported UTC range") from exc
        if "slot" in raw:
            row["slot"] = _id(raw["slot"])
        records[key] = row
    return {key: records[key] for key in sorted(records, key=lambda k: (instant(records[k]["at"]), k))}


def _reach(actions, options):
    """The union of explicitly declared impact closures, including the seeds."""
    arcs = defaultdict(set)
    nodes = set(options.get("protected", ()))
    for a, b in options.get("impact_edges", ()):
        arcs[a].add(b)
        nodes.update((a, b))
    for row in actions.values():
        nodes.update(row["affects"])
    if len(nodes) > _MAX_NODES:
        raise ValueError("At most 256 distinct impact IDs")
    result = {}
    for key, row in actions.items():
        reached = set(row["affects"])
        queue = deque(reached)
        while queue:
            fresh = arcs[queue.popleft()] - reached
            reached.update(fresh)
            queue.extend(fresh)
        result[key] = reached
    return result


def _assess(keys, actions, impacts, start, release, end, limits):
    # Sorted by end instant. A person's work occupies [at - minutes, at).
    last, load, touched = {}, defaultdict(int), set()
    ready = release
    conflict = None
    for key in keys:
        action = actions[key]
        actor, minutes = action["actor_id"], action["minutes"]
        when = instant(action["at"])
        span = timedelta(minutes=minutes)
        if when - start < span:
            conflict = "work_before_observation"
        elif actor in last and when - last[actor] < span:
            conflict = "actor_overlap"
        last[actor] = when
        load[actor] += minutes
        ready = max(ready, when)
        touched.update(impacts[key])
    peak = max(load.values(), default=0)
    cost = {"changes": len(keys), "elapsed_us": (ready - start) // timedelta(microseconds=1),
            "peak_minutes": peak, "impact_count": len(touched)}
    if len(keys) > limits.get("max_changes", _MAX_ITEMS):
        conflict = "change_limit"
    elif ready > end:
        conflict = "deadline"
    elif peak > limits.get("max_actor_minutes", peak):
        conflict = "actor_limit"
    elif any(total > limits.get("capacity_minutes", {}).get(k, total) for k, total in load.items()):
        conflict = "capacity"
    elif len(touched) > limits.get("max_impacts", _MAX_NODES):
        conflict = "impact_limit"
    elif touched.intersection(limits.get("protected", ())):
        conflict = "protected_target"
    return {"changes": list(keys), "cost": cost, "ready_at": utc(ready), "load_minutes": dict(load),
            "total_minutes": sum(load.values()), "affected": sorted(touched)}, conflict


def _dominates(a, b):
    left, right = a["cost"], b["cost"]
    return left != right and all(left[k] <= right[k] for k in OBJECTIVES)


def _evaluate(check, plan):
    row = check(tuple(plan["changes"]), plan["ready_at"])
    if (type(row) is not dict or row.keys() & _RESERVED
            or row.get("outcome") not in ("reachable", "rejected", "blocked", "undetermined")):
        raise ValueError("A recovery evaluator must return a domain outcome without overwriting costs")
    # Freeze a reused callback buffer and reject keys that JSON coerces to
    # strings. Otherwise a later call could silently rewrite earlier evidence.
    try:
        frozen = json.loads(canonical_json(row))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Evaluator evidence must be JSON") from exc
    if row != frozen:
        raise ValueError("Use JSON lists and string keys for evaluator evidence")
    return frozen


def _search(groups, evaluate, max_checks, coverage=None):
    """Traverse disjoint suffixes, using cardinality order by default.

    Adding another fixed action never improves a cost coordinate and strictly
    increases changes. A feasible subset dominates all its supersets, even
    when their route outcomes are non-monotone. Resource conflicts also
    persist. A negative domain result by itself never prunes a branch.
    """
    if coverage:
        groups = coverage.groups
    suffix = [1] * (len(groups) + 1)
    for i in reversed(range(len(groups))):
        suffix[i] = suffix[i + 1] * (1 + len(groups[i]))
    trials, frontier, minimum = [], [], []
    pending = deque([((), 0)])
    uncertain = False
    skipped = 0

    def extend(keys, offset, needed):
        extra = [((*keys, key), i + 1) for i in range(offset, len(groups)) for key in groups[i]]
        if coverage:
            extra.sort(key=lambda child: child[0][-1] not in needed)
            extra.reverse()
        pending.extend(extra)

    while pending:
        if coverage and coverage.visited >= coverage.state_limit:
            break
        keys, offset = pending.pop() if coverage else pending.popleft()
        if coverage:
            removed, needed = coverage.branch(keys, offset, suffix[offset], frontier, minimum)
            skipped += removed
            if removed:
                if needed:
                    extend(keys, offset, needed)
                continue
        if len(trials) == max_checks:
            pending.append((keys, offset))
            break
        row = evaluate(keys)
        trials.append(row)
        outcome = row["outcome"]
        uncertain |= outcome == "undetermined"
        if outcome == "reachable":
            if not minimum or len(keys) < len(minimum[0]):
                minimum = [row["changes"]]
            elif len(keys) == len(minimum[0]):
                minimum.append(row["changes"])
            if not any(_dominates(other, row) for other in frontier):
                frontier = [other for other in frontier if not _dominates(row, other)]
                frontier.append(row)
        # Even if this trial failed, an existing solution no worse on all
        # four costs dominates every strict superset of this selection.
        if outcome in ("infeasible", "reachable") or any(
                all(w["cost"][k] <= row["cost"][k] for k in OBJECTIVES) for w in frontier):
            row["pruned"] = suffix[offset] - 1
            skipped += row["pruned"]
            continue
        extend(keys, offset, set())

    if pending:
        status = "limited"
    elif uncertain:
        status = "undetermined"
    else:
        status = "minimum" if minimum else "no_solution"
    complete = status == "minimum"
    return {
        "status": status, "max_checks": max_checks, "compatible_sets": suffix[0],
        **({"coverage": coverage.stats()} if coverage else {}),
        "pruned": skipped, "unchecked": suffix[0] - skipped - len(trials),
        "trials": trials, "minimum_changes": len(minimum[0]) if complete else None,
        "plans": minimum if complete else [],
        "frontier": [{k: row[k] for k in ("changes", "cost", "ready_at", "load_minutes", "total_minutes", "affected")}
                     for row in frontier] if complete else [],
    }


def plan_recovery(actions, *, observed_at, as_of, evaluate, planning=None, max_checks=256):
    """Find every Pareto-efficient plan over a finite set of fixed slots.

    evaluate(ids, ready_at) must be deterministic, read-only and return
    a JSON dict with outcome (reachable, blocked, rejected, undetermined)
    and optional evidence. IDs follow the schedule. The callback must check
    any domain conditions, including expiration, for the supplied time.

    The four minimised coordinates are action count, elapsed microseconds,
    maximum assigned minutes for one actor and distinct potentially affected
    targets. Equal vectors retain distinct plans. No weights are assumed.
    Only status minimum certifies plans, including the empty one.
    Optional requires_any specifies groups of alternatives. At least
    one action from each group is mandatory, independent of the callback.
    """
    start, horizon = instant(observed_at), instant(as_of)
    if horizon <= start or not callable(evaluate):
        raise ValueError("Supply a later horizon and a recovery evaluator")
    _count(max_checks, 1024, positive=True)
    options = validate_planning({} if planning is None else planning)
    rows = _actions(actions, start, horizon)
    impacts = _reach(rows, options)
    if options.get("capacity_minutes", {}).keys() - {row["actor_id"] for row in rows.values()}:
        raise ValueError("A capacity must name an offered actor")
    release = max(start, instant(options["not_before"])) if "not_before" in options else start
    end = min(horizon, instant(options["deadline"])) if "deadline" in options else horizon
    slots = defaultdict(list)
    for key, row in rows.items():
        # A slot label must never alias an action that has no slot.
        slots[("slot", row["slot"]) if "slot" in row else ("single", key)].append(key)
    order = {key: i for i, key in enumerate(rows)}

    def trial(selected):
        ordered = sorted(selected, key=order.get)
        row, conflict = _assess(ordered, rows, impacts, start, release, end, options)
        if conflict:
            return {**row, "outcome": "infeasible", "reason": conflict}
        return {**row, **_evaluate(evaluate, row)}

    groups = list(slots.values())
    coverage = None
    if "requires_any" in options:
        work = {k: (instant(v["at"]), v["minutes"]) for k, v in rows.items()}
        coverage = Coverage(options["requires_any"], groups, work, impacts, start, release, end)
    result = {"profile": "recovery_planning/1", "simulation_only": True,
              "observed_at": utc(start), "as_of": utc(horizon), "objectives": list(OBJECTIVES),
              "planning": options, "schedule": rows, **_search(groups, trial, max_checks, coverage)}
    return {**result, "search_id": sha256(canonical_json(result))}


def verify_recovery(search, *, evaluate=None):
    """Recompute an entire search and compare it with a saved result.

    Without a callback, replay the saved domain outcomes to check resources,
    pruning, coverage, ties and digests. Pass an independent evaluator to also
    reproduce the outcomes. For an ontology forward search, the outer proof
    and its candidate and withdrawal records need separate source checks.
    Returns the verified standalone search, excluding any ontology wrapper.
    """
    if type(search) is not dict or search.get("profile") != "recovery_planning/1":
        raise ValueError("Supply a recovery_planning/1 search")
    saved = dict(search)
    if saved.get("operation") == "append_approval" and "candidates" in saved:
        del saved["operation"], saved["candidates"]
        # The route proof adds evidence for upcoming ledger withdrawals
        # after sealing the resource search, alongside the candidate list.
        saved.pop("withdrawals", None)
        saved.pop("prefix_gates", None)
    try:
        actions = [dict(row, id=key) for key, row in saved["schedule"].items()]
        outcomes = {tuple(t["changes"]): {k: v for k, v in t.items() if k not in _RESERVED}
                    for t in saved["trials"]}
        checked = plan_recovery(
            actions, observed_at=saved["observed_at"], as_of=saved["as_of"],
            planning=saved["planning"], max_checks=saved["max_checks"],
            evaluate=(lambda ids, at: outcomes[ids]) if evaluate is None else evaluate,
        )
        if canonical_json(checked) != canonical_json(saved):
            raise ValueError("Recovery search does not match replay")
    except (KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("Malformed recovery search") from exc
    return checked
