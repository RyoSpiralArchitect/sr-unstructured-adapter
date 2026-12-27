"""Re-time reviewed work under actor calendars, dependencies and expiring approvals.

The search covers minute-aligned, nonpreemptive jobs. For a given set of
actions it picks a representative earliest schedule, retaining distinct
action sets even when costs tie. All applicability decisions are external.
"""
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta, timezone
from itertools import combinations, permutations
import json
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .approval_time import instant, utc
from .knowledge import sha256
from .recovery_plans import OBJECTIVES, _count, _dominates, _id, _ids, _reach, validate_planning, validate_work
from .tables import canonical_json
from .working_days import _closed_dates, _date

_MINUTE = timedelta(minutes=1)
_PROFILE = "recovery_schedule/1"
_LIMIT = 366 * 24 * 60


def _clock(hm):
    try:
        t = time.fromisoformat(hm)
        if t.tzinfo is not None or t.strftime("%H:%M") != hm:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("Use local HH:MM boundaries") from None
    return t


def _civil(day, t, zone):
    local = datetime.combine(day, t)
    candidates = set()
    for fold in (0, 1):
        try:
            value = local.replace(tzinfo=zone, fold=fold).astimezone(timezone.utc)
            if value.astimezone(zone).replace(tzinfo=None) == local:
                candidates.add(value)
        except OverflowError:
            raise ValueError("Office boundary is outside the UTC range") from None
    if len(candidates) != 1:
        raise ValueError("Supply unambiguous, existing local office boundaries")
    return utc(candidates.pop())


def office_windows(first, last, *, zone, opens, closes, weekdays=None, holidays=None):
    """Expand a local calendar into UTC half-open intervals for one actor.

    The date range is inclusive. When supplied, holidays is the normalized
    {valid_from, valid_through, holidays} regional calendar. A closure in
    any supplied region closes this office. Missing coverage is an error.
    """
    start, end = _date(first), _date(last)
    if not 0 <= (end - start).days < 366:
        raise ValueError("Supply 1..366 civil dates")
    try:
        office = ZoneInfo(zone)
    except (TypeError, ValueError, ZoneInfoNotFoundError):
        raise ValueError("Expected a known IANA time zone") from None
    days = [0, 1, 2, 3, 4] if weekdays is None else weekdays
    if (type(days) is not list or not days or any(type(i) is not int or i not in range(7) for i in days)
            or len(set(days)) != len(days)):
        raise ValueError("Weekdays are distinct integers 0 (Monday) through 6")
    opens, closes = _clock(opens), _clock(closes)
    if opens >= closes:
        raise ValueError("Use an increasing within-day office window")
    closed = set()
    if holidays is not None:
        if (type(holidays) is not dict or set(holidays) - {"source_sha256"} != {"holidays", "valid_from", "valid_through"}
                or _date(holidays["valid_from"]) > start or _date(holidays["valid_through"]) < end):
            raise ValueError("Holiday calendar does not cover the office range")
        regions = _closed_dates(holidays["holidays"], holidays.get("source_sha256"))
        closed = set().union(*regions.values())
    result = []
    for offset in range((end - start).days+1):
        day = start + timedelta(days=offset)
        if day.weekday() in days and day not in closed:
            result.append([_civil(day, opens, office), _civil(day, closes, office)])
    return result


def retiming_limits(planning, work):
    """Combine the host's reviewed limits with all binding constraints."""
    limits = validate_planning(planning)
    binding = validate_planning(work)
    if binding.keys() - {"requires_any", "protected", "impact_edges"}:
        raise ValueError("Unexpected work constraints")
    for key, values in binding.items():
        combined = limits.get(key, []) + values
        if key == "protected":
            limits[key] = sorted(set(combined))
        else:
            limits[key] = [list(row) for row in sorted({tuple(v) for v in combined})]
    return validate_planning(limits)


def _minute(value):
    dt = instant(value)
    if dt.second or dt.microsecond:
        raise ValueError("Use timestamps on a whole minute")
    return dt


def _offset(start, value):
    return (_minute(value) - start) // _MINUTE


def _windows(start, availability, actors, horizon):
    if type(availability) is not dict or set(availability) != actors:
        raise ValueError("Every offered actor needs explicit availability. Use [] for absence")
    result = {}
    for actor, windows in availability.items():
        if type(windows) is not list or len(windows) > 1024:
            raise ValueError("Supply at most 1024 availability windows per actor")
        bounds = []
        for pair in windows:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("Supply pairs of opening and closing timestamps")
            low, high = (_offset(start, v) for v in pair)
            if low >= high:
                raise ValueError("Availability window must be increasing")
            if max(0, low) < min(high, horizon):
                bounds.append((max(0, low), min(high, horizon)))
        merged = []
        for a, b in sorted(bounds):
            if merged and a <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(b, merged[-1][1])
            else:
                merged.append((a, b))
        result[actor] = merged
    return result


def _jobs(actions, start, horizon):
    if type(actions) is not list or len(actions) > 16:
        raise ValueError("Supply at most 16 flexible actions")
    jobs = {}
    for raw in actions:
        required = {"id", "actor_id", "minutes", "affects"}
        if (type(raw) is not dict or not required <= raw.keys()
                or raw.keys() - required - {"slot", "after", "earliest", "finish_by", "expires_at", "valid_for"}):
            raise ValueError("Invalid flexible action fields")
        key, actor = _id(raw["id"]), _id(raw["actor_id"])
        if key in jobs:
            raise ValueError("Duplicate flexible action ID")
        work = validate_work({"minutes": raw["minutes"], "affects": raw["affects"]})
        if not work["minutes"]:
            raise ValueError("Flexible work needs at least one minute")
        limits = {k: _offset(start, raw[k]) for k in ("earliest", "finish_by", "expires_at") if k in raw}
        jobs[key] = {
            **work, "actor": actor, "after": _ids(raw.get("after", []), subject="predecessor"),
            "slot": _id(raw["slot"]) if "slot" in raw else None,
            "earliest": max(0, limits.get("earliest", 0)), "finish_by": min(horizon, limits.get("finish_by", horizon)),
            "expires_at": limits.get("expires_at", horizon+1),
            "valid_for": _count(raw["valid_for"], _LIMIT, positive=True) if "valid_for" in raw else None,
        }
    if any(key in row["after"] or set(row["after"]) - jobs.keys() for key, row in jobs.items()):
        raise ValueError("Unknown or self predecessor")
    return jobs


def _orders(selected, jobs):
    people = defaultdict(list)
    for key in selected:
        people[jobs[key]["actor"]].append(key)
    queues = sorted(queue for queue in people.values() if len(queue) > 1)
    constrained = any(jobs[k]["after"] for k in selected)

    def extensions(remaining, ancestors):
        if not remaining:
            yield ()
            return
        for i, k in enumerate(remaining):
            if ancestors[k].isdisjoint(remaining):
                for tail in extensions(remaining[:i] + remaining[i+1:], ancestors):
                    yield (k,) + tail

    def choices(i, edges):
        if i == len(queues):
            yield edges
            return
        if constrained:
            # An earlier actor's order can constrain a later actor through
            # other people. Extend only the projected partial order. Any
            # linear extension on this subset preserves acyclicity.
            dag = _precedence(selected, jobs, edges)
            if dag is None:
                # A cycle already present in the requested precedences is
                # enough to reject the whole set with one diagnostic.
                yield edges
                return
            order, ancestors = dag
            for k in order:
                for parent in tuple(ancestors[k]):
                    ancestors[k].update(ancestors[parent])
            orders = extensions(queues[i], ancestors)
        else:
            orders = permutations(queues[i])
        for order in orders:
            yield from choices(i+1, edges + list(zip(order, order[1:])))

    yield from choices(0, [])


def _precedence(selected, jobs, edges):
    before = {k: set(jobs[k]["after"]) for k in selected}
    for a, b in edges:
        before[b].add(a)
    order, done = [], set()
    while len(done) < len(selected):
        ready = [k for k in selected if k not in done and before[k] <= done]
        if not ready:
            return None
        done.update(ready)
        order.extend(ready)
    return order, before


def _fit(selected, jobs, edges, release, deadline, spans, durations):
    dag = _precedence(selected, jobs, edges)
    if dag is None:
        return None, "cycle"
    order, before = dag
    # R >= start + longest duration + downstream critical path.
    # R < start + shortest duration + lifetime. If the interval
    # between these bounds is empty, delaying cannot resolve it.
    tail = dict.fromkeys(selected, 0)
    for key in reversed(order):
        low, high = durations[key]
        tail[key] += high
        ttl = jobs[key]["valid_for"]
        if ttl is not None and tail[key] >= low + ttl:
            return None, "lifetime"
        for predecessor in before[key]:
            tail[predecessor] = max(tail[predecessor], tail[key])
    release_limit = min([deadline] + [jobs[k]["expires_at"] - 1 for k in selected])
    ready = release
    cursors = dict.fromkeys(selected, 0)
    # Each pass is a lower bound on every feasible placement for this
    # order. After the first pass, an increase in R requires crossing an
    # unavailable interval: all delay cycles with positive weight were
    # rejected above. Reposition short-lived approvals instead of blindly
    # accepting the first available slot.
    while True:
        if ready > release_limit:
            return None, "expiry" if release_limit < deadline else "deadline"
        starts, ends = {}, {}
        for key in order:
            low, high = durations[key]
            earliest = max((ends[k] for k in before[key]), default=0)
            if jobs[key]["valid_for"] is not None:
                earliest = max(earliest, ready - jobs[key]["valid_for"] - low + 1)
            index, windows = cursors[key], spans[key]
            while index < len(windows) and windows[index][1] < earliest:
                index += 1
            if index == len(windows):
                return None, "no_slot"
            cursors[key] = index
            starts[key] = max(earliest, windows[index][0])
            ends[key] = starts[key] + high
        updated = max([release] + list(ends.values()))
        if updated == ready:
            return (ready, starts), None
        ready = updated


def _resources(selected, jobs, impacts, limits, durations):
    touched = sorted({t for key in selected for t in impacts[key]})
    if (len(touched) > limits.get("max_impacts", 256) or set(touched).intersection(limits.get("protected", []))):
        return None, "impact"
    loads = {}
    for name, scenario in durations.items():
        load = Counter()
        for k in selected:
            load[jobs[k]["actor"]] += scenario[k][1]
        if any(n > limits.get("max_actor_minutes", n) or n > limits.get("capacity_minutes", {}).get(actor, n)
               for actor, n in load.items()):
            return None, "capacity"
        loads[name] = dict(load)
    peak = max((n for load in loads.values() for n in load.values()), default=0)
    return (touched, loads, peak), None


def _eligible(selected, jobs, groups, limits):
    chosen = set(selected)
    slots = [jobs[k]["slot"] for k in selected if jobs[k]["slot"] is not None]
    if len(selected) > limits.get("max_changes", 16) or len(set(slots)) != len(slots):
        return "selection"
    if any(not group.intersection(chosen) for group in groups):
        return "uncovered"
    if any(not chosen.issuperset(jobs[k]["after"]) for k in selected):
        return "prerequisite"
    return None


def _starts(job, windows, minutes):
    return [(max(a, job["earliest"]), min(b, job["finish_by"])-minutes)
            for a, b in windows if max(a, job["earliest"])+minutes <= min(b, job["finish_by"])]


def _nominal(jobs, windows):
    durations = {k: (job["minutes"], job["minutes"]) for k, job in jobs.items()}
    spans = {k: _starts(job, windows[job["actor"]], job["minutes"]) for k, job in jobs.items()}
    return spans, durations, {"nominal": durations}


def _intersection(left, right):
    """Intersect sorted sets of inclusive *start* ranges, including isolated starts."""
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        x, y = right[j]
        if max(a, x) <= min(b, y):
            merged.append((max(a, x), min(b, y)))
        if b <= y:
            i += 1
        else:
            j += 1
    return merged


def _scenarios(jobs, windows, start, horizon, scenarios, select):
    """Intersect feasible starts per scenario; retain correlated actor loads."""
    spans, fixed, durations = _nominal(jobs, windows)
    if type(scenarios) is not dict or not 1 <= len(scenarios) <= 16 or "nominal" in scenarios:
        raise ValueError("Supply 1..16 named stress scenarios in addition to nominal")
    if select is not None and _id(select) != "nominal" and select not in scenarios:
        raise ValueError("Unknown selected scenario")
    for name, values in scenarios.items():
        _id(name)
        if type(values) is not dict or not values or values.keys() - {"minutes", "availability"}:
            raise ValueError("Use minutes or availability overrides")
        adjustments = values.get("minutes", {})
        changes = values.get("availability", {})
        if (type(adjustments) is not dict or adjustments.keys() - jobs.keys()
                or type(changes) is not dict or changes.keys() - windows.keys()):
            raise ValueError("Scenario must refer to offered actions and actors")
        offices = {**windows, **_windows(start, changes, set(changes), horizon)}
        times = dict(fixed)
        for key, pair in adjustments.items():
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("Use inclusive [min, max] work minutes")
            low, high = (_count(n, 525600, positive=True) for n in pair)
            if low > high:
                raise ValueError("Duration bounds are reversed")
            times[key] = (low, high)
        if select is not None and name != select:
            continue
        durations[name] = times
        for key, job in jobs.items():
            slots = _starts(job, offices[job["actor"]], times[key][1])
            spans[key] = slots if select else _intersection(spans[key], slots)
    if select is not None:
        durations = {select: durations[select]}
    bounds = {k: (min(s[k][0] for s in durations.values()), max(s[k][1] for s in durations.values()))
              for k in jobs}
    return spans, bounds, durations


def _placement(selected, jobs, start, solution, bounds, resources):
    ready, starts = solution
    affected, loads, peak = resources
    timeline = []
    for k in sorted(selected, key=lambda name: (starts[name], name)):
        t = start + _MINUTE * starts[k]
        low, high = bounds[k]
        timeline.append({"id": k, "actor_id": jobs[k]["actor"], "start": utc(t),
                         "earliest_finish": utc(t + _MINUTE * low), "latest_finish": utc(t + _MINUTE * high)})
    return {
        "changes": list(selected), "ready_at": utc(start + _MINUTE * ready), "timeline": timeline,
        "cost": {"changes": len(selected), "elapsed_us": ready * 60_000_000, "peak_minutes": peak,
                 "impact_count": len(affected)}, "affected": affected, "actor_minutes": loads,
    }


def _schedule(request, build):
    start = _minute(request["observed_at"])
    horizon = _offset(start, request["as_of"])
    if not 0 < horizon <= _LIMIT:
        raise ValueError("Use a positive horizon up to 366 days")
    limit = _count(request["max_orders"], 65536, positive=True)
    limits = validate_planning(request["planning"])
    deadline = min(horizon, _offset(start, limits.get("deadline", request["as_of"])))
    release = max(0, _offset(start, limits.get("not_before", request["observed_at"])))
    jobs = _jobs(request["actions"], start, horizon)
    actors = {row["actor"] for row in jobs.values()}
    windows = _windows(start, request["availability"], actors, horizon)
    groups = [set(g) for g in limits.get("requires_any", [])]
    if any(g - jobs.keys() for g in groups) or limits.get("capacity_minutes", {}).keys() - actors:
        raise ValueError("Requirements or capacity refer to an unknown action/actor")
    impacts = _reach(jobs, limits)
    spans, bounds, durations = build(jobs, windows, start, horizon)
    if request["eligibility"] not in ("reviewed", "undetermined", "blocked"):
        raise ValueError("Supply a reviewed eligibility, undetermined or blocked")
    winners, minimal = [], []
    checks, considered = 0, 0
    reasons, order_reasons = Counter(), Counter()

    def report(status):
        complete = status == "minimum"
        frontier = []
        if complete:
            for row in winners:
                if not any(_dominates(other, row) for other in frontier):
                    frontier = [other for other in frontier if not _dominates(row, other)]
                    frontier.append(row)
        size = len(winners[0]["changes"]) if complete else None
        result = {
            "profile": _PROFILE, "simulation_only": True, "objectives": list(OBJECTIVES), "request": request,
            "status": status, "order_checks": checks, "checked_sets": considered,
            "possible_sets": 2**len(jobs), "rejected_sets": dict(reasons), "rejected_orders": dict(order_reasons),
            "minimum_changes": size, "plans": [w for w in winners if len(w["changes"]) == size] if complete else [],
            "frontier": frontier,
        }
        return {**result, "schedule_id": sha256(canonical_json(result))}

    if request["eligibility"] != "reviewed":
        return report("undetermined" if request["eligibility"] == "undetermined" else "no_solution")
    for count in range(len(jobs)+1):
        for selected in combinations(sorted(jobs), count):
            reason = _eligible(selected, jobs, groups, limits)
            if not reason and any(s.issubset(selected) for s in minimal):
                # Removing extra jobs never increases any of the four costs.
                reason = "feasible_subset"
            if not reason:
                resources, reason = _resources(selected, jobs, impacts, limits, durations)
            if reason:
                reasons[reason] += 1
                considered += 1
                continue
            best = None
            for edges in _orders(selected, jobs):
                if checks == limit:
                    return report("limited")
                checks += 1
                result, reason = _fit(selected, jobs, edges, release, deadline, spans, bounds)
                if reason:
                    order_reasons[reason] += 1
                elif best is None or result[0] < best[0]:
                    best = result
            considered += 1
            if best is not None:
                if len(winners) >= 1024:
                    # Do not silently drop tied or non-dominated action sets.
                    reasons["output_limit"] += 1
                    return report("limited")
                minimal.append(frozenset(selected))
                winners.append(_placement(selected, jobs, start, best, bounds, resources))
            else:
                reasons["no_placement"] += 1
    return report("minimum" if winners else "no_solution")


def schedule_recovery(actions, *, observed_at, as_of, availability, planning, eligibility, max_orders=4096,
                      scenarios=None, select=None):
    """Schedule the host's complete reviewed work requirements.

    Each action occupies one actor, within availability, after all its
    required predecessors. Finish bounds and the decision deadline are
    inclusive. Expiration at the common ready instant is too late. A relative
    lifetime starts on completion. All times are aligned to whole minutes.
    An empty set of requirements allows the empty plan.

    Optional scenarios add named duration intervals and availability
    overrides. Unless select names a single case, one set of actions,
    starts and a common release must be safe for nominal and every supplied
    case. Earlier finishes can also expire earlier. Load is bounded per
    actor within each scenario, then maximized over the scenarios.
    """
    request = dict(actions=actions, observed_at=observed_at, as_of=as_of, availability=availability,
                   planning=planning, eligibility=eligibility, max_orders=max_orders)
    if scenarios is not None:
        request.update(scenarios=scenarios, select=select)
    elif select is not None:
        raise ValueError("A single-case selection needs scenarios")
    try:
        raw = canonical_json(request)
        frozen = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Supply JSON scheduling inputs") from None
    if frozen != request or len(raw) > 2 * 1024 * 1024:
        raise ValueError("Supply at most 2 MiB of lossless JSON scheduling inputs")

    def build(jobs, windows, start, horizon):
        if "scenarios" in frozen:
            return _scenarios(jobs, windows, start, horizon, frozen["scenarios"], frozen["select"])
        return _nominal(jobs, windows)

    return _schedule(frozen, build)


def verify_schedule(schedule):
    """Repeat eligibility, placement, tie handling and all objective calculations."""
    if type(schedule) is not dict or schedule.get("profile") != _PROFILE or type(schedule.get("request")) is not dict:
        raise ValueError("Expected a recovery schedule")
    try:
        result = schedule_recovery(**schedule["request"])
        if canonical_json(schedule) == canonical_json(result):
            return result
    except (TypeError, KeyError, RecursionError):
        pass
    raise ValueError("Recovery schedule differs from replay")
