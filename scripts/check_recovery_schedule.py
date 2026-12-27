"""Small independent minute-by-minute oracle. No scheduler helpers or network."""
import argparse
from datetime import datetime, timedelta, timezone
from itertools import product
import json
from random import Random

from sr_adapter.recovery_schedule import schedule_recovery

_BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _at(n):
    return (_BASE + timedelta(minutes=n)).isoformat()


def _n(value):
    return int((datetime.fromisoformat(value.replace("Z", "+00:00")) - _BASE).total_seconds()/60)


def _sample(rng):
    count, horizon = rng.randint(1, 4), rng.randint(3, 8)
    keys = list("abcd"[:count])
    jobs = []
    for i, k in enumerate(keys):
        job = {"id": k, "actor_id": rng.choice("XY"), "minutes": rng.randint(1, 3),
               "affects": [rng.choice("pqr")], "earliest": _at(rng.randint(0, 1)),
               "finish_by": _at(rng.randint(horizon-1, horizon))}
        if rng.random() < .4:
            job["valid_for"] = rng.randint(1, horizon)
        if rng.random() < .2:
            job["expires_at"] = _at(rng.randint(2, horizon+1))
        if i and rng.random() < .3:
            job["after"] = [rng.choice(keys[:i])]
        if rng.random() < .2:
            job["slot"] = "one"
        jobs.append(job)
    actors = sorted({j["actor_id"] for j in jobs})

    def office():
        if rng.random() < .55:
            return [[_at(0), _at(horizon)]]
        gap = rng.randint(1, horizon - 2)
        return [[_at(0), _at(gap)], [_at(gap + 1), _at(horizon)]]

    groups = [sorted(rng.sample(keys, rng.randint(1, len(keys)))) for _ in range(rng.randint(1, 3))]
    limits = {"requires_any": [list(g) for g in sorted({tuple(g) for g in groups})],
              "max_actor_minutes": rng.randint(2, horizon+2), "not_before": _at(rng.randint(0, horizon)),
              "impact_edges": [["q", "p"], ["p", "q"]], "protected": ["r"] if rng.random() < .1 else []}
    result = dict(actions=jobs, observed_at=_at(0), as_of=_at(horizon), availability={a: office() for a in actors},
                  planning=limits, eligibility="reviewed")
    if rng.random() < .7:
        result["scenarios"] = {"wide": {"minutes": {rng.choice(keys): [1, rng.randint(1, 3)]},
                                       "availability": {rng.choice(actors): [] if rng.random() < .2 else office()}}}
        if rng.random() < .3:
            result["scenarios"]["other"] = {"minutes": {rng.choice(keys): [2, 3]}}
        if rng.random() < .2:
            result["select"] = rng.choice(["nominal", "wide"])
    return result


def _oracle(req):
    jobs = {j["id"]: j for j in req["actions"]}
    cases = {"nominal": {}, **req.get("scenarios", {})}
    if "select" in req:
        cases = {req["select"]: cases[req["select"]]}
    limit, horizon = req["planning"], _n(req["as_of"])
    openings = {}
    for label, case in cases.items():
        for who, spans in {**req["availability"], **case.get("availability", {})}.items():
            openings[label, who] = {n for a, b in spans for n in range(_n(a), _n(b))}
    times = {(n, k): case.get("minutes", {}).get(k, [v["minutes"], v["minutes"]])
             for n, case in cases.items() for k, v in jobs.items()}
    alternatives = {}
    for k, job in jobs.items():
        alternatives[k] = [None] + [
            t for t in range(_n(job["earliest"]), _n(job["finish_by"]))
            if all(t + times[c, k][1] <= _n(job["finish_by"]) and
                   set(range(t, t+times[c, k][1])) <= openings[c, job["actor_id"]] for c in cases)
        ]
    best, schedules = {}, {}
    placements = 0
    for combo in product(*alternatives.values()):
        placements += 1
        starts = {k: v for k, v in zip(jobs, combo) if v is not None}
        keys = tuple(starts)
        if any(not set(group).intersection(keys) for group in limit["requires_any"]):
            continue
        if sum("slot" in jobs[k] for k in keys) > 1:
            continue
        impacts = {t for k in keys for t in jobs[k]["affects"]}
        if impacts.intersection("pq"):
            impacts.update("pq")
        if impacts.intersection(limit["protected"]):
            continue
        valid, peak = True, 0
        ready = max([_n(limit["not_before"])] + [starts[k]+times[c, k][1] for k in keys for c in cases])
        for c in cases:
            busy = set()
            for k in keys:
                job, begin = jobs[k], starts[k]
                low, high = times[c, k]
                chunks = {(job["actor_id"], n) for n in range(begin, begin+high)}
                if (chunks & busy or ready >= begin+low+job.get("valid_for", horizon+1)
                        or ("expires_at" in job and ready >= _n(job["expires_at"]))
                        or any(p not in keys or starts[p]+times[c, p][1] > begin for p in job.get("after", []))):
                    valid = False
                    break
                busy.update(chunks)
            peak = max(peak, *(sum(a == actor for a, _ in busy) for actor in ("X", "Y")))
        if not valid or peak > limit["max_actor_minutes"]:
            continue
        cost = (len(keys), ready*60_000_000, peak, len(impacts))
        if keys not in best or cost < best[keys]:
            best[keys] = cost
            schedules[keys] = {combo}
        elif cost == best[keys]:
            schedules[keys].add(combo)
    return best, schedules, placements


def check(seed=1226, n=3000):
    rng = Random(seed)
    total = possible = robust = 0
    for i in range(n):
        req = _sample(rng)
        robust += "scenarios" in req and "select" not in req
        best, schedules, visits = _oracle(req)
        total += visits
        actual = schedule_recovery(**req)
        possible += bool(best)
        minimum = min(map(len, best), default=None)
        front = {k for k, v in best.items() if not any(
            u != v and all(a <= b for a, b in zip(u, v)) for u in best.values())}
        expected = {"plans": {k for k in best if len(k) == minimum}, "frontier": front}
        if actual["status"] != ("minimum" if best else "no_solution") or actual["minimum_changes"] != minimum:
            raise ValueError(("status", i, req, actual))
        for group, wanted in expected.items():
            if {tuple(p["changes"]) for p in actual[group]} != wanted or len(actual[group]) != len(wanted):
                raise ValueError((group, i, req, wanted, actual))
            for plan in actual[group]:
                key = tuple(plan["changes"])
                starts = {j["id"]: _n(j["start"]) for j in plan["timeline"]}
                combo = tuple(starts.get(j["id"]) for j in req["actions"])
                cost = tuple(plan["cost"][k] for k in ("changes", "elapsed_us", "peak_minutes", "impact_count"))
                if cost != best[key] or combo not in schedules[key]:
                    raise ValueError(("placement", i, req, key, plan, best))
    return {"seed": seed, "cases": n, "common_schedule_cases": robust, "feasible": possible,
            "infeasible": n-possible, "placements": total, "differences": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1226)
    parser.add_argument("--cases", type=int, default=3000)
    args = parser.parse_args()
    print(json.dumps(check(args.seed, args.cases), sort_keys=True))
