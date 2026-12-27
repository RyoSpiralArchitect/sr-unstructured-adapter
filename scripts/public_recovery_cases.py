"""Explicit, versioned examples of recovery constraints. No legal decision engine.

The public records supply dates, a documented procurement reason and locators.
All defects, approvals, costs, policy mappings and schedules are hypothetical.
"""
from collections import Counter
from datetime import timedelta

from public_recovery_sources import SNAPSHOT, UPDATE
from sr_adapter.approval_time import instant, utc
from sr_adapter.recovery_analysis import constrain_recovery
from sr_adapter.recovery_plans import plan_recovery
from sr_adapter.working_days import working_day_window


def _day(iso):
    # The pinned comparisons cover winter only. The later BST signing
    # timestamps stay separate and retain their published offsets.
    value = instant(iso)
    if value.month not in (11, 12, 1, 2):
        raise ValueError("Outside the example's winter GMT window")
    return value.date().isoformat()


def _classification(record, award):
    if record["basis"] != "2023/54":
        return "other_basis"
    if "awardUpdate" in record["tags"]:
        return "update"
    if record["regimes"]:
        return "special_regime"
    if award["above"] is not True:
        return "below_or_unknown"
    if record["method"] != "open":
        return "other_procedure"
    return "open_above"


def _compare(calendar, records):
    # All dates are civil UK dates. The date on an amendment is explicitly
    # labelled as an update, never inferred to restart a standstill.
    all_dates = {}
    rows = []
    for record in records:
        day = _day(record["date"])
        if day not in all_dates:
            full = working_day_window(day, 8, **calendar)
            single = working_day_window(day, 8, holidays={"england-and-wales": calendar["holidays"]["england-and-wales"]},
                                        valid_from=calendar["valid_from"], valid_through=calendar["valid_through"])
            all_dates[day] = (full["last_working_day"], full["next_working_day"], single["next_working_day"])
        eighth, ninth, regional = all_dates[day]
        for n, award in enumerate(record["awards"]):
            dates = award["signature"]
            target = _day(dates[0]) if len(dates) == 1 and dates[0] else None
            end = _day(award["until"]) if award["until"] else None

            def relative(reference):
                if target is None:
                    return "missing" if not dates else "ambiguous"
                return "before" if target < reference else "after" if target > reference else "same"

            rows.append({"id": record["id"], "award_index": n, "group": _classification(record, award),
                         "published": day, "eighth": eighth, "ninth": ninth, "england_wales": regional,
                         "stated_end": end, "future_signature": target, "comparison": relative(ninth),
                         "regional_comparison": relative(regional)})
    return {
        "releases": len(records), "without_awards": sum(not r["awards"] for r in records),
        "awards": len(rows), "observed_ends": sum(r["stated_end"] is not None for r in rows),
        "end_matches_eighth": sum(r["stated_end"] == r["eighth"] for r in rows),
        "comparison": dict(Counter(r["comparison"] for r in rows)),
        "regional_comparison": dict(Counter(r["regional_comparison"] for r in rows)),
        "changed_comparisons": sum(r["comparison"] != r["regional_comparison"] for r in rows),
        "by_group": {key: dict(Counter(r["comparison"] for r in rows if r["group"] == key))
                     for key in sorted({r["group"] for r in rows})},
        "rows": rows,
    }


def calendar_checks(facts):
    return {name: _compare(facts["uk-days.json"], facts[name]) for name in ("day.json", "hour.json")}


def _job(action, actor, finish, minutes, affects, restores):
    return dict(id=action, actor_id=actor, finish_after_minutes=finish, minutes=minutes,
                affects=[affects], restores=restores)


def _offers(first, second, shared_actor=False):
    both = [first, second]
    return [
        _job("rapid", "central", 30, 28, "register", both),
        _job("desk", "local", 95, 18, "file", both),
        _job("first", "specialist-A", 38, 12, "queue-" + first, [first]),
        _job("second", "specialist-A" if shared_actor else "specialist-B", 45, 10, "queue-" + second, [second]),
    ]


def _case(start, end, jobs, needs, evidence, context, *, limits=None, review=None, blocked=None):
    planning = {"impact_edges": [["register", "file"], ["register", "audit"],
                                 ["filed-copy", "audit"], ["audit", "filed-copy"]], **(limits or {})}
    actions, fixes = [], {}
    for job in jobs:
        task = dict(job)
        fixes[task["id"]] = task.pop("restores")
        task["at"] = utc(instant(start) + timedelta(minutes=task.pop("finish_after_minutes")))
        actions.append(task)
    inputs = {"snapshot_id": SNAPSHOT, "simulation": True, "context": context,
              "assumptions": {"required": sorted(needs), "effects": fixes, "review": review, "block": blocked}}
    spec = {"actions": actions, "observed_at": start, "as_of": end, "planning": planning}
    return {"inputs": inputs, "search": plan_recovery(**spec, evaluate=checker(inputs)),
            "evidence": sorted(evidence)}


def checker(inputs):
    """Rebuild the example's check from its saved assumptions."""
    rules = inputs["assumptions"]

    def evaluate(ids, at):
        if rules["review"]:
            return {"outcome": "undetermined", "reason": rules["review"]}
        if rules["block"]:
            return {"outcome": "blocked", "reason": rules["block"]}
        missing = set(rules["required"])
        for key in ids:
            missing.difference_update(rules["effects"][key])
        if missing:
            return {"outcome": "blocked", "reason": "remaining_differences", "missing": sorted(missing)}
        return {"outcome": "reachable", "reason": "selected_checks_pass"}

    return evaluate


def _japan(facts, event, *, changed=("spec", "bond", "performance_deadline"), over=0,
           apportionable="single", shared_actor=False, limits=None, planned_delta=0):
    observed = facts["jp-award.xlsx"]
    repeat = event in ("repeat_no_winner", "no_bidders")
    refusal = event == "winner_declines"
    # For the alternative refusal, the actual contract price is reused only
    # as a HYPOTHETICAL winning cap. The public row contains no winning bid.
    cap = observed["planned_yen" if repeat else "contract_yen"]
    value = cap + over
    start = observed["contract_date"] + "T09:00:00+09:00"
    end = observed["contract_date"] + "T17:00:00+09:00"
    refs = ["jp-award.xlsx"]
    review, blocked = None, None
    if repeat:
        refs.append("jp-rules.xml:article-99_2-1")
        excluded = {"bond", "performance_deadline"}
    elif refusal:
        refs.append("jp-rules.xml:article-99_3-1")
        excluded = {"performance_deadline"}
    else:
        refs.append("jp-rules.xml:article-99_2-1")
        excluded, review = set(), "unestablished_procedure"
    needs = set(changed) - excluded
    if planned_delta:
        if not repeat:
            raise ValueError("Use the original planned-price test only for Article 99-2")
        needs.add("planned_price")
    if repeat or refusal:
        refs += ["jp-rules.xml:article-99_6-1", "jp-rules.xml:article-102_4-1-7"]
    parts = [value]
    if apportionable != "single":
        parts = [cap // 2, value - cap // 2]
        refs.append("jp-rules.xml:article-99_4-1")
        if apportionable is None:
            review = "apportionment_unknown"
        elif apportionable is False:
            blocked = "not_apportionable"
    jobs = _offers("spec", "bond", shared_actor)
    if "planned_price" in needs:
        jobs.append(_job("restore-ceiling", "finance", 52, 8, "ceiling", ["planned_price"]))
    if sum(parts) > cap:
        needs.add("price")
        jobs.append(_job("trim-total", "finance", 62, 9, "quote", ["price"]))
    context = {"jurisdiction": "JP", "event": event, "case_basis_observed": event == observed["event"],
               "observed_row": observed, "changed": sorted(set(changed).union(["planned_price"] if planned_delta else [])),
               "simulated_total_yen": sum(parts), "simulated_parts_yen": parts,
               "simulated_planned_yen": observed["planned_yen"] + planned_delta,
               "simulated_limit_yen": cap, "apportionable": apportionable,
               "consultation": "exception_only" if repeat or refusal else "unassessed",
               "quote_review": "advisory_only" if repeat or refusal else "unassessed"}
    return _case(start, end, jobs, needs, refs, context, limits=limits, review=review, blocked=blocked)


def _britain(facts, *, basis="ordinary", supplied_days=None, actual=None, deadline=None, needs_work=True):
    """Winter, 09:00 London desk, no other exclusions, no challenge or suspension modelled."""
    day, start, end = "2026-12-18", "2026-12-18T09:00:00Z", "2027-01-15T17:00:00Z"
    refs, stated, scheduled = [], None, None
    if actual:
        original = next(r for r in facts["hour.json"] if r["id"] == actual)
        award, = original["awards"]
        if (_classification(original, award) != "open_above" or not award["until"]
                or len(award["signature"]) != 1 or not award["signature"][0]
                or basis != "ordinary" or supplied_days is not None):
            raise ValueError("Use a reviewed single-award record with both dates")
        day = _day(original["date"])
        start, end = "2025-12-18T15:00:00Z", "2026-01-15T17:00:00Z"
        stated, scheduled = _day(award["until"]), _day(award["signature"][0])
        refs.append("hour.json:" + actual)
    year = day[:4]
    section = "uk-" + year + "-51.xml:section-51-"
    exempt = basis == "framework"
    refs.extend(section + item for item in (("3-d", "4", "5") if exempt else ("1-a", "1-b", "2")))
    wait = supplied_days if exempt else max(8, supplied_days or 0)
    calendar = facts["uk-days.json"]
    review = "short_voluntary_period" if exempt and wait is not None and wait < 8 else None
    limits = {"deadline": deadline} if deadline else {}
    window = None
    if wait is not None:
        refs.extend(["uk-days.json", "uk-" + year + "-123.xml:term-working-day"])
        window = working_day_window(day, wait, **calendar)
        if not review:
            available = [window["next_working_day"]]
            if stated:
                # The published period includes the last date. No implied
                # equivalence between a standstill and a signature milestone.
                tomorrow = (instant(stated + "T00:00:00Z") + timedelta(days=1)).date().isoformat()
                for earliest in (tomorrow, scheduled):
                    available.append(working_day_window(earliest, 1, **calendar)["working_days"][0])
            limits["not_before"] = max(available) + "T09:00:00Z"
    context = {"jurisdiction": "UK", "basis": basis, "notice": actual, "publication_day": day,
               "reported_end": stated, "scheduled_signature_day": scheduled,
               "supplied_days": supplied_days, "window": window, "office": "09:00 London, winter"}
    return _case(start, end, _offers("record", "review"), ["record", "review"] if needs_work else [], refs,
                 context, limits=limits, review=review)


def _amendment(facts, *, sign=False):
    # Only the public update and preceding notice are observable at this time.
    # Later contract dates are kept in the separate retrospective report.
    item = facts["notice.json"]
    detail = item["amendment"]
    target = detail["target_lot"]
    if not target or item["after"] != next(r for r in facts["hour.json"] if r["id"] == UPDATE):
        raise ValueError("Unresolved lot or inconsistent release projection")
    scope = "lot-" + target
    spec = ["index-" + target, "check-" + target]
    jobs = _offers(*spec)
    jobs[0]["affects"] = ["all-lots"]
    for job in jobs[1:]:
        job["affects"] = [scope]
    lots = {"lot-" + lot for group in item["award_lots"].values() for lot in group}
    limits = {"protected": sorted(lots - {scope}), "impact_edges": [["all-lots", lot] for lot in sorted(lots)]}
    section = "uk-2025-51.xml:section-51-"
    refs = ["notice.json:" + UPDATE] + [section + suffix for suffix in ["3-f", "4", "5"]]
    context = {"jurisdiction": "UK", "notice": UPDATE, "task": "sign" if sign else "correct_index",
               "release_change": detail, "regime": item["regimes"], "published": item["published"],
               "amended": item["amended"]}
    return _case("2025-12-18T15:00:00Z", "2025-12-19T17:00:00Z", jobs, spec, refs, context, limits=limits,
                 review="unresolved_notice_period" if sign else None)


def build_cases(facts, evidence):
    jp, uk = facts["jp-award.xlsx"], facts["notice.json"]
    evidence["jp-award.xlsx"]["facts"] = jp
    for release in facts["hour.json"]:
        if release["id"] in ("084491-2025", "084481-2025"):
            evidence["hour.json:" + release["id"]] = {"source": evidence["hour.json"]["source"], "facts": release}
    evidence["notice.json:" + UPDATE] = {"source": evidence["notice.json"]["source"],
                                        "facts": {k: v for k, v in uk.items() if k != "observed_later"}}
    repeat = _japan(facts, jp["event"], over=jp["contract_yen"]-jp["planned_yen"])
    protected = constrain_recovery(repeat["search"], limits={"protected": ["queue-spec"]},
                                  evaluate=checker(repeat["inputs"]))
    return {
        "jp-repeat": repeat,
        "jp-protected": {**repeat, "search": protected},
        "jp-none": _japan(facts, "no_bidders"),
        "jp-first": _japan(facts, "first_no_winner"),
        "jp-decline": _japan(facts, "winner_declines"),
        "jp-one-yen": _japan(facts, "winner_declines", over=1),
        "jp-lower-ceiling": _japan(facts, "repeat_no_winner", changed=(), planned_delta=-1,
                                   over=jp["contract_yen"]-jp["planned_yen"]),
        "jp-unchanged": _japan(facts, "repeat_no_winner", changed=("bond", "performance_deadline")),
        "jp-overlap": _japan(facts, "winner_declines", shared_actor=True),
        "jp-capped": _japan(facts, "winner_declines", limits={"max_actor_minutes": 15, "protected": ["audit"]}),
        "jp-split": _japan(facts, "winner_declines", apportionable=True, over=1),
        "jp-split-no": _japan(facts, "winner_declines", apportionable=False),
        "jp-split-unknown": _japan(facts, "winner_declines", apportionable=None),
        "uk-notice": _britain(facts, actual="084491-2025"),
        "uk-later": _britain(facts, actual="084481-2025"),
        "uk-calendar": _britain(facts),
        "uk-wait": _britain(facts, needs_work=False),
        "uk-framework": _britain(facts, basis="framework"),
        "uk-voluntary": _britain(facts, basis="framework", supplied_days=8),
        "uk-short": _britain(facts, basis="framework", supplied_days=7),
        "uk-long": _britain(facts, supplied_days=10),
        "uk-deadline": _britain(facts, deadline="2027-01-04T17:00:00Z"),
        "uk-amend": _amendment(facts),
        "uk-sign": _amendment(facts, sign=True),
    }
