"""Replay the existing 24 human configurations using source-backed predicates.

This is an explicit experimental interpretation, not a general legal engine.
Only *matched* directed edges may be used. Missing evidence holds a binding.
A reference never adds an edge. Resource estimates and applicability remain
hypothetical inputs. Work groups and impact paths come from the separate
simulated instructions. No model output changes an actual state.
"""
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path

from public_recovery_cases import build_cases, checker
from public_recovery_sources import load_snapshot
from sr_adapter.recovery_analysis import constrain_recovery
from sr_adapter.recovery_plans import plan_recovery
from sr_adapter.requirement_archive import read_requirement_archive
from sr_adapter.requirement_binding import bind_requirement_work
from sr_adapter.tables import canonical_json
from sr_adapter.working_days import working_day_window


class EvidenceGap(ValueError):
    pass


class Supported:
    """Only the predeclared simulation subset is interpretable by the host."""
    def __init__(self, checked, rubric):
        from requirement_rubric import compare

        report = compare(checked, rubric)
        accepted = {n for ids in report["matched"].values() for n in ids}
        self.edges = {(c["s"], c["p"], c["o"]): c["claim"] for c in checked["claims"] if c["claim"] in accepted}
        self.used = set()

    def need(self, s, p, o):
        if (s, p, o) not in self.edges:
            raise EvidenceGap(f"missing supported edge {s} {p} {o}")
        self.used.add(self.edges[s, p, o])
        return o

    def value(self, s, p):
        values = [o for a, b, o in self.edges if (a, b) == (s, p)]
        if len(values) != 1:
            raise EvidenceGap(f"missing or ambiguous value {s} {p}")
        return self.need(s, p, values[0])


def _ja(facts, context):
    event = context["event"]
    if context["case_basis_observed"]:
        event = facts.value("row6", "reports")
    # The first unsuccessful tender alone is outside the two reviewed paths.
    if event == "first_no_winner":
        return [], {}, "unestablished_procedure", None
    proc = "A3" if event == "winner_declines" else "A2"
    facts.need(proc, "trigger", event)
    facts.need("direct", "requires", "consult")
    facts.need(proc, "exempt_from", "consult")
    facts.need("direct", "endeavour", "two_quotes")
    facts.need(proc, "preserves", "conditions")
    exceptions = {facts.need(proc, "excepts", "performance_deadline")}
    if proc == "A2":
        exceptions.add(facts.need(proc, "excepts", "bond"))
    changed = set(context["changed"]) - exceptions
    guards = []
    if "spec" in changed:
        guards.append("spec_diff")
    if "bond" in changed:
        guards.append("bond_diff")
    if "planned_price" in changed:
        facts.need(proc, "preserves", "planned_price")
        if context["simulated_planned_yen"] != int(facts.value("row6", "planned_yen")):
            guards.append("plan_diff")
    if proc == "A3":
        facts.need(proc, "ceiling", "winning")
        # The record's contract amount is only a hypothetical winning cap.
        limit = int(facts.value("row6", "contract_yen"))
    else:
        # This original estimate is a host simulation bound, not a new statutory ceiling.
        limit = int(facts.value("row6", "planned_yen"))
    if len(context["simulated_parts_yen"]) > 1:
        facts.need("split", "applies", proc)
        facts.need("split", "requires", "apportionable")
        facts.need("split", "ceiling", "applicable_total")
        if context["apportionable"] is None:
            return guards, {}, "apportionment_unknown", None
        if context["apportionable"] is False:
            return guards, {}, None, "not_apportionable"
    if sum(context["simulated_parts_yen"]) > limit:
        guards.append("over")
    return guards, {}, None, None


def _uk_amendment(facts, context):
    update = context["notice"]
    facts.need(update, "reports", "light")
    facts.need("light", "exempt_from", "rule1")
    facts.need("excepted", "voluntary_until", "voluntary")
    for award in context["release_change"]["carriers"]:
        facts.need("award-"+award, "carries", update)
    if facts.value(update, "affects") != "lot-3":
        raise EvidenceGap("No reviewed instruction for another lot")
    facts.value(update, "reported_end")
    # No approved conversion of 'midnight' to a signing instant.
    review = "unresolved_notice_period" if context["task"] == "sign" else None
    return ["correct"], {}, review, None


def _uk(facts, context, calendar, *, open_correction):
    guards = ["open"] if open_correction else []
    supplied = context["supplied_days"]
    if context["basis"] == "framework":
        facts.need("framework", "exempt_from", "rule1")
        facts.need("excepted", "voluntary_until", "voluntary")
        if supplied is None:
            return guards, {}, None, None
        facts.need("voluntary", "starts", "publication")
        minimum = int(facts.value("voluntary", "minimum").removesuffix("wd"))
        if supplied < minimum:
            return guards, {}, "short_voluntary_period", None
        wait = supplied
    else:
        facts.need("entry", "until", "mandatory")
        facts.need("entry", "later_until", "other")
        facts.need("mandatory", "starts", "publication")
        wait = max(int(facts.value("mandatory", "duration").removesuffix("wd")), supplied or 0)
    for exclusion in ("sat", "sun", "any_bank"):
        facts.need("working", "excludes", exclusion)
    if context["publication_day"].startswith("2026-"):
        facts.need("scotland", "holiday", "2027-01-04")
    release = working_day_window(context["publication_day"], wait, **calendar)["next_working_day"]
    notice = context["notice"]
    if notice:
        stated = date.fromisoformat(facts.value(notice, "reported_end"))
        target = facts.value(notice, "scheduled")
        # Simulation policy: the additional scheduling date cannot advance readiness.
        for earliest in ((stated + timedelta(days=1)).isoformat(), target):
            release = max(release, working_day_window(earliest, 1, **calendar)["working_days"][0])
    return guards, {"not_before": release+"T09:00:00Z"}, None, None


def _decision(result):
    return result["status"], result["minimum_changes"], sorted(result["plans"]), sorted(
        result["frontier"], key=lambda p: p["changes"])


def _matched_work(result, rubric, instruction):
    from requirement_rubric import compare

    match = compare(result, rubric)
    if match["missed"] or match["issues"] or match["unlisted"] or match["wrong_unit_claims"]:
        raise EvidenceGap("instruction not fully supported: " + instruction)
    return sorted({n for claims in match["matched"].values() for n in claims})


def _rebuild(name, context, resources, archive, db, calendar, stage, *, include_work):
    from requirement_rubric import compare, reference

    # Select the applicable source revision, not the answer for the case.
    if context["jurisdiction"] == "JP":
        public, work = "ja-source", "ja-work"
    elif "release_change" in context:
        public, work = "en-2025", "en-lot"
    else:
        public, work = "en-" + context["publication_day"][:4], "en-work"
    mode = "passage" if stage == "combined" else stage
    run_id = ("identity" if stage == "combined" and public == "en-2025" else mode) + "." + public
    facts = Supported(archive["checked"][run_id], reference()[public])
    if public == "ja-source":
        guards, gates, review, block = _ja(facts, context)
    elif work == "en-lot":
        guards, gates, review, block = _uk_amendment(facts, context)
    else:
        # Whether a correction is open is a host-supplied scenario flag.
        guards, gates, review, block = _uk(facts, context, calendar, open_correction=name != "uk-wait")
    trace = {"source_run": run_id, "source_claims": sorted(facts.used), "guards": guards,
             "gates": gates, "review": review, "block": block}
    if not include_work:
        return {**trace, "status": "host_instruction_required"}
    instruction = mode + "." + work
    result = archive["checked"][instruction]
    accepted = _matched_work(result, reference()[work], instruction)
    schedule = resources["schedule"]
    binding = bind_requirement_work(
        db, expected_id=archive["archive_id"], run_id=instruction,
        accepted=accepted, active_guards=guards, offered=list(schedule), complete=True,
    )
    actions = [dict(r, id=k, affects=binding["affects"][k])
               for k, r in schedule.items()]
    planning = {**binding["planning"], **gates}
    clauses = planning.pop("requires_any", [])
    # Host-imposed budget, protection and deadline. The lot protection comes
    # from the runbook rather than this list.
    for k in ("deadline", "max_actor_minutes", "protected"):
        if k in resources["planning"] and not (work == "en-lot" and k == "protected"):
            planning[k] = resources["planning"][k]
    rules = {"required": binding["required"], "effects": binding["effects"], "review": review, "block": block}
    evaluate = checker({"assumptions": rules})
    rebuilt = plan_recovery(actions, observed_at=resources["observed_at"], as_of=resources["as_of"],
                            planning=planning, evaluate=evaluate)
    fast = rebuilt
    if clauses and not review and not block:
        fast = constrain_recovery(rebuilt, limits={"requires_any": clauses}, evaluate=evaluate)
    return {**trace, "binding": binding, "search": rebuilt, "accelerated": fast}


def replay(database, pin, snapshot, *, baseline=None, stages_to_check=("quote", "passage", "combined")):
    archive = read_requirement_archive(database, expected_id=pin)
    inputs, evidence = load_snapshot(snapshot)
    cases = build_cases(inputs, evidence)
    if baseline is not None and any(c["search"] != baseline[k]["search"] for k, c in cases.items()):
        raise ValueError("The frozen parent searches differ from the controls")
    stages, plans = {}, {}
    for stage in stages_to_check:
        rows, counts = {}, Counter()
        for name, case in cases.items():
            context = case["inputs"]["context"]
            resources = case["search"]
            args = (name, context, resources, archive, database, inputs["uk-days.json"], stage)
            try:
                trace = _rebuild(*args, include_work=False)
                counts["source_guards_evaluated"] += 1
                rows[name] = {"source_only": trace}
                result = _rebuild(*args, include_work=True)
            except EvidenceGap as exc:
                rows.setdefault(name, {})["hold"] = str(exc)
                continue
            expected = case["inputs"]["assumptions"]
            compiled, fast = result.pop("search"), result.pop("accelerated")
            same = (
                compiled["search_id"] == resources["search_id"] and _decision(fast) == _decision(resources)
                and not fast["unchecked"] and not compiled["unchecked"]
                and expected["review"] == result["review"] and expected["block"] == result["block"]
                and (bool(result["review"] or result["block"]) or expected["required"] == result["binding"]["required"])
                and {k: sorted(v) for k, v in expected["effects"].items()} == result["binding"]["effects"]
            )
            counts["exact_searches"] += int(same)
            counts["trials"] += len(compiled["trials"])
            counts["accelerated_trials"] += len(fast["trials"])
            counts["frontier"] += len(compiled["frontier"])
            counts[compiled["status"]] += 1
            if not result["review"] and not result["block"]:
                counts["applicable_task_sets"] += 1
                counts["applicable_needs"] += len(result["binding"]["required"])
            rows[name].update(result, exact=same, status=compiled["status"],
                              search_id=compiled["search_id"], accelerated_id=fast["search_id"])
            if stage == "combined":
                plans[name] = {"search": compiled, "inputs": result, "evidence": [result["source_run"],
                               result["binding"]["run_id"]]}
        stages[stage] = {"cases": rows, "counts": dict(counts)}
    return {"archive_id": pin, "stages": stages}, plans


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    from sr_adapter.recovery_archive import write_recovery_archive
    db = opts.root / "evidence/requirements.sqlite"
    pin = json.loads((opts.root/"evidence/score.json").read_bytes())["archive_id"]
    result, plans = replay(db, pin, opts.root/"inputs/snapshot")
    refs = {run: {"archive_id": pin, "run_id": run} for case in plans.values() for run in case["evidence"]}
    opts.out.mkdir(exist_ok=False, parents=True)
    result["planning_id"] = (write_recovery_archive(opts.out/"plans.sqlite", cases=plans, evidence=refs)
                             if plans else None)
    (opts.out / "replay.json").write_bytes(canonical_json(result))
    for key, row in result["stages"].items():
        print(key, row["counts"])


if __name__ == "__main__":
    main()
