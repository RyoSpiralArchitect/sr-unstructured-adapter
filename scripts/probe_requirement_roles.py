"""Post-hoc sensitivity analysis. No reference triples or expected plans at prediction time.

Run freeze, predict and compare in separate processes. This artificial exercise
does not approve any runbook. The same scenarios, procedures, actor estimates,
case routing and offer inventories are known, including which actions exist.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from public_recovery_cases import build_cases, checker
from public_recovery_sources import load_snapshot
from replay_requirements import EvidenceGap, Supported, _ja, _uk, _uk_amendment
from sr_adapter.knowledge import sha256
from sr_adapter.recovery_plans import plan_recovery
from sr_adapter.requirement_archive import read_requirement_archive
from sr_adapter.requirement_binding import _bind
from sr_adapter.requirement_roles import _lookup
from sr_adapter.tables import canonical_json

HOST = "038a0540ea8cb56b772de7db4d428698bd2b91e98746e262e0bf3163c5209870"


def freeze():
    facts, docs = load_snapshot()
    cases = {}
    for key, control in sorted(build_cases(facts, docs).items()):
        c, s = control["inputs"]["context"], control["search"]
        if c["jurisdiction"] == "JP":
            fields = ["jurisdiction", "case_basis_observed", "changed", "simulated_parts_yen", "apportionable"]
            if "planned_price" in c["changed"]:
                fields.append("simulated_planned_yen")
            ctx = {k: c[k] for k in fields}
            ctx["event"] = None if ctx["case_basis_observed"] else c["event"]
        elif "release_change" in c:
            ctx = {k: c[k] for k in ("jurisdiction", "notice", "task")}
            ctx["release_change"] = {"carriers": c["release_change"]["carriers"]}
        else:
            ctx = {k: c[k] for k in ("jurisdiction", "basis", "publication_day", "supplied_days", "notice")}
            ctx["open_correction"] = key != "uk-wait"
        limits = {k: v for k, v in s["planning"].items() if k in ("deadline", "max_actor_minutes", "protected")
                  and not (k == "protected" and "release_change" in ctx)}
        offers = {k: {f: j[f] for f in ("actor_id", "minutes", "at")} for k, j in s["schedule"].items()}
        cases[key] = dict(context=ctx, offers=offers, limits=limits, observed_at=s["observed_at"], as_of=s["as_of"])
    return {"cases": cases, "calendar": facts["uk-days.json"]}


class Observed(Supported):
    """Use all anchored edges in one primary run. Role evidence is optional."""
    def __init__(self, archive, run, join):
        self.edges = {(c["s"], c["p"], c["o"]): c["claim"] for c in archive["checked"][run]["claims"]}
        self.used = set()
        self.archive, self.run, self.join = archive, run, join

    def value(self, s, p):
        if self.join and (s, p) == ("row6", "reports"):
            role = _lookup(self.archive, self.run, "jp-award.xlsx", s, p, "jp-rules.xml", "trigger", "object")
            if role["role_status"] != "unique":
                raise EvidenceGap("Unresolved event role: " + role["role_status"])
            self.used.update(row["claim"] for row in role["claims"])
            return self.need(s, p, role["value"])
        value = super().value(s, p)
        if p in ("planned_yen", "contract_yen") and not (value.isascii() and value.isdecimal()):
            raise EvidenceGap("Non-numeric monetary term")
        return value


def _case(archive, job, calendar, mode, join, connected, work_holds):
    c = job["context"]
    jp, amend = c["jurisdiction"] == "JP", "release_change" in c
    name = "ja-source" if jp else "en-2025" if amend else "en-" + c["publication_day"][:4]
    base = "passage" if mode == "combined" else mode
    source = ("identity" if mode == "combined" and name == "en-2025" else base) + "." + name
    work = base + "." + ("ja-work" if jp else "en-lot" if amend else "en-work")
    if work in work_holds:
        return {"work": work, "hold": work_holds[work]}
    for run, layer in ((source, "primary"), (work, "operations")):
        checked = archive["checked"][run]
        if checked["issues"] or any(u["layer"] != layer for u in checked["units"].values()):
            raise EvidenceGap("Rejected proposals or mixed source layers")
    obs = Observed(archive, source, join)
    if jp:
        guards, gates, review, block = _ja(obs, c)
    elif amend:
        guards, gates, review, block = _uk_amendment(obs, c)
    else:
        guards, gates, review, block = _uk(obs, c, calendar, open_correction=c["open_correction"])
    # Probe a *hypothetical* projection of every anchored instruction. Never
    # create a reviewed work assertion or write this to a planning archive.
    ids = [c["claim"] for c in archive["checked"][work]["claims"]]
    mapping = _bind(archive["checked"], archive["archive_id"], work, ids, guards, list(job["offers"]),
                    require_connected=connected)
    offers = [dict(id=k, **j, affects=mapping["affects"][k]) for k, j in job["offers"].items()]
    planning = {**mapping["planning"], **gates, **job["limits"]}
    planning.pop("requires_any", None)
    rules = dict(required=mapping["required"], effects=mapping["effects"], review=review, block=block)
    search = plan_recovery(offers, observed_at=job["observed_at"], as_of=job["as_of"], planning=planning,
                           evaluate=checker({"assumptions": rules}))
    return {"search_id": search["search_id"], "status": search["status"], "source": source, "work": work,
            "plans": search["plans"], "frontier": search["frontier"],
            "source_claims": sorted(obs.used), "required": mapping["required"], "review": review, "block": block}


def predict(host, database, archive_id, mode, join, *, connected=False, work_holds=None):
    if not archive_id or sha256(canonical_json(host)) != HOST:
        raise ValueError("Pin the extraction archive and use the frozen host contexts")
    if mode not in ("quote", "passage", "combined") or type(join) is not bool or type(connected) is not bool:
        raise ValueError("Expected an extraction cohort and an explicit role choice")
    archive = read_requirement_archive(database, expected_id=archive_id)
    if work_holds is None:
        work_holds = {}
    if (type(work_holds) is not dict or work_holds.keys() - archive["checked"].keys()
            or any(type(reason) is not str or not reason for reason in work_holds.values())):
        raise ValueError("Supply a reason for each held work run in the archive")
    cases = {}
    for name, job in host["cases"].items():
        try:
            cases[name] = _case(archive, job, host["calendar"], mode, join, connected, work_holds)
        except ValueError as exc:
            cases[name] = {"hold": str(exc)}
    return dict(archive_id=archive_id, host_id=HOST, mode=mode, join=join, connected=connected,
                cases=cases, simulation_only=True)


def compare(predictions):
    facts, docs = load_snapshot()
    controls = build_cases(facts, docs)
    if (predictions["host_id"] != HOST or predictions["cases"].keys() != controls.keys()
            or predictions["simulation_only"] is not True):
        raise ValueError("Use a complete simulated prediction set")
    summary = Counter()
    for name, control in controls.items():
        case = predictions["cases"][name]
        summary["cases"] += 1
        if "hold" in case:
            summary["held_before_search"] += 1
            continue
        rules = control["inputs"]["assumptions"]
        summary["identical_task_sets"] += int(case["required"] == rules["required"])
        same = (case["search_id"] == control["search"]["search_id"]
                and case["review"] == rules["review"] and case["block"] == rules["block"])
        summary["identical_searches" if same else "different_searches"] += 1
    return dict(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    sub.add_parser("freeze")
    probe = sub.add_parser("predict")
    probe.add_argument("host", type=Path)
    probe.add_argument("database", type=Path)
    probe.add_argument("--archive-id", required=True)
    probe.add_argument("--mode", choices=("quote", "passage", "combined"), default="combined")
    probe.add_argument("--join", action="store_true")
    probe.add_argument("--connected", action="store_true")
    sub.add_parser("compare").add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.op == "freeze":
        result = freeze()
    elif args.op == "predict":
        result = predict(json.loads(args.host.read_bytes()), args.database, args.archive_id, args.mode, args.join,
                         connected=args.connected)
    else:
        result = compare(json.loads(args.predictions.read_bytes()))
    print(canonical_json(result).decode())


if __name__ == "__main__":
    main()
