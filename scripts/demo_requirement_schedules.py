"""Re-time the work bound from reviewed passages. All calendars and costs are simulations."""
import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from public_recovery_sources import load_snapshot
from sr_adapter.approval_time import instant, utc
from sr_adapter.recovery_archive import read_recovery_archive
from sr_adapter.recovery_schedule import office_windows, retiming_limits, schedule_recovery
from sr_adapter.schedule_archive import read_schedule_archive, write_schedule_archive
from sr_adapter.tables import canonical_json


def request(name, case, calendar):
    search, inputs = case["search"], case["inputs"]
    start, end = search["observed_at"], search["as_of"]
    jp = name.startswith("jp-")
    zone = "Asia/Tokyo" if jp else "Europe/London"
    dates = [instant(v).astimezone(ZoneInfo(zone)).date().isoformat() for v in (start, end)]
    windows = office_windows(*dates, zone=zone, opens="09:00", closes="17:00", holidays=None if jp else calendar)
    # No earlier starts than the original offers. Permit delays, including at a release gate.
    jobs = [dict(id=k, actor_id=j["actor_id"], minutes=j["minutes"], affects=j["affects"],
                 earliest=utc(instant(j["at"]) - timedelta(minutes=j["minutes"])),
                 **({"slot": j["slot"]} if "slot" in j else {}))
            for k, j in search["schedule"].items()]
    return {
        "actions": jobs, "observed_at": start, "as_of": end,
        "availability": {j["actor_id"]: windows for j in jobs},
        "planning": retiming_limits(search["planning"], inputs["binding"]["planning"]),
        "eligibility": "undetermined" if inputs["review"] else "blocked" if inputs["block"] else "reviewed",
    }


def build(root):
    pin = json.loads((root / "planning/replay.json").read_bytes())["planning_id"]
    cases = read_recovery_archive(root / "planning/plans.sqlite", expected_id=pin)["cases"]
    if len(cases) != 24:
        raise ValueError("Require all reviewed public cases")
    facts, _ = load_snapshot(root / "inputs/snapshot")
    calendar = facts["uk-days.json"]
    fixed, scenarios, relations = {}, {}, {}
    for name, case in cases.items():
        inputs = request(name, case, calendar)
        fixed[name] = schedule_recovery(**inputs)
        # A simulated absence, plus a work interval. No observed agency timings.
        stress = {"cover": {"availability": {"central": []}},
                  "delays": {"minutes": {"rapid": [10, 30], "first": [10, 30], "second": [10, 30]}}}
        scenarios[f"stress.{name}"] = schedule_recovery(**inputs, scenarios=stress)
        relations[name] = {"parent": case["search"]["search_id"], "source": case["inputs"]["source_run"],
                           "work": case["inputs"]["binding"]["run_id"],
                           "before": [p["changes"] for p in case["search"]["frontier"]],
                           "after": [p["changes"] for p in fixed[name]["frontier"]]}
    # Require a fresh specialist review for a winter reopening.
    fresh = request("uk-calendar", cases["uk-calendar"], calendar)
    fresh["planning"]["protected"] = ["audit", "file"]
    for job in fresh["actions"]:
        if job["id"] == "second":
            job["valid_for"] = 15
    scenarios["fresh.uk"] = schedule_recovery(**fresh)
    # A common schedule may be impossible even though alternatives exist after the absence is known.
    switch = request("jp-decline", cases["jp-decline"], calendar)
    switch["scenarios"] = {
        "desks-out": {"availability": {"central": [], "local": []}},
        "specialists-out": {"availability": {"specialist-A": [], "specialist-B": []}},
    }
    scenarios["switch.common"] = schedule_recovery(**switch)
    for key in switch["scenarios"]:
        scenarios[f"switch.{key}"] = schedule_recovery(**switch, select=key)
    # The 10-minute completion can expire while the 30-minute completion remains valid.
    for lifetime in (25, 26):
        s, z = "2026-06-01T00:00:00Z", "2026-06-01T01:00:00Z"
        scenarios[f"expiry.{lifetime}"] = schedule_recovery(
            [dict(id="approve", actor_id="A", minutes=30, affects=["record"], valid_for=lifetime),
             dict(id="issue", actor_id="B", minutes=5, affects=["document"], after=["approve"])],
            observed_at=s, as_of=z, eligibility="reviewed", planning={"requires_any": [["issue"]]},
            availability={"A": [[s, z]], "B": [[s, z]]}, scenarios={"variable": {"minutes": {"approve": [10, 30]}}})
    return {**fixed, **scenarios}, {"planning_id": pin, "sources": relations,
                                   "nominal": dict(Counter(v["status"] for v in fixed.values())),
                                   "stress": dict(Counter(v["status"] for k, v in scenarios.items()
                                                          if k.startswith("stress.")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    schedules, summary = build(args.root)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"schedules.sqlite"
    pin = write_schedule_archive(path, schedules)
    read_schedule_archive(path, expected_id=pin)
    (args.out/"summary.json").write_bytes(canonical_json({**summary, "archive_id": pin}))
    print(pin, len(schedules), summary["nominal"], summary["stress"])
    for name in ("jp-overlap", "fresh.uk", "switch.common", "switch.desks-out", "switch.specialists-out",
                 "expiry.25", "expiry.26"):
        report = schedules[name]
        print(name, report["status"], [(r["changes"], r["ready_at"]) for r in report["frontier"]])


if __name__ == "__main__":
    main()
