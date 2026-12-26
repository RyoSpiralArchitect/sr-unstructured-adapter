"""Assemble the bilingual case study offline. Never send a model request."""
import argparse
import json
from pathlib import Path

from confirm_requirement_cases import confirmations
from public_recovery_cases import build_cases
from public_recovery_sources import load_snapshot
from public_rule_choices import freeze
from score_requirements import read_inputs
from sr_adapter.recovery_archive import read_recovery_archive
from sr_adapter.recovery_study import read_recovery_study, write_recovery_study
from sr_adapter.requirement_archive import read_requirement_archive
from sr_adapter.schedule_archive import read_schedule_archive
from sr_adapter.tables import canonical_json


def build(root, destination):
    def load(name):
        return json.loads((root/name).read_bytes())

    initial = load("evidence/score.json")
    confirmation = load("confirmation/score.json")
    baseline = load("planning/replay.json")
    summary = load("scheduling/summary.json")
    runs, refs = read_inputs(root)
    inputs = read_requirement_archive(root/"evidence/requirements.sqlite", expected_id=initial["archive_id"])
    repeats = read_requirement_archive(root/"confirmation/requirements.sqlite", expected_id=confirmation["archive_id"])
    plans = read_recovery_archive(root/"planning/plans.sqlite", expected_id=baseline["planning_id"])
    calendar = read_schedule_archive(root/"scheduling/schedules.sqlite", expected_id=summary["archive_id"])
    if (runs != inputs["runs"] or baseline["archive_id"] != inputs["archive_id"]
            or summary["planning_id"] != plans["archive_id"]):
        raise ValueError("Study inputs differ from the frozen parents")
    _, extra, _ = confirmations(root)
    comparisons = {"repeat."+k: v for k, v in repeats["runs"].items()}
    refs.update({k: extra[k.split(".", 2)[-1]] for k in comparisons})
    expected = {**initial["runs"], **{"repeat."+k: v for k, v in confirmation["scores"].items()}}
    supplements = {"repeat": repeats["archive_id"]}
    for tag in ("choices", "scoped"):
        record = load(tag+"/score.json")
        params = freeze(root, scoped=tag == "scoped")
        supplemental = read_requirement_archive(root/tag/"requirements.sqlite", expected_id=record["archive_id"])
        supplements[tag] = supplemental["archive_id"]
        for k, value in supplemental["runs"].items():
            if canonical_json(value["spec"]) != params[k+".spec.json"]:
                raise ValueError("Unexpected policy challenge")
            comparisons[tag+"."+k] = value
            refs[tag+"."+k] = json.loads(params["rubric.json"])[k]
            expected[tag+"."+k] = record["scores"][k]
    mapping = {tag+name: name for tag in ("", "stress.") for name in plans["cases"]}
    mapping["fresh.uk"] = "uk-calendar"
    mapping.update({k: "jp-decline" for k in calendar["schedules"] if k.startswith("switch.")})
    independent = build_cases(*load_snapshot(root/"inputs/snapshot"))
    controls = {k: {"search": c["search"], "context": c["inputs"]["context"],
                    "assumptions": c["inputs"]["assumptions"]} for k, c in independent.items()}
    db = Path(destination)/"study.sqlite"
    pin = write_recovery_study(db, runs=runs, comparisons=comparisons, expectations=refs, cases=plans["cases"],
                               evidence=plans["evidence"], schedules=calendar["schedules"], schedule_cases=mapping,
                               controls=controls)
    report = read_recovery_study(db, expected_id=pin)
    if (report.pop("scores") != expected or report["planning_input_id"] != initial["archive_id"]
            or report["schedule_id"] != summary["archive_id"] or report["recovery_id"] != baseline["planning_id"]):
        raise ValueError("The linked study failed to reproduce the original scores or IDs")
    report["additional_input_ids"] = supplements
    (db.parent/"study.json").write_bytes(canonical_json(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = build(args.root, args.destination)
    print(result["archive_id"], result["runs"], result["cases"], len(result["schedule_cases"]))
