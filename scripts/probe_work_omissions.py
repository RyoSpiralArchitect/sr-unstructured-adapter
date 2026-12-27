"""Omit one citation from a synthetic copy, then compare simulated decisions.

A recorded public trial supplies all 117 anchored claims. Never edit either
archive. The repeat option compares only the three operation runs. A shared
omission deliberately drops the same relationship from both of those runs.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from probe_requirement_roles import compare, freeze, predict
from sr_adapter.requirement_archive import compare_requirement_runs, read_requirement_archive, write_requirement_archive

WORK = ("passage.ja-work", "passage.en-work", "passage.en-lot")
RUNS = ("passage.ja-source", "identity.en-2025", "passage.en-2026", *WORK)


def _omit(runs, name, claim, parent, db):
    selected = deepcopy(runs[name])
    rows = selected["answer"]["claims"]
    if rows.count(claim) != 1:
        raise ValueError("Omit one unique occurrence with the same source unit")
    rows.remove(claim)
    selected["provenance"] = {"simulation_only": True, "parent": parent, "removed": claim}
    return write_requirement_archive(db, {**runs, name: selected})


def _different(left, right, name, pin, other):
    report = compare_requirement_runs(left, right, left_id=pin, right_id=other, run_id=name)
    # Different prose in free-text gaps is retained, never counted as a missing edge.
    return bool(report["changes"] or any(report["issues"]))


def compare_cases(baseline, results):
    flags = {k: [] for k in ("held", "search", "status", "required", "plans", "frontier", "visible")}
    for key, old in baseline.items():
        new = results[key]
        if "hold" in new:
            if "search_id" in new:
                raise ValueError("A held case must not contain a search result")
            flags["held"].append(key)
            continue
        if any(new[k] != old[k] for k in ("search_id", "block", "review")):
            flags["search"].append(key)
        for field in ("status", "required", "plans", "frontier"):
            if new[field] != old[field]:
                flags[field].append(key)
        if any(new[k] != old[k] for k in ("plans", "frontier")):
            flags["visible"].append(key)
    return flags


def run(base, *, connected=False, repeat="off"):
    if repeat not in ("off", "recorded", "shared"):
        raise ValueError("Unknown repeat condition")
    host = freeze()
    source = base/"evidence/requirements.sqlite"
    study = json.loads((base/"study.json").read_bytes())
    pin = study["planning_input_id"]
    original = read_requirement_archive(source, expected_id=pin)
    runs = {k: original["runs"][k] for k in RUNS}
    initial = predict(host, source, pin, "combined", True, connected=connected)
    if compare(initial)["identical_searches"] != 24:
        raise ValueError("Initial comparison did not reproduce")
    if repeat != "off":
        other = base/"confirmation/requirements.sqlite"
        other_id = study["additional_input_ids"]["repeat"]
        if any(_different(source, other, name, pin, other_id) for name in WORK):
            raise ValueError("Expected the three original work extractions to agree")
        control = read_requirement_archive(other, expected_id=other_id)["runs"]
    rows = []
    with TemporaryDirectory() as temp:
        for name in RUNS:
            for no, claim in enumerate(runs[name]["answer"]["claims"], 1):
                db = Path(temp)/"omit.sqlite"
                key = _omit(runs, name, claim, pin, db)
                work_holds = {}
                if repeat != "off" and name in WORK:
                    right, right_id = other, other_id
                    if repeat == "shared":
                        right = Path(temp)/"repeat.sqlite"
                        right_id = _omit({name: control[name]}, name, claim, other_id, right)
                    if _different(db, right, name, key, right_id):
                        work_holds[name] = "Work extraction disagrees with repeat"
                    if repeat == "shared":
                        right.unlink()
                new = predict(host, db, key, "combined", True, connected=connected, work_holds=work_holds)
                db.unlink()
                flags = compare_cases(initial["cases"], new["cases"])
                rows.append({"run_id": name, "claim": no, "unit": claim["unit"],
                             "triple": [claim[k] for k in ("s", "p", "o")], "synthetic_archive_id": key,
                             "work_disagreement": name in work_holds, "cases": flags})
    counts = {k: sum(len(row["cases"][k]) for row in rows) for k in rows[0]["cases"]}
    return {"simulation_only": True, "parent": pin, "connected": connected, "repeat": repeat,
            "omissions": len(rows), "tested": len(rows)*len(host["cases"]), "counts": counts, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--connected", action="store_true")
    parser.add_argument("--repeat", choices=("off", "recorded", "shared"), default="off")
    args = parser.parse_args()
    print(json.dumps(run(args.recording, connected=args.connected, repeat=args.repeat), sort_keys=True))
