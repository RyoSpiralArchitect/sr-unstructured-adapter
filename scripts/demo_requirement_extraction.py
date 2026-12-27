"""Offline public-control preparation. Run the resulting requests explicitly."""
import argparse
import json
from pathlib import Path

from requirement_rubric import identity_reference, key, reference
from requirement_sources import experiments, identity_experiments, minimize, src
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_json import loads
from sr_adapter.recovery_requirements import MODEL, requirement_request
from sr_adapter.tables import canonical_json


def prepare(snapshot, fields, *, mode="quote"):
    refs = identity_reference() if mode == "identity" else reference()
    specs = identity_experiments(snapshot, fields) if mode == "identity" else experiments(snapshot, fields, mode=mode)
    files = {"rubric.json": canonical_json(refs)}
    order = []
    for tag, spec in specs.items():
        request = requirement_request(spec)
        units = json.loads(request["wire"]["input"][1]["content"])["units"]
        rubric = refs[tag]
        if len({key(r) for r in rubric}) != len(rubric):
            raise ValueError("Duplicate reference triple")
        for row in rubric:
            if ({row["s"], row["o"]} - spec["terms"].keys() or row["p"] not in spec["relations"]
                    or any(c not in units[u]["text"] for u in row["units"] for c in row["cues"])):
                raise ValueError(f"Check reference in {tag} {row}")
        order.append(tag)
        files[tag + ".spec.json"] = canonical_json(spec)
        files[tag + ".request.json"] = canonical_json(request["wire"])
    plan = {"model": MODEL, "snapshot": src.SNAPSHOT, "order": order, "mode": mode, "automatic_retries": 0,
            "metrics": ["directed triple", "triple + unit", "triple + unit + all quote cues"],
            "sha256": {name: sha256(data) for name, data in files.items()}}
    return {**files, "plan.json": canonical_json(plan)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--mode", choices=["quote", "passage", "identity"], default="quote")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--fields", type=Path, help="Pinned minimised primary fields")
    sources.add_argument("--raw", type=Path, help="Private saved original inputs")
    args = parser.parse_args()
    fields = minimize(args.raw) if args.raw else loads(args.fields.read_bytes())
    files = prepare(args.snapshot, fields, mode=args.mode)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "fields.json").write_bytes(canonical_json(fields))
    for name, data in files.items():
        (args.output / name).write_bytes(data)
    print(sha256(files["plan.json"]), "0 requests sent")


if __name__ == "__main__":
    main()
