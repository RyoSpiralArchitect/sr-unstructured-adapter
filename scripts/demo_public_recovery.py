"""Offline Japanese and UK public-record controls with optional ontology replay."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from public_recovery_cases import build_cases, calendar_checks, checker
from public_recovery_sources import SNAPSHOT, load_snapshot
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_routes import evaluate_ontology_route
from sr_adapter.recovery_archive import read_recovery_archive, write_recovery_archive
from sr_adapter.recovery_plans import verify_recovery
from sr_adapter.tables import canonical_json


def _load(path):
    return json.loads(path.read_bytes())


def _save(path, data):
    path.write_bytes(canonical_json(data) + b"\n")


def _route_controls(root, out, cases, evidence):
    """Apply explicit synthetic workload assumptions to both eight-level ledgers."""
    original = _load(root / "restoration" / "scenarios.json")
    for mode in ("restoration", "reissued"):
        folder = root / mode
        db = (root if mode == "restoration" else folder) / "routes.sqlite"
        before = sha256(db.read_bytes())
        for name in ("eight", "alpha", "beta", "gamma"):
            base = original[name] if mode == "restoration" else _load(folder / f"{name}-scenario.json")
            prior = _load(folder / f"{name}-proof.json")
            if evaluate_ontology_route(db, **base) != prior:
                raise ValueError("Earlier restoration proof did not replay")
            scenario = deepcopy(base)
            forward = scenario["proof"]["restoration"]["forward"]
            forward["planning"] = {"impact_edges": [["X", "file"], ["file", "archive"]]}
            for offer in forward["events"]:
                target = offer["scope"]["object_id"]
                offer["work"] = {"minutes": 20 if target == "X" else 10, "affects": [target]}
            proof = evaluate_ontology_route(db, **scenario)
            result = proof["restoration"]["forward"]
            previous = prior["restoration"]["forward"]
            if (result["status"], result["plans"]) != (previous["status"], previous["plans"]):
                raise ValueError(f"Work changed the control on {name}")
            key = mode + "-" + name
            evidence[key] = {"ledger_sha256": before, "prior_proof_id": prior["proof_id"],
                             "proof_id": proof["proof_id"], "source": "synthetic"}
            cases[key] = {"search": result, "evidence": [key],
                          "inputs": {"simulation": True, "scenario": scenario, "proof_id": proof["proof_id"]}}
            _save(out / f"{key}.json", proof)
        if sha256(db.read_bytes()) != before:
            raise ValueError("Source ledger changed")


def run(out, *, sources=None, routes=None):
    facts, evidence = load_snapshot(sources)
    cases = build_cases(facts, evidence)
    out.mkdir(parents=True, exist_ok=False)
    if routes:
        _route_controls(routes, out, cases, evidence)
    calendar = calendar_checks(facts)
    _save(out / "calendar-checks.json", calendar)
    _save(out / "retrospective.json", facts["notice.json"]["observed_later"])
    report = out / "recovery.sqlite"
    identifier = write_recovery_archive(report, cases=cases, evidence=evidence)
    stored = read_recovery_archive(report, expected_id=identifier)
    summary = {}
    for key, row in stored["cases"].items():
        inputs = row["inputs"]
        if "scenario" in inputs:
            proof = _load(out / f"{key}.json")
            if inputs["proof_id"] != proof["proof_id"] or verify_recovery(
                    proof["restoration"]["forward"]) != row["search"]:
                raise ValueError("Stored route differs from source proof")
        else:
            verify_recovery(row["search"], evaluate=checker(inputs))
        s = row["search"]
        summary[key] = {"status": s["status"], "minimum_changes": s["minimum_changes"],
                        "frontier": s["frontier"], "search_id": s["search_id"], "trials": len(s["trials"]),
                        "pruned": s["pruned"], "unchecked": s["unchecked"], "compatible_sets": s["compatible_sets"]}
    result = {"snapshot_id": SNAPSHOT, "archive_id": identifier, "source_xml_opened": bool(sources),
              "scenarios": summary,
              "calendar": {name: {k: v for k, v in r.items() if k != "rows"} for name, r in calendar.items()}}
    _save(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New directory for recovery.sqlite and the verified report")
    parser.add_argument("--sources", type=Path, help="Reopen a snapshot from public_recovery_sources.py")
    parser.add_argument("--routes", type=Path, help="Existing output of demo_route_restoration.py --with-reissue")
    args = parser.parse_args()
    result = run(args.out, sources=args.sources, routes=args.routes)
    print(result["archive_id"], len(result["scenarios"]), "scenarios")
