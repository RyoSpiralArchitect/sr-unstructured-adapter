"""Portable SQLite projections of recovery searches and their cited evidence.

A new file is independent of the source ontology ledger. Keep its identifier
separately. A digest does not authenticate an estimate or a source.
"""
import json

from . import archive_sqlite
from .knowledge import sha256
from .recovery_plans import _id, verify_recovery
from .tables import canonical_json

_PROFILE = "recovery_archive/1"
_TABLES = {
    "metadata": "profile TEXT PRIMARY KEY, archive_id TEXT",
    "evidence": "evidence_id TEXT PRIMARY KEY, record_json TEXT",
    "scenario": """scenario_id TEXT PRIMARY KEY, status TEXT, minimum_changes INTEGER,
        compatible_sets INTEGER, pruned INTEGER, unchecked INTEGER, search_id TEXT,
        inputs_json TEXT, search_json TEXT""",
    "scenario_evidence": """scenario_id TEXT REFERENCES scenario, evidence_id TEXT REFERENCES evidence,
        PRIMARY KEY(scenario_id, evidence_id)""",
    "offer": """scenario_id TEXT REFERENCES scenario, action_id TEXT, actor_id TEXT, finish_utc TEXT,
        minutes INTEGER, slot TEXT, seeds_json TEXT, PRIMARY KEY(scenario_id, action_id)""",
    "trial": """scenario_id TEXT REFERENCES scenario, trial_no INTEGER, outcome TEXT, ready_utc TEXT,
        changes INTEGER, elapsed_us INTEGER, peak_minutes INTEGER, impact_count INTEGER,
        total_minutes INTEGER, on_frontier INTEGER, minimum_count_plan INTEGER, pruned INTEGER,
        detail_json TEXT, PRIMARY KEY(scenario_id, trial_no)""",
    "step": """scenario_id TEXT, trial_no INTEGER, position INTEGER, action_id TEXT,
        PRIMARY KEY(scenario_id, trial_no, position),
        FOREIGN KEY(scenario_id, trial_no) REFERENCES trial,
        FOREIGN KEY(scenario_id, action_id) REFERENCES offer""",
    "actor_load": """scenario_id TEXT, trial_no INTEGER, actor_id TEXT, minutes INTEGER,
        PRIMARY KEY(scenario_id, trial_no, actor_id),
        FOREIGN KEY(scenario_id, trial_no) REFERENCES trial""",
    "impact": """scenario_id TEXT, trial_no INTEGER, target_id TEXT,
        PRIMARY KEY(scenario_id, trial_no, target_id),
        FOREIGN KEY(scenario_id, trial_no) REFERENCES trial""",
}


def _json(value):
    return canonical_json(value).decode("utf-8")


def _record(value):
    try:
        text = _json(value)
        if json.loads(text) != value:
            raise ValueError("Lossy JSON conversion")
        return text
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Archive records require JSON objects with string keys") from exc


def _project(cases, evidence):
    """Produce the same ordered rows for both export and verification."""
    if type(cases) is not dict or not cases or type(evidence) is not dict:
        raise ValueError("Supply non-empty cases and an evidence mapping")
    rows = {name: [] for name in _TABLES}
    for key, record in evidence.items():
        if type(record) is not dict or not record:
            raise ValueError("Evidence must be a non-empty JSON object")
        rows["evidence"].append((_id(key), _record(record)))
    for key, case in cases.items():
        _id(key)
        if (type(case) is not dict or set(case) != {"search", "inputs", "evidence"}
                or type(case["inputs"]) is not dict or type(case["evidence"]) is not list):
            raise ValueError("Each case needs search, inputs and a list of evidence IDs")
        linked = [_id(k) for k in case["evidence"]]
        if len(set(linked)) != len(linked) or set(linked) - evidence.keys():
            raise ValueError("Missing or repeated evidence reference")
        rows["scenario_evidence"].extend((key, k) for k in linked)
        s = verify_recovery(case["search"])
        rows["scenario"].append((key, s["status"], s["minimum_changes"], s["compatible_sets"], s["pruned"],
                                 s["unchecked"], s["search_id"], _record(case["inputs"]), _json(s)))
        for action, offer in s["schedule"].items():
            rows["offer"].append((key, action, offer["actor_id"], offer["at"], offer["minutes"],
                                  offer.get("slot"), _json(offer["affects"])))
        frontier = {tuple(plan["changes"]) for plan in s["frontier"]}
        smallest = {tuple(ids) for ids in s["plans"]}
        for n, t in enumerate(s["trials"]):
            cost, ids = t["cost"], tuple(t["changes"])
            rows["trial"].append((
                key, n, t["outcome"], t["ready_at"], cost["changes"], cost["elapsed_us"],
                cost["peak_minutes"], cost["impact_count"], t["total_minutes"],
                int(ids in frontier), int(ids in smallest), t.get("pruned", 0), _json(t)))
            rows["step"].extend((key, n, i, action) for i, action in enumerate(ids))
            rows["actor_load"].extend((key, n, who, mins) for who, mins in t["load_minutes"].items())
            rows["impact"].extend((key, n, impact) for impact in t["affected"])
    for table in rows.values():
        table.sort()
    rows["metadata"].append((_PROFILE, sha256(canonical_json([_PROFILE, rows]))))
    return rows


def write_recovery_archive(path, *, cases, evidence):
    """Create a fresh archive and return its content ID. Never replace a file.

    cases maps an ID to {search, inputs, evidence}. inputs holds host JSON
    such as model assumptions and source proof IDs. evidence lists keys in
    the evidence mapping. An embedded ontology search is unwrapped.
    """
    rows = _project(cases, evidence)
    archive_sqlite.create(path, _TABLES, rows)
    return rows["metadata"][0][1]


def read_recovery_archive(path, *, expected_id=None):
    """Check all projections and return the saved cases, evidence and archive ID.

    For trusted, locally generated files. Supply a separately pinned ID to
    detect replacement. Replay the original domain evaluator independently
    before drawing conclusions from external evidence.
    """
    with archive_sqlite.snapshot(path, "recovery") as db:
        return _read(db, expected_id=expected_id)


def _read(db, *, expected_id=None):
    evidence = {k: json.loads(value) for k, value in db.execute("SELECT * FROM evidence")}
    cases = {k: {"inputs": json.loads(inputs), "search": json.loads(search), "evidence": []}
             for k, inputs, search in db.execute("SELECT scenario_id, inputs_json, search_json FROM scenario")}
    for key, ref in db.execute("SELECT * FROM scenario_evidence ORDER BY scenario_id, evidence_id"):
        cases[key]["evidence"].append(ref)
    rows = _project(cases, evidence)
    identifier = rows["metadata"][0][1]
    if expected_id is not None and identifier != expected_id:
        raise ValueError("Recovery archive identifier mismatch")
    archive_sqlite.check_rows(db, rows, "Recovery archive")
    return {"archive_id": identifier, "profile": _PROFILE, "cases": cases, "evidence": evidence}
