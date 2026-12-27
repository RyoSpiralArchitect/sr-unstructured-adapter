"""Immutable SQLite evidence ledger for scoped extraction experiments.

Run IDs namespace the glossary and source IDs. Every projection can be
recomputed from the saved request specification and the proposed answer.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .knowledge import sha256
from .recovery_plans import _id
from .recovery_requirements import _copy, check_requirements
from .tables import canonical_json

_PROFILE = "requirement_archive/1"
_TABLES = {
    "req_metadata": "profile TEXT PRIMARY KEY, archive_id TEXT NOT NULL",
    "req_run": """run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, wire_sha256 TEXT NOT NULL,
        mode TEXT NOT NULL, semantic_review TEXT NOT NULL, spec_json TEXT NOT NULL,
        answer_json TEXT NOT NULL, provenance_json TEXT NOT NULL""",
    "req_document": """run_id TEXT REFERENCES req_run, document TEXT, layer TEXT NOT NULL,
        source_sha256 TEXT NOT NULL, origin_json TEXT NOT NULL, PRIMARY KEY(run_id, document)""",
    "req_unit": """run_id TEXT, unit_id TEXT, document TEXT NOT NULL, locator_json TEXT NOT NULL,
        passage TEXT NOT NULL, passage_sha256 TEXT NOT NULL, PRIMARY KEY(run_id, unit_id),
        FOREIGN KEY(run_id,document) REFERENCES req_document""",
    "req_term": """run_id TEXT REFERENCES req_run, term TEXT, label TEXT NOT NULL,
        PRIMARY KEY(run_id, term)""",
    "req_predicate": """run_id TEXT REFERENCES req_run, predicate TEXT, definition TEXT NOT NULL,
        PRIMARY KEY(run_id, predicate)""",
    "req_claim": """run_id TEXT, claim_no INTEGER, subject TEXT NOT NULL, predicate TEXT NOT NULL,
        object TEXT NOT NULL, unit_id TEXT NOT NULL, start_cp INTEGER NOT NULL,
        end_cp INTEGER NOT NULL, quote TEXT NOT NULL, PRIMARY KEY(run_id, claim_no),
        FOREIGN KEY(run_id,unit_id) REFERENCES req_unit, FOREIGN KEY(run_id,subject) REFERENCES req_term,
        FOREIGN KEY(run_id,object) REFERENCES req_term, FOREIGN KEY(run_id,predicate) REFERENCES req_predicate""",
    "req_rejected": """run_id TEXT REFERENCES req_run, claim_no INTEGER, reason TEXT NOT NULL,
        proposal_json TEXT NOT NULL, PRIMARY KEY(run_id, claim_no)""",
    "req_gap": "run_id TEXT REFERENCES req_run, gap_no INTEGER, description TEXT NOT NULL, PRIMARY KEY(run_id, gap_no)",
}


def _json(value):
    return canonical_json(value).decode()


def _project(runs):
    if type(runs) is not dict or not 1 <= len(runs) <= 128:
        raise ValueError("Supply 1..128 named extraction runs")
    rows = {name: [] for name in _TABLES}
    checked = {}
    for name, run in runs.items():
        _id(name)
        if type(run) is not dict or set(run) != {"spec", "answer", "request_id", "provenance"}:
            raise ValueError("Supply spec, answer, request_id and provenance per run")
        spec, answer, meta = run["spec"], run["answer"], _copy(run["provenance"], 65536)
        if type(meta) is not dict:
            raise ValueError("Expected a provenance object")
        review = check_requirements(spec, answer, request_id=run["request_id"])
        checked[name] = review
        rows["req_run"].append((name, review["request_id"], review["wire_sha256"], spec["mode"],
                                review["semantic_review"], _json(spec), _json(answer), _json(meta)))
        for doc in spec["documents"]:
            rows["req_document"].append((name, doc["name"], doc["layer"], doc["sha256"], _json(doc["origin"])))
        for uid, unit in review["units"].items():
            rows["req_unit"].append((name, uid, unit["document"], _json(unit["locator"]),
                                     unit["text"], sha256(unit["text"].encode())))
        for table, mapping in [("req_term", "terms"), ("req_predicate", "relations")]:
            rows[table].extend((name, k, v) for k, v in spec[mapping].items())
        rows["req_claim"].extend((name, c["claim"], c["s"], c["p"], c["o"], c["unit"], c["start"], c["end"],
                                  c["quote"]) for c in review["claims"])
        rows["req_rejected"].extend((name, r["claim"], r["error"], _json(answer["claims"][r["claim"]-1]))
                                    for r in review["issues"])
        rows["req_gap"].extend((name, n, gap) for n, gap in enumerate(review["gaps"], 1))
    for group in rows.values():
        group.sort()
    rows["req_metadata"] = [(_PROFILE, sha256(canonical_json([_PROFILE, rows])))]
    return rows, checked


def write_requirement_archive(path, runs):
    """Create an independent database. Never truncate an existing archive."""
    rows, _ = _project(runs)
    path = Path(path).absolute()
    with path.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            for name, schema in _TABLES.items():
                db.execute(f"CREATE TABLE {name}({schema}) WITHOUT ROWID")
                if rows[name]:
                    params = ",".join("?" for _ in rows[name][0])
                    db.executemany(f"INSERT INTO {name} VALUES ({params})", rows[name])
            db.execute("CREATE INDEX req_subject ON req_claim(run_id,subject,predicate,object)")
            db.execute("CREATE INDEX req_object ON req_claim(run_id,object,predicate,subject)")
            db.commit()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return rows["req_metadata"][0][1]


def read_requirement_archive(path, *, expected_id=None):
    """Verify a local archive, including every quote, locator, error and normalized edge."""
    with closing(sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if (db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Invalid requirement archive structure")
        runs = {k: {"spec": json.loads(spec), "answer": json.loads(answer),
                    "request_id": req, "provenance": json.loads(meta)}
                for k, req, spec, answer, meta in db.execute(
                    "SELECT run_id, request_id, spec_json, answer_json, provenance_json FROM req_run")}
        rows, checked = _project(runs)
        identifier = rows["req_metadata"][0][1]
        if expected_id is not None and identifier != expected_id:
            raise ValueError("Requirement archive identifier mismatch")
        for name, expected in rows.items():
            if sorted(db.execute(f"SELECT * FROM {name}")) != expected:
                raise ValueError(f"Requirement archive projection mismatch in {name}")
    return {"profile": _PROFILE, "archive_id": identifier, "runs": runs, "checked": checked}


def inspect_requirement_archive(path, *, expected_id, run_id, term=None, predicate=None, claim_no=None,
                                offset=0, limit=20):
    """Look in either direction and reopen the full passage in one pinned run."""
    if (not expected_id or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100
            or claim_no is not None and (type(claim_no) is not int or claim_no < 1)):
        raise ValueError("Pin a valid archive, positive claim number and a range of 1..100 rows")
    archive = read_requirement_archive(path, expected_id=expected_id)
    if _id(run_id) not in archive["checked"]:
        raise ValueError("Unknown extraction run")
    checked = archive["checked"][run_id]
    spec = archive["runs"][run_id]["spec"]
    if ((term is not None and _id(term) not in spec["terms"])
            or (predicate is not None and _id(predicate) not in spec["relations"])):
        raise ValueError("Term or predicate not in this run")
    docs = {doc["name"]: doc for doc in spec["documents"]}
    claims = [row for row in checked["claims"]
              if (term is None or term in (row["s"], row["o"])) and
              (predicate is None or predicate == row["p"]) and (claim_no is None or claim_no == row["claim"])]
    rows = []
    for row in claims[offset:offset+limit]:
        unit = checked["units"][row["unit"]]
        doc = docs[unit["document"]]
        rows.append({**row, "subject_label": spec["terms"][row["s"]], "object_label": spec["terms"][row["o"]],
                     "definition": spec["relations"][row["p"]], "source_sha256": doc["sha256"],
                     "origin": doc["origin"], "evidence": unit})
    return {"archive_id": expected_id, "run_id": run_id, "request_id": checked["request_id"],
            "semantic_review": checked["semantic_review"], "total": len(claims), "rows": rows,
            "gaps": checked["gaps"], "issues": checked["issues"]}


def compare_requirement_runs(left, right, *, left_id, right_id, run_id, right_run_id=None):
    """Compare independently recorded proposals for the same pinned source selection.

    Returns both semantic-edge and evidence changes. Never import an absent
    edge from another version, run, document or provider response.
    """
    if not left_id or not right_id:
        raise ValueError("Supply both archive identities")
    sides = []
    for db, pin, name in ((left, left_id, run_id), (right, right_id, right_run_id if right_run_id is not None else run_id)):
        runs = read_requirement_archive(db, expected_id=pin)["checked"]
        if _id(name) not in runs:
            raise ValueError("Unknown requirement run")
        sides.append(runs[name])
    if sides[0]["request_id"] != sides[1]["request_id"]:
        raise ValueError("Compare identical requests and source identities only")
    grouped = []
    for result in sides:
        claims = {}
        for row in result["claims"]:
            key = row["s"], row["p"], row["o"]
            claims.setdefault(key, {})[(row["unit"], row["start"], row["end"])] = row["claim"]
        grouped.append(claims)
    before, after = grouped
    changed = []
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key, {}), after.get(key, {})
        if old.keys() != new.keys():
            changed.append({
                "s": key[0], "p": key[1], "o": key[2],
                "change": "added" if not old else "missing" if not new else "evidence_changed",
                "left_claims": sorted(old.values()), "right_claims": sorted(new.values()),
            })
    return {
        "left_id": left_id, "right_id": right_id, "run_id": run_id,
        "right_run_id": run_id if right_run_id is None else right_run_id,
        "request_id": sides[0]["request_id"], "left_edges": len(before), "right_edges": len(after),
        "common_edges": len(before.keys() & after.keys()), "changes": changed,
        "issues": [r["issues"] for r in sides], "gaps": [r["gaps"] for r in sides],
    }
