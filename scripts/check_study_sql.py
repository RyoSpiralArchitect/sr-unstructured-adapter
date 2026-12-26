"""Run the shipped SQL against local SQLite and optionally a matching DuckDB replica."""
import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3

from sr_adapter.knowledge import sha256
from sr_adapter.recovery_study import read_recovery_study
from sr_adapter.tables import canonical_json

QUERIES = Path(__file__).resolve().parents[1]/"examples/public-recovery/requirements/queries.sql"


def check(database, *, study_id, replica=None, replica_id=None):
    """Use a read transaction for each engine. Do not emit source passages."""
    if not study_id or (replica is None) != (replica_id is None):
        raise ValueError("Pin the study and any optional DuckDB replica")
    read_recovery_study(database, expected_id=study_id)
    with ExitStack() as stack:
        source = stack.enter_context(closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True)))
        source.execute("PRAGMA trusted_schema=OFF")
        source.execute("BEGIN")
        if source.execute("SELECT archive_id FROM study_metadata").fetchall() != [(study_id,)]:
            raise ValueError("Study changed")
        if replica:
            from sr_adapter.database_duckdb import _connect, verify_duckdb

            verify_duckdb(replica, expected_id=replica_id)
            target = stack.enter_context(closing(_connect(replica, True)))
            if target.execute("SELECT archive_id FROM study_metadata").fetchall() != [(study_id,)]:
                raise ValueError("Unexpected DuckDB study")
        # Fixed single-statement SELECTs shipped alongside this script.
        statements = [q for q in QUERIES.read_text(encoding="utf-8").split(";") if q.strip()]
        report = []
        for index, query in enumerate(statements, 1):
            rows = source.execute(query).fetchall()
            if replica and target.execute(query).fetchall() != rows:
                raise ValueError(f"Query {index} differs between SQLite and DuckDB")
            report.append({"number": index, "count": len(rows), "sqlite_rows_sha256": sha256(canonical_json(rows))})
    return {"study_id": study_id, "replica_id": replica_id, "statements": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--duckdb", type=Path)
    parser.add_argument("--replica-id")
    args = parser.parse_args()
    print(json.dumps(check(args.study, study_id=args.study_id, replica=args.duckdb, replica_id=args.replica_id),
                     sort_keys=True))
