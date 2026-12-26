"""CLI for immutable, cross-engine SR database snapshots."""
from pathlib import Path

from .ontology_cli import _read_json

_COMMANDS = {
    "export": "Export a local SR database including original files and provider evidence",
    "verify": "Check the manifest and every typed table locally",
    "restore": "Rebuild the complete SR SQLite database locally",
    "duckdb": "Materialize a standalone DuckDB replica",
    "verify-duckdb": "Check all tables in a standalone DuckDB replica",
    "restore-duckdb": "Recreate SQLite from a standalone DuckDB replica",
    "plan": "Prepare a OneLake/ADLS staging plan and optional registration cell",
    "stage": "Upload the snapshot and verify bytes, without changing a catalog",
    "fetch": "Download a pinned snapshot from OneLake or ADLS",
}


def add_parser(commands):
    parser = commands.add_parser("database", help="Move SR ledgers across SQLite, Parquet, Delta and DuckDB")
    sub = parser.add_subparsers(dest="database_command", required=True)
    for name, text in _COMMANDS.items():
        cmd = sub.add_parser(name, help=text)
        if name != "fetch":
            cmd.add_argument("source", type=Path)
        if name == "export":
            cmd.add_argument("--format", choices=("parquet", "delta"), default="parquet")
        else:
            cmd.add_argument("--archive-id", required=True, help="Physical database archive ID from export")
        if name in ("export", "restore", "duckdb", "restore-duckdb", "fetch"):
            cmd.add_argument("--out", required=True, type=Path, help="New file or directory")
        if name in ("plan", "stage", "fetch"):
            cmd.add_argument("--target", type=Path, required=True)
        if name == "plan":
            cmd.add_argument("--notebook", type=Path, help="Generate a standalone Spark Python cell")
        if name in ("stage", "fetch"):
            cmd.add_argument("--execute", action="store_true", required=True,
                             help="Explicit remote storage access. Staging includes the full ledger.")
        if name == "stage":
            cmd.add_argument("--receipt", required=True, type=Path)


def handle(args):
    from . import portable_database as db

    action = args.database_command
    if action == "export":
        return db.export_database(args.source, args.out, format=args.format)
    pin = args.archive_id
    if action == "restore":
        return db.restore_database(args.source, args.out, expected_id=pin)
    if action == "verify":
        return db.verify_database(args.source, expected_id=pin)
    if "duckdb" in action:
        from . import database_duckdb as duck
        if action == "verify-duckdb":
            return duck.verify_duckdb(args.source, expected_id=pin)
        if action == "restore-duckdb":
            return duck.restore_duckdb(args.source, args.out, expected_id=pin)
        return duck.materialize_duckdb(args.source, args.out, expected_id=pin)
    from .database_cloud import fetch_database, stage_database, staging_plan

    target = _read_json(args.target, dict)
    if action == "plan":
        return staging_plan(args.source, target, expected_id=pin, notebook=args.notebook)
    if not args.execute:
        raise ValueError("Explicit execution required")
    if action == "stage":
        return stage_database(args.source, target, expected_id=pin, receipt=args.receipt)
    return fetch_database(target, args.out, expected_id=pin)
