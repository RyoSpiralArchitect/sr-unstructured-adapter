"""A standalone DuckDB replica with ordinary SQL tables and a pinned manifest."""
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import database_schema as schema
from .knowledge import sha256
from .portable_database import _hydrate, _read, _receipt, manifest_for_database
from .tables import canonical_json

_TYPES = {"INTEGER": "BIGINT", "BLOB": "BLOB", "TEXT": "VARCHAR"}


def _connect(path, readonly):
    import duckdb

    return duckdb.connect(str(path), read_only=readonly,
                          config={"enable_external_access": False, "threads": 2})


def _read_table(con, name, group):
    cols = [(c["name"], _TYPES[c["type"]]) for c in group["columns"]]
    result = con.execute(f'SELECT * FROM "{name}"')
    if [(key, str(t)) for key, t, *_ in result.description] != cols:
        raise ValueError(f"Unexpected DuckDB schema in {name}")
    return result.fetchall()


def _catalog(con, expected_id):
    names = {name for name, in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_type='BASE TABLE'"
    ).fetchall()}
    if "sr_portable_manifest" not in names:
        raise ValueError("Missing DuckDB manifest")
    rows = con.execute("SELECT content FROM sr_portable_manifest LIMIT 2").fetchall()
    if len(rows) != 1 or type(rows[0][0]) is not bytes or sha256(rows[0][0]) != expected_id:
        raise ValueError("DuckDB source archive identifier mismatch")
    data = json.loads(rows[0][0])
    if set(data["tables"]) != names - {"sr_portable_manifest"}:
        raise ValueError("Unexpected DuckDB table inventory")
    schema.definitions(data["tables"])
    return data


def materialize_duckdb(directory, destination, *, expected_id):
    """Create actual typed DuckDB tables without retaining any dependency on external files."""
    data = manifest_for_database(directory, expected_id=expected_id)
    target = Path(destination).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent, prefix=".sr-duckdb-") as scratch:
        local = Path(scratch) / "ledger.duckdb"
        with closing(_connect(local, False)) as con:
            con.execute("BEGIN")
            con.execute("CREATE TABLE sr_portable_manifest(content BLOB NOT NULL)")
            con.execute("INSERT INTO sr_portable_manifest VALUES (?)", [canonical_json(data)])
            for name, group in data["tables"].items():
                table = _read(Path(directory), name, group, data["format"])
                con.register("sr_import", table)
                con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM sr_import')
                con.unregister("sr_import")
            con.execute("COMMIT")
            con.execute("CHECKPOINT")
        verify_duckdb(local, expected_id=expected_id)
        os.link(local, target)
    return {**_receipt(data), "replica": "duckdb"}


def verify_duckdb(path, *, expected_id):
    with closing(_connect(path, True)) as con:
        data = _catalog(con, expected_id)
        for name, group in data["tables"].items():
            rows = _read_table(con, name, group)
            if schema.digest(rows, group["columns"]) != {k: group[k] for k in ("rows", "rows_sha256")}:
                raise ValueError(f"DuckDB table content mismatch in {name}")
    return {**_receipt(data), "replica": "duckdb"}


def restore_duckdb(path, database, *, expected_id):
    """Recreate a complete SR SQLite ledger from an independent DuckDB replica."""
    with closing(_connect(path, True)) as con:
        data = _catalog(con, expected_id)
        return _hydrate(data, database, lambda k, group: _read_table(con, k, group))
