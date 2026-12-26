"""Lossless SR SQLite snapshots as queryable Parquet or Delta Lake table families.

This profile transports private ledgers including source bytes and provider
evidence. It never contacts a service. Keep the returned physical archive ID
separately. A digest is an integrity check, not a signature or authorization.
"""
from contextlib import closing, contextmanager
from hashlib import sha256 as new_hash
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from . import database_schema as schema
from .knowledge import sha256
from .ontology_json import loads as strict_loads
from .tables import canonical_json

_PROFILE = "sr_database/1"
_LOG = "_delta_log/00000000000000000000.json"
_PART = re.compile(r"part-[A-Za-z0-9._-]+[.]parquet")
_NAMES = {"TEXT": "string", "INTEGER": "long", "BLOB": "binary"}


def _arrow(columns):
    import pyarrow as pa

    types = {"TEXT": pa.string(), "INTEGER": pa.int64(), "BLOB": pa.binary()}
    return pa.schema([pa.field(c["name"], types[c["type"]], nullable=c["nullable"]) for c in columns])


def _table(columns, records):
    import pyarrow as pa

    return pa.Table.from_arrays([[r[i] for r in records] for i in range(len(columns))], schema=_arrow(columns))


def _rows(data):
    return list(zip(*(col.to_pylist() for col in data.columns)))


def _write(folder, table, fmt):
    if fmt == "parquet":
        import pyarrow.parquet as pq

        folder.mkdir(parents=True)
        pq.write_table(table, folder / "part-00000.parquet", compression="snappy")
    else:
        try:
            from deltalake import write_deltalake
        except ImportError as exc:
            raise RuntimeError("Writing Delta requires the delta extra") from exc
        write_deltalake(folder, table, mode="error")


def _hash(path):
    value = new_hash()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def _files(root):
    found = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Portable databases require local regular files")
        if not path.is_dir() and rel != "manifest.json":
            found[rel] = _hash(path)
    return found


def _parts(directory, fmt, columns):
    names = {f.relative_to(directory).as_posix() for f in directory.rglob("*") if f.is_file()}
    if fmt == "parquet":
        if names != {"part-00000.parquet"}:
            raise ValueError("Unexpected Parquet files")
        return sorted(names)
    # Only our one-version, unpartitioned file profile is supported. Never
    # dereference an external path taken from a transaction log.
    if _LOG not in names or (directory/_LOG).stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Expected a version-zero Delta log")
    metadata, parts, protocol = [], [], []
    for line in (directory/_LOG).read_bytes().splitlines():
        entry = strict_loads(line)
        if type(entry) is not dict or len(entry) != 1:
            raise ValueError("Invalid Delta transaction")
        kind, row = next(iter(entry.items()))
        if type(row) is not dict:
            raise ValueError("Invalid Delta action")
        if kind == "metaData":
            metadata.append(row)
        elif kind == "add":
            path = row.get("path")
            if (type(path) is not str or not _PART.fullmatch(path) or row.get("partitionValues")
                    or row.get("deletionVector") is not None or path not in names
                    or row.get("size") != (directory/path).stat().st_size):
                raise ValueError("Unexpected Delta data reference")
            parts.append(path)
        elif kind == "protocol":
            protocol.append(row)
        elif kind != "commitInfo":
            raise ValueError("Unsupported Delta action")
    if (len(metadata) != 1 or protocol != [{"minReaderVersion": 1, "minWriterVersion": 2}]
            or metadata[0].get("partitionColumns") != [] or metadata[0].get("configuration") != {}
            or metadata[0].get("format", {}).get("provider") != "parquet"
            or len(set(parts)) != len(parts) or set(parts) | {_LOG} != names):
        raise ValueError("Unexpected Delta protocol or active files")
    fields = [{"name": c["name"], "type": _NAMES[c["type"]], "nullable": c["nullable"], "metadata": {}}
              for c in columns]
    if strict_loads(metadata[0]["schemaString"]) != {"type": "struct", "fields": fields}:
        raise ValueError("Delta column mismatch")
    return sorted(parts)


def _read(root, name, group, fmt):
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = root / "Tables" / name
    expected = _arrow(group["columns"])
    data = []
    for path in _parts(directory, fmt, group["columns"]):
        with pq.ParquetFile(directory/path) as parquet:
            table = parquet.read()
        if table.schema != expected:
            raise ValueError(f"Schema mismatch in {name}")
        data.append(table)
    combined = pa.concat_tables(data) if data else _table(group["columns"], [])
    if schema.digest(_rows(combined), group["columns"]) != {k: group[k] for k in ("rows", "rows_sha256")}:
        raise ValueError(f"SR database rows differ in {name}")
    return combined


def _content(tables):
    return sha256(canonical_json([_PROFILE, tables]))


def _describe(db, destination=None, fmt=None):
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Invalid database integrity or foreign key")
    tables = schema.catalog(db)
    for name, group in tables.items():
        rows = schema.records(db, group)
        group.update(schema.digest(rows, group["columns"]))
        if destination:
            _write(destination / "Tables" / name, _table(group["columns"], rows), fmt)
            _read(destination, name, group, fmt)
    return tables


def _receipt(manifest):
    tables = manifest["tables"]
    return {
        "status": "complete", "archive_id": sha256(canonical_json(manifest)), "database_id": manifest["database_id"],
        "format": manifest["format"], "tables": len(tables), "members": sum(len(t["members"]) for t in tables.values()),
        "rows": sum(t["rows"] for t in tables.values()), "payload_files": len(manifest["files"]),
        "includes_raw_ledger": bool({"sro_files", "sro_ingestion_files", "sro_reading_reviews", "srr_files"} & tables.keys()),
    }


def export_database(database, destination, *, format="parquet"):
    """Freeze one SQLite read transaction. Always write to a new local directory."""
    if format not in ("parquet", "delta"):
        raise ValueError("Choose parquet or delta")
    target = Path(destination).absolute()
    with closing(sqlite3.connect(Path(database).absolute().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        target.mkdir(mode=0o700, parents=True, exist_ok=False)
        tables = _describe(db, target, format)
    manifest = {"profile": _PROFILE, "format": format, "database_id": _content(tables),
                "tables": tables, "files": _files(target)}
    # No partial export is consumable without the final manifest and an external pin.
    with (target/"manifest.json").open("xb") as stream:
        stream.write(canonical_json(manifest))
    return _receipt(manifest)


def manifest_for_database(directory, *, expected_id):
    """Check the external pin, local schema and every file before reading any table."""
    root = Path(directory)
    manifest = root / "manifest.json"
    if root.is_symlink() or not manifest.is_file() or manifest.is_symlink():
        raise ValueError("Missing or indirect database manifest")
    with manifest.open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024 or sha256(raw) != expected_id:
        raise ValueError("Database archive identifier mismatch")
    data = json.loads(raw)
    if (type(data) is not dict or set(data) != {"profile", "format", "tables", "files", "database_id"}
            or raw != canonical_json(data) or data["profile"] != _PROFILE or data["format"] not in ("parquet", "delta")
            or type(data["tables"]) is not dict or data["database_id"] != _content(data["tables"])):
        raise ValueError("Invalid database manifest")
    schema.definitions(data["tables"])
    if (data["files"] != _files(root) or any(len(p.split("/")) < 3 or p.split("/")[0] != "Tables"
            or p.split("/")[1] not in data["tables"] for p in data["files"])):
        raise ValueError("Database file inventory or digest mismatch")
    return data


def database_tables(directory, *, expected_id):
    """Yield verified (family, Arrow table) pairs, including empty schemas."""
    root = Path(directory)
    data = manifest_for_database(root, expected_id=expected_id)
    for key, group in data["tables"].items():
        yield key, _read(root, key, group, data["format"])


def verify_database(directory, *, expected_id):
    data = manifest_for_database(directory, expected_id=expected_id)
    for key, group in data["tables"].items():
        _read(Path(directory), key, group, data["format"])
    return _receipt(data)


def restore_database(directory, database, *, expected_id):
    """Hydrate all normalized tables in a new SQLite file. Never replace an existing file."""
    data = manifest_for_database(directory, expected_id=expected_id)
    return _hydrate(data, database, lambda k, group: _rows(_read(Path(directory), k, group, data["format"])))


def _hydrate(data, database, reader):
    ddl, indexes = schema.definitions(data["tables"])
    target = Path(database).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".sr-restore-", dir=target.parent) as scratch:
        local = Path(scratch) / "ledger.sqlite"
        with closing(sqlite3.connect(local)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            db.execute("PRAGMA defer_foreign_keys=ON")
            for sql in ddl.values():
                db.execute(sql)
            for name, group in data["tables"].items():
                rows = reader(name, group)
                if schema.digest(rows, group["columns"]) != {k: group[k] for k in ("rows", "rows_sha256")}:
                    raise ValueError(f"Database table content mismatch in {name}")
                schema.insert(db, group, rows)
            for sql in indexes.values():
                db.execute(sql)
            if _content(_describe(db)) != data["database_id"]:
                raise ValueError("Restored database identity mismatch")
            db.commit()
        os.link(local, target)
    return _receipt(data)


@contextmanager
def open_replica(source, *, expected_id):
    """Expose a private, temporary SQLite working copy for existing read APIs."""
    with TemporaryDirectory(prefix="sr-replica-") as scratch:
        local = Path(scratch)/"snapshot.sqlite"
        if Path(source).is_dir():
            restore_database(source, local, expected_id=expected_id)
        else:
            from .database_duckdb import restore_duckdb
            restore_duckdb(source, local, expected_id=expected_id)
        yield local
