"""Database portability contract for SR ledgers, archives and scalar datasets.

Rebuild DDL from local schema definitions. No external SQL, triggers,
functions, views or extension import. The row identity includes every blob.
"""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import re
import sqlite3

from .knowledge import sha256
from .requirement_archive import _INDEXES
from .relation_dataset import Column, RelationTable
from .relation_dataset_store import _create_sql
from .tables import canonical_json

RELATION = re.compile(r"srd_([0-9a-f]{64})_([a-z][a-z0-9_]{0,63})")
_KEY = "sr_snapshot_id"


def _registry():
    from . import approval_history, local_ontology, ontology_graphs, ontology_ingest, ontology_reread
    from . import ontology_routes, recovery_archive, recovery_study, relation_receiver, requirement_archive, schedule_archive

    fixed = {
        **local_ontology._SCHEMA, **ontology_ingest._RUN_SCHEMA, **relation_receiver._SCHEMA,
        "sro_search_index": local_ontology._SEARCH_INDEX_SQL,
        "sro_reading_reviews": ontology_reread._SCHEMA,
        "sro_graphs": ontology_graphs._GRAPH_INDEX,
        "sro_approval_histories": approval_history._SQL,
        "sro_route_policies": ontology_routes._SQL,
        "sr_relation_datasets": "CREATE TABLE sr_relation_datasets (snapshot_id TEXT PRIMARY KEY NOT NULL, "
                                "profile TEXT NOT NULL, descriptor TEXT NOT NULL)",
        "sr_knowledge_records": "CREATE TABLE sr_knowledge_records ("
                                "package_id TEXT NOT NULL, kind TEXT NOT NULL, record_id TEXT NOT NULL, "
                                "payload_json TEXT NOT NULL, PRIMARY KEY(package_id, kind, record_id))",
    }
    archives = [recovery_archive._TABLES, requirement_archive._TABLES, schedule_archive._TABLES]
    archives.append(recovery_study._TABLES)
    for tables in archives:
        fixed.update({name: f"CREATE TABLE {name}({sql}) WITHOUT ROWID" for name, sql in tables.items()})
    return fixed, archives, [local_ontology._SCHEMA, ontology_ingest._RUN_SCHEMA, relation_receiver._SCHEMA]


def _columns(db, name):
    return [{"name": row[1], "type": row[2], "nullable": not bool(row[3]), "pk": row[5]}
            for row in db.execute(f'PRAGMA table_info("{name}")')]


def _layout(names, shapes):
    """Return validated DDL and table families with a snapshot discriminator."""
    fixed, archives, catalogs = _registry()
    if (not names or set(names) != (names & fixed.keys()) | shapes.keys()
            or ("study_metadata" in names and not all(group.keys() <= names for group in archives))
            or any(names.intersection(group) and not group.keys() <= names for group in archives + catalogs)
            or ((shapes or "srr_snapshots" in names) and "sr_relation_datasets" not in names)):
        raise ValueError("Supply only complete, recognized SR tables")
    ddl = {k: fixed[k] for k in sorted(names - shapes.keys())}
    index = dict(_INDEXES) if "req_claim" in names else {}
    groups = defaultdict(lambda: defaultdict(list))
    tables = {}
    with closing(sqlite3.connect(":memory:")) as db:
        for key, sql in ddl.items():
            db.execute(sql)
            tables[key] = {"members": [key], "columns": _columns(db, key)}
        for name, shape in sorted(shapes.items()):
            match = RELATION.fullmatch(name)
            if not match or match[2] != shape.name or any(c.name == _KEY for c in shape.columns):
                raise ValueError("Unexpected dataset member or reserved column")
            ddl[name] = _create_sql(name, shape)
            groups["srd_"+shape.name][(shape.columns, shape.primary_key)].append(name)
        for kind, variants in groups.items():
            for (columns, primary_key), members in variants.items():
                name = members[0]
                db.execute(ddl[name])
                shape = {"columns": [c.describe() for c in columns], "primary_key": list(primary_key)}
                key = kind if len(variants) == 1 else kind + "_v" + sha256(canonical_json(shape))[:16]
                if key in tables:
                    raise ValueError("Conflicting scalar table family")
                infos = _columns(db, name)
                for item in infos:
                    if item["pk"]:
                        item["pk"] += 1
                discriminator = {"name": _KEY, "type": "TEXT", "nullable": False, "pk": 1}
                tables[key] = {"members": members, "shape": shape, "columns": [discriminator, *infos]}
    return ddl, index, tables


def _verify_receiver(db):
    from .relation_receiver import _collection, _read_delivery

    profiles = {k: _read_delivery(db, k).source.profile for k, in db.execute("SELECT snapshot_id FROM srr_snapshots")}
    active = {k: (sid, profile) for k, sid, profile in db.execute("SELECT * FROM srr_collections")}
    members = set(db.execute("SELECT * FROM srr_members"))
    for name, (snapshot, _) in active.items():
        _collection(name)
        if (name, snapshot) not in members:
            raise ValueError("Unbound receiver activation")
    if (any(k not in active or profiles.get(sid) != active[k][1] for k, sid in members)
            or {sid for _, sid in members} != profiles.keys()
            or {sid for sid, in db.execute("SELECT DISTINCT snapshot_id FROM srr_files")} != profiles.keys()):
        raise ValueError("Unbound receiver snapshot or profile")


def _verify_ontologies(db, schema):
    from .local_ontology import _read_semantics
    from .ontology_graphs import _load_graphs
    from .relation_dataset_store import _hashes

    snapshots = {sid for sid, in db.execute("SELECT snapshot_id FROM sro_snapshots")}
    if snapshots and "sr_relation_datasets" not in schema:
        raise ValueError("Populated ontology snapshots require dataset metadata")
    active = {(k, n): sid for k, n, sid in db.execute("SELECT * FROM sro_entries")}
    members = set(db.execute("SELECT * FROM sro_members"))
    if (any((k, n, sid) not in members for (k, n), sid in active.items())
            or any((k, n) not in active for k, n, _ in members)
            or {sid for _, _, sid in members} != snapshots):
        raise ValueError("Unbound ontology activation or membership")
    for sid in snapshots:
        semantics, _ = _read_semantics(db, sid, schemas=schema)
        _load_graphs(db, semantics)
    archives, backed = set(), set()
    for key, sid, kind, descriptor in db.execute("SELECT * FROM sro_archives"):
        files = dict(db.execute("SELECT path,data FROM sro_files WHERE archive_id=?", (key,)))
        expected = canonical_json({"kind": kind, "snapshot_id": sid, "files": _hashes(files)})
        if expected.decode() != descriptor or sha256(expected) != key:
            raise ValueError("Archived ontology inputs have changed")
        archives.add(key)
        backed.add(sid)
    if backed != snapshots or {k for k, in db.execute("SELECT DISTINCT archive_id FROM sro_files")} != archives:
        raise ValueError("Orphaned ontology archive")


def _verify_ingestions(db):
    files = db.execute("SELECT run_id FROM sro_ingestion_files EXCEPT SELECT run_id FROM sro_ingestions")
    if files.fetchone():
        raise ValueError("Unbound ingestion file")
    for run, text, data in db.execute(
            "SELECT i.run_id,i.receipt,f.data FROM sro_ingestions i LEFT JOIN sro_ingestion_files f "
            "ON i.run_id=f.run_id AND f.path='source.bin'"):
        receipt = json.loads(text)
        # Older ingestion runs can predate source retention. Template-only
        # runs have always stored the original in the same transaction.
        if (type(receipt) is not dict or receipt.get("run_id") != run
                or data is None and receipt.get("status") == "source_only"
                or data is not None and (type(data) is not bytes or sha256(data) != receipt.get("source_sha256"))):
            raise ValueError("Archived ingestion source differs from its receipt")


def catalog(db):
    from .local_ontology import _read_dataset

    rows = db.execute("SELECT type,name,sql FROM sqlite_schema WHERE sql IS NOT NULL").fetchall()
    if any(kind not in ("table", "index") for kind, _, _ in rows):
        raise ValueError("Views, triggers and external schemas cannot be transported")
    schema = {k: v for kind, k, v in rows if kind == "table" and not k.startswith("sqlite_")}
    indexes = {k: v for kind, k, v in rows if kind == "index"}
    shapes = {}
    if "sr_relation_datasets" in schema:
        if schema["sr_relation_datasets"] != _registry()[0]["sr_relation_datasets"]:
            raise ValueError("Unexpected SR relation metadata schema")
        for snapshot, in db.execute("SELECT snapshot_id FROM sr_relation_datasets"):
            dataset = _read_dataset(db, snapshot, schemas=schema)
            for table in dataset.tables:
                name = f"srd_{snapshot}_{table.name}"
                shapes[name] = RelationTable(table.name, table.columns, table.primary_key, ())
    ddl, index, tables = _layout(set(schema), shapes)
    if ddl != schema or index != indexes:
        raise ValueError("Unexpected SR schema or index definition")
    if "srr_snapshots" in schema:
        _verify_receiver(db)
    if "sro_snapshots" in schema:
        _verify_ontologies(db, schema)
    if "sro_ingestions" in schema:
        _verify_ingestions(db)
    # Never bless already-corrupted projections with a fresh transport
    # identity. Verify archive semantics inside the same read transaction.
    from . import recovery_archive, recovery_study, requirement_archive, schedule_archive

    checks = (recovery_study,) if "study_metadata" in schema else (requirement_archive, recovery_archive, schedule_archive)
    for archive in checks:
        if archive._TABLES.keys() <= schema.keys():
            archive._read(db)
    return tables


def definitions(manifest):
    """Cross-check every member before reading any table from a bundle."""
    try:
        names, shapes = set(), {}
        for item in manifest.values():
            for name in item["members"]:
                if name in names:
                    raise ValueError("Duplicate SR table")
                names.add(name)
                if "shape" in item:
                    shape = item["shape"]
                    columns = tuple(Column(**c) for c in shape["columns"])
                    match = RELATION.fullmatch(name)
                    if not match:
                        raise ValueError("Unexpected dataset table")
                    shapes[name] = RelationTable(match[2], columns, tuple(shape["primary_key"]), ())
        ddl, indexes, expected = _layout(names, shapes)
        if "sr_relation_datasets" not in names and manifest.get("sro_snapshots", {}).get("rows"):
            raise ValueError("Populated ontology snapshots require dataset metadata")
        actual = {k: {f: v for f, v in t.items() if f not in ("rows", "rows_sha256")} for k, t in manifest.items()}
        if canonical_json(expected) != canonical_json(actual):
            raise ValueError("Database layout differs from the local schema")
        return ddl, indexes
    except (TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError("Invalid SR database manifest") from exc


def records(db, group):
    rows = []
    for name in group["members"]:
        match = RELATION.fullmatch(name)
        prefix = (match[1],) if match else ()
        rows.extend(prefix + row for row in db.execute(f'SELECT * FROM "{name}"'))
    return rows


def insert(db, group, rows):
    if "shape" in group:
        partitions = {RELATION.fullmatch(n)[1]: (n, []) for n in group["members"]}
        for row in rows:
            if row[0] not in partitions:
                raise ValueError("Unregistered SR snapshot")
            partitions[row[0]][1].append(row[1:])
        parts = partitions.values()
    else:
        parts = [(group["members"][0], rows)]
    for name, data in parts:
        if data:
            params = ",".join("?" for _ in data[0])
            db.executemany(f'INSERT INTO "{name}" VALUES ({params})', data)


def digest(rows, columns):
    """Order-independent, multiplicity-sensitive typed identity, including exact binary values."""
    codes = {"TEXT": str, "BLOB": bytes, "INTEGER": int}
    types = [(codes[c["type"]], c["nullable"]) for c in columns]
    hashes = []
    for row in rows:
        normalized = []
        if len(row) != len(types):
            raise ValueError("Unexpected column count")
        for value, (kind, nullable) in zip(row, types):
            if value is None and nullable:
                normalized.append(None)
            elif type(value) is not kind:
                raise ValueError("Invalid scalar value in SR table")
            elif kind is bytes:
                normalized.append({"binary": sha256(value)})
            else:
                normalized.append(value)
        hashes.append(hashlib.sha256(canonical_json(normalized)).digest())
    return {"rows": len(hashes), "rows_sha256": sha256(b"".join(sorted(hashes)))}
