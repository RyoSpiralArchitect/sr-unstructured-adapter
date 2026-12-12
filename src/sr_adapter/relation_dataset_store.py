"""Portable relation snapshots and a local SQL sink, independent of cloud targets.

Saved inputs allow replay without a model call. Parquet is only a serialization;
source verification and the versioned profile remain authoritative for the rows.
"""
from __future__ import annotations

from contextlib import closing
import io
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3

from .knowledge import sha256
from .knowledge_store import atomic_json
from .relation_dataset import RelationTable
from .relation_profiles import narrative_dataset, visual_dataset
from .tables import canonical_json

MAX_BYTES = 64 * 1024 * 1024
PROFILES = {"narrative": "narrative_relations/1", "visual": "visual_relations/1"}


def _key(package_id):
    key = package_id.rsplit(":", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Source package ID must end in a SHA-256 hash")
    return key


def _project(profile, bundles, review):
    if profile == PROFILES["narrative"]:
        from .narrative import verify_narrative_payloads
        if review is not None:
            raise ValueError("Visual review findings require the visual profile")
        return narrative_dataset([(verify_narrative_payloads(files), files) for files in bundles])
    if profile != PROFILES["visual"]:
        raise ValueError("Unsupported dataset profile/version")
    from .visual_relations import project_visual
    packages = []
    for bundle in bundles:
        files = dict(bundle)
        saved = json.loads(files.pop("manifest.json"))
        package = project_visual(files)
        if saved != {"version": package["config"]["version"], "status": "complete",
                     "package_id": package["package_id"], "files": _hashes(files)}:
            raise ValueError("Visual source receipt mismatch")
        packages.append(package)
    return visual_dataset(packages, review)


def _hashes(files):
    return {name: {"bytes": len(data), "sha256": sha256(data)} for name, data in files.items()}


def load_relation_dataset(bundles, *, profile, review=None):
    """Verify saved source bundles and return an immutable dataset plus source files."""
    if profile not in PROFILES or not 1 <= len(bundles) <= 20:
        raise ValueError("Select 1 to 20 bundles and an explicit narrative or visual profile")
    if profile == "narrative":
        from .narrative import verify_narrative as verify
    else:
        from .visual_relations import verify_visual as verify
    payloads, sources, total = [], {}, 0
    for bundle in bundles:
        package, files = verify(bundle)
        key = _key(package["package_id"])
        if key in sources:
            raise ValueError("Duplicate source package")
        total += sum(map(len, files.values()))
        if total > MAX_BYTES:
            raise ValueError("Source selection exceeds 64 MiB")
        sources[key] = files
        payloads.append(files)
    dataset = _project(PROFILES[profile], payloads, review)
    return dataset, sources


def _manifest(dataset, files):
    description = dataset.describe()
    return {"schema_version": 1, "kind": "relation_dataset", "status": "complete",
            "snapshot_id": sha256(canonical_json(description)), **description, "files": _hashes(files)}


def _dataset_files(dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = {"dataset.json": canonical_json(dataset.describe())}
    for table in dataset.tables:
        stream = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(table.rows(), schema=table.arrow_schema()), stream)
        files[f"tables/{table.name}.parquet"] = stream.getvalue()
    return files


def _save_snapshot(destination, files, manifest):
    if sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError("Relation dataset exceeds 64 MiB")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    atomic_json(root / "manifest.json", manifest)
    return manifest


def export_relation_dataset(bundles, destination, *, profile, review=None):
    """Save all scalar tables and replay inputs; no endpoint, identity or network."""
    dataset, sources = load_relation_dataset(bundles, profile=profile, review=review)
    files = _dataset_files(dataset)
    files.update({f"sources/{key}/{name}": data for key, entries in sources.items() for name, data in entries.items()})
    if review is not None:
        files["review.json"] = canonical_json(review)
    return _save_snapshot(destination, files, _manifest(dataset, files))


def _view_manifest(dataset, files, view, source):
    return {**_manifest(dataset, files), "kind": "relation_view", "view": view,
            "input_snapshot_id": source.snapshot_id, "input_profile": source.profile}


def _search_file(dataset):
    return b"".join(canonical_json(row) + b"\n" for row in dataset.rows()["cards"])


def export_relation_view(bundle, destination, *, view):
    """Derive search cards, an assertion graph or authored diagrams locally from a replay-verified base dataset."""
    from .relation_views import project_relation_view
    source, inputs = _load_dataset(bundle, allow_view=False)
    dataset = project_relation_view(source, view=view)
    files = _dataset_files(dataset)
    files.update({"input/" + name: data for name, data in inputs.items()})
    if view == "search":
        files["cards.jsonl"] = _search_file(dataset)
    return _save_snapshot(destination, files, _view_manifest(dataset, files, view, source))


def _semantics_manifest(dataset, files, source):
    return {**_manifest(dataset, files), "kind": "relation_semantics",
            "input_snapshot_id": source.snapshot_id, "input_profile": source.profile}


def export_relation_semantics(bundle, destination, *, overlay):
    """Save a declared semantic overlay with its replay-verified, unchanged source."""
    from .relation_semantics import normalize_overlay, project_relation_semantics
    source, inputs = _load_dataset(bundle, allow_view=False)
    normalized = normalize_overlay(overlay)
    dataset = project_relation_semantics(source, normalized)
    files = _dataset_files(dataset)
    files["semantics.json"] = canonical_json(normalized)
    files.update({"input/" + name: data for name, data in inputs.items()})
    return _save_snapshot(destination, files, _semantics_manifest(dataset, files, source))


def _read_files(root, manifest):
    files, total = {}, 0
    for name, expected in manifest["files"].items():
        relative = PurePosixPath(name)
        if (not name or name != str(relative) or relative.is_absolute() or "\\" in name
                or ".." in relative.parts or name == "manifest.json"):
            raise ValueError("Invalid dataset file path")
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError("Dataset file escapes its root")
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES - total + 1)
        total += len(data)
        if total > MAX_BYTES or expected != {"bytes": len(data), "sha256": sha256(data)}:
            raise ValueError("Dataset size/hash mismatch")
        files[name] = data
    return files


def _check_header(manifest, *, allow_view):
    from .relation_semantics import PROFILES as SEMANTIC_PROFILES
    from .relation_views import VIEW_PROFILES
    kind = manifest.get("kind")
    profile = manifest.get("profile")
    supported = (kind == "relation_dataset" and profile in PROFILES.values()) or (
        allow_view and kind == "relation_view" and manifest.get("view") in VIEW_PROFILES
        and profile == VIEW_PROFILES[manifest["view"]]) or (
        allow_view and kind == "relation_semantics" and profile in SEMANTIC_PROFILES.values())
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("status") != "complete" or not supported
            or type(manifest.get("contract_version")) is not int or manifest["contract_version"] != 1):
        raise ValueError("Incomplete or unsupported relation dataset/view")


def _verify_tables(dataset, files):
    import pyarrow as pa
    import pyarrow.parquet as pq
    names = {"dataset.json"}
    if files["dataset.json"] != canonical_json(dataset.describe()):
        raise ValueError("Dataset contract differs from replayed source/candidates")
    for table in dataset.tables:
        filename = f"tables/{table.name}.parquet"
        names.add(filename)
        saved = pq.read_table(pa.BufferReader(files[filename]))
        if saved.schema != table.arrow_schema() or saved.to_pylist() != table.rows():
            raise ValueError("Dataset table differs from replayed source/candidates")
    return names


def _verify_payloads(manifest, files, *, allow_view):
    _check_header(manifest, allow_view=allow_view)
    if manifest["kind"] == "relation_semantics":
        from .relation_semantics import normalize_overlay, project_relation_semantics
        inputs = {name.removeprefix("input/"): data for name, data in files.items() if name.startswith("input/")}
        inner = json.loads(inputs["manifest.json"])
        source = _verify_payloads(inner, {n: v for n, v in inputs.items() if n != "manifest.json"}, allow_view=False)
        overlay = normalize_overlay(json.loads(files["semantics.json"]))
        if files["semantics.json"] != canonical_json(overlay):
            raise ValueError("Semantic overlay differs from its canonical declaration")
        dataset = project_relation_semantics(source, overlay)
        expected = _verify_tables(dataset, files) | {"input/" + n for n in inputs} | {"semantics.json"}
        if set(files) != expected or manifest != _semantics_manifest(dataset, files, source):
            raise ValueError("Semantic tables differ from the declared overlay and source")
        return dataset
    if manifest["kind"] == "relation_view":
        from .relation_views import project_relation_view
        inputs = {name.removeprefix("input/"): data for name, data in files.items() if name.startswith("input/")}
        inner = json.loads(inputs["manifest.json"])
        source = _verify_payloads(inner, {n: v for n, v in inputs.items() if n != "manifest.json"}, allow_view=False)
        dataset = project_relation_view(source, view=manifest["view"])
        expected = _verify_tables(dataset, files) | {"input/" + n for n in inputs}
        if manifest["view"] == "search":
            expected.add("cards.jsonl")
            if files["cards.jsonl"] != _search_file(dataset):
                raise ValueError("Search cards differ from the source dataset")
        if set(files) != expected or manifest != _view_manifest(dataset, files, manifest["view"], source):
            raise ValueError("Relation view differs from the source dataset")
        return dataset
    packages = manifest["package_ids"]
    if not 1 <= len(packages) <= 20 or len(set(packages)) != len(packages):
        raise ValueError("Invalid dataset package selection")
    payloads, expected = [], {"dataset.json"}
    for package_id in packages:
        prefix = "sources/" + _key(package_id) + "/"
        payload = {name[len(prefix):]: data for name, data in files.items() if name.startswith(prefix)}
        if json.loads(payload["manifest.json"])["package_id"] != package_id:
            raise ValueError("Source package ID differs from its directory")
        payloads.append(payload)
        expected.update(prefix + name for name in payload)
    review = None
    if "review.json" in files:
        review = json.loads(files["review.json"])
        if review is None:
            raise ValueError("A saved review cannot be null")
        expected.add("review.json")
    dataset = _project(manifest["profile"], payloads, review)
    expected.update(_verify_tables(dataset, files))
    if set(files) != expected or manifest != _manifest(dataset, files):
        raise ValueError("Dataset contract differs from replayed source/candidates")
    return dataset


def _load_dataset(folder, *, allow_view):
    root = Path(folder).resolve()
    with (root / "manifest.json").open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Dataset manifest exceeds 1 MiB")
    manifest = json.loads(raw)
    _check_header(manifest, allow_view=allow_view)
    files = _read_files(root, manifest)
    return _verify_payloads(manifest, files, allow_view=allow_view), {**files, "manifest.json": raw}


def verify_relation_dataset(folder):
    """Replay a base dataset or a single derived view from the enclosed source bytes."""
    return _load_dataset(folder, allow_view=True)[0]


def _create_sql(name, table):
    fields = []
    for column in table.columns:
        sql = f'"{column.name}" ' + ("TEXT" if column.kind == "string" else "INTEGER")
        if not column.nullable:
            sql += " NOT NULL"
        if column.kind == "boolean":
            sql += f' CHECK ("{column.name}" IN (0, 1))'
        fields.append(sql)
    fields.append("PRIMARY KEY (" + ", ".join(f'"{c}"' for c in table.primary_key) + ")")
    return f'CREATE TABLE "{name}" (' + ", ".join(fields) + ")"


def _read_sql_table(connection, name, table):
    fields = ", ".join(f'"{c.name}"' for c in table.columns)
    rows = []
    for values in connection.execute(f'SELECT {fields} FROM "{name}"'):
        row = {}
        for column, value in zip(table.columns, values):
            if column.kind == "boolean" and value is not None:
                if type(value) is not int or value not in (0, 1):
                    raise ValueError("SQLite boolean differs from the scalar contract")
                value = bool(value)
            row[column.name] = value
        rows.append(row)
    return RelationTable.from_rows(table.name, table.columns, table.primary_key, rows)


def _sqlite_receipt(dataset, inserted=0):
    snapshot = dataset.snapshot_id
    return {"status": "committed", "snapshot_id": snapshot, "profile": dataset.profile,
            "inserted_rows": inserted, "tables": {
                t.name: {"name": f"srd_{snapshot}_{t.name}", **t.describe()} for t in dataset.tables}}


def _verify_sqlite_dataset(connection, dataset):
    """Readback only; the caller owns the transaction and replayed source dataset."""
    snapshot = dataset.snapshot_id
    old = connection.execute("SELECT profile, descriptor FROM sr_relation_datasets WHERE snapshot_id=?",
                             (snapshot,)).fetchone()
    if old != (dataset.profile, canonical_json(dataset.describe()).decode()):
        raise ValueError("Existing SQLite snapshot has different metadata")
    for table in dataset.tables:
        name = f"srd_{snapshot}_{table.name}"
        saved = connection.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        if saved != (_create_sql(name, table),) or _read_sql_table(connection, name, table) != table:
            raise ValueError("Existing SQLite table differs from the complete dataset")
    return _sqlite_receipt(dataset)


def _write_sqlite_dataset(connection, dataset):
    """Store/readback a snapshot inside a transaction owned by the caller."""
    snapshot = dataset.snapshot_id
    descriptor = canonical_json(dataset.describe()).decode()
    inserted = 0
    connection.execute("CREATE TABLE IF NOT EXISTS sr_relation_datasets (snapshot_id TEXT PRIMARY KEY NOT NULL, "
                       "profile TEXT NOT NULL, descriptor TEXT NOT NULL)")
    old = connection.execute("SELECT profile, descriptor FROM sr_relation_datasets WHERE snapshot_id=?",
                             (snapshot,)).fetchone()
    if old is None:
        for table in dataset.tables:
            name = f"srd_{snapshot}_{table.name}"
            connection.execute(_create_sql(name, table))  # Missing marker + existing table is a conflict.
            placeholders = ", ".join("?" for _ in table.columns)
            connection.executemany(f'INSERT INTO "{name}" VALUES ({placeholders})', table.values)
            inserted += len(table.values)
        connection.execute("INSERT INTO sr_relation_datasets VALUES (?, ?, ?)",
                           (snapshot, dataset.profile, descriptor))
    _verify_sqlite_dataset(connection, dataset)
    return _sqlite_receipt(dataset, inserted)


def write_dataset_sqlite(bundle, database):
    """Commit a complete snapshot transactionally; repeated writes require exact readback.

    Each snapshot gets separate tables, so equal labels or multiple source versions
    are never implicitly merged. Existing databases and other snapshots are kept.
    """
    dataset = verify_relation_dataset(bundle)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        receipt = _write_sqlite_dataset(connection, dataset)
    return receipt
