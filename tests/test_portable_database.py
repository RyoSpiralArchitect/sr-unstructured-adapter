"""SR ledgers retain their identities across typed stores and offline cloud protocols."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from sr_adapter.cli import main
from sr_adapter.database_cloud import fetch_database, stage_database, staging_plan
from sr_adapter.database_duckdb import materialize_duckdb, restore_duckdb, verify_duckdb
from sr_adapter.knowledge import sha256
from sr_adapter.knowledge_store import export_bundle, write_sqlite
from sr_adapter.local_ontology import read_ontology_source
from sr_adapter.ontology_graphs import list_ontology_graphs
from sr_adapter.portable_database import (
    database_tables, export_database, open_replica, restore_database, verify_database,
)
from sr_adapter.requirement_archive import read_requirement_archive, write_requirement_archive
from sr_adapter.tables import canonical_json
from test_fabric import FabricFixture, target as target
from test_fabric_narrative import narrative as narrative
from test_knowledge_store import FakeADLS
from test_ontology_graphs import approval as approval, ENTRY
from test_recovery_requirements import fixture

ADLS = {"service": "adls", "account": "example123", "filesystem": "data", "prefix": "sr-adapter/lab"}
DATABRICKS = {**ADLS, "service": "databricks", "namespace": "lab.demos"}


@pytest.fixture
def archive(tmp_path):
    db, root = tmp_path/"ledger.sqlite", tmp_path/"archive"
    pin = write_requirement_archive(db, {"same": fixture()})
    record = export_database(db, root)
    return root, record["archive_id"], pin


def test_cli_reuses_archive_both_directions_and_checks_two_pins(archive, capsys, tmp_path):
    root, replica, original = archive
    args = ["knowledge", "ontology", "inspect-requirements", "--run-id", "same",
            "--archive-id", original, "--term", "need", "--database", str(root), "--replica-id"]
    assert main(args + [replica]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 3
    assert main(args + [original]) == 1
    capsys.readouterr()
    db = tmp_path / "recovered"
    assert main(["knowledge", "database", "restore", str(root), "--archive-id", replica, "--out", str(db)]) == 0
    assert read_requirement_archive(db, expected_id=original)["runs"] == {"same": fixture()}
    assert main(["knowledge", "database", "verify", str(root), "--archive-id", replica]) == 0
    with pytest.raises(FileExistsError):
        restore_database(root, db, expected_id=replica)


def test_ledger_retains_real_graph_and_raw_bytes_without_original(approval, tmp_path):
    doc, db, receipt, scope = approval
    original = doc.read_bytes()
    root = tmp_path/"copy"
    result = export_database(db, root)
    assert result["members"] >= result["tables"] and result["includes_raw_ledger"]
    frames = dict(database_tables(root, expected_id=result["archive_id"]))
    assert "sr_snapshot_id" in frames["srd_diagram_edges"].column_names
    assert frames["srd_diagram_edges"].num_rows == 6
    assert frames["sro_files"].schema.field("data").type.id != frames["sro_files"].schema.field("path").type.id
    doc.unlink()
    db.unlink()
    with open_replica(root, expected_id=result["archive_id"]) as source:
        listing = list_ontology_graphs(source, **ENTRY)
        assert listing["graph_snapshot_id"] == receipt["graph_snapshot_id"]
        data = read_ontology_source(source, **scope, package_id=listing["graphs"][0]["package_id"])
        assert data["data"] == original
    assert not source.exists()


def test_legacy_knowledge_storage_roundtrip(package, tmp_path):
    db, bundle = tmp_path/"kb", tmp_path/"package"
    export_bundle(package, bundle, parquet=True)
    assert write_sqlite(bundle, db)["inserted"]
    saved = export_database(db, tmp_path/"saved")
    with open_replica(tmp_path/"saved", expected_id=saved["archive_id"]) as copy:
        assert write_sqlite(bundle, copy)["inserted"] == 0


def test_export_replays_projection_before_minting_an_identity(tmp_path):
    db, root = tmp_path / "ledger", tmp_path / "archive"
    write_requirement_archive(db, {"one": fixture()})
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("UPDATE req_claim SET start_cp = start_cp + 1")
        assert con.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    with pytest.raises(ValueError, match="projection mismatch"):
        export_database(db, root)
    assert not (root / "manifest.json").exists()


@pytest.mark.parametrize("change", ["drop", "append", "alter", "extra", "link", "schema", "renamed"])
def test_tampered_files_and_unsupported_schema_never_restored(archive, tmp_path, change):
    root, pin, _ = archive
    part = root/"Tables/req_claim/part-00000.parquet"
    if change == "drop":
        part.unlink()
    if change == "append":
        part.write_bytes(part.read_bytes() + b" ")
    if change == "link":
        alt = tmp_path/"source"
        part.rename(alt)
        part.symlink_to(alt)
    if change == "extra":
        (root/"orphan").write_text("untracked")
    if change == "alter":
        (root/"manifest.json").write_bytes(b"{}")
    if change in ("schema", "renamed"):
        data = json.loads((root/"manifest.json").read_bytes())
        info = data["tables"]["req_claim"]
        if change == "schema":
            info["columns"][0]["name"] = "foreign"
        else:
            info["members"][0] = "req_claim_bad"
        data["database_id"] = sha256(canonical_json([data["profile"], data["tables"]]))
        (root/"manifest.json").write_bytes(canonical_json(data))
        pin = sha256(canonical_json(data))
    with pytest.raises(ValueError):
        restore_database(root, tmp_path/"invalid.db", expected_id=pin)
    assert not (tmp_path/"invalid.db").exists()


def test_unrecognized_schema_never_exports_triggers_or_foreign_tables(tmp_path):
    for n, sql in enumerate(("CREATE TABLE local_secret(v)", "CREATE VIEW extra AS SELECT * FROM req_claim",
                             "CREATE TRIGGER x AFTER INSERT ON req_claim BEGIN SELECT 1; END")):
        db = tmp_path/f"db{n}"
        write_requirement_archive(db, {"x": fixture()})
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute(sql)
        with pytest.raises(ValueError):
            export_database(db, tmp_path/f"copy{n}")


def test_duckdb_reopens_without_staging_and_detects_tamper(archive, tmp_path):
    duck = pytest.importorskip("duckdb")
    root, pin, original = archive
    path = tmp_path/"native.duckdb"
    result = materialize_duckdb(root, path, expected_id=pin)
    root.rename(tmp_path/"unavailable")
    assert verify_duckdb(path, expected_id=pin) == result
    with open_replica(path, expected_id=pin) as db:
        assert read_requirement_archive(db, expected_id=original)["runs"]["same"] == fixture()
    with closing(duck.connect(str(path))) as con:
        assert con.execute("SELECT COUNT(*) FROM req_claim WHERE predicate='option'").fetchone()[0] == 2
        con.execute("UPDATE req_claim SET subject='broken'")
    with pytest.raises(ValueError, match="mismatch"):
        restore_duckdb(path, tmp_path/"tamper", expected_id=pin)
    assert not (tmp_path/"tamper").exists()


def test_delta_empty_table_profiles_and_external_plan(tmp_path, archive):
    delta = pytest.importorskip("deltalake")
    root, pin, original = archive
    folder = tmp_path/"delta"
    exported = export_database(tmp_path/"ledger.sqlite", folder, format="delta")
    delta_id = exported["archive_id"]
    assert verify_database(root, expected_id=pin)["database_id"] == exported["database_id"]
    assert not delta.DeltaTable(folder/"Tables/req_rejected").file_uris()
    assert len(delta.DeltaTable(folder/"Tables/req_claim").file_uris()) == 1
    with open_replica(folder, expected_id=delta_id) as copy:
        assert read_requirement_archive(copy, expected_id=original)["runs"]["same"] == fixture()
    plan = staging_plan(folder, DATABRICKS, expected_id=delta_id, notebook=tmp_path/"register.py")
    assert plan["catalog"] == "not_registered" and plan["namespace"] == "lab.demos"
    assert plan["spark_uri"] == f"abfss://data@example123.dfs.core.windows.net/sr-adapter/lab/{delta_id}"
    source = (tmp_path/"register.py").read_text()
    compile(source, "register.py", "exec")
    assert "external=True" in source and "LOCAL_ONLY" not in source
    log = folder/"Tables/req_claim/_delta_log/00000000000000000000.json"
    log.write_bytes(log.read_bytes().rstrip()+ b'\n{"remove":{}}\n')
    manifest = json.loads((folder/"manifest.json").read_bytes())
    manifest["files"][log.relative_to(folder).as_posix()] = sha256(log.read_bytes())
    data = canonical_json(manifest)
    (folder/"manifest.json").write_bytes(data)
    with pytest.raises(ValueError, match="Delta action"):
        verify_database(folder, expected_id=sha256(data))


class Files(FakeADLS):
    def get_file_client(self, path):
        file = super().get_file_client(path)
        file.get_file_properties = lambda: SimpleNamespace(size=len(self.objects[path]))
        return file


def test_adls_manifest_last_replay_fetch_and_conflict(archive, tmp_path):
    root, pin, _ = archive
    store = Files()
    params = dict(service_client=store, expected_id=pin)
    first = stage_database(root, ADLS, receipt=tmp_path/"first", **params)
    assert store.uploads[-1].endswith("/manifest.json") and first["catalog"] == "not_registered"
    repeat = stage_database(root, ADLS, receipt=tmp_path/"repeat", **params)
    assert all(f["status"] == "already_present_verified" for f in repeat["files"])
    out = tmp_path/"fetched"
    assert fetch_database(ADLS, out, **params) == verify_database(root, expected_id=pin)
    store.objects[store.uploads[0]] = b"unexpected"
    with pytest.raises(RuntimeError):
        stage_database(root, ADLS, receipt=tmp_path/"conflict", **params)
    assert store.objects[store.uploads[0]] == b"unexpected"
    with pytest.raises(ValueError):
        fetch_database(ADLS, tmp_path/"broken", **params)
    assert not (tmp_path/"broken/manifest.json").exists()


@pytest.mark.parametrize("prefix", ["sr-adapter/demo", "sr-lab", "sr-adapter", "sr-adapter-v2"])
def test_fabric_file_readback_never_creates_or_changes_managed_tables(archive, target, tmp_path, prefix):
    root, pin, _ = archive
    mock = FabricFixture(target)
    config = {"service": "fabric", "lakehouse": target.model_dump(), "prefix": prefix}
    folder = prefix if prefix.split("/")[0] == "sr-adapter" else f"sr-adapter/{prefix}"
    expected = f"Files/{folder}/{pin}"
    assert staging_plan(root, config, expected_id=pin)["staging_path"] == expected
    first = stage_database(root, config, expected_id=pin, receipt=tmp_path/"log", **mock.kwargs)
    assert first["status"] == "committed" and first["catalog"] == "not_registered" and not mock.loads
    assert first["staging_path"] == expected
    assert all(path.startswith(expected + "/") for path in mock.files)
    assert "fixture-secret" not in (tmp_path/"log").read_text()
    assert fetch_database(config, tmp_path/"test", expected_id=pin, **mock.kwargs)["archive_id"] == pin
    mock.fail_upload = True
    with pytest.raises(RuntimeError):
        stage_database(root, dict(config, prefix="sr-adapter/other"), expected_id=pin,
                       receipt=tmp_path/"failure", **mock.kwargs)
    assert not any(p.startswith("Files/sr-adapter/other") and p.endswith("manifest.json") for p in mock.files)
    assert "secret" not in (tmp_path/"failure").read_text()


def test_spark_location_preserves_selected_regional_endpoint(archive, target):
    root, pin, _ = archive
    endpoint = "https://westus-onelake.dfs.fabric.microsoft.com"
    config = {"service": "fabric", "prefix": "example",
              "lakehouse": {**target.model_dump(), "onelake_endpoint": endpoint}}
    info = staging_plan(root, config, expected_id=pin)
    assert info["spark_uri"] == (f"abfss://{target.workspace_id}@westus-onelake.dfs.fabric.microsoft.com/"
                                 f"{target.lakehouse_id}/Files/sr-adapter/example/{pin}")


def test_cloud_rejects_ambiguous_targets_and_non_delta_databricks(archive):
    root, pin, _ = archive
    for spec in [DATABRICKS, dict(ADLS, prefix="../path"), dict(ADLS, account="x@host/"), dict(ADLS, filesystem="x--y"),
                 dict(ADLS, service="other"), dict(DATABRICKS, namespace="a.b; drop thing")]:
        with pytest.raises(ValueError):
            staging_plan(root, spec, expected_id=pin)


def test_received_history_queries_reopen_source_through_replica(narrative, tmp_path, capsys):
    from test_relation_receiver import pair, revision
    from sr_adapter.relation_receiver import SQLiteRelationReceiver, search_received_relations, trace_received_relation

    db = tmp_path/"history"
    sink = SQLiteRelationReceiver(db)
    sink.receive(pair(narrative, tmp_path/"first"), collection="test")
    before = search_received_relations(db, collection="test")
    sink.receive(revision(narrative, tmp_path/"second"), collection="test", expected_snapshot=before["snapshot_id"])
    current = search_received_relations(db, collection="test")
    assert current["active_snapshot_id"] != before["snapshot_id"]
    old = trace_received_relation(db, collection="test", card_id=before["hits"][0]["card_id"],
                                  snapshot_id=before["snapshot_id"])
    replica = tmp_path/"replica"
    info = export_database(db, replica)
    assert info["includes_raw_ledger"] and info["members"] > info["tables"]
    args = ["--database", str(replica), "--collection", "test", "--replica-id", info["archive_id"]]
    assert main(["knowledge", "dataset-query", *args]) == 0
    assert json.loads(capsys.readouterr().out) == current
    assert main(["knowledge", "dataset-trace", old["card"]["card_id"], "--snapshot", before["snapshot_id"], *args]) == 0
    assert json.loads(capsys.readouterr().out) == old
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM srr_members WHERE snapshot_id=?", (before["snapshot_id"],))
    with pytest.raises(ValueError, match="Unbound receiver"):
        export_database(db, tmp_path/"orphan")


def test_archived_input_changes_in_ontology_reject_export(approval, tmp_path):
    _, db, _, _ = approval
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE sro_files SET data=X'00' WHERE path='manifest.json'")
    with pytest.raises(ValueError, match="Archived ontology"):
        export_database(db, tmp_path/"tampered")


@pytest.mark.parametrize("outcome", ["source_only", "prepared", "failed", "unknown"])
def test_initial_ingestion_before_first_snapshot_round_trips(tmp_path, outcome):
    from sr_adapter.ontology_ingest import ingest_ontology_source, ontology_ingestion_status

    path, db = tmp_path / "data.csv", tmp_path / "unbound.sqlite"
    path.write_bytes(b"A,B\n" if outcome == "source_only" else b"A,B\na,b\n")

    def fail(*args, **kwargs):
        if outcome == "unknown":
            raise ValueError("Stopped")
        if outcome == "failed":
            return {"status": "completed", "model": "gpt-6-luna", "output": []}
        pytest.fail("No model call expected")

    report = ingest_ontology_source(path, db, execute=outcome != "prepared", complete=fail, adapter_id="fixture")
    assert report["status"] == outcome
    run = report["run_id"]
    before = ontology_ingestion_status(db, run)
    root = tmp_path/"replica"
    transfer = export_database(db, root)
    with open_replica(root, expected_id=transfer["archive_id"]) as restored:
        assert ontology_ingestion_status(restored, run) == before
        with closing(sqlite3.connect(restored)) as conn:
            assert conn.execute("SELECT data FROM sro_ingestion_files WHERE path='source.bin'").fetchone() == (
                path.read_bytes(),)
            assert conn.execute("SELECT count(*) FROM sro_snapshots").fetchone() == (0,)


def test_populated_ontology_cannot_omit_relation_metadata(approval, tmp_path):
    _, db, *_ = approval
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TABLE sr_relation_datasets")
    with pytest.raises(ValueError):
        export_database(db, tmp_path/"broken")


@pytest.mark.parametrize("tamper", [
    "UPDATE sro_ingestion_files SET data=X'00'",
    "DELETE FROM sro_ingestion_files",
    "UPDATE sro_ingestion_files SET run_id='wrong'",
])
def test_template_source_is_verified_before_portable_export(tmp_path, tamper):
    from sr_adapter.ontology_ingest import ingest_ontology_source

    path, db = tmp_path / "template.csv", tmp_path / "template.sqlite"
    path.write_bytes(b"A,B\n")
    assert ingest_ontology_source(path, db)["status"] == "source_only"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(tamper)
    with pytest.raises(ValueError, match="ingestion"):
        export_database(db, tmp_path/"broken")
