"""Public multi-reference reads keep each reference's document, version and evidence."""

from contextlib import closing
import sqlite3

import pytest

from sr_adapter import local_ontology as ontology
from sr_adapter.relation_dataset_store import export_relation_semantics
from sr_adapter.tables import canonical_json
from test_local_ontology import narrative as narrative, saved as saved_fixture

saved = saved_fixture


def test_interleaved_references_read_each_snapshot_once_and_keep_independent_results(saved, tmp_path, monkeypatch):
    db = tmp_path / "ontology.sqlite"
    base, bundle, _, overlay = saved
    original = ontology.import_ontology(bundle, db, name="policy")
    ontology.import_ontology(bundle, db, name="alias", collection="archive")
    claim = ontology.search_ontology(db, name="policy", kind="claim")["hits"][0]["reference"]
    term = ontology.search_ontology(db, name="policy", kind="term")["hits"][0]["reference"]
    overlay["author"] = "revised"
    newer = tmp_path / "new"
    export_relation_semantics(base, newer, overlay=overlay)
    revised = ontology.import_ontology(newer, db, name="policy", expected_snapshot=original["snapshot_id"])

    references = [
        claim, {**claim, "snapshot_id": revised["snapshot_id"]},
        {**term, "collection": "archive", "name": "alias", "vocabulary_offset": 1},
        claim,
    ]
    expected = [ontology.inspect_ontology(db, **ref) for ref in references]
    actual_read = ontology._read_semantics
    scopes = []

    def counted(connection, snapshot):
        assert connection.in_transaction
        scopes.append((connection, snapshot))
        return actual_read(connection, snapshot)

    monkeypatch.setattr(ontology, "_read_semantics", counted)
    results = ontology.inspect_ontology_batch(db, references=iter(references))
    assert results == expected
    assert [snapshot for _, snapshot in scopes] == [original["snapshot_id"], revised["snapshot_id"]]
    assert scopes[0][0] is scopes[1][0]
    assert results[0]["active_snapshot_id"] == revised["snapshot_id"]
    assert results[2]["active_snapshot_id"] == original["snapshot_id"]
    value = results[0]["value"]
    value["terms"][0].clear()
    value["source_records"][0]["record"].clear()
    value["source_context"]["documents"][0].clear()
    assert results[-1] == expected[-1]
    with pytest.raises(sqlite3.ProgrammingError):
        scopes[0][0].execute("SELECT 1")


@pytest.mark.parametrize("bad", [
    {"collection": "missing"}, {"name": None}, {"name": "absent"},
    {"id": "missing"}, {"kind": []}, {"vocabulary_offset": True},
    {"snapshot_id": ""}, {"_connect": None}, {"_load_semantics": None},
])
def test_one_bad_reference_fails_the_entire_batch_and_releases_reader(saved, tmp_path, bad):
    db = tmp_path / "ontology.sqlite"
    ontology.import_ontology(saved[1], db)
    ref = ontology.search_ontology(db, kind="claim")["hits"][0]["reference"]
    with pytest.raises(ValueError):
        ontology.inspect_ontology_batch(db, references=[ref, {**ref, **bad}])
    with closing(sqlite3.connect(db, timeout=0)) as connection:
        connection.execute("BEGIN EXCLUSIVE")


def test_bounds_iterators_and_exact_serialized_size(saved, tmp_path, monkeypatch):
    db = tmp_path / "ontology.sqlite"
    ontology.import_ontology(saved[1], db)
    ref = ontology.search_ontology(db, kind="claim")["hits"][0]["reference"]
    with pytest.raises(ValueError, match="1..12"):
        ontology.inspect_ontology_batch(db, references=[])

    def too_many():
        for _ in range(ontology.MAX_BATCH_INSPECTIONS + 1):
            yield ref
        pytest.fail("The batch consumed more than one surplus reference")

    with pytest.raises(ValueError, match="1..12"):
        ontology.inspect_ontology_batch(db, references=too_many())
    single = ontology.inspect_ontology(db, **ref)
    expected = [single] * ontology.MAX_BATCH_INSPECTIONS
    refs = [ref] * len(expected)
    exact = len(canonical_json(expected))
    monkeypatch.setattr(ontology, "MAX_RAW_BYTES", exact)
    assert ontology.inspect_ontology_batch(db, references=refs) == expected
    monkeypatch.setattr(ontology, "MAX_RAW_BYTES", exact - 1)
    with pytest.raises(ValueError, match="byte budget"):
        ontology.inspect_ontology_batch(db, references=refs)


def test_batch_pins_active_versions_during_another_wal_commit(saved, tmp_path, monkeypatch):
    if sqlite3.sqlite_version_info < (3, 51, 3) and sqlite3.sqlite_version_info not in {(3, 44, 6), (3, 50, 7)}:
        pytest.skip("Concurrent WAL test requires SQLite with the WAL-reset fix")
    db = tmp_path / "ontology.sqlite"
    base, bundle, _, overlay = saved
    first = ontology.import_ontology(bundle, db)
    original = ontology.search_ontology(db, kind="claim")["hits"][0]["reference"]
    overlay["author"] = "second version"
    new_bundle = tmp_path / "revised"
    export_relation_semantics(base, new_bundle, overlay=overlay)
    updated = ontology.import_ontology(new_bundle, db, expected_snapshot=first["snapshot_id"])
    with closing(sqlite3.connect(db)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        read = ontology._read_semantics

        def reactivate_original(reader, snapshot):
            compiled = read(reader, snapshot)
            with writer:
                writer.execute("UPDATE sro_entries SET active_snapshot_id=?", (first["snapshot_id"],))
            return compiled

        monkeypatch.setattr(ontology, "_read_semantics", reactivate_original)
        refs = [original, {**original, "snapshot_id": updated["snapshot_id"]}]
        result = ontology.inspect_ontology_batch(db, references=refs)
        assert [item["active_snapshot_id"] for item in result] == [updated["snapshot_id"]] * 2
        assert writer.execute("SELECT active_snapshot_id FROM sro_entries").fetchone() == (first["snapshot_id"],)
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
