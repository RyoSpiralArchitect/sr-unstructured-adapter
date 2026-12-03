from contextlib import closing
import json
import sqlite3

import pytest

from sr_adapter import local_ontology as ontology
from sr_adapter.cli import main
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.relation_dataset_store import export_relation_semantics
from test_local_ontology import narrative, saved as saved_fixture  # noqa: F401

saved = saved_fixture

def test_index_backfill_preserves_order_counts_and_scope(saved, tmp_path, monkeypatch, capsys):
    base, bundle, _, overlay = saved
    db = tmp_path / "onto.sqlite"
    old = ontology.import_ontology(bundle, db, name="policy")
    overlay["claims"][0]["context"] = 'Straße 確認%_ "欄"\t詳細'
    second = tmp_path / "second"
    export_relation_semantics(base, second, overlay=overlay)
    new = ontology.import_ontology(second, db, name="policy", expected_snapshot=old["snapshot_id"])
    ontology.import_ontology(second, db, name="alias")
    with closing(sqlite3.connect(db)) as connection, connection:
        assert {key for (key,) in connection.execute("SELECT snapshot_id FROM sro_search_index")} == {
            old["snapshot_id"], new["snapshot_id"],
        }
        connection.execute("DROP TABLE sro_search_index")

    probes = [
        {"query": "STRASSE 確認", "kind": "claim"},
        {"query": '認%_ "欄"\t詳'},
        {"query": "確認", "limit": 1, "offset": 1},
        {"query": "確認", "name": "policy", "snapshot_id": old["snapshot_id"]},
        {"query": '"status":', "kind": "claim"},
        {"query": "department", "kind": "term"},
        {"kind": "claim", "status": "denied", "modality": "required"},
        {"kind": "term", "status": "denied"},
        {"limit": 2, "offset": 13},
    ]
    expected = [ontology.search_ontology(db, **p) for p in probes]
    assert [r["total"] for r in expected[:8]] == [2, 2, 2, 0, 0, 2, 2, 0]
    assert expected[2]["hits"][0]["reference"]["name"] == "policy"
    assert main(["knowledge", "ontology", "index", "--database", str(db)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["indexed_snapshots"] == 2 and receipt["skipped_snapshots"] == 0

    def unexpected(*args):
        pytest.fail("indexed search reconstructed an ontology snapshot")

    original = db.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(ontology, "_read_semantics", unexpected)
        assert [ontology.search_ontology(db, **p) for p in probes] == [
            {**result, "readback_verified": False, "index_checked_documents": result["scanned_documents"]}
            for result in expected
        ]
    assert db.read_bytes() == original
    old_hit = ontology.search_ontology(db, name="policy", snapshot_id=old["snapshot_id"], kind="claim")["hits"][0]
    trace = ontology.inspect_ontology(db, **old_hit["reference"])
    assert trace["active_snapshot_id"] == new["snapshot_id"]
    assert all(c["context"] != overlay["claims"][0]["context"] for c in trace["value"]["claims"])

    ontology.import_ontology(bundle, db, name="legacy")
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("DELETE FROM sro_search_index WHERE snapshot_id=?", (old["snapshot_id"],))
    mixed = ontology.search_ontology(db, query="Handle", kind="claim")
    assert mixed["scanned_documents"] == 3 and mixed["index_checked_documents"] == 2
    assert mixed["total"] == 6 and mixed["readback_verified"] is False


@pytest.mark.parametrize("change", [
    "DELETE FROM sro_search_index",
    "UPDATE sro_search_index SET format='other'",
    "UPDATE sro_search_index SET payload=x'5B5D'",
    "ALTER TABLE sro_search_index ADD COLUMN unknown",
])
def test_unavailable_index_never_hides_hits(saved, tmp_path, change):
    db = tmp_path / "onto.sqlite"
    ontology.import_ontology(saved[1], db)
    expected = ontology.search_ontology(db, query="Handle")
    assert expected["total"] > 0 and expected.pop("index_checked_documents") == 1
    assert expected["readback_verified"] is False
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute(change)
    assert ontology.search_ontology(db, query="Handle") == {**expected, "readback_verified": True}


def test_index_receipt_does_not_verify_the_ontology_rows(saved, tmp_path):
    db = tmp_path / "onto.sqlite"
    ontology.import_ontology(saved[1], db)
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE sro_snapshots SET overlay='{}'")

    for query, total in (("Handle", 2), ("no matching text", 0)):
        result = ontology.search_ontology(db, query=query, kind="claim")
        assert result["status"] == "complete" and result["total"] == total
        assert result["readback_verified"] is False and result["index_checked_documents"] == 1
        if total:
            reference = result["hits"][0]["reference"]
            with pytest.raises(ValueError):
                ontology.inspect_ontology(db, **reference)

    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("DROP TABLE sro_search_index")
    with pytest.raises(ValueError):
        ontology.search_ontology(db, query="Handle", kind="claim")


def test_canonical_search_preserves_scope_order_and_continuation(saved, tmp_path, capsys):
    db = tmp_path / "onto.sqlite"
    ontology.import_ontology(saved[1], db)
    original = db.read_bytes()
    args = {"collection": "default", "query": "Handle", "kind": "claim"}
    automatic = ontology.search_ontology(db, **args)
    canonical = ontology.search_ontology(db, **args, verification="canonical")
    assert automatic.pop("index_checked_documents") == 1
    assert automatic["readback_verified"] is False
    assert canonical == {**automatic, "readback_verified": True}
    assert canonical["total"] == 2

    tools = OntologyTools(db, ("default",), max_results=1)
    first = tools.call("search_ontology", {**args, "verification": "canonical"})
    next_search = first["next_search"]
    assert next_search["arguments"]["verification"] == "canonical"
    second = tools.call(next_search["name"], next_search["arguments"])
    assert [page["hits"][0]["reference"] for page in (first, second)] == [
        hit["reference"] for hit in canonical["hits"]
    ]
    assert all(page["readback_verified"] and page["total"] == 2 for page in (first, second))
    for invalid in (True, "other", []):
        with pytest.raises(ValueError, match="search verification"):
            ontology.search_ontology(db, **args, verification=invalid)
        assert tools.call("search_ontology", {**args, "verification": invalid})["error"]["code"] == "invalid_arguments"

    assert main([
        "knowledge", "ontology", "search", "Handle", "--kind", "claim",
        "--database", str(db), "--verification", "canonical",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == canonical
    assert db.read_bytes() == original


@pytest.mark.parametrize("indexed", [False, True])
def test_canonical_search_rechecks_ontology_for_zero_hits(saved, tmp_path, indexed):
    db = tmp_path / "onto.sqlite"
    ontology.import_ontology(saved[1], db)
    if not indexed:
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute("DELETE FROM sro_search_index")

    # Keep a valid disposable index or warm cache while changing canonical rows.
    cache = ontology._PinnedSearchCache()
    tools = OntologyTools(db, ("default",), _pinned_cache=cache)
    args = {"collection": "default", "query": "no matching text", "kind": "claim"}
    before = tools.call("search_ontology", args)
    assert before["status"] == "complete" and before["total"] == 0
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE sro_snapshots SET overlay='{}'")
    assert tools.call("search_ontology", args) == before
    assert tools.call("search_ontology", {**args, "verification": "canonical"})["error"]["code"] == "ontology_unavailable"
    with pytest.raises(ValueError):
        ontology.search_ontology(db, **args, verification="canonical")


def test_oversized_search_index_keeps_snapshot_searchable(saved, tmp_path, monkeypatch):
    db = tmp_path / "onto.sqlite"
    monkeypatch.setattr(ontology, "_MAX_INDEX_BYTES", 64)
    ontology.import_ontology(saved[1], db)
    receipt = ontology.build_ontology_search_index(db)
    assert receipt["indexed_snapshots"] == 0 and receipt["skipped_snapshots"] == 1
    assert ontology.search_ontology(db, query="Handle", kind="claim")["total"] == 2


def test_repeated_source_text_is_capped_before_index_encoding(saved, tmp_path, monkeypatch):
    base, _, _, overlay = saved
    approved = next(expression for expression in overlay["expressions"] if expression["id"] == "approved")
    evidence_node = overlay["claims"][0]["evidence"][0]
    approved["arguments"] = [{
        "role": approved["arguments"][0]["role"],
        "value": {"kind": "source", "node_id": evidence_node},
    }] * 100
    bundle = tmp_path / "repeated-evidence"
    export_relation_semantics(base, bundle, overlay=overlay)
    monkeypatch.setattr(ontology, "_MAX_INDEX_BYTES", 1024)

    def unexpected(*args):
        pytest.fail("oversized search text reached index encoding")

    monkeypatch.setattr(ontology, "_append_search_row", unexpected)
    db = tmp_path / "onto.sqlite"
    assert ontology.import_ontology(bundle, db)["status"] == "committed"
    receipt = ontology.build_ontology_search_index(db)
    assert receipt["indexed_snapshots"] == 0 and receipt["skipped_snapshots"] == 1
    result = ontology.search_ontology(db, query="Handle", kind="claim")
    assert result["total"] == 2 and result["readback_verified"] is True


def test_index_build_rolls_back_if_ontology_read_fails(saved, tmp_path, monkeypatch):
    db = tmp_path / "onto.sqlite"
    ontology.import_ontology(saved[1], db)
    original = db.read_bytes()

    def fail(*args, **kwargs):
        raise ValueError("Cannot read snapshot")

    monkeypatch.setattr(ontology, "_read_semantics", fail)
    with pytest.raises(ValueError, match="Cannot read snapshot"):
        ontology.build_ontology_search_index(db)
    assert db.read_bytes() == original


def test_bulk_reads_reject_changed_dataset_table_definitions(saved, tmp_path):
    db = tmp_path / "onto.sqlite"
    imported = ontology.import_ontology(saved[1], db, name="first")
    ontology.import_ontology(saved[1], db, name="second")
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("DELETE FROM sro_search_index")
        table = f'srd_{imported["snapshot_id"]}_claims'
        connection.execute(f'ALTER TABLE "{table}" ADD COLUMN extra TEXT')

    with pytest.raises(ValueError, match="schema differs"):
        ontology.build_ontology_search_index(db)
    with pytest.raises(ValueError, match="schema differs"):
        ontology.search_ontology(db, query="Handle")
    with pytest.raises(ValueError, match="schema differs"):
        ontology.list_ontologies(db)
