from contextlib import closing
import sqlite3

import pytest

from sr_adapter.local_ontology import (
    _PinnedSearchCache,
    import_ontology,
    list_ontologies,
    search_ontology,
)
from sr_adapter.ontology_tools import OntologyTools
from test_local_ontology import saved as saved_fixture, narrative  # noqa: F401
from test_ontology_ingest import proposed
from sr_adapter.ontology_ingest import ingest_ontology_source

saved = saved_fixture


def test_catalog_and_search_continue_past_the_old_collection_limit(saved, tmp_path):
    db = tmp_path / "large.sqlite"
    for i in range(50):
        import_ontology(saved[1], db, name=f"routine-{i:03d}")
    late = tmp_path / "z-last.md"
    late.write_text("Straße 固有の根拠", encoding="utf-8")
    result = ingest_ontology_source(
        late,
        db,
        model="fixture",
        complete=proposed,
        adapter_id="scale-regression",
        execute=True,
    )
    assert result["status"] == "complete", result
    original = db.read_bytes()

    # The public catalog still defaults to 50 entries. Its continuation includes
    # the exact active snapshot of the document that used to reject the catalog.
    first = list_ontologies(db)
    assert len(first["entries"]) == 50 and first["total"] == 51 and first["has_more"]
    final = list_ontologies(db, offset=50)
    assert [(e["name"], e["snapshot_id"]) for e in final["entries"]] == [
        (late.name, result["snapshot_id"])
    ]
    assert not final["has_more"]
    assert list_ontologies(db, offset=51)["entries"] == []

    tools = OntologyTools(
        db, ("default",), max_results=10, _pinned_cache=_PinnedSearchCache()
    )
    page = tools.call(
        "list_ontologies", {"collection": "default", "limit": 6, "offset": 48}
    )
    assert [e["name"] for e in page["entries"]] == [
        "routine-048",
        "routine-049",
        late.name,
    ]
    start = tools.call("list_ontologies", {"collection": "default"})
    follow = start["next_list"]
    assert (
        tools.call(follow["name"], follow["arguments"])["entries"][0]["name"]
        == "routine-010"
    )

    expected = search_ontology(db, query="STRASSE", kind="claim")
    actual = tools.call(
        "search_ontology",
        {"collection": "default", "query": "STRASSE", "kind": "claim"},
    )
    assert actual["total"] == expected["total"] == 1
    assert actual["scanned_documents"] == 51
    assert "selected" not in actual and len(expected["selected"]) == 51
    ref = actual["hits"][0]["reference"]
    assert ref == expected["hits"][0]["reference"] and ref["name"] == late.name
    binding = actual["hits"][0]["inspect"]
    assert tools.call(binding["name"], binding["arguments"])["reference"] == ref

    # The standalone tool has the same bounded scope metadata as the question tool.
    standalone = OntologyTools(db, ("default",), max_response_bytes=4096)
    no_match = standalone.call(
        "search_ontology", {"collection": "default", "query": "no-match", "limit": 1}
    )
    assert no_match["status"] == "complete" and no_match["total"] == 0
    assert no_match["scanned_documents"] == 51 and "selected" not in no_match
    named = standalone.call(
        "search_ontology", {"collection": "default", "name": late.name, "query": "STRASSE"}
    )
    assert named["hits"][0]["reference"] == ref
    assert [scope["name"] for scope in named["selected"]] == [late.name]

    # Offset pagination preserves the old sort order, even when the cached
    # snapshot is shared under many different document names.
    opts = {
        "collection": "default",
        "query": "",
        "kind": "claim",
        "limit": 3,
        "offset": 95,
    }
    first = tools.call("search_ontology", opts)
    continuation = first["next_search"]
    second = tools.call(continuation["name"], continuation["arguments"])
    expected = search_ontology(db, query="", kind="claim", limit=6, offset=95)
    assert first["total"] == second["total"] == expected["total"] == 101
    assert [h["reference"] for h in first["hits"] + second["hits"]] == [
        h["reference"] for h in expected["hits"]
    ]
    assert db.read_bytes() == original


def test_missing_membership_fails_only_for_the_selected_page(saved, tmp_path):
    db = tmp_path / "missing-member.sqlite"
    for entry in ("a", "b"):
        receipt = import_ontology(saved[1], db, name=entry)
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("DELETE FROM sro_members WHERE name='b'")

    page = list_ontologies(db, limit=1)
    assert [entry["name"] for entry in page["entries"]] == ["a"]
    assert list_ontologies(db, limit=1, offset=2)["entries"] == []
    with pytest.raises(ValueError, match="does not belong"):
        list_ontologies(db, limit=1, offset=1)
    with pytest.raises(ValueError, match="does not belong"):
        search_ontology(db, query="no hits here")
    with pytest.raises(ValueError, match="does not belong"):
        search_ontology(db, name="b", snapshot_id=receipt["snapshot_id"])
