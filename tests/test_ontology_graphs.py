"""SQLite-only diagram reuse, scoped claims and separation from proposed paths."""
from pathlib import Path
import shutil
import sqlite3

import pytest

from sr_adapter.diagram_view import project_diagrams
from sr_adapter.local_ontology import (
    _read_semantics, import_ontology, inspect_ontology, list_ontologies, read_ontology_source, search_ontology,
)
from sr_adapter.markdown_forms import mermaid_diagrams
from sr_adapter.ontology_graphs import (
    find_ontology_route, ingest_ontology_graphs, inspect_ontology_graph, list_ontology_graphs, ontology_graph_neighbors,
)
from sr_adapter.ontology_ingest import _source_dataset, ingest_ontology_source, ontology_ingestion_status
from sr_adapter.relation_dataset_store import _write_sqlite_dataset, export_relation_semantics
from sr_adapter.relation_receiver import ReceiverConflict
from test_path_proposals import MARKDOWN, path_payload
from test_visual_relations import response


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "approval-flow.md"
ENTRY = {"collection": "workflow", "name": "desk"}


@pytest.fixture
def approval(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Local graphs called a provider"))
    document, db = tmp_path / "approval.md", tmp_path / "graphs.sqlite"
    document.write_bytes(EXAMPLE.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
    receipt = ingest_ontology_graphs(document, db, **ENTRY)
    return document, db, receipt, {**ENTRY, "snapshot_id": receipt["snapshot_id"]}


def test_copied_database_retains_diagrams_and_original_line_anchors(approval, tmp_path):
    document, db, receipt, scope = approval
    assert receipt["submitted_requests"] == 0 and receipt["graph_inserted_rows"] > 0
    assert ingest_ontology_graphs(document, db, **ENTRY)["inserted_rows"] == 0
    original = document.read_bytes()
    document.unlink()
    copy = shutil.copy2(db, tmp_path / "copy.sqlite")
    db.unlink()
    listing = list_ontology_graphs(copy, **ENTRY)
    assert listing["graph_snapshot_id"] == receipt["graph_snapshot_id"]
    assert listing["storage"] == "sqlite" and listing["readback_verified"]
    first, second = listing["graphs"]
    assert [(g["node_count"], g["edge_count"]) for g in (first, second)] == [(5, 5), (2, 1)]
    assert read_ontology_source(copy, **scope, package_id=first["package_id"])["data"] == original

    ref = {**scope, "graph_id": first["graph_id"]}
    drawn = inspect_ontology_graph(copy, **ref)
    lines = original.decode().splitlines()
    for item in [drawn["header"], *(r["anchor"] for r in drawn["nodes"] + drawn["edges"])]:
        assert item["text"] == lines[item["line"] - 1]
    route = find_ontology_route(copy, **ref, source_id="A", target_id="C")
    assert route["route_kind"] == "composed" and not route["inference_performed"]
    assert [(e["label"], e["anchor"]["line"]) for e in route["edges"]] == [(None, 5), ("承認時のみ", 6)]
    assert find_ontology_route(copy, **ref, source_id="A", target_id="C", max_hops=1)["edges"] == []
    direct = find_ontology_route(copy, **scope, graph_id=second["graph_id"], source_id="A", target_id="C")
    assert direct["route_kind"] == "direct" and direct["edges"][0]["anchor"]["line"] == 16
    assert ontology_graph_neighbors(copy, **ref, node_id="E", direction="both")["edges"] == []
    neighbors = ontology_graph_neighbors(copy, **ref, node_id="B")
    assert [e["label"] for e in neighbors["edges"]] == ["承認時のみ", "要修正", "再審査"]
    cycle = find_ontology_route(copy, **ref, source_id="A", target_id="A")
    assert [n["id"] for n in cycle["nodes"]] == ["A", "B", "D", "A"]
    assert cycle["edges"][1]["anchor"] == cycle["edges"][2]["anchor"]
    assert cycle["edges"][1]["id"] != cycle["edges"][2]["id"]


def test_arrow_claims_are_searchable_without_merging_equal_labels(approval):
    _, db, receipt, scope = approval
    entry, = list_ontologies(db, collection=ENTRY["collection"])["entries"]
    assert entry["claim_count"] == 7 + 6 and entry["path_count"] == 0
    for label in ("撮影申請", "審査"):
        hits = search_ontology(db, **scope, kind="term", query=label)["hits"]
        assert len({h["iri"] for h in hits if h["label"] == label}) == 2
    graph = inspect_ontology_graph(db, **scope, graph_id=receipt["graphs"][0]["graph_id"])
    arrow = graph["edges"][1]
    for mode in ("auto", "canonical"):
        hits = search_ontology(db, **scope, kind="claim", query="承認時のみ", verification=mode)["hits"]
        match, = [h for h in hits if h["id"] == arrow["claim_id"]]
        value = inspect_ontology(db, **match["reference"])["value"]
        assert value["claims"][0]["modality"] == "descriptive" and not value["paths"]
        expr, = value["expressions"]
        args = {arg["role"].split(":")[-1]: arg["value"] for arg in expr["arguments"]}
        assert args["edgeLabel"]["lexical"] == arrow["label"]
        assert args["from"]["iri"] != args["to"]["iri"]
        for role, endpoint in (("from", "source_id"), ("to", "target_id")):
            node = next(n for n in graph["nodes"] if n["id"] == arrow[endpoint])
            assert args[role]["iri"] == node["claim_id"]
        assert args["statement"]["node_id"] == arrow["anchor"]["node_id"]
        records = {r["node_id"]: r["record"]["text"] for r in value["source_records"]}
        for anchor in (graph["header"], graph["nodes"][1]["anchor"], arrow["anchor"]):
            assert records[anchor["node_id"]] == anchor["text"]


def test_rewired_document_does_not_change_pinned_routes_or_allow_mixed_ids(approval):
    document, db, old, scope = approval
    document.write_text("```mermaid\ngraph LR\nA --> B\nC --> B\n```", encoding="utf-8")
    with pytest.raises(ReceiverConflict):
        ingest_ontology_graphs(document, db, **ENTRY)
    current = ingest_ontology_graphs(document, db, **ENTRY, expected_snapshot=old["snapshot_id"])
    assert current["graph_snapshot_id"] != old["graph_snapshot_id"]
    listing = list_ontology_graphs(db, **ENTRY)
    assert listing["active_snapshot_id"] == current["snapshot_id"]
    historical = {**scope, "graph_id": old["graphs"][0]["graph_id"]}
    new = {**listing["reference"], "graph_id": current["graphs"][0]["graph_id"]}
    previous = find_ontology_route(db, **historical, source_id="A", target_id="C")
    assert previous["hop_count"] == 2 and previous["active_snapshot_id"] == current["snapshot_id"]
    assert find_ontology_route(db, **new, source_id="A", target_id="C")["edges"] == []
    for wrong in ({"collection": "elsewhere"}, {"name": "other"}, {"snapshot_id": None},
                  {"snapshot_id": current["snapshot_id"]}, {"graph_id": new["graph_id"]}):
        with pytest.raises(ValueError):
            inspect_ontology_graph(db, **{**historical, **wrong})


def test_reviews_follow_queries_and_multiline_literals_never_create_edges(tmp_path):
    source, db = tmp_path / "partial.txt", tmp_path / "partial.sqlite"
    source.write_text("""```mermaid
flowchart TD
A[First]
A[Other]
B
A -.-> B
```
```mermaid
graph LR
A --> B
X["start
B --> C
end"]
```""", encoding="utf-8")
    ingest_ontology_graphs(source, db)
    listing = list_ontology_graphs(db, name=source.name)
    first, second = listing["graphs"]
    route = find_ontology_route(db, **listing["reference"], graph_id=first["graph_id"], source_id="A", target_id="B")
    assert not route["edges"] and route["review_required"]
    assert {i["code"] for i in route["issues"]} == {"unsupported_statement", "ambiguous_label"}
    assert any(i["anchor"]["text"] == "A -.-> B" for i in route["issues"])
    held = inspect_ontology_graph(db, **listing["reference"], graph_id=second["graph_id"])
    assert held["review_required"] and not held["edges"] and not held["nodes"]
    assert held["issues"][0]["anchor"]["line"] == 11


def test_proposal_without_diagram_claims_still_archives_the_written_graph(tmp_path):
    document, db = tmp_path / "route.md", tmp_path / "proposal.sqlite"
    document.write_bytes(MARKDOWN)

    def table_only(wire):
        payload = path_payload(wire)
        overlay = payload["overlay"]
        overlay["paths"] = []
        overlay["expressions"] = overlay["expressions"][:1]
        overlay["claims"] = overlay["claims"][:1]
        overlay["terms"] = [term for term in overlay["terms"] if term["label"] not in ("C", "reports")]
        for row in payload["coverage"]:
            if "diagram-claim" in row["claim_ids"]:
                row["claim_ids"].remove("diagram-claim")
                if not row["claim_ids"]:
                    row["disposition"] = "context_only"
        return response(payload)

    saved = ingest_ontology_source(document, db, proposal_version=7, execute=True, complete=table_only, adapter_id="fixture")
    assert saved["status"] == "complete" and saved["claim_count"] == 1 and not saved["path_count"]
    assert ontology_ingestion_status(db, saved["run_id"])["graph_snapshot_id"] == saved["graph_snapshot_id"]
    assert not search_ontology(db, kind="claim", query="reports")["hits"]
    listing = list_ontology_graphs(db, name=document.name)
    diagram, = listing["graphs"]
    ref = {**listing["reference"], "graph_id": diagram["graph_id"]}
    route = find_ontology_route(db, **ref, source_id="B", target_id="C")
    assert route["storage"] == "sqlite" and route["edges"][0]["label"] == "reports"
    assert not any(item.get("claim_id") for item in route["nodes"] + route["edges"])
    from sr_adapter.ontology_routes import bind_ontology_graph
    from sr_adapter.ontology_tools import OntologyTools

    policy = bind_ontology_graph(db, **ref, bindings=[{"edge_id": route["edges"][0]["id"], "unconditional": True}])
    scenarios = {"legacy": {"collection": "default", "policy_id": policy["policy_id"],
                            "source_id": "B", "target_id": "C", "facts": {}}}
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios=scenarios)
    result = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": "legacy"})
    assert result["route_state"] == "reachable" and result["review_required"]
    assert result["graph"] == ref and result["inspect"] == []
    assert result["edges"][0]["arrow_evidence"] == "no_citable_claim"
    with pytest.raises(ValueError):  # A appears only in the Markdown table.
        find_ontology_route(db, **ref, source_id="A", target_id="C")
    local = ingest_ontology_graphs(document, db, name="local")
    assert local["snapshot_id"] != saved["snapshot_id"]
    assert local["graph_snapshot_id"] == saved["graph_snapshot_id"] and not local["graph_inserted_rows"]

    # Simulate an older archive with evidence but no diagram catalog. Replaying
    # a proposal remains read-only. Local-mode imports always require a projection.
    with sqlite3.connect(db) as connection:
        connection.execute("DROP TABLE sro_graphs")
    before = db.read_bytes()
    replay = find_ontology_route(db, **ref, source_id="B", target_id="C")
    assert replay["storage"] == "source_replay" and replay["edges"] == route["edges"]
    with pytest.raises(ValueError):
        list_ontology_graphs(db, name="local")
    assert db.read_bytes() == before


@pytest.mark.parametrize("name, body", [
    ("plain.txt", "A --> B"),
    ("open.md", "```mermaid\nflowchart LR\nA --> B"),
    ("wrong.csv", "```mermaid\ngraph TD\nA --> B\n```"),
])
def test_source_without_a_supported_diagram_cannot_create_an_entry(tmp_path, name, body):
    document, db = tmp_path / name, tmp_path / "refused.sqlite"
    document.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        ingest_ontology_graphs(document, db)
    assert not db.exists()


def test_failed_projection_rolls_back_the_whole_activation(approval):
    document, db, old, scope = approval
    with sqlite3.connect(db) as connection:
        connection.execute("""CREATE TRIGGER block_graph BEFORE INSERT ON sro_graphs
            BEGIN SELECT RAISE(ABORT, 'fixture failure'); END""")
        tables = list(connection.execute("SELECT name FROM sqlite_master ORDER BY name"))
    document.write_text("```mermaid\ngraph TD\nA --> C\n```", encoding="utf-8")
    with pytest.raises(sqlite3.IntegrityError, match="fixture failure"):
        ingest_ontology_graphs(document, db, **ENTRY, expected_snapshot=old["snapshot_id"])
    assert list_ontology_graphs(db, **ENTRY)["active_snapshot_id"] == scope["snapshot_id"]
    with sqlite3.connect(db) as connection:
        assert list(connection.execute("SELECT name FROM sqlite_master ORDER BY name")) == tables
        assert list(connection.execute("SELECT snapshot_id FROM sro_snapshots")) == [(old["snapshot_id"],)]
        assert list(connection.execute("SELECT archive_id FROM sro_archives")) == [(old["archive_id"],)]


@pytest.mark.parametrize("alteration", ["edge", "evidence", "redirect"])
def test_damaged_or_rehashed_graph_cannot_rewire_route(approval, alteration):
    _, db, receipt, scope = approval
    with sqlite3.connect(db) as connection:
        if alteration == "edge":
            table = f'srd_{receipt["graph_snapshot_id"]}_diagram_edges'
            connection.execute(f'UPDATE "{table}" SET target_id=? WHERE line=5', ("C",))
        elif alteration == "evidence":
            table = f'srd_{receipt["source_snapshot_id"]}_evidence'
            connection.execute(f'UPDATE "{table}" SET text=? WHERE line_start=5', ("A --> C",))
        else:
            # Use a fully valid dataset with the same packages and line keys.
            # Only checking its internal checksum would accept the changed target.
            semantics, _ = _read_semantics(connection, receipt["snapshot_id"])
            graphs = list(mermaid_diagrams(semantics.source))
            graphs[0]["edges"][0]["target_id"] = "C"
            altered = project_diagrams(semantics.source, graphs)
            assert altered.snapshot_id != receipt["graph_snapshot_id"]
            _write_sqlite_dataset(connection, altered)
            connection.execute("UPDATE sro_graphs SET graph_snapshot_id=?", (altered.snapshot_id,))
    with pytest.raises(ValueError):
        find_ontology_route(db, **scope, graph_id=receipt["graphs"][0]["graph_id"], source_id="A", target_id="C")


def test_reserved_local_author_cannot_override_an_arrow_label(approval, tmp_path):
    document, db, receipt, _ = approval
    _source_dataset(document.read_bytes(), document.name, tmp_path)
    with sqlite3.connect(db) as connection:
        compiled, _ = _read_semantics(connection, receipt["snapshot_id"])
    overlay = compiled.data
    label, = [arg["value"] for expr in overlay["expressions"] for arg in expr["arguments"]
              if arg["value"].get("lexical") == "承認時のみ"]
    label["lexical"] = "無条件"
    # A syntactically valid interpretation can still contradict the written arrow.
    bundle = tmp_path / "spoof"
    export_relation_semantics(tmp_path / "dataset", bundle, overlay=overlay)
    with pytest.raises(ValueError):
        import_ontology(bundle, db, collection=ENTRY["collection"], name="spoof")
    assert list_ontologies(db, collection=ENTRY["collection"])["total"] == 1


def test_repeated_proposal_rechecks_graph_before_reusing_receipt(tmp_path):
    document, db = tmp_path / "route.md", tmp_path / "repeat.sqlite"
    document.write_bytes(MARKDOWN)
    options = {"proposal_version": 7, "adapter_id": "fixture", "execute": True}
    saved = ingest_ontology_source(document, db, complete=lambda wire: response(path_payload(wire)), **options)
    assert saved["status"] == "complete"

    def no_retry(_wire):
        pytest.fail("Repeated ingestion must not call the model")

    reused = ingest_ontology_source(document, db, complete=no_retry, **options)
    assert reused["run_id"] == saved["run_id"] and reused["submitted_requests_this_call"] == 0
    with sqlite3.connect(db) as connection:
        table = f'srd_{saved["graph_snapshot_id"]}_diagram_edges'
        connection.execute(f'UPDATE "{table}" SET target_id=?', ("B",))
    with pytest.raises(ValueError):
        ingest_ontology_source(document, db, complete=no_retry, **options)



def test_sqlite_cannot_promote_multiline_label_contents_to_an_arrow(tmp_path):
    source, db = tmp_path / "label.md", tmp_path / "label.sqlite"
    source.write_text("""```mermaid
graph LR
A -->|"test|foo
X --> Y
bar -->|test"| B
```
```mermaid
graph LR
A --> B
click A "https://example.invalid/a--b"
```""", encoding="utf-8")
    ingest_ontology_graphs(source, db)
    listing = list_ontology_graphs(db, name=source.name)
    held, independent = listing["graphs"]
    graph = inspect_ontology_graph(db, **listing["reference"], graph_id=held["graph_id"])
    assert not graph["nodes"] and not graph["edges"]
    assert graph["issues"][0]["code"] == "unsupported_multiline"
    route = find_ontology_route(db, **listing["reference"], graph_id=independent["graph_id"], source_id="A", target_id="B")
    assert route["storage"] == "sqlite" and len(route["edges"]) == 1 and route["review_required"]
