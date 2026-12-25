"""Local, source-authored diagrams. A directed walk describes only the drawing."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from .diagram_traversal import diagram_neighbors, diagram_route
from .diagram_view import project_diagrams
from .local_ontology import (_name, _read_dataset, _read_semantics, _reader, _receipt, _selected, _snapshot,
                             import_ontology)
from .markdown_forms import mermaid_diagrams
from .relation_dataset_store import _write_sqlite_dataset, export_relation_semantics
from .relation_semantics import XSD, normalize_overlay
from .relation_views import VIEW_PROFILES, _Source
from .tables import identifier

_GRAPH_INDEX = (
    "CREATE TABLE sro_graphs (source_snapshot_id TEXT PRIMARY KEY NOT NULL, "
    "graph_snapshot_id TEXT NOT NULL)"
)
_AUTHOR = "local-mermaid/1"
_NS = "urn:sr:diagram:"
_GUIDANCE = (
    "Arrows describe the source drawing only. A composed walk is a traversal of separate arrows. "
    "Labels are literal text. No eligibility, authorization, condition or real-world outcome was evaluated. "
    "Review issues before relying on a missing route."
)


def _summary(graph):
    return {"graph_id": graph["graph_id"], "package_id": graph["package_id"],
            "header_line": graph["header"]["line"], "layout": graph["direction"],
            "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"]),
            "issue_count": len(graph["issues"])}


def _stored_id(connection, source_id, *, create=False):
    schema = connection.execute("SELECT sql FROM sqlite_master WHERE name='sro_graphs'").fetchone()
    if schema is None:
        if create:
            connection.execute(_GRAPH_INDEX)
        return None
    if schema != (_GRAPH_INDEX,):
        raise ValueError("Unsupported local diagram catalog")
    row = connection.execute("SELECT graph_snapshot_id FROM sro_graphs WHERE source_snapshot_id=?",
                             (source_id,)).fetchone()
    return row[0] if row else None


def _source_graphs(semantics):
    graphs = list(mermaid_diagrams(semantics.source))
    # A caller-provided author string alone must never bind an unrelated claim.
    if (semantics.model.author == _AUTHOR
            and normalize_overlay(_graph_overlay(semantics.source, graphs)) != semantics.data):
        raise ValueError("Diagram declarations differ from their source")
    return graphs


def _store_graphs(connection, semantics):
    """Commit a derived projection with its ontology. Reuse across overlays of identical source rows."""
    source = semantics.source
    graphs = _source_graphs(semantics)
    if not graphs:
        return {}
    dataset = project_diagrams(source, graphs)
    previous = _stored_id(connection, source.snapshot, create=True)
    if previous is not None and previous != dataset.snapshot_id:
        raise ValueError("Existing diagram projection differs from its source")
    saved = _write_sqlite_dataset(connection, dataset)
    if previous is None:
        connection.execute("INSERT INTO sro_graphs VALUES (?, ?)", (source.snapshot, saved["snapshot_id"]))
        if _stored_id(connection, source.snapshot) != saved["snapshot_id"]:
            raise ValueError("Diagram projection was not registered")
    return {"graph_snapshot_id": saved["snapshot_id"], "graph_inserted_rows": saved["inserted_rows"],
            "graphs": [_summary(graph) for graph in graphs]}


def _load_graphs(connection, semantics):
    """Verify the stored topology against the same immutable source used by the ontology."""
    source = semantics.source
    graphs = _source_graphs(semantics)
    snapshot = _stored_id(connection, source.snapshot)
    if snapshot is None:
        # Older databases may have only the original evidence. Never write on a read.
        if semantics.model.author == _AUTHOR:
            raise ValueError("Missing authored graph projection")
        return None, graphs
    _snapshot(snapshot)
    # Checking the table digest alone would let a rehashed edge point at a
    # different destination while still citing the original arrow's line.
    expected = project_diagrams(source, graphs)
    if snapshot != expected.snapshot_id:
        raise ValueError("Stored diagram projection differs from its source")
    schemas = dict(connection.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name GLOB ?",
                                      (f"srd_{snapshot}_*",)))
    if _read_dataset(connection, snapshot, schemas=schemas) != expected:
        raise ValueError("Stored diagram tables differ from their source")
    return snapshot, graphs


class DiagramInputError(ValueError):
    """Safe syntax diagnostic without source content or filenames."""


def _graph_overlay(source, graphs):
    """Make written nodes and arrows individually discoverable by the existing claim tools."""
    terms = [{"iri": _NS + role, "kind": "role", "label": role}
             for role in ("vertex", "from", "to", "statement", "edgeLabel")]
    terms.extend({"iri": _NS + kind, "kind": "relation", "label": kind} for kind in ("showsNode", "drawsArrow"))
    expressions, claims = [], []
    count = sum(len(graph["nodes"]) + len(graph["edges"]) for graph in graphs)
    if count == 0:
        issue = next((item for graph in graphs for item in graph["issues"]), None)
        detail = f" ({issue['code']} at line {issue['anchor']['line']})" if issue else ""
        raise DiagramInputError("No supported nodes in closed Mermaid flowcharts" + detail)
    if count > 1000:
        raise DiagramInputError("Use at most 1000 supported nodes and arrows in total")

    for graph in graphs:
        gid, pid = graph["graph_id"], graph["package_id"]
        nodes = {n["id"]: n for n in graph["nodes"]}
        iris = {key: identifier("mermaid-node", gid, key) for key in nodes}
        for key, node in nodes.items():
            label = node["label"]
            terms.append({"iri": iris[key], "kind": "individual",
                          "label": label if len(label) <= 256 else iris[key], "description": label if len(label) > 256 else ""})

        def declare(key, predicate, item, endpoints):
            evidence = [gid, item["anchor"]["node_id"]]
            arguments = []
            for role, local_id in endpoints:
                evidence.append(nodes[local_id]["anchor"]["node_id"])
                arguments.append({"role": _NS + role, "value": {"kind": "term", "iri": iris[local_id]}})
            if predicate == "drawsArrow" and item["label"] is not None:
                arguments.append({"role": _NS + "edgeLabel", "value": {"kind": "literal", "lexical": item["label"],
                                  "datatype": XSD + "string"}})
            arguments.append({"role": _NS + "statement", "value": {"kind": "source", "node_id": evidence[1]}})
            expressions.append({"id": key, "package_id": pid, "operator": "atom", "predicate": _NS + predicate,
                                "arguments": arguments})
            claims.append({"id": key, "package_id": pid, "expression_id": key, "status": "asserted",
                           "modality": "descriptive", "basis": "source_interpretation", "attributed_to": _AUTHOR,
                           "context": _GUIDANCE + (" Partial diagram." if graph["issues"] else ""),
                           "evidence": list(dict.fromkeys(evidence))})

        for key, node in nodes.items():
            declare(iris[key], "showsNode", node, [("vertex", key)])
        for edge in graph["edges"]:
            declare(edge["id"], "drawsArrow", edge, [("from", edge["source_id"]), ("to", edge["target_id"])])
    return {"version": 4, "author": _AUTHOR, "source_snapshot_id": source.snapshot,
            "terms": terms, "expressions": expressions, "claims": claims}


def ingest_ontology_graphs(source, database, *, collection="default", name=None, expected_snapshot=None):
    """Ingest fenced Mermaid diagrams and original Markdown bytes locally, with no model request."""
    from .ontology_ingest import _source_dataset

    path = Path(source)
    if path.suffix.lower() not in (".md", ".txt"):
        raise ValueError("Use a Markdown or text document with fenced Mermaid diagrams")
    with path.open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        dataset, _ = _source_dataset(data, path.name, root)
        reading = _Source(dataset)
        overlay = _graph_overlay(reading, list(mermaid_diagrams(reading)))
        export_relation_semantics(root / "dataset", root / "semantics", overlay=overlay)
        receipt = import_ontology(root / "semantics", database, collection=collection, name=name,
                                  expected_snapshot=expected_snapshot)
    return {**receipt, "submitted_requests": 0, "source_reading": _AUTHOR}


def _read_graphs(database, collection, name, snapshot_id, _connect):
    _name(name)
    with _reader(database, _connect=_connect) as connection:
        _, active, snapshot = next(_selected(connection, collection, name, snapshot_id))
        semantics, _ = _read_semantics(connection, snapshot)
        projection, graphs = _load_graphs(connection, semantics)
    scope = {"collection": collection, "name": name, "snapshot_id": snapshot}
    receipt = {**_receipt(collection), "reference": scope, "active_snapshot_id": active,
               "graph_snapshot_id": projection, "source_snapshot_id": semantics.source.snapshot,
               "graph_profile": VIEW_PROFILES["diagram"], "storage": "sqlite" if projection else "source_replay",
               "guidance": _GUIDANCE}
    return receipt, graphs, semantics


def list_ontology_graphs(database, *, collection="default", name, snapshot_id=None, _connect=None):
    """Discover diagram IDs within one document version, defaulting to its active version."""
    receipt, graphs, _ = _read_graphs(database, collection, name, snapshot_id, _connect)
    return {**receipt, "graphs": [_summary(graph) for graph in graphs]}


def _select_graph(database, collection, name, snapshot_id, graph_id, _connect):
    _snapshot(snapshot_id)
    if not isinstance(graph_id, str) or not graph_id:
        raise ValueError("Use a diagram ID from the selected version")
    receipt, graphs, semantics = _read_graphs(database, collection, name, snapshot_id, _connect)
    graph = next((g for g in graphs if g["graph_id"] == graph_id), None)
    if graph is None:
        raise ValueError("Unknown diagram in this version")
    # Only the deterministic overlay guarantees the arrow-to-claim binding.
    # Other imported ontologies keep their own scoped claims and interpretations.
    if semantics.model.author == _AUTHOR:
        for node in graph["nodes"]:
            node["claim_id"] = identifier("mermaid-node", graph_id, node["id"])
        for edge in graph["edges"]:
            edge["claim_id"] = edge["id"]
    receipt["source"] = semantics.source.sources[graph["package_id"]]
    receipt["reference"]["graph_id"] = graph_id
    receipt.update(header=graph["header"], layout=graph["direction"], issues=graph["issues"],
                   review_required=bool(graph["issues"]))
    return receipt, graph


def inspect_ontology_graph(database, *, collection="default", name, snapshot_id, graph_id, _connect=None):
    """Return the complete graph, including isolated nodes and parallel arrows in source order."""
    receipt, graph = _select_graph(database, collection, name, snapshot_id, graph_id, _connect)
    return {**receipt, "nodes": graph["nodes"], "edges": graph["edges"]}


def ontology_graph_neighbors(database, *, collection="default", name, snapshot_id, graph_id,
                             node_id, direction="outgoing", _connect=None):
    """Inspect all incoming or outgoing arrows incident to one diagram-local ID."""
    receipt, graph = _select_graph(database, collection, name, snapshot_id, graph_id, _connect)
    return {**receipt, **diagram_neighbors(graph, node_id=node_id, direction=direction)}


def find_ontology_route(database, *, collection="default", name, snapshot_id, graph_id,
                        source_id, target_id, max_hops=8, _connect=None):
    """Inspect one shortest nonempty directed walk within a single pinned diagram."""
    receipt, graph = _select_graph(database, collection, name, snapshot_id, graph_id, _connect)
    return {**receipt, **diagram_route(graph, source_id=source_id, target_id=target_id, max_hops=max_hops)}
