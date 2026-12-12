"""Optional graph discovery for the pinned ontology question loop."""

from .ontology_graphs import (
    _AUTHOR,
    find_ontology_route,
    inspect_ontology_graph,
    list_ontology_graphs,
    ontology_graph_neighbors,
)

GRAPH_READS = {
    "list_ontology_graphs": list_ontology_graphs,
    "inspect_ontology_graph": inspect_ontology_graph,
    "ontology_graph_neighbors": ontology_graph_neighbors,
    "find_ontology_route": find_ontology_route,
}


def graph_definitions(scope):
    graph = {**scope, "graph_id": {"type": "string", "pattern": "^n_[0-9a-f]{64}$"}}
    node = {"type": "string", "maxLength": 65536}
    return [
        ("list_ontology_graphs", "List authored diagrams by header line in one pinned document.",
         scope, list(scope)),
        ("inspect_ontology_graph", "Discover diagram-local IDs, labels, arrows and review issues. Use IDs within this graph only.",
         graph, list(graph)),
        ("ontology_graph_neighbors", "Find arrows incident to a local ID, outgoing by default. Inspect returned claims before citing.",
         {**graph, "node_id": node, "direction": {"type": "string", "enum": ["outgoing", "incoming", "both"]}},
         [*graph, "node_id"]),
        ("find_ontology_route", "Find one shortest directed route, up to 8 arrows by default. Inspect each hop before citing. A composed route adds no direct arrow.",
         {**graph, "source_id": node, "target_id": node, "max_hops": {"type": "integer", "minimum": 1, "maximum": 32}},
         [*graph, "source_id", "target_id"]),
    ]


def graph_navigation(database, name, arguments, *, connect):
    """Keep raw evidence behind inspect_ontology and its existing citation budget."""
    result = GRAPH_READS[name](database, _connect=connect, **arguments)
    result["graph_guidance"] = result.pop("guidance")
    if name == "list_ontology_graphs":
        return result
    result.pop("source")
    result["header_line"] = result.pop("header")["line"]
    result["evidence_included"] = False
    scope = {key: arguments[key] for key in ("collection", "name", "snapshot_id")}
    items = result["edges"] or result["nodes"]
    result["references"] = [{**scope, "kind": "claim", "id": item["claim_id"]}
                            for item in items if "claim_id" in item]
    for field in ("edges", "nodes", "issues"):
        # A cycle visits its origin twice. Build new rows instead of mutating shared anchors.
        result[field] = [
            {**{k: v for k, v in item.items() if k not in ("anchor", "claim_id")}, "line": item["anchor"]["line"]}
            for item in result[field]
        ]
    # Repeating collection, document and snapshot for every arrow can exceed
    # the tool budget even for a 500-line chart. Full-chart discovery uses a
    # common scope. Routes keep one ready-to-call action per hop.
    if result["references"] and (name == "inspect_ontology_graph" or len(result["references"]) > 32):
        field = "edge" if result["edges"] else "node"
        if field == "node":
            for node, ref in zip(result["nodes"], result["references"]):
                node["claim_id"] = ref["id"]
        result["inspect_" + field] = {
            "tool": "inspect_ontology", "scope": {**scope, "kind": "claim"},
            "id_field": "edges[].id" if field == "edge" else "nodes[].claim_id",
        }
    else:
        result["inspect"] = [{"name": "inspect_ontology", "arguments": ref} for ref in result["references"]]
    return result


def diagram_text_context(value):
    """Keep all surrounding lines, with complete evidence records for the inspected declaration."""
    if value.get("author") != _AUTHOR:
        return
    context = value["source_context"]
    if (len(context.get("documents", [])) != 1 or any(r["source_kind"] != "text" for r in context["evidence"])
            or any(context[key] for key in ("relations", "entities", "evidence_links", "limitations"))):
        return
    # Each plain text unit repeats source hashes and three location records.
    # Exact row IDs, full locators and the literal texts of every cited line
    # remain in source_records. Keep uncited lines for titles and limitations.
    value["source_context"] = {
        "documents": context["documents"],
        "document_lines": [{"line": row["line_start"], "text": row["text"]}
                           for row in sorted(context["evidence"], key=lambda r: r["line_start"])],
    }
    value["context_scope"] = "full_document_lines_and_cited_source_records"


def compact_graph_history(result):
    """Reference discovery already ran. The inspect actions retain the same pinned arguments."""
    result.pop("references", None)
    result.pop("guidance", None)
