"""Scalar tables for source-authored diagrams with exact narrative evidence keys."""
from __future__ import annotations

from collections import Counter

from .relation_dataset import RelationDataset
from .relation_views import COMMON, VIEW_PROFILES, _Budget, _Source, _table


def project_diagrams(source: _Source, diagrams) -> RelationDataset:
    """Project parsed diagrams without merging identifiers across graph boundaries."""
    charts, nodes, edges, issues = [], [], [], []
    budget = _Budget()
    positions = Counter()
    evidence = {source.node_id("evidence", row): row for row in source.rows["evidence"]} if source.narrative else {}

    def anchored(common, position, anchor, **fields):
        record = evidence.get(anchor["node_id"])
        if (record is None or record["package_id"] != common["package_id"] or record["source_kind"] != "text"
                or record["line_start"] != anchor["line"] or record["line_end"] != anchor["line"]
                or record["text"] != anchor["text"]):
            raise ValueError("Diagram anchor must match a source line in the same package")
        return budget.add({**common, "position": position, "anchor_node_id": anchor["node_id"],
                           "line": anchor["line"], "unit_id": record["unit_id"], **fields})

    for graph in diagrams:
        pid = graph["package_id"]
        if graph["graph_id"] != graph["header"]["node_id"]:
            raise ValueError("Diagram ID must be the source node of its header")
        common = {**source.common(pid), "graph_id": graph["graph_id"]}
        charts.append(anchored(common, positions[pid], graph["header"], direction=graph["direction"]))
        positions[pid] += 1
        local_ids = {node["id"] for node in graph["nodes"]}
        for i, node in enumerate(graph["nodes"]):
            nodes.append(anchored(common, i, node["anchor"], node_id=node["id"],
                                  label=node["label"], label_status=node["label_status"]))
        for i, edge in enumerate(graph["edges"]):
            if edge["source_id"] not in local_ids or edge["target_id"] not in local_ids:
                raise ValueError("Arrow endpoint outside its diagram")
            edges.append(anchored(common, i, edge["anchor"], edge_id=edge["id"], source_id=edge["source_id"],
                                  target_id=edge["target_id"], label=edge["label"]))
        for i, issue in enumerate(graph["issues"]):
            issues.append(anchored(common, i, issue["anchor"], code=issue["code"]))

    columns = COMMON + " graph_id position anchor_node_id line unit_id"
    key = "package_id graph_id"
    integers = {"position", "line"}
    return RelationDataset(VIEW_PROFILES["diagram"], source.dataset.package_ids, (
        _table("diagrams", columns + " direction", key, charts, integers=integers),
        _table("diagram_nodes", columns + " node_id label label_status", key + " node_id", nodes, integers=integers),
        _table("diagram_edges", columns + " edge_id source_id target_id label", key + " edge_id", edges,
               nullable={"label"}, integers=integers),
        _table("diagram_issues", columns + " code", key + " position", issues, integers=integers),
    ))
