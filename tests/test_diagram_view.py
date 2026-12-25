"""Portable authored graphs retain the same source anchors in Parquet and SQLite."""
import json
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sr_adapter.cli import main
from sr_adapter.diagram_view import project_diagrams
from sr_adapter.markdown_forms import mermaid_diagrams
from sr_adapter.narrative import render_narrative, save_narrative
from sr_adapter.relation_dataset_store import (
    export_relation_dataset, export_relation_view, load_relation_dataset, verify_relation_dataset, write_dataset_sqlite,
)
from sr_adapter.relation_views import _Source, project_relation_view
from test_narrative import ontology as ontology, response
from test_relation_dataset import rehash, source as source, visual as visual


FLOW = """~~~mermaid
flowchart LR
  A -->|申請| B --> C
  A --> B
  B[審査]
  D[審査]
  E -.-> F
~~~

~~~mermaid
graph TD
  B --> A
~~~
"""


@pytest.fixture
def diagram_source(ontology, tmp_path):
    manifest, files = render_narrative(data=FLOW.encode(), source_name="route.md", ontology=ontology,
                                       model="fixture", response=response([]))
    out = tmp_path / "source"
    save_narrative(out, manifest, files)
    return out


def test_diagram_schema_connections_and_source_order(diagram_source):
    source, _ = load_relation_dataset([diagram_source], profile="narrative")
    graph = project_relation_view(source, view="diagram")
    assert graph.profile == "authored_graph/1"
    rows = graph.rows()
    first, second = sorted(rows["diagrams"], key=lambda item: item["position"])
    assert [(r["direction"], r["position"], r["line"]) for r in (first, second)] == [("LR", 0, 2), ("TD", 1, 11)]
    assert first["graph_id"] != second["graph_id"]
    nodes = {(r["graph_id"], r["node_id"]): r for r in rows["diagram_nodes"]}
    assert len(nodes) == 6
    assert nodes[first["graph_id"], "B"]["label"] == nodes[first["graph_id"], "D"]["label"] == "審査"
    assert nodes[first["graph_id"], "B"]["line"] == 5
    assert nodes[second["graph_id"], "B"]["label_status"] == "id"
    arrows = sorted(rows["diagram_edges"], key=lambda e: (e["line"], e["position"]))
    assert len({e["edge_id"] for e in arrows}) == 4
    assert [(e["position"], e["source_id"], e["target_id"], e["label"]) for e in arrows] == [
        (0, "A", "B", "申請"), (1, "B", "C", None), (2, "A", "B", None), (0, "B", "A", None)]
    issue, = rows["diagram_issues"]
    assert (issue["graph_id"], issue["line"], issue["code"]) == (first["graph_id"], 7, "unsupported_statement")
    # The assertion graph stays separate. Its evidence keys also anchor the diagram.
    assertions = project_relation_view(source, view="graph").rows()
    evidence_ids = {n["node_id"] for n in assertions["nodes"] if n["source_table"] == "evidence"}
    assert not any(e["role"] in {"subject", "object"} for e in assertions["edges"])
    for group in rows.values():
        assert all(r["anchor_node_id"] in evidence_ids and r["source_snapshot_id"] == source.snapshot_id for r in group)


def test_diagram_joins_original_sqlite_evidence_and_rejects_rehashed_arrow(diagram_source, tmp_path, capsys):
    base, view, db = (tmp_path / name for name in ("dataset", "view", "view.sqlite"))
    export_relation_dataset([diagram_source], base, profile="narrative")
    assert main(["knowledge", "dataset-view", str(base), "--view", "diagram", "--out", str(view)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["profile"] == "authored_graph/1"
    assert verify_relation_dataset(view) == project_relation_view(verify_relation_dataset(base), view="diagram")
    evidence = write_dataset_sqlite(base, db)["tables"]["evidence"]["name"]
    tables = write_dataset_sqlite(view, db)["tables"]
    assert write_dataset_sqlite(view, db)["inserted_rows"] == 0
    with sqlite3.connect(db) as con:
        rows = con.execute(f'''SELECT e.line, u.text FROM "{tables["diagram_edges"]["name"]}" AS e
            JOIN "{evidence}" AS u USING (package_id, unit_id) ORDER BY e.line, e.position''').fetchall()
    assert rows == [(number, FLOW.splitlines()[number - 1]) for number in (3, 3, 4, 12)]

    name = "tables/diagram_edges.parquet"
    original = pq.read_table(view / name)
    rows = original.to_pylist()
    rows[0]["target_id"] = "D"
    pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), view / name)
    rehash(view, name)
    with pytest.raises(ValueError, match="replayed"):
        verify_relation_dataset(view)


def test_projection_preserves_package_scope_and_checks_references(diagram_source, ontology, tmp_path):
    manifest, files = render_narrative(data=FLOW.encode(), source_name="other.txt", ontology=ontology,
                                       model="fixture", response=response([]))
    other = tmp_path / "other"
    save_narrative(other, manifest, files)
    first, _ = load_relation_dataset([diagram_source, other], profile="narrative")
    second, _ = load_relation_dataset([other, diagram_source], profile="narrative")
    graph = project_relation_view(first, view="diagram")
    assert graph == project_relation_view(second, view="diagram")
    assert len({r["graph_id"] for r in graph.rows()["diagrams"]}) == 4
    source = _Source(first)
    a, b, c, _ = mermaid_diagrams(source)
    assert a["package_id"] != c["package_id"]
    a["edges"][0]["anchor"] = c["edges"][0]["anchor"]
    with pytest.raises(ValueError, match="anchor"):
        project_diagrams(source, [a])
    b["edges"][0]["target_id"] = "D"
    with pytest.raises(ValueError, match="endpoint"):
        project_diagrams(source, [b])


def test_visual_dataset_has_no_authored_flowchart(visual):
    dataset, _ = load_relation_dataset([visual], profile="visual")
    assert project_relation_view(dataset, view="diagram").rows() == {
        "diagrams": [], "diagram_nodes": [], "diagram_edges": [], "diagram_issues": []}


def test_view_budget_rejects_output_before_writing(diagram_source, monkeypatch, tmp_path):
    base, out = tmp_path / "base", tmp_path / "view"
    export_relation_dataset([diagram_source], base, profile="narrative")
    monkeypatch.setattr("sr_adapter.relation_views.MAX_VIEW_BYTES", 10)
    with pytest.raises(ValueError, match="no truncation"):
        export_relation_view(base, out, view="diagram")
    assert not out.exists()
