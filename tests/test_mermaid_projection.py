"""Source diagrams preserve written topology independently of proposal hints."""
from types import SimpleNamespace

import pytest

from sr_adapter.markdown_forms import markdown_forms, mermaid_diagrams
from test_markdown_forms import source_and_ids
from test_narrative import ontology as ontology


def test_evidence_and_arrow_identity_are_scoped_to_the_written_flowchart(ontology):
    text = '''# 図

```mermaid
flowchart RL;
 A -->|受付| B --> A --> B;\x20\x20
 A --> B
 A[申請]
 C["申請"]
 A[申請]
 B --> B
```

~~~MERMAID
graph TD
A[独立]
~~~'''
    source, ids = source_and_ids(ontology, {"申請.MD": text.replace("\n", "\r\n")})
    hints = markdown_forms(source)
    main, other = mermaid_diagrams(source)
    assert [main, other] == list(mermaid_diagrams(source))
    assert markdown_forms(source) == hints

    def anchor(number):
        return {"node_id": ids["申請.MD", number], "text": text.splitlines()[number - 1], "line": number}

    assert main["header"] == anchor(4)
    assert main["graph_id"] == anchor(4)["node_id"] == hints[ids["申請.MD", 5]]["diagram_node_id"]
    assert main["direction"] == "RL"
    assert main["issues"] == []
    assert main["nodes"] == [
        {"id": "A", "label": "申請", "label_status": "explicit", "anchor": anchor(7)},
        {"id": "B", "label": "B", "label_status": "id", "anchor": anchor(5)},
        {"id": "C", "label": "申請", "label_status": "explicit", "anchor": anchor(8)},
    ]
    assert [(e["source_id"], e["label"], e["target_id"], e["anchor"]) for e in main["edges"]] == [
        ("A", "受付", "B", anchor(5)), ("B", None, "A", anchor(5)), ("A", None, "B", anchor(5)),
        ("A", None, "B", anchor(6)), ("B", None, "B", anchor(10))]
    assert len({e["id"] for e in main["edges"]}) == 5
    assert other == {"graph_id": ids["申請.MD", 14], "package_id": main["package_id"], "direction": "TD",
                     "header": anchor(14), "edges": [], "issues": [],
                     "nodes": [{"id": "A", "label": "独立", "label_status": "explicit", "anchor": anchor(15)}]}


def test_unsupported_lines_and_conflicting_labels_remain_visible_without_phantom_nodes(ontology):
    text = '''```mermaid
graph LR
subgraph check
A[one] --> B[one]
A[two]
B[other] -.-> C
Q --> Z & W
%% X --> Y
end
```'''
    source, ids = source_and_ids(ontology, {"flow.txt": text})
    graph, = mermaid_diagrams(source)
    assert [(n["id"], n["label"], n["label_status"]) for n in graph["nodes"]] == [
        ("A", "A", "ambiguous"), ("B", "B", "ambiguous")]
    assert [(e["source_id"], e["target_id"]) for e in graph["edges"]] == [("A", "B")]
    assert [(i["code"], i["anchor"]["line"]) for i in graph["issues"]] == [
        ("unsupported_statement", 3), ("ambiguous_label", 4), ("ambiguous_label", 5),
        ("unsupported_statement", 6), ("unsupported_statement", 7), ("unsupported_statement", 9)]
    for issue in graph["issues"]:
        anchor = issue["anchor"]
        assert anchor["node_id"] == ids["flow.txt", anchor["line"]]
        assert anchor["text"] == text.splitlines()[anchor["line"] - 1]


@pytest.mark.parametrize("opening", ['X["label', 'accDescr {', '%%{init: {', 'A -->|marker', 'A -- label', 'A -. text', 'A == value'])
def test_multiline_risk_withholds_entire_fence_but_preserves_next_diagram(ontology, opening):
    text = f"""```mermaid
graph BT
P --> Q
{opening}
A --> B
```
```mermaid
graph BT
P --> Q
```"""
    source, ids = source_and_ids(ontology, {"flow.md": text})
    first, second = mermaid_diagrams(source)
    assert first["nodes"] == first["edges"] == []
    assert first["issues"] == [{"code": "unsupported_multiline",
                                "anchor": {"node_id": ids["flow.md", 4], "line": 4, "text": opening}}]
    assert second["issues"] == [] and len(second["edges"]) == 1


def test_only_closed_top_level_flowchart_fences(ontology):
    assert list(mermaid_diagrams(SimpleNamespace(narrative=False))) == []
    source, _ = source_and_ids(ontology, {"examples.md": """A --> B

> ```mermaid
> graph LR
> A --> B
> ```

```mermaid
sequenceDiagram
A --> B
```

```mermaid
graph TD
A --> B
"""})
    assert list(mermaid_diagrams(source)) == []


def test_long_chain_does_not_expand_unbounded_or_leave_a_prefix(ontology):
    chain = "-->".join(["A"] * 15_000)
    source, _ = source_and_ids(ontology, {"long.md": f"```mermaid\ngraph LR\nZ\n{chain}\n```"})
    graph, = mermaid_diagrams(source)
    assert graph["nodes"] == graph["edges"] == []
    assert graph["issues"] == [{"code": "projection_too_large", "anchor": graph["header"]}]



@pytest.mark.parametrize(("opening", "closing"), [
    ('A -->|"test|foo', 'bar -->|test"| B'),
    ("A -- wait...", "--> B"),
    ("A -. wait...", ".-> B"),
    ("A == wait...", "==> B"),
])
def test_edge_label_continuations_never_assert_an_embedded_arrow(ontology, opening, closing):
    text = f"```mermaid\ngraph LR\nP --> Q\n{opening}\nX --> Y\n{closing}\n```"
    source, _ = source_and_ids(ontology, {"chart.md": text})
    graph, = mermaid_diagrams(source)
    assert graph["issues"][0]["code"] == "unsupported_multiline"
    assert graph["nodes"] == graph["edges"] == []
    assert not markdown_forms(source)


@pytest.mark.parametrize("closed", [
    'X -.-> Y["a | b"]', 'click A "https://example.invalid/a--b"', 'X -- wait... --> Y',
    'X -. wait... .-> Y', 'X == wait... ==> Y', 'X -.-> Y["( ]"]',
])
def test_closed_literals_on_unsupported_lines_do_not_swallow_other_edges(ontology, closed):
    text = f"```mermaid\ngraph LR\nA --> B\n{closed}\n```"
    source, _ = source_and_ids(ontology, {"chart.md": text})
    graph, = mermaid_diagrams(source)
    assert [issue["code"] for issue in graph["issues"]] == ["unsupported_statement"]
    assert [(edge["source_id"], edge["target_id"]) for edge in graph["edges"]] == [("A", "B")]
    assert len(markdown_forms(source)) == 1
