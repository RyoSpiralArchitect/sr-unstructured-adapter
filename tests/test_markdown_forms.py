"""Evidence identities and physical locations come from the real narrative reader."""
import pytest

from sr_adapter.markdown_forms import markdown_forms
from sr_adapter.narrative import render_narrative
from sr_adapter.relation_profiles import narrative_dataset
from sr_adapter.relation_views import _Source
from test_narrative import ontology as ontology, response


def source_and_ids(ontology, documents):
    packages = [render_narrative(data=text.encode(), source_name=name, ontology=ontology,
                                 model="fixture", response=response([])) for name, text in documents.items()]
    source = _Source(narrative_dataset(packages))
    ids = {(row["source_name"], row["line_start"]): source.node_id("evidence", row)
           for row in source.rows["evidence"]}
    return source, ids


@pytest.mark.parametrize("extension", ["MD", "txt"])
def test_table_cells_preserve_column_position_raw_line_and_header_evidence(ontology, extension):
    table = "台帳\n\nService | Owner | Note\r\n:---|:---:|---:\r\n| API\\|v2 | | 0% |\r\n"
    name = f"inventory.{extension}"
    source, ids = source_and_ids(ontology, {name: table, "prose.txt": "Plain text | without a table."})
    header, separator, row = (ids[name, i] for i in (3, 4, 5))
    forms = markdown_forms(source)
    assert forms == {row: {"kind": "markdown_table_row", "line": 5, "header_line": 3,
                           "header_node_id": header, "separator_node_id": separator, "cells": [
                               {"column": 1, "header": "Service", "value": "API|v2"},
                               {"column": 2, "header": "Owner", "value": ""},
                               {"column": 3, "header": "Note", "value": "0%"}]}}
    assert next(e["text"] for e in source.rows["evidence"] if source.node_id("evidence", e) == row) == r"| API\|v2 | | 0% |"
    aliases = {value: f"s{i}" for i, value in enumerate(ids.values(), 1)}
    aliased = markdown_forms(source, references=aliases)
    assert aliased == {row: {**forms[row], "header_node_id": aliases[header], "separator_node_id": aliases[separator]}}


def test_table_stops_on_bad_width_physical_gaps_fences_and_package_boundaries(ontology):
    text = """|a|b|
|---|---|
|1|2|
|extra|cell|here|
|3|4|

x|y

-|-
v|w

````text
```mermaid
graph LR
A-->B
```
not|table
-|-
v|w
````

a|b
---|---

no|bridge

x|y
---|
no|match

    xx|yy
    -|-
    vv|ww

|a|b|
|---|---|
"""
    source, ids = source_and_ids(ontology, {"a.md": text, "b.md": "not|in previous table"})
    assert set(markdown_forms(source)) == {ids["a.md", 3]}


def test_mermaid_chains_keep_direction_label_provenance_and_fence_scope(ontology):
    source, ids = source_and_ids(ontology, {"flow.md": """~~~mermaid
flowchart LR
 A[Gateway] -->|uses| B["Queue"]

 B -->|operated by| C[運用] --> D;
 D-->A
 click D "https://example.invalid"
 style D fill:#fff
 X -.-> Y
 Q --> Z & W
 %% A --> E
~~~

```mermaid
graph TD;
A --> B
```"""})
    chart, first, chain, back, chart2, next_edge = (ids["flow.md", i] for i in (2, 3, 5, 6, 15, 16))
    forms = markdown_forms(source)
    assert set(forms) == {first, chain, back, next_edge}
    assert forms[first] == {"kind": "mermaid_edge", "diagram_node_id": chart, "line": 3, "edges": [{
        "source_id": "A", "source_label": "Gateway", "source_label_node_id": first,
        "target_id": "B", "target_label": "Queue", "target_label_node_id": first, "label": "uses",
    }]}
    assert forms[chain]["edges"] == [
        {"source_id": "B", "source_label": "Queue", "source_label_node_id": first,
         "target_id": "C", "target_label": "運用", "target_label_node_id": chain, "label": "operated by"},
        {"source_id": "C", "source_label": "運用", "source_label_node_id": chain,
         "target_id": "D", "target_label": "D", "target_label_node_id": chain, "label": None}]
    assert forms[back]["edges"][0]["target_label_node_id"] == first
    assert forms[next_edge] == {"kind": "mermaid_edge", "diagram_node_id": chart2, "line": 16, "edges": [{
        "source_id": "A", "source_label": "A", "source_label_node_id": next_edge,
        "target_id": "B", "target_label": "B", "target_label_node_id": next_edge, "label": None}]}


def test_unsupported_diagrams_and_multiline_literals_do_not_emit_arrows(ontology):
    source, _ = source_and_ids(ontology, {"unsupported.md": """A-->B
```mermaid
sequenceDiagram
A-->B
```

```mermaid
graph LR
%%{init: {
A --> B
} }%%
```

```mermaid
graph LR
m["Multi-line
A --> B
label"]
```

```mermaid
flowchart RL
A-->B -->|incomplete|
```

```mermaid
flowchart RL
A-->B
"""})
    assert markdown_forms(source) == {}


@pytest.mark.parametrize("syntax", ["table", "diagram"])
def test_document_expansion_falls_back_to_original_evidence(ontology, syntax):
    large = "X" * 30_000
    if syntax == "table":
        body = f"key|{large}\n---|---\n" + "a|b\n" * 20
    else:
        body = f"```mermaid\ngraph LR\nA[{large}]\n" + "-->".join(["A"] * 30) + "\n```"
    source, ids = source_and_ids(ontology, {"large.md": body, "small.txt": "x|y\n-|-\na|b"})
    before = source.dataset.snapshot_id
    assert set(markdown_forms(source)) == {ids["small.txt", 3]}
    assert source.dataset.snapshot_id == before
    assert large in "".join(row["text"] for row in source.rows["evidence"])


def test_markdown_inside_raw_html_is_only_original_source(ontology):
    body = """<!-- draft example
```mermaid
flowchart LR
A[old] --> B[removed]
```
-->
"""
    # Put each literal in its own document. A fence after the literal "-->"
    # inside the first HTML comment can itself open an unterminated code block.
    table = "h|y\n-| -\nv|w\n"
    source, ids = source_and_ids(ontology, {
        "comment.md": body, "table-comment.md": "<!--\n" + table + "-->\n\n" + table,
        "pre.md": "<PRE>\n\n```mermaid\ngraph LR\nA-->B\n```\n\n" + table + "</PRE>\n" + table,
        "style.md": "<style>\n" + table + "</style>\n", "container.md": "<div>\n" + table + "</div>\n",
    })
    assert set(markdown_forms(source)) == {ids["table-comment.md", 9], ids["pre.md", 14]}


def test_nested_fenced_examples_do_not_become_tables(ontology):
    source, ids = source_and_ids(ontology, {"example.txt": """- ```text
  Heading|Owner
  ---|---
  A|B
  ```

> ````text
> ```mermaid
> graph LR
> A-->B
> ```
> ````

Real|Table
---|---
A|B"""})
    assert set(markdown_forms(source)) == {ids["example.txt", 16]}


@pytest.mark.parametrize("interruption", ["# Changelog | FY26", "   ###### Change | owner",
                                          "> disclaimer | example", "- retired | item", "1. open | issue"])
def test_table_never_promotes_a_following_block_to_a_row_or_a_header(ontology, interruption):
    text = f"Name | Owner\n- | -\nA | B\n{interruption}\n--- | ---\nC | D\n"
    source, ids = source_and_ids(ontology, {"boundary.md": text})
    assert set(markdown_forms(source)) == {ids["boundary.md", 3]}


def test_mermaid_unsupported_redeclaration_keeps_supported_edge_and_independent_labels(ontology):
    source, ids = source_and_ids(ontology, {"mixed.md": """```mermaid
flowchart LR
A[Old]
B[Safe]
A[New] -.-> X["B[example]"]
X -.->|B[text]| Y
A --> B
```"""})
    edge_line = ids["mixed.md", 7]
    forms = markdown_forms(source)
    assert set(forms) == {edge_line}
    edge, = forms[edge_line]["edges"]
    assert edge == {"source_id": "A", "source_label": "A", "source_label_node_id": edge_line,
                    "target_id": "B", "target_label": "Safe", "target_label_node_id": ids["mixed.md", 4],
                    "label": None}


@pytest.mark.parametrize("example", [
    "> ```text\n> code | only",
    "- ```text\n  code | only",
    "- example\n  ```text\n  code | only",
    "> - ```text\n>   code | only",
    "- > ```text\n  > code | only",
])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_fence_ends_on_container_exit_and_reprocesses_first_top_level_line(ontology, example, gap):
    source, ids = source_and_ids(ontology, {"boundary.md": example + gap + "Name | Owner\n--- | ---\nA | B"})
    line = example.count("\n") + len(gap) + 3
    assert set(markdown_forms(source)) == {ids["boundary.md", line]}


@pytest.mark.parametrize("prefix", ["> Draft", "- Draft"])
def test_lazy_paragraph_continuations_cannot_introduce_top_level_tables(ontology, prefix):
    source, ids = source_and_ids(ontology, {"draft.md": f"{prefix}\nName|Owner\n---|---\nA|B\n\nReal|Owner\n---|---\nA|B"})
    assert set(markdown_forms(source)) == {ids["draft.md", 8]}


@pytest.mark.parametrize("list_line", ["-", "-     example"])
def test_indented_mermaid_in_list_uses_the_list_items_content_indent(ontology, list_line):
    src = f"{list_line}\n  ```mermaid\n  flowchart LR\n  A --> B\n  ```\n\n```mermaid\ngraph LR\nC --> D\n```"
    source, ids = source_and_ids(ontology, {"diagrams.md": src})
    assert set(markdown_forms(source)) == {ids["diagrams.md", 9]}


@pytest.mark.parametrize("marker", ["---o", "---x"])
def test_mermaid_circle_and_cross_invalidate_only_the_redeclared_target(ontology, marker):
    src = f"```mermaid\ngraph LR\nA[Old]\nB[Related]\nX{marker}A[New]\nA --> B\n```"
    source, ids = source_and_ids(ontology, {"shapes.md": src})
    edge_line = ids["shapes.md", 6]
    forms = markdown_forms(source)
    assert set(forms) == {edge_line}
    edge, = forms[edge_line]["edges"]
    assert (edge["source_id"], edge["source_label"], edge["source_label_node_id"]) == ("A", "A", edge_line)
    assert (edge["target_label"], edge["target_label_node_id"]) == ("Related", ids["shapes.md", 4])


def test_sparse_line_numbers_preserve_original_positions_and_bound_parser_input(ontology, monkeypatch):
    from markdown_it.parser_block import ParserBlock

    inputs = []
    parse = ParserBlock.parse

    def observe(parser, src, *args):
        inputs.append(src)
        return parse(parser, src, *args)

    monkeypatch.setattr(ParserBlock, "parse", observe)
    documents = {"sparse.md": "\n" * 4_000 + "Note" + "\n" * 8_000 + "Name|Owner\n---|---\nA|B\n\n"}
    source, ids = source_and_ids(ontology, documents)
    forms = markdown_forms(source)
    assert set(forms) == {ids["sparse.md", 12003]}
    assert forms[ids["sparse.md", 12003]]["header_line"] == 12001
    assert inputs == ["Note\n\n\nName|Owner\n---|---\nA|B"]
