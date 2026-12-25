"""Read source-local Markdown syntax over immutable narrative evidence lines.

The proposal view annotates data rows of explicit pipe tables and complete
directed-edge statements in closed Mermaid flowchart fences. It references
original evidence rows, including header and node-label declarations. If
annotations exceed 256 KiB for a document, its representation falls back to
the original source lines. The independent diagram projection also retains
isolated nodes, individual arrow identities and source-bound review issues.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from markdown_it import MarkdownIt

from .tables import canonical_json, identifier


@dataclass(frozen=True)
class _Line:
    number: int
    text: str
    node_id: str


class _FormsTooLarge(Exception):
    pass


class _DocumentForms:
    def __init__(self, limit=256 * 1024):
        self.rows = {}
        self.remaining = limit

    def charge(self, value):
        self.remaining -= len(canonical_json(value)) + 1  # Include a separator.
        if self.remaining < 0:
            raise _FormsTooLarge

    def add(self, node_id, metadata, field, items):
        metadata[field] = []
        self.charge({node_id: metadata})
        for item in items:
            self.charge(item)
            metadata[field].append(item)
        self.rows[node_id] = metadata


_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})([^\n]*)")
_LIST_LIKE_DELIMITER = re.compile(r"( {0,3})-(?=[ \t])")
_PIPE_TOKENS = re.compile(r"\\[\\|]|\||[^\\|]+|\\")
_DELIMITER = re.compile(r":?-+:?")


def _pipe_cells(text):
    if text.startswith("    ") or text.lstrip(" ").startswith("\t"):
        return None
    cells, fragments = [], []
    for match in _PIPE_TOKENS.finditer(text.strip()):
        token = match[0]
        if token == "|":
            cells.append("".join(fragments).strip())
            fragments.clear()
        else:
            fragments.append("|" if token == r"\|" else token)
    if not cells:  # Require a written, unescaped column delimiter.
        return None
    cells.append("".join(fragments).strip())
    # Each optional outer delimiter accounts for one empty boundary fragment.
    start = 1 if not cells[0] else 0
    end = len(cells) - 1 if not cells[-1] else len(cells)
    return cells[start:end]


def _table_forms(lines, forms):
    cells = [_pipe_cells(line.text) for line in lines]
    delimiters = [bool(row and all(_DELIMITER.fullmatch(cell) for cell in row)) for row in cells]
    headers = {
        i for i in range(len(lines) - 1)
        if cells[i] and all(cells[i]) and not delimiters[i] and delimiters[i + 1]
        and len(cells[i]) == len(cells[i + 1]) and lines[i + 1].number == lines[i].number + 1
    }
    header = None
    for i, (line, values) in enumerate(zip(lines, cells)):
        if i in headers:
            header = i
        elif header is not None and i > header + 1:
            if (not values or len(values) != len(cells[header]) or delimiters[i]
                    or line.number != lines[i - 1].number + 1):
                header = None
                continue
            metadata = {
                "kind": "markdown_table_row", "line": line.number,
                "header_node_id": lines[header].node_id, "header_line": lines[header].number,
                "separator_node_id": lines[header + 1].node_id,
            }
            forms.add(line.node_id, metadata, "cells", (
                {"column": column, "header": heading, "value": value}
                for column, (heading, value) in enumerate(zip(cells[header], values), 1)))


# Consume a complete single-line statement before emitting any of its edges.
# Basic rectangle labels and pipe edge labels are plain text, never rendered.
_CHART = re.compile(r"(?:flowchart|graph)\s+(TD|TB|BT|LR|RL)\s*;?")
_NODE = re.compile(r'(\w+(?:-\w+)*)(?:\[("[^"\[\]<>\x60]+"|[^"\[\]<>\x60]+)\])?')
_ARROW = re.compile(r'\s*-->\s*(?:\|([^|<>\x60]+)\|\s*)?')


def _statement(text):
    text = text.strip().removesuffix(";").rstrip()
    pos = 0
    nodes, labels = [], []
    while True:
        node = _NODE.match(text, pos)
        if node is None:
            return None
        name, label = node.groups()
        if label is not None:
            if label.startswith(("/", "\\", "(")):
                return None  # Shape syntax such as [(database)] is outside this subset.
            label = label.strip('"').strip()
            if not label:
                return None
        nodes.append((name, label))
        if node.end() == len(text):
            return nodes, labels
        arrow = _ARROW.match(text, node.end())
        if arrow is None:
            return None
        label = arrow[1]
        if label is not None:
            label = label.strip()
            if not label:
                return None
        labels.append(label)
        pos = arrow.end()


# In unsupported statements only identify possible redeclarations. Skip quoted
# text, edge labels and nested shapes so words inside labels stay literal.
_MERMAID_TOKENS = re.compile(r'"[^"]*"|\|[^|]*\||(?:-{2,}|={2,}|-\.+-)(?:[ox](?=\w))?|(?P<node>\w+(?:-\w+)*)|[\[({\])}]')
_SHAPE_START = re.compile(r"\s*(?:[\[({>]|@\{)")


def _uncertain_labels(text):
    depth = 0
    for token in _MERMAID_TOKENS.finditer(text):
        if token["node"] is not None:
            if depth == 0 and _SHAPE_START.match(text, token.end()):
                yield token["node"]
        elif token[0] in ("[", "(", "{"):
            depth += 1
        elif token[0] in ("]", ")", "}"):
            depth = max(0, depth - 1)


def _mermaid_forms(lines, forms):
    if not lines or not _CHART.fullmatch(lines[0].text.strip()):
        return
    names = defaultdict(dict)
    statements = []
    uncertain = set()
    for line in lines[1:]:
        text = line.text.strip()
        if text.startswith("%%"):
            if text.startswith("%%{") and not text.endswith("}%%"):
                return  # A multiline configuration directive can contain apparent edges.
            continue
        if _could_continue(text):
            return
        statement = _statement(text)
        if statement is None:
            uncertain.update(_uncertain_labels(text))
            continue
        nodes, labels = statement
        for name, label in nodes:
            if label is not None:
                names[name].setdefault(label, line.node_id)
        if labels:
            statements.append((line, nodes, labels))

    for line, nodes, labels in statements:
        endpoints = []
        for name, label in nodes:
            reference = line.node_id
            if label is None and name not in uncertain and len(names[name]) == 1:
                label, reference = next(iter(names[name].items()))
            endpoints.append((name, label or name, reference))
        metadata = {"kind": "mermaid_edge", "line": line.number, "diagram_node_id": lines[0].node_id}
        forms.add(line.node_id, metadata, "edges", (
            {"source_id": start, "source_label": start_label, "source_label_node_id": start_ref,
             "target_id": end, "target_label": end_label, "target_label_node_id": end_ref, "label": label}
            for (start, start_label, start_ref), (end, end_label, end_ref), label
            in zip(endpoints, endpoints[1:], labels)))


def _document_blocks(lines):
    if not lines:
        return
    # Keep one entry per source line plus at most two blank lines per physical
    # gap. This preserves block separation (including empty list items) without
    # allocating in proportion to an external line number.
    locations, text = [], []
    for i, line in enumerate(lines):
        if i:
            gap = min(2, line.number - lines[i - 1].number - 1)
            locations.extend([None] * gap)
            text.extend([""] * gap)
        raw = line.text
        marker = _LIST_LIKE_DELIMITER.match(raw)
        if marker and i and line.number == lines[i - 1].number + 1:
            # Our explicit table grammar accepts "- | -" as a delimiter.
            # Supply an outer pipe for block classification so its first dash
            # cannot start a list. Read all actual cells and IDs from the source.
            cells = _pipe_cells(raw)
            header = _pipe_cells(lines[i - 1].text)
            if (cells and header and all(header) and len(cells) == len(header)
                    and all(_DELIMITER.fullmatch(c) for c in cells)):
                raw = raw[:marker.end(1)] + "|" + raw[marker.end(1):]
        locations.append(line)
        text.append(raw)

    parser = MarkdownIt("commonmark")
    tokens = []
    parser.block.parse("\n".join(text), parser, {}, tokens)
    for token in tokens:
        if token.level or token.map is None:
            continue
        start, end = token.map
        if token.type == "paragraph_open":
            yield "paragraph", [line for line in locations[start:end] if line is not None]
        elif token.type == "fence" and token.info.strip().casefold() == "mermaid" and end > start + 1:
            # CommonMark also emits a fence token for unterminated examples.
            last = locations[end - 1]
            closing = _FENCE.fullmatch(last.text) if last is not None else None
            if closing and closing[1].startswith(token.markup) and not closing[2].strip(" \t"):
                yield "mermaid", [line for line in locations[start + 1:end - 1] if line is not None]


def _documents(source):
    if not source.narrative:
        return {}
    packages = {pid for pid, origin in source.sources.items() if origin["source_name"].lower().endswith((".md", ".txt"))}
    documents = defaultdict(list)
    for row in source.rows["evidence"]:
        if (row["package_id"] in packages and row["source_kind"] == "text"
                and row["line_start"] is not None and row["line_start"] == row["line_end"]):
            node_id = source.node_id("evidence", row)
            documents[row["package_id"]].append(_Line(row["line_start"], row["text"], node_id))
    for lines in documents.values():
        lines.sort(key=lambda line: line.number)
    return documents


def markdown_forms(source, *, references=None):
    """Map original evidence node IDs to syntax. Optionally alias nested references."""
    forms = {}
    for lines in _documents(source).values():
        document = _DocumentForms()
        try:
            for kind, block in _document_blocks(lines):
                if kind == "paragraph":
                    _table_forms(block, document)
                else:
                    _mermaid_forms(block, document)
        except _FormsTooLarge:
            continue
        forms.update(document.rows)
    if references is not None:
        for form in forms.values():
            for record in (form, *form.get("edges", [])):
                for key in record:
                    if key.endswith("_node_id"):
                        record[key] = references[record[key]]
    return forms


# A control statement such as 'end' must not become an isolated node. Keep
# the original proposal hints independent of this stricter diagram contract.
_CONTROL_WORDS = frozenset("""
    flowchart graph subgraph end direction class classDef style linkStyle click
    accTitle accDescr
""".split())


def _could_continue(text):
    """Check delimiters before accepting even an apparently complete arrow."""
    closers = {"[": "]", "{": "}", "(": ")"}
    stack, outside = [], []
    quote = None
    for char in text:
        if quote:
            if char == quote:
                quote = None
        elif char in '"`':
            quote = char
            outside.append(" ")
        elif stack and char == stack[-1]:
            stack.pop()
        elif stack and stack[-1] == "|":
            continue
        elif char in closers or (char == "|" and not stack):
            stack.append(closers.get(char, "|"))
            outside.append(" ")
        elif char in "])}":
            return True
        elif not stack:
            outside.append(char)
    if quote or stack:
        return True

    # Only an actual end marker can close unquoted edge text. Punctuation
    # such as the ellipsis in "A -- wait..." does not finish the label.
    ends = {"--": "-->", "==": "==>", "-.": ".->"}
    pending = None
    for marker in re.findall(r"-\.+->?|-{2,}>?|={2,}>?|-\.|\.->", "".join(outside)):
        if pending is None:
            pending = ends.get(marker)
        elif marker == pending:
            pending = None
    return pending is not None


def _diagram_rows(lines, graph):
    # A long chain repeats its original line in each anchor. Charge each row
    # before appending, never serialize the entire potentially expanded graph.
    budget = _DocumentForms(1024 * 1024)
    budget.charge(graph)

    def append(key, item):
        budget.charge(item)
        graph[key].append(item)

    first = {}
    declarations = defaultdict(dict)
    uncertain = set()
    for line in lines:
        text = line.text.strip()
        anchor = {"node_id": line.node_id, "line": line.number, "text": line.text}
        if text.startswith("%%"):
            if text.startswith("%%{") and not text.endswith("}%%"):
                return {"code": "unsupported_multiline", "anchor": anchor}
            continue
        if _could_continue(text):
            return {"code": "unsupported_multiline", "anchor": anchor}
        statement = _statement(text)
        if statement is None or any(name in _CONTROL_WORDS for name, _ in statement[0]):
            uncertain.update(_uncertain_labels(text))
            append("issues", {"code": "unsupported_statement", "anchor": anchor})
            continue

        nodes, labels = statement
        for name, label in nodes:
            first.setdefault(name, anchor)
            if label is not None:
                declarations[name].setdefault(label, anchor)
        for offset, label in enumerate(labels):
            append("edges", {"id": identifier("mermaid-edge", line.node_id, offset),
                             "source_id": nodes[offset][0], "target_id": nodes[offset + 1][0],
                             "label": label, "anchor": anchor})

    conflicts = {}
    for name, anchor in first.items():
        choices = declarations[name]
        label, status = name, "id"
        if name in uncertain or len(choices) > 1:
            status = "ambiguous"
            for declaration in choices.values():
                conflicts[declaration["node_id"]] = declaration
        elif choices:
            (label, anchor), = choices.items()
            status = "explicit"
        append("nodes", {"id": name, "label": label, "label_status": status, "anchor": anchor})
    for anchor in conflicts.values():
        append("issues", {"code": "ambiguous_label", "anchor": anchor})
    graph["issues"].sort(key=lambda item: item["anchor"]["line"])


def mermaid_diagrams(source):
    """Yield one directed graph per closed top-level Mermaid flowchart fence.

    Graph IDs are header evidence IDs. A local name is unique only within
    its graph. The order of nodes is first mention and edges are in source
    order, including parallel edges, loops and each separate step in a chain.
    """
    for package_id, lines in _documents(source).items():
        for kind, block in _document_blocks(lines):
            if kind != "mermaid" or not block:
                continue
            header = block[0]
            chart = _CHART.fullmatch(header.text.strip())
            if not chart:
                continue
            graph = {"graph_id": header.node_id, "package_id": package_id, "direction": chart[1],
                     "header": {"node_id": header.node_id, "line": header.number, "text": header.text},
                     "nodes": [], "edges": [], "issues": []}
            try:
                issue = _diagram_rows(block[1:], graph)
            except _FormsTooLarge:
                issue = {"code": "projection_too_large", "anchor": graph["header"]}
            if issue:
                graph.update(nodes=[], edges=[], issues=[issue])
            yield graph
