"""Read source-local Markdown syntax over immutable narrative evidence lines.

Only data rows of explicit pipe tables and whole directed-edge statements in
closed Mermaid flowchart fences receive metadata. All references point to the
original evidence rows, including header and node-label declarations. If
annotations exceed 256 KiB for a document, its representation falls back to
the original source lines.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from .tables import canonical_json


@dataclass(frozen=True)
class _Line:
    number: int
    text: str
    node_id: str


class _FormsTooLarge(Exception):
    pass


class _DocumentForms:
    def __init__(self):
        self.rows = {}
        self.remaining = 256 * 1024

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
_QUOTE = re.compile(r" {0,3}> ?")
_LIST = re.compile(r" {0,3}(?:[-+*]|[0-9]{1,9}[.)]) +")
_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_PIPE_TOKENS = re.compile(r"\\[\\|]|\||[^\\|]+|\\")
_DELIMITER = re.compile(r":?-+:?")


def _pipe_cells(text):
    if text.startswith("    ") or text.lstrip(" ").startswith("\t") or _HEADING.match(text):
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
_CHART = re.compile(r"(?:flowchart|graph)\s+(?:TD|TB|BT|LR|RL)\s*;?")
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
_MERMAID_TOKENS = re.compile(r'"[^"]*"|\|[^|]*\||(?P<node>\w+(?:-\w+)*)|[\[({\])}]')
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
        statement = _statement(text)
        if statement is None:
            # An unsupported multiline label, description or directive could
            # contain arrow-looking lines. Leave this fence entirely as source.
            if (text.count('"') % 2 or any(text.count(left) != text.count(right)
                                            for left, right in (("[", "]"), ("{", "}"), ("(", ")")))):
                return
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


_RAW_HTML = re.compile(r"<(pre|script|style|textarea)(?=[\s>]|$)", re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?=[\s/>]|$)")


def _html_terminator(text):
    # Raw HTML and comments can contain complete examples of Markdown syntax.
    # Ordinary HTML block tags extend to a blank physical line.
    raw = _RAW_HTML.match(text)
    if raw:
        return f"</{raw[1].lower()}>"
    if "<!--" in text:
        return "-->"
    if text.startswith("<![CDATA["):
        return "]]>"
    if text.startswith("<?"):
        return "?>"
    if text.startswith("<!"):
        return ">"
    if _HTML_TAG.match(text):
        return ""
    return None


def _document_forms(lines, forms):
    prose, diagram = [], []
    marker, mermaid = None, False
    # A quote continues with a quote marker; a list item continues at its
    # content indentation. A fence ends when any enclosing container ends.
    containers = []
    html_end = None
    previous = 0
    for line in lines:
        text = line.text.expandtabs(4)
        gap = line.number > previous + 1
        previous = line.number
        pos = 0
        for depth, indent in enumerate(containers):
            if indent is None:
                quote = _QUOTE.match(text, pos)
                if quote and not gap:
                    pos = quote.end()
                    continue
            elif text.startswith(" " * indent, pos):
                pos += indent
                continue
            del containers[depth:]
            marker = None
            break
        if marker is not None:
            fence = _FENCE.fullmatch(text, pos)
            if fence and fence[1].startswith(marker) and not fence[2].strip():
                if mermaid:
                    _mermaid_forms(diagram, forms)
                diagram = []
                marker = None
            elif mermaid:
                diagram.append(line)
            continue
        if html_end == "" and gap:
            html_end = None
        if html_end is not None:
            if html_end and html_end in text.lower():
                html_end = None
            continue
        while True:
            quote = _QUOTE.match(text, pos)
            item = _LIST.match(text, pos)
            if quote:
                containers.append(None)
                pos = quote.end()
            elif item:
                # A table delimiter such as "- | -" takes precedence over
                # a new list when it immediately follows a matching header.
                if (not containers and prose and line.number == prose[-1].number + 1
                        and text[pos:].startswith("-")):
                    cells = _pipe_cells(line.text)
                    headings = _pipe_cells(prose[-1].text)
                    if cells and headings and len(cells) == len(headings) and all(_DELIMITER.fullmatch(c) for c in cells):
                        break
                containers.append(item.end() - pos)
                pos = item.end()
            else:
                break
        if not containers:
            html_end = _html_terminator(text.lstrip())
            if html_end is not None:
                if html_end and html_end in text.lower():
                    html_end = None
                continue
        fence = _FENCE.fullmatch(text, pos)
        if fence and not (fence[1][0] == "`" and "`" in fence[2]):
            _table_forms(prose, forms)
            prose = []
            marker = fence[1]
            mermaid = not containers and fence[2].strip().casefold() == "mermaid"
        elif not containers:
            prose.append(line)
    _table_forms(prose, forms)


def markdown_forms(source, *, references=None):
    """Map original evidence node IDs to syntax. Optionally alias nested references."""
    if not source.narrative:
        return {}
    packages = {pid for pid, origin in source.sources.items() if origin["source_name"].lower().endswith((".md", ".txt"))}
    documents = defaultdict(list)
    for row in source.rows["evidence"]:
        if (row["package_id"] in packages and row["source_kind"] == "text"
                and row["line_start"] is not None and row["line_start"] == row["line_end"]):
            node_id = source.node_id("evidence", row)
            documents[row["package_id"]].append(_Line(row["line_start"], row["text"], node_id))
    forms = {}
    for lines in documents.values():
        document = _DocumentForms()
        try:
            _document_forms(sorted(lines, key=lambda line: line.number), document)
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
