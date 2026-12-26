# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded XML reading. Paths are exact identifiers, never XPath expressions."""
from collections import Counter
from pathlib import Path
import re
from xml.etree import ElementTree as ET

MAX_BYTES = 8 * 1024 * 1024
MAX_PROJECTION_BYTES = 16 * 1024 * 1024
_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


class ProjectionBudget:
    """Bound repeated field values and locators before accumulating an output."""

    def __init__(self):
        self.size = self.fields = 0

    def add(self, strings, *, separators=0):
        self.fields += 1
        self.size += separators + sum(len(s.encode("utf-8")) for s in strings)
        if self.size > MAX_PROJECTION_BYTES or self.fields > 100_000:
            raise ValueError("XML projection exceeds 16 MiB or 100,000 fields")


class _Builder(ET.TreeBuilder):
    def __init__(self):
        super().__init__()
        self.count = self.depth = self.expanded = 0

    def start(self, tag, attrs):
        self.count += 1
        self.depth += 1
        self.expanded += len(tag) + sum(map(len, attrs))
        if (self.count > 100_000 or self.depth > 128 or len(attrs) > 256 or self.expanded > MAX_BYTES
                or any(len(k) > 1024 for k in (tag, *attrs))):
            raise ValueError("XML exceeds the element, attribute, name or nesting limit")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)

    def doctype(self, name, pubid, system):
        raise ValueError("XML document type declarations and entities are not supported")


def xml_root(data):
    if type(data) is not bytes or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Supply a nonempty XML document of at most 8 MiB")
    try:
        # Expat's byte parser treats UTF8 differently from UTF-8. Decode
        # that alias strictly before invoking the same bounded builder.
        if re.match(rb"""(?:\xef\xbb\xbf)?<\?xml\s+[^?]*?\bencoding\s*=\s*(['"])utf8\1""", data, re.I):
            data = data.decode("utf-8-sig")
        return ET.fromstring(data, parser=ET.XMLParser(target=_Builder()))
    except (ET.ParseError, LookupError, UnicodeError) as exc:
        raise ValueError("Invalid XML document or unsupported encoding") from exc


def read_xml_bytes(path):
    with Path(path).open("rb") as source:
        return source.read(MAX_BYTES + 1)


def _walk(node, path, selected, wanted, visited, preserve=False):
    # A selected subtree includes its own mixed content, never the text
    # following the selected element in its parent.
    if len(path) > 8192:
        raise ValueError("XML path exceeds 8192 characters")
    if path in wanted:
        visited.add(path)
        selected = True
    preserve = node.get(_SPACE, "preserve" if preserve else "default") == "preserve"
    if selected:
        for key, value in sorted(node.attrib.items()):
            yield value, {"kind": "xml_attribute", "xml_path": path, "xml_attribute": key}
        if node.text and (node.text.strip() or preserve):
            yield node.text, {"kind": "xml_text", "xml_path": path}
        elif not len(node) and not node.attrib:
            yield "", {"kind": "xml_empty", "xml_path": path}
    counts = Counter()
    for child in node:
        counts[child.tag] += 1
        child_path = f"{path}/{child.tag}[{counts[child.tag]}]"
        yield from _walk(child, child_path, selected, wanted, visited, preserve)
        if selected and child.tail and (child.tail.strip() or preserve):
            yield child.tail, {"kind": "xml_tail", "xml_path": child_path}


def xml_fields(data, *, selectors=None):
    """Read ordered scalar fields or selected e-Gov / UK CLML provisions.

    Same-name sibling positions start at one. Namespace-qualified names
    retain the URI. For legislation a unit includes any parent lead-in.
    """
    if selectors is not None:
        if (type(selectors) is not list or not 1 <= len(selectors) <= 128
                or any(type(s) is not str or not 1 <= len(s) <= 8192 for s in selectors)
                or len(set(selectors)) != len(selectors)):
            raise ValueError("Use 1..128 distinct XML selectors")
        if not all(s.startswith("/") for s in selectors):
            from .legislation import extract_legislation

            law = extract_legislation(data, selectors=selectors)
            result = []
            for key, part in law["passages"].items():
                value = "\n".join(part["context"] + part["lines"])
                location = dict(kind="xml_provision", xml_selector=key, label=part["label"],
                                context_lines=len(part["context"]), has_children=part["has_children"],
                                revision=law["revision"], format=law["format"])
                result.append((value, location))
            return result
    root = xml_root(data)
    wanted, visited = set(selectors or ()), set()
    result, budget = [], ProjectionBudget()
    for value, location in _walk(root, f"/{root.tag}[1]", not wanted, wanted, visited):
        budget.add((value, *location.values()))
        result.append((value, location))
    if wanted != visited:
        raise ValueError("XML selection did not match every requested path")
    return result
