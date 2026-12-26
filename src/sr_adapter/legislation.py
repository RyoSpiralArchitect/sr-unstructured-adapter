"""Extract scoped passages from e-Gov v2 and UK primary legislation XML.

These are explicit locators, not a translation or a legal interpretation.
Text runs retain their document order, including provisos and list lead-ins.
"""
import re

from .knowledge import sha256
from .tables import canonical_json
from .xml_source import MAX_BYTES, ProjectionBudget, xml_root

_UK = "{http://www.legislation.gov.uk/namespaces/legislation}"
_DC = "{http://purl.org/dc/elements/1.1/}"


def _one(elements, description):
    if len(elements) != 1:
        raise ValueError(f"Missing or ambiguous {description}")
    return elements[0]


def _text(node):
    value = " ".join("".join(node.itertext()).split())
    if not value:
        raise ValueError("Empty legislation text")
    return value


def _sentences(container):
    # Columns and tables have their own scope. Returning only a neighbouring
    # Sentence could change the meaning of a condition.
    if any(child.tag != "Sentence" for child in container):
        raise ValueError("Expected plain sentence runs in this e-Gov passage")
    return [_text(v) for v in container]


def _require_visible(nodes, parents):
    """Check the selected subtree and its ancestors, never unrelated siblings."""
    checked = set()

    def check(tag):
        if any(tag.get(k, "false").strip() not in ("0", "false") for k in ("Hide", "Delete")):
            raise ValueError("Unavailable legislation passage")

    for node in nodes:
        for tag in node.iter():
            check(tag)
        while node in parents and node not in checked:
            checked.add(node)
            node = parents[node]
            check(node)


def _jp(root, selectors):
    main = _one(root.findall("./law_full_text/Law/LawBody/MainProvision"), "main provision")
    title = _text(_one(root.findall("revision_info/law_title"), "law title"))
    revision = _text(_one(root.findall("revision_info/law_revision_id"), "revision"))
    parents = {child: node for node in root.iter() for child in node}
    passages, budget = {}, ProjectionBudget()
    for locator in selectors:
        match = re.fullmatch(r"article-(\d+(?:_\d+)*)-(\d+)(?:-(\d+(?:_\d+)*))?", locator)
        if not match:
            raise ValueError("Use article-N-P or article-N-P-I for e-Gov main provisions")
        article, paragraph, item = match.groups()
        art = _one(main.findall(f'.//Article[@Num="{article}"]'), "main article")
        para = _one(art.findall(f'Paragraph[@Num="{paragraph}"]'), "paragraph")
        lead = _one(para.findall("ParagraphSentence"), "paragraph lead")
        lines = _sentences(lead)
        heading = _one(art.findall("ArticleTitle"), "article title")
        selected = [heading, lead]
        label = _text(heading) + f" 第{paragraph}項"
        context = []
        if item:
            entry = _one(para.findall(f'Item[@Num="{item}"]'), "item")
            body = _one(entry.findall("ItemSentence"), "item text")
            selected.append(body)
            context, lines = lines, _sentences(body)
            label += f" 第{item}号"
            parts = entry
        else:
            parts = para
        _require_visible(selected, parents)
        if not lines or (item and not context):
            raise ValueError("Unavailable legislation passage")
        # Lead-ins may be repeated for every selected child. Charge each
        # copy here, before constructing the archive or its canonical JSON.
        budget.add((locator, label, revision, "xml_provision", "egov-v2", *context, *lines),
                   separators=len(context) + len(lines) - 1)
        passages[locator] = {"label": label, "context": context, "lines": lines,
                             "has_children": any(c.tag == "Item" or c.tag.startswith("Subitem") for c in parts)}
    return {"format": "egov-v2", "language": "ja", "title": title, "revision": revision, "passages": passages}


def _lead(para):
    lines, nested = [], False
    for node in para:
        if node.tag == _UK+"Text" and not nested:
            lines.append(_text(node))
        elif node.tag in (_UK+"P3", _UK+"P4", _UK+"OrderedList", _UK+"UnorderedList"):
            nested = True
        else:
            raise ValueError("Unsupported or interleaved UK provision text")
    return lines, nested


def _uk(root, selectors):
    body = _one(root.findall(f"{_UK}Primary/{_UK}Body"), "UK primary legislation body")
    title = _text(_one(root.findall(".//"+_DC+"title"), "title"))
    revision = root.get("RestrictStartDate")
    if not revision:
        raise ValueError("Missing UK revision start")
    parents = {child: node for node in body.iter() for child in node}
    passages, budget = {}, ProjectionBudget()
    for locator in selectors:
        if not re.fullmatch(r"(?:section|term)-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", locator):
            raise ValueError("Use an exact numbered UK provision or defined term ID")
        unit = _one([node for node in body.iter() if node.get("id") == locator], "UK locator")
        context = []
        if unit.tag == _UK+"Term":
            container = parents[unit]
            while container.tag != _UK+"ListItem":
                if container not in parents:
                    raise ValueError("The defined term must be in a list item")
                container = parents[container]
            label = _text(unit)
            if (len(container.findall(".//"+_UK+"Term")) != 1
                    or len(container.findall(_UK+"Para")) != 1):
                raise ValueError("Ambiguous UK defined term")
            lines = [_text(e) for e in container.iter(_UK+"Text")]
            nested = any(e.tag in (_UK+"OrderedList", _UK+"UnorderedList") for e in container.iter())
        elif unit.tag in (_UK+"P2", _UK+"P3"):
            level = unit.tag[len(_UK):]
            para = _one(unit.findall(_UK+level+"para"), "provision text")
            lines, nested = _lead(para)
            label = locator
            if level == "P3":
                context, _ = _lead(parents[unit])
                if not context or parents[unit].tag != _UK+"P2para":
                    raise ValueError("Missing parent lead-in")
        else:
            raise ValueError("Only numbered P2/P3 provisions and defined terms are supported")
        if not lines:
            raise ValueError("Empty UK provision")
        # Lead-ins may be repeated for every selected child. Charge each
        # copy here, before constructing the archive or its canonical JSON.
        budget.add((locator, label, revision, "xml_provision", "uk-clml", *context, *lines),
                   separators=len(context) + len(lines) - 1)
        passages[locator] = {"label": label, "context": context, "lines": lines, "has_children": nested}
    return {"format": "uk-clml", "language": _text(_one(root.findall(".//"+_DC+"language"), "language")),
            "title": title, "revision": revision, "passages": passages}


def extract_legislation(data, *, selectors):
    """Select numbered text on a pinned XML document, retaining its identity.

    Request a particular Japanese item or UK P3 rather than treating a
    parent's lead-in as its list. Ordered lists inside a UK defined term
    are returned as successive text lines. Read the source for other markup.
    """
    if type(data) is not bytes or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Supply up to 8 MiB of UTF-8 legislation XML")
    if (type(selectors) is not list or not 1 <= len(selectors) <= 128 or
            any(type(k) is not str or not 1 <= len(k) <= 120 for k in selectors)
            or len(set(selectors)) != len(selectors)):
        raise ValueError("Use 1..128 unique passage locators")
    text = data.decode("utf-8-sig")
    encoding = re.match(r"""<\?xml\s+[^?]*?encoding\s*=\s*['"]([^'"]+)""", text, re.I)
    if (encoding and encoding[1].lower() not in {"utf-8", "utf8"}) or "\0" in text or re.search(
            r"<!\s*(?:DOCTYPE|ENTITY)", text, re.I):
        raise ValueError("Only plain legislation XML without DTDs is supported")
    root = xml_root(data)
    if root.tag == "law_data_response":
        result = _jp(root, sorted(selectors))
    elif root.tag == _UK+"Legislation":
        result = _uk(root, sorted(selectors))
    else:
        raise ValueError("Unsupported legislation document")
    result.update(source_sha256=sha256(data), profile="legislation_passages/1")
    return {**result, "selection_id": sha256(canonical_json(result))}
