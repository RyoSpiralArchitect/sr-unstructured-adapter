"""Locate quotations in original evidence, with local addresses for numbered PDF blocks and cells."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .relation_semantics import resolve_text_selector


_NUMBER_CHARS = "0-9０-９一二三四五六七八九十百千万〇零"
_NUMBER = rf"[{_NUMBER_CHARS}]+"
# Match written line-leading markers. A printed line wrap alone is never a new provision.
_MARKER = re.compile(
    rf"^[ \t　]*(?:(?P<section>第{_NUMBER}条(?:の{_NUMBER})?(?=[ \t　（(]|$)|[0-9０-９]+[)）])"
    rf"|(?P<paragraph>[（(]{_NUMBER}[)）])|(?P<item>[ア-ン])(?=[ \t　]|$))", re.MULTILINE
)
_MARKER_V2 = re.compile(
    rf"^[ \t　]*(?:(?P<section>第{_NUMBER}条(?:の{_NUMBER})?(?![のにでをがはと{_NUMBER_CHARS}])|[0-9０-９]+[)）]"
    rf"|[0-9０-９]+[.．](?=[ \t　]|$))|(?P<paragraph>[（(]{_NUMBER}[)）])"
    rf"|(?P<item>[ア-ン])(?=[ \t　]|$))", re.MULTILINE
)
_JAPANESE = r"ぁ-ゖァ-ヺー一-鿿々〆"
_LAYOUT_GAP = re.compile(rf"(?<=[{_JAPANESE}])(?: |\r\n|\n|\r)(?=[{_JAPANESE}])")
PDF_LAYOUT_POLICY = "japanese_pdf_layout_v1"
PDF_LINE_SPACE_POLICY = "japanese_pdf_layout_v2"
_ITEM = re.compile(r"[ア-ン]")
_LIST_LEAD = re.compile(
    r"(?:^|(?<=[。\n]))[ \t　]*(?P<statement>(?:以下の|次の|下記の|次に掲げる)"
    r"[^。\n、]{1,80}(?:については|に関しては|は)[、，][^。]{1,300}。)"
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def pdf_layout_fold(text):
    return _LAYOUT_GAP.sub("", text)


def pdf_layout_offsets(text, start, end):
    """Map a half-open interval from the folded reading into the original."""
    raw_start, raw_end, removed = start, end, 0
    for gap in _LAYOUT_GAP.finditer(text):
        position = gap.start() - removed
        if position >= end:
            break
        width = len(gap[0])
        if position <= start:
            raw_start += width
        raw_end += width
        removed += width
    return raw_start, raw_end


def pdf_layout_quote(text, requested, occurrence, *, allow_line_space=False):
    """Recover a unique original substring through supported Japanese layout gaps."""
    if occurrence != 0 or not requested or requested in text:
        return None
    needle = pdf_layout_fold(requested)
    compact = pdf_layout_fold(text)
    start = compact.find(needle)
    if start == -1 or compact.find(needle, start + 1) != -1:
        return None
    raw_start, raw_end = pdf_layout_offsets(text, start, start + len(needle))
    original = text[raw_start:raw_end]
    # Folded matching alone could add a space or alter whitespace. Allow only
    # omissions and, with v2, a single space in place of an original line ending.
    previous = consumed = 0
    for gap in _LAYOUT_GAP.finditer(original):
        segment = original[previous:gap.start()]
        if not requested.startswith(segment, consumed):
            return None
        consumed += len(segment)
        if requested.startswith(gap[0], consumed):
            consumed += len(gap[0])
        elif allow_line_space and gap[0] != " " and requested.startswith(" ", consumed):
            consumed += 1
        previous = gap.end()
    if original[previous:] != requested[consumed:]:
        return None
    # Preserve the location of the unique folded match even when an identical
    # raw substring elsewhere has different layout gaps just outside its span.
    prior = 0
    offset = text.find(original)
    while 0 <= offset < raw_start:
        prior += 1
        offset = text.find(original, offset + 1)
    return original, prior


@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    start: int
    location: dict
    json_string: bool = False

    def wire(self):
        return {"id": self.id, "text": self.text, **self.location}

    def encoded(self, text):
        return _json(text)[1:-1] if self.json_string else text

    def select(self, reading, exact, occurrence):
        selector = {"kind": "text", "exact": exact, "occurrence": occurrence}
        span = resolve_text_selector(self.text, selector)
        return self.select_span(reading, span["start"], span["end"])

    def select_span(self, reading, left, right):
        start = self.start + len(self.encoded(self.text[:left]))
        raw = self.encoded(self.text[left:right])
        if reading[start:start + len(raw)] != raw:
            raise ValueError("Passage differs from saved source reading")
        # Occurrences in a cell/block are local; the overlay selector is relative
        # to the complete saved row/page. Count overlaps before this exact start.
        previous = 0
        offset = reading.find(raw)
        while 0 <= offset < start:
            previous += 1
            offset = reading.find(raw, offset + 1)
        return {"kind": "text", "exact": raw, "occurrence": previous}

    def locate(self, reading, start, end):
        """Translate a stored interval to decoded cell or block coordinates."""
        if not self.start <= start < end <= self.start + len(self.encoded(self.text)):
            return None
        prefix = reading[self.start:start]
        quote = reading[start:end]
        if self.json_string:
            try:
                prefix = json.loads('"' + prefix + '"')
                quote = json.loads('"' + quote + '"')
            except ValueError:
                return None  # An arbitrary explicit overlay may select only part of an escape.
        return {"passage": self.id, **self.location, "exact": quote,
                "start": len(prefix), "end": len(prefix) + len(quote)}


def _blocks(text, legacy):
    positions = [(0, ())]
    section = paragraph = ()
    pattern = _MARKER if legacy else _MARKER_V2
    for match in pattern.finditer(text):
        marker = match[match.lastgroup]
        if match.lastgroup == "section":
            section, paragraph = (marker,), ()
            headings = section
        elif match.lastgroup == "paragraph":
            paragraph = (marker,)
            headings = section + paragraph
        else:
            headings = section + paragraph + (marker,)
        positions.append((match.start(), headings))
    positions.append((len(text), ()))
    blocks = []
    for (start, markers), (end, _) in zip(positions, positions[1:]):
        if text[start:end].strip():
            blocks.append(Passage(f"b{len(blocks) + 1}", text[start:end], start, {"markers": list(markers)}))
    return blocks


def _cells(text, kind):
    # The native readers serialize each row with this compact JSON encoding.
    # Check the representation before assigning offsets into an archived row.
    row = json.loads(text)
    if list(row) != ["cells"] or _json(row) != text:
        raise ValueError("Unexpected saved tabular row representation")
    start = len('{"cells":[')
    result = []
    for cell in row["cells"]:
        position = start + 1
        for key, value in cell.items():
            position += len(_json(key)) + 1
            if key == "value" and value:
                if kind == "xlsx":
                    name, location = cell["ref"], {"cell": cell["ref"], "cell_type": cell["type"]}
                else:
                    name = f'c{cell["column"]}'
                    location = {"column": cell["column"], "header": cell["header"]}
                result.append(Passage(name, value, position + 1, location, json_string=True))
            position += len(_json(value)) + 1
        start += len(_json(cell)) + 1
    return result


def numbered_pdf(record, *, legacy=False):
    kind = record.get("source_kind")
    return kind == "pdf" or (not legacy and kind == "ocr_page" and record.get("grounding") == "source_text")


def _lead_statements(block, marker):
    if marker is None:
        return []
    # The lead can start after the written number on the same line.
    start = marker.end()
    return [(start + m.start("statement"), start + m.end("statement"))
            for m in _LIST_LEAD.finditer(block.text[start:])]


def pdf_enumerations(blocks, *, nested=False, unresolved_items=None):
    """Find explicit enumerations under concrete parent blocks in source order."""
    groups = {}
    parent = section = None
    leads = section_leads = []
    nested_child = False
    for block in blocks:
        markers = block.location["markers"]
        if markers and _ITEM.fullmatch(markers[-1]):
            if (len(leads) == 1 or (nested and (leads or nested_child))) and markers[:-1] == parent.location["markers"]:
                groups.setdefault(parent.id, {"leads": leads, "items": []})["items"].append(block)
            continue
        marker = _MARKER_V2.match(block.text) if markers else None
        leads = _lead_statements(block, marker)
        if nested and leads:
            groups[block.id] = {"leads": leads, "items": []}
        nested_child = False
        if nested and marker is not None:
            if marker.lastgroup == "section":
                section, section_leads = block, leads
            elif (marker.lastgroup == "paragraph" and section_leads
                  and markers[:-1] == section.location["markers"]):
                groups.setdefault(section.id, {"leads": section_leads, "items": []})["items"].append(block)
                nested_child = True
        parent = block
    result = {}
    unresolved = []
    for parent_id, group in groups.items():
        items = group["items"]
        lead = group["leads"][0] if len(group["leads"]) == 1 else None
        unique = len({item.location["markers"][-1] for item in items}) == len(items)
        same_level = len({len(item.location["markers"]) for item in items}) == 1
        if lead is not None and unique and (not nested or same_level):
            result[parent_id] = (lead, [item.id for item in items])
        elif nested:
            result[parent_id] = (lead, [])
            unresolved.extend(item.id for item in items)
    if unresolved_items is not None:
        while unresolved:
            child = unresolved.pop()
            if child not in unresolved_items:
                unresolved_items.add(child)
                unresolved.extend(item.id for item in groups.get(child, {}).get("items", []))
    return result


def passages(record, table, *, legacy=False):
    if table not in ("evidence", "items"):
        return []
    text = record.get("text" if table == "evidence" else "label")
    if not text:
        return []
    kind = record.get("source_kind")
    if kind in ("xlsx", "csv"):
        return _cells(text, kind)
    if numbered_pdf(record, legacy=legacy):
        return _blocks(text, legacy)
    return [Passage("text", text, 0, {})]
