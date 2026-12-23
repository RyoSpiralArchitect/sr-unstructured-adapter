"""Locate quotations in original evidence, with local addresses for numbered PDF blocks and cells."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
from unicodedata import category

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
_HORIZONTAL = r"[ \t　]"
_LEAD_WRAP = rf"(?:\r\n|[\r\n]){_HORIZONTAL}*(?=[^\W_]|[、，])"
_OPTIONAL_LEAD_WRAP = rf"(?:{_HORIZONTAL}*{_LEAD_WRAP})?"


def _list_phrases(*phrases):
    return "(?:" + "|".join(_OPTIONAL_LEAD_WRAP.join(phrase) for phrase in phrases) + ")"


_EXPLICIT_LEAD_PREFIX = _list_phrases("以下の", "下記の", "次に掲げる", "次の各")
_POSSIBLE_LEAD_PREFIX = _list_phrases("次の")
_LEAD_SUFFIX = _list_phrases("については", "に関しては", "は")
_LIST_LEAD = re.compile(
    rf"(?:^|(?<=[。\n\r])){_HORIZONTAL}*(?P<statement>"
    rf"(?:(?P<explicit>{_EXPLICIT_LEAD_PREFIX})|{_POSSIBLE_LEAD_PREFIX})"
    rf"(?:[^。\n\r、，]|{_LEAD_WRAP}){{1,80}}{_LEAD_SUFFIX}{_OPTIONAL_LEAD_WRAP}[、，][^。]{{1,300}}。)"
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def pdf_marker_end(text):
    """Skip only a printed marker at the start of a numbered block."""
    marker = _MARKER_V2.match(text)
    return marker.end() if marker else 0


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


@dataclass(frozen=True)
class PdfEnumeration:
    leads: tuple[tuple[int, int], ...]
    items: tuple[str, ...]
    resolved: bool


def pdf_list_leads(block, marker, *, with_items):
    """Find original lead intervals, requiring explicit wording when no items were read."""
    if marker is None:
        return ()
    # A lead can begin on the same line as the marker.
    start = marker.end()
    return tuple((start + match.start("statement"), start + match.end("statement"))
                 for match in _LIST_LEAD.finditer(block.text[start:])
                 if with_items or match["explicit"] is not None)


def pdf_enumeration_candidates(blocks, *, nested=False, unresolved_items=None):
    """Retain identified lead spans even when the item links are unresolved."""
    groups = {}
    parent = section = None
    for block in blocks:
        markers = block.location["markers"]
        if markers and _ITEM.fullmatch(markers[-1]):
            if parent is not None and parent.id in groups and markers[:-1] == parent.location["markers"]:
                groups[parent.id][2].append(block)
            continue
        parent = block
        marker = _MARKER_V2.match(block.text) if markers else None
        if marker is not None:
            groups[parent.id] = (block, marker, [])
            if nested and marker.lastgroup == "section":
                section = block
            elif (nested and marker.lastgroup == "paragraph" and section is not None
                  and markers[:-1] == section.location["markers"]):
                groups[section.id][2].append(block)
    candidates = {}
    nested_paragraphs = set()
    for parent_id, (block, marker, items) in groups.items():
        leads = pdf_list_leads(block, marker, with_items=bool(items))
        # Physical children prevent a linked paragraph with an unreadable lead
        # from being treated as a terminal item.
        if not leads and (parent_id not in nested_paragraphs or not items):
            continue
        if nested and marker.lastgroup == "section":
            nested_paragraphs.update(item.id for item in items if item.id in groups)
        labels = {item.location["markers"][-1] for item in items}
        same_level = len({len(item.location["markers"]) for item in items}) == 1
        resolved = len(leads) == 1 and bool(items) and len(labels) == len(items) and (not nested or same_level)
        candidates[parent_id] = PdfEnumeration(leads, tuple(item.id for item in items), resolved)
    if unresolved_items is not None:
        unresolved = [item for candidate in candidates.values() if not candidate.resolved for item in candidate.items]
        while unresolved:
            child = unresolved.pop()
            if child not in unresolved_items:
                unresolved_items.add(child)
                if child in candidates:
                    unresolved.extend(candidates[child].items)
    return candidates


def pdf_enumerations(blocks, *, nested=False, unresolved_items=None):
    """Present direct list links, including unresolved branches in nested lists."""
    return {
        parent_id: (candidate.leads[0] if len(candidate.leads) == 1 else None,
                    list(candidate.items) if candidate.resolved else [])
        for parent_id, candidate in pdf_enumeration_candidates(
            blocks, nested=nested, unresolved_items=unresolved_items,
        ).items()
        if nested or candidate.resolved
    }


def pdf_item_has_content(passage, start, end):
    """Require item text or a meaningful symbol beyond its printed marker."""
    marker = _MARKER_V2.match(passage.text)
    if marker is None or marker.lastgroup not in ("item", "paragraph"):
        return False
    start = max(start - passage.start, marker.end())
    end -= passage.start
    return any(category(character)[0] in "LNS" for character in passage.text[start:end])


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
