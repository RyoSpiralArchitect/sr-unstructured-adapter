# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read populated worksheet rows without expanding worksheet dimensions or evaluating formulas."""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, time, timedelta

from openpyxl.styles.numbers import BUILTIN_FORMATS
from openpyxl.utils.cell import column_index_from_string, get_column_letter
from openpyxl.utils.datetime import MAC_EPOCH, WINDOWS_EPOCH, from_excel

from .relation_sources import (_CONTENT_TYPES, _MAX_TEXT_BYTES, _MAX_UNITS, _R, _is_relationship,
                               _relationships, _xml, _zip_parts)


_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_STRICT_S = "{http://purl.oclc.org/ooxml/spreadsheetml/main}"
_WORKBOOK_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
_COORDINATE = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")
_STRING_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_FORMAT_LITERALS = re.compile(r'"[^"]*"|\\.')
_TIME_FIELDS = re.compile(r"am/pm|a/p|\[(?:hh?|mm?|ss?)\]|y+|m+|d+|h+|s+|\.0+")
_CLOCK = r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]+)?)?"
_ZONE = r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
_ISO_CELL = re.compile(rf"(?:(?P<date>[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})(?:T(?P<clock>{_CLOCK}){_ZONE})?|{_CLOCK}{_ZONE})")
_ISO_ELAPSED = re.compile(r"PT(?=[0-9])(?:[0-9]+H)?(?:[0-9]+M)?(?:[0-9]+(?:\.[0-9]+)?S)?")


def _part(data, name):
    root = _xml(data)
    if root.tag == _STRICT_S + name:
        for node in root.iter():
            if node.tag.startswith(_STRICT_S):
                node.tag = _S + node.tag[len(_STRICT_S):]
    if root.tag != _S + name:
        raise ValueError(f"Invalid XLSX {name} part")
    return root


def _index(raw, limit):
    if not raw or not raw.isascii() or not raw.isdigit() or len(raw) > 10 or int(raw) >= limit:
        raise ValueError("Invalid XLSX index or coordinate")
    return int(raw)


def _cell_text(text, legacy):
    if legacy or "_x" not in text:
        return text
    # One pass preserves a literal token: _x005F_x000D_ becomes _x000D_.
    decoded = _STRING_ESCAPE.sub(lambda m: chr(int(m[1], 16)), text)
    if any("\ud800" <= char <= "\udfff" for char in decoded):
        decoded = decoded.encode("utf-16-le", errors="surrogatepass").decode("utf-16-le")
    return decoded


def _rich_text(node, legacy):
    # Retain text run order. Phonetic guides are annotations, not cell values.
    pieces = []
    for child in node:
        if child.tag == _S + "t":
            pieces.append(_cell_text(child.text or "", legacy))
        elif child.tag == _S + "r":
            pieces.extend(_cell_text(t.text or "", legacy) for t in child.findall(_S + "t"))
    return "".join(pieces)


def _styles(root):
    custom = {int(fmt.attrib["numFmtId"]): fmt.attrib["formatCode"]
              for fmt in root.findall(f"{_S}numFmts/{_S}numFmt")}
    styles = []
    for xf in root.findall(f"{_S}cellXfs/{_S}xf"):
        num = int(xf.get("numFmtId", "0"))
        styles.append(custom.get(num, BUILTIN_FORMATS.get(num)))
    return styles or ["General"]


def _temporal(value):
    if isinstance(value, timedelta):
        return "duration", str(value)
    if isinstance(value, datetime):
        return "datetime", value.isoformat()
    return ("time" if isinstance(value, time) else "date"), value.isoformat()


def _temporal_format(fmt):
    """Classify simple Excel date/clock fields. Preserve other formats as authored numbers."""
    if not fmt or len(fmt) > 255:
        return None
    pattern = _FORMAT_LITERALS.sub(" ", fmt.lower())
    if _TIME_FIELDS.sub("", pattern).strip(" .,:/-年月日時分秒"):
        return None  # Includes conditional or multiple sections and unsupported directives.
    fields = _TIME_FIELDS.findall(pattern)
    elapsed = any(field.startswith("[") for field in fields)
    calendar = clock = False
    for index, field in enumerate(fields):
        if field.startswith(("d", "y")):
            calendar = True
        elif field.startswith("m"):
            # Excel m/mm is minutes after hours or before seconds, otherwise it is a month.
            after_hour = index > 0 and fields[index - 1].strip("[]").startswith("h")
            before_second = index + 1 < len(fields) and fields[index + 1].strip("[]").startswith("s")
            if len(field) <= 2 and (after_hour or before_second):
                clock = True
            else:
                calendar = True
        elif field.startswith(("h", "s")):
            clock = True
    if elapsed:
        return None if calendar else "duration"
    if calendar:
        return "datetime" if clock else "date"
    return "time" if clock else None


def _iso_cell(value):
    # Textual values are already authored ISO strings. Keep the complete lexeme,
    # including zone and fractional precision, after validating the supported form.
    if _ISO_ELAPSED.fullmatch(value):
        return {"type": "duration", "value": value}
    match = _ISO_CELL.fullmatch(value)
    if match is None:
        raise ValueError("Invalid ISO date or time in XLSX cell")
    kind = "time"
    if match["date"]:
        date.fromisoformat(match["date"])  # Reject impossible calendar dates.
        kind = "datetime" if match["clock"] else "date"
    return {"type": kind, "value": value}


def _number(value, fmt, epoch):
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError
        display = _temporal_format(fmt)
        if display is None:
            return {"type": "number", "value": value, **({"number_format": fmt} if fmt not in (None, "General") else {})}
        elapsed = display == "duration"
        # Serial 60 is a fictitious February 29, and day zero has no Gregorian
        # date in the Windows epoch. Do not invent a calendar date in those cases.
        if epoch == WINDOWS_EPOCH and not elapsed and display != "time" and (0 <= numeric < 1 or 60 <= numeric < 61):
            return {"type": "number", "value": value, "number_format": fmt}
        parsed = from_excel(numeric, epoch, timedelta=elapsed)
        if isinstance(parsed, time) and display in ("date", "datetime"):
            parsed = datetime.combine(epoch.date(), parsed)
        if isinstance(parsed, datetime):
            if display == "time":
                parsed = parsed.time()
            elif display == "date":
                parsed = parsed.date()
        typ, normalized = _temporal(parsed)
        return {"type": typ, "value": normalized, "serial": value, "number_format": fmt}
    except (OverflowError, ValueError) as exc:
        raise ValueError("Invalid numeric or calendar value in XLSX cell") from exc


def _value(cell, strings, styles, epoch, legacy):
    formula = cell.find(_S + "f")
    if formula is not None:
        if not legacy and formula.get("t") in ("array", "dataTable"):
            ref = formula.get("ref", "")
            if not ref or ref not in (cell.get("r"), f"{cell.get('r')}:{cell.get('r')}"):
                raise ValueError("XLSX multi-cell formula result ranges are unsupported")
        if not formula.text:
            raise ValueError("XLSX formula cell has no authored formula text (shared followers and data tables are unsupported)")
        return {"type": "formula", "value": "=" + formula.text}
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        inline = cell.find(_S + "is")
        value = _rich_text(inline, legacy) if inline is not None else ""
        return {"type": "string", "value": value} if value else None
    raw = cell.findtext(_S + "v")
    if raw is None or raw == "":
        return None
    if kind == "s":
        value = strings[_index(raw, len(strings))]
        return {"type": "string", "value": value} if value else None
    if kind == "n":
        return _number(raw, styles[_index(cell.get("s", "0"), len(styles))], epoch)
    if kind == "b" and raw in ("0", "1", "true", "false"):
        return {"type": "boolean", "value": "true" if raw in ("1", "true") else "false"}
    if kind == "d":
        return _iso_cell(raw)
    if kind in ("e", "str"):
        return {"type": "error" if kind == "e" else "string", "value": _cell_text(raw, legacy) if kind == "str" else raw}
    raise ValueError("Unsupported XLSX cell value type")


def _worksheet(root, location, strings, styles, epoch, units, legacy):
    sheet_data = root.find(_S + "sheetData")
    if sheet_data is None:
        raise ValueError("XLSX worksheet has no sheetData")
    previous_row = 0
    for row in sheet_data.findall(_S + "row"):
        number = _index(row.get("r", str(previous_row + 1)), 1048577)
        if number <= previous_row:
            raise ValueError("XLSX rows must have unique increasing coordinates")
        previous_row = number
        column = 0
        cells = []
        remaining = _MAX_TEXT_BYTES - units.text_bytes
        for cell in row.findall(_S + "c"):
            ref = cell.get("r")
            if ref is None:
                column += 1
                if column > 16384:
                    raise ValueError("XLSX column out of range")
                ref = get_column_letter(column) + str(number)
            else:
                match = _COORDINATE.fullmatch(ref)
                if not match or int(match[2]) != number:
                    raise ValueError("Invalid XLSX cell coordinate for this row")
                next_column = column_index_from_string(match[1])
                if not column < next_column <= 16384:
                    raise ValueError("XLSX cells must have unique increasing coordinates within columns A..XFD")
                column = next_column
            value = _value(cell, strings, styles, epoch, legacy)
            if value is None:
                continue
            # Shared strings and formats can be reused thousands of times in one row.
            item = json.dumps({"ref": ref, **value}, ensure_ascii=False, separators=(",", ":"))
            remaining -= len(item.encode("utf-8")) + 1
            if remaining < 0:
                raise ValueError("XLSX source exceeds 64 KiB of extracted UTF-8 text")
            cells.append(item)
        if cells:
            units.add('{"cells":[' + ",".join(cells) + "]}",
                      {**location, "row": number})


def _read_workbook(data, units, legacy):
    parts = _zip_parts(data)
    links = _relationships(parts, allow_external_hyperlinks=True)
    names = [target for kind, target in links.get("", {}).values() if _is_relationship(kind, "officeDocument")]
    if len(names) != 1 or "[Content_Types].xml" not in parts:
        raise ValueError("XLSX requires one workbook and content types")
    name, = names
    types = _xml(parts["[Content_Types].xml"])
    if types.tag != "{" + _CONTENT_TYPES + "}Types" or not any(
        o.get("PartName") == "/" + name and o.get("ContentType") == _WORKBOOK_TYPE for o in types
    ):
        raise ValueError("Unsupported XLSX workbook content type")
    workbook = _part(parts[name], "workbook")
    related = links.get(name, {})
    strings, styles = [], ["General"]
    for role in ("sharedStrings", "styles"):
        matches = [target for kind, target in related.values() if _is_relationship(kind, role)]
        if len(matches) > 1:
            raise ValueError(f"Duplicate XLSX {role} part")
        if matches:
            if role == "styles":
                styles = _styles(_part(parts[matches[0]], "styleSheet"))
            else:
                strings = [_rich_text(si, legacy) for si in _part(parts[matches[0]], "sst").findall(_S + "si")]
    properties = workbook.find(_S + "workbookPr")
    epoch = MAC_EPOCH if properties is not None and properties.get("date1904") in ("1", "true") else WINDOWS_EPOCH
    sheet_list = workbook.findall(f"{_S}sheets/{_S}sheet")
    if not 1 <= len(sheet_list) <= _MAX_UNITS:
        raise ValueError("XLSX must contain between 1 and 500 sheets")
    seen_names, seen_parts = set(), set()
    for index, sheet in enumerate(sheet_list, 1):
        title = sheet.get("name", "")
        state = sheet.get("state", "visible")
        linked = related.get(sheet.get("{" + _R + "}id"))
        if not 1 <= len(title) <= 31 or title.casefold() in seen_names or state not in ("visible", "hidden", "veryHidden"):
            raise ValueError("Invalid or duplicate XLSX sheet name or visibility")
        if not linked or linked[1] in seen_parts:
            raise ValueError("Missing or repeated XLSX sheet relationship")
        seen_names.add(title.casefold())
        seen_parts.add(linked[1])
        if _is_relationship(linked[0], "chartsheet"):
            units.warn("XLSX chart sheets contain no extracted worksheet rows.")
            continue
        if not _is_relationship(linked[0], "worksheet"):
            raise ValueError("Unsupported XLSX sheet relationship")
        _worksheet(_part(parts[linked[1]], "worksheet"), {
            "kind": "xlsx", "sheet": index, "sheet_name": title, "sheet_state": state,
        }, strings, styles, epoch, units, legacy)
    units.warn("XLSX units are physical rows. Headers and merged values are not inferred. Formula text is not evaluated. "
               "Charts, drawings, comments, and print headers or footers are not extracted.")


def read_xlsx(data, units, *, legacy=False):
    try:
        _read_workbook(data, units, legacy)
    except ValueError as exc:
        if "PPTX" in str(exc):
            raise ValueError(str(exc).replace("PPTX", "XLSX")) from exc
        raise
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed XLSX value or style") from exc
