"""Ground worksheet facts in sparse, physical cells without expanding dimensions."""
from datetime import date, time
import io
import json
import zipfile
import xml.etree.ElementTree as ET

from openpyxl import Workbook
from openpyxl.styles import Font
import pytest

from sr_adapter.relation_sources import read_source


def workbook_bytes(workbook):
    stream = io.BytesIO()
    workbook.save(stream)
    workbook.close()
    return stream.getvalue()


def parts_of(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def zip_parts(parts):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, value)
    return stream.getvalue()


def workbook_case():
    workbook = Workbook()
    blank, examples = workbook.active, workbook.create_sheet("作成例")
    blank.title = "様式"
    examples.sheet_state = "hidden"
    for sheet in (blank, examples):
        sheet.append(["ID", "名称", "開始", "備考"])
    blank["Z1048576"].font = Font(bold=True)  # Formatted empty cell, not an observation.
    examples.append(["001", "会館", time(9, 0), "祝日を除く"])
    examples["A4"] = "002"
    examples["C4"] = date(2026, 12, 4)
    examples["D4"] = False
    examples["F4"] = "=1+1"
    examples["H4"] = 0
    examples["J4"] = "#N/A"
    examples.merge_cells("A4:B4")
    examples["C500000"] = "end"
    return workbook_bytes(workbook)


def test_sheet_row_and_value_roundtrip():
    data = workbook_case()
    read = read_source(data, "sample.xlsx")
    assert read["media_type"].endswith("spreadsheetml.sheet")
    assert read == read_source(data, "sample.xlsx")
    assert [(u["locator"]["sheet"], u["locator"]["row"]) for u in read["units"]] == [(1, 1), (2, 1), (2, 2), (2, 4), (2, 500000)]
    assert read["units"][2]["locator"] == {"kind": "xlsx", "sheet": 2, "sheet_name": "作成例", "sheet_state": "hidden", "row": 2}
    assert all(u["grounding"] == "source_text" for u in read["units"])
    cells = json.loads(read["units"][2]["text"])["cells"]
    assert [(c["ref"], c["type"], c["value"]) for c in cells] == [
        ("A2","string","001"),("B2","string","会館"),("C2","time","09:00:00"),("D2","string","祝日を除く")]
    assert cells[2]["serial"] == "0.375"
    fourth = json.loads(read["units"][3]["text"])["cells"]
    assert [(c["ref"], c["type"], c["value"]) for c in fourth] == [
        ("A4","string","002"),("C4","date","2026-12-04"),("D4","boolean","false"),
        ("F4","formula","=1+1"),("H4","number","0"),("J4","error","#N/A")]
    assert len({u["id"] for u in read["units"]}) == len(read["units"])
    assert json.loads(read["units"][-1]["text"])["cells"][0]["ref"] == "C500000"


def test_noncanonical_package_paths_shared_rich_text_and_cached_formula():
    data = parts_of(workbook_case())
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    links = ET.fromstring(data["xl/_rels/workbook.xml.rels"])
    ET.SubElement(links, rel+"Relationship", Id="rShared", Target="data/text.xml",
                  Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings")
    sheet_link = next(link for link in links if link.get("Target", "").endswith("sheet2.xml"))
    sheet_link.set("Target", "data/second.xml")
    data["xl/_rels/workbook.xml.rels"] = ET.tostring(links)
    data["xl/data/text.xml"] = ('<sst xmlns="' + ns[1:-1] + '"><si><r><t>会</t></r><r><t>館</t></r>'
                                '<rPh sb="0" eb="2"><t>カイカン</t></rPh></si></sst>').encode()
    sheet = ET.fromstring(data.pop("xl/worksheets/sheet2.xml"))
    b2 = sheet.find(f".//{ns}c[@r='B2']")
    b2.set("t", "s")
    b2.remove(b2.find(ns+"is"))
    ET.SubElement(b2, ns+"v").text = "0"
    sheet.find(f".//{ns}c[@r='F4']/{ns}v").text = "999"
    data["xl/data/second.xml"] = ET.tostring(sheet)
    units = read_source(zip_parts(data), "test.xlsx")["units"]
    assert json.loads(units[2]["text"])["cells"][1] == {"ref":"B2","type":"string","value":"会館"}
    assert json.loads(units[3]["text"])["cells"][3] == {"ref":"F4","type":"formula","value":"=1+1"}


def test_spreadsheet_string_escapes_are_decoded_once_and_old_bundles_replay(tmp_path):
    from sr_adapter.ontology_ingest import _source_bundle

    book = Workbook()
    book.active.append(["x", "x", "x"])
    parts = parts_of(workbook_bytes(book))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    links = ET.fromstring(parts["xl/_rels/workbook.xml.rels"])
    ET.SubElement(links, rel + "Relationship", Id="rShared", Target="sharedStrings.xml",
                  Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings")
    parts["xl/_rels/workbook.xml.rels"] = ET.tostring(links)
    parts["xl/sharedStrings.xml"] = (
        f'<sst xmlns="{ns[1:-1]}"><si><r><t>before_x000D_after</t></r>'
        '<r><t>_x005F_x0001_</t></r></si></sst>'
    ).encode()
    sheet = ET.fromstring(parts["xl/worksheets/sheet1.xml"])
    a, b, c = sheet.findall(f".//{ns}c")
    a.set("t", "s")
    a.remove(a.find(ns + "is"))
    ET.SubElement(a, ns + "v").text = "0"
    b.find(f"{ns}is/{ns}t").text = "before_x000D_after"
    c.find(f"{ns}is/{ns}t").text = "_xD83D__xDE00_"
    parts["xl/worksheets/sheet1.xml"] = ET.tostring(sheet)
    raw = zip_parts(parts)
    cells = json.loads(read_source(raw, "escaped.xlsx")["units"][0]["text"])["cells"]
    assert [cell["value"] for cell in cells] == ["before\rafter_x0001_", "before\rafter", "😀"]
    inputs = _source_bundle(raw, "escaped.xlsx", tmp_path, _legacy_xlsx=True)
    source = next(v for k, v in inputs.items() if k.endswith("/source.json"))
    assert "_x005F_x0001_" in json.loads(source)["units"][0]["text"]


def test_array_result_range_cannot_masquerade_as_authored_numeric_cells():
    book = Workbook()
    book.active.append(["=ROW(A1:A2)"])
    book.active.append([0, 0])
    parts = parts_of(workbook_bytes(book))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sheet = ET.fromstring(parts["xl/worksheets/sheet1.xml"])
    formula = sheet.find(f".//{ns}f")
    formula.set("t", "array")
    formula.set("ref", "A1:A2")
    parts["xl/worksheets/sheet1.xml"] = ET.tostring(sheet)
    with pytest.raises(ValueError, match="multi-cell formula result ranges"):
        read_source(zip_parts(parts), "array.xlsx")


@pytest.mark.parametrize(("kind","error"), [("coordinates","coordinate"), ("string-index","index"), ("quantity","64 KiB"),
                                          ("formula-follower","authored formula")])
def test_invalid_or_unsupported_row_has_no_partial_read(kind, error):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["a", "b"])
    parts = parts_of(workbook_bytes(workbook))
    name = "xl/worksheets/sheet1.xml"
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sheet = ET.fromstring(parts[name])
    cells = sheet.findall(f".//{ns}c")
    target = cells[1]
    if kind == "coordinates":
        target.set("r", "B2")
    elif kind == "quantity":
        target.find(f"{ns}is/{ns}t").text = "日" * 25000
    elif kind == "formula-follower":
        ET.SubElement(target, ns+"f", t="shared", si="0")
    else:
        target.set("t","s")
        ET.SubElement(target, ns+"v").text = "-1"
    parts[name] = ET.tostring(sheet)
    with pytest.raises(ValueError, match=error):
        read_source(zip_parts(parts), "malformed.xlsx")


def test_empty_workbook_has_no_facts():
    with pytest.raises(ValueError, match="no extractable text"):
        read_source(workbook_bytes(Workbook()), "empty.xlsx")


def test_date_system_and_number_format_do_not_invent_an_epoch_date():
    from openpyxl.utils.datetime import MAC_EPOCH

    for mac in (False, True):
        book = Workbook()
        if mac:
            book.epoch = MAC_EPOCH
        sheet = book.active
        for address, number, fmt in (("A1", 0, "yyyy-mm-dd"), ("B1", 60, "yyyy-mm-dd"),
                                     ("C1", 2.375, "hh:mm"), ("D1", 1.5, "[h]:mm")):
            sheet[address] = number
            sheet[address].number_format = fmt
        read = read_source(workbook_bytes(book), "dates.xlsx")["units"]
        cells = json.loads(read[0]["text"])["cells"]
        assert (cells[0]["type"], cells[0]["value"]) == (("date","1904-01-01") if mac else ("number","0"))
        assert (cells[1]["type"], cells[1]["value"]) == (("date","1904-03-01") if mac else ("number","60"))
        assert (cells[2]["type"], cells[2]["value"], cells[2]["serial"]) == ("time","09:00:00","2.375")
        assert (cells[3]["type"], cells[3]["value"], cells[3]["serial"]) == ("duration","1 day, 12:00:00","1.5")


@pytest.mark.parametrize(("fmt", "typ", "value"), [
    ("mm", "date", "2025-02-15"), ("mmm", "date", "2025-02-15"), ("mm:ss", "time", "13:45:00"),
    ('hh:mm "days"', "time", "13:45:00"), (r"hh:mm \d", "time", "13:45:00"),
    ('yyyy-mm-dd"T"hh:mm', "datetime", "2025-02-15T13:45:00"),
    ("m/d/yy;hh:mm", "number", "45703.57291666666"),
    ('0.0 "months"', "number", "45703.57291666666"),
])
def test_temporal_number_format_distinguishes_months_minutes_and_literals(fmt, typ, value):
    book = Workbook()
    book.active["A1"] = 45703.57291666666
    book.active["A1"].number_format = fmt
    cell, = json.loads(read_source(workbook_bytes(book), "months.xlsx")["units"][0]["text"])["cells"]
    assert (cell["type"], cell["value"], cell["number_format"]) == (typ, value, fmt)


@pytest.mark.parametrize(("lexeme", "typ"), [
    ("2024-02-29", "date"), ("13:45:07.100", "time"), ("19:45:07.123456+09:00", "time"),
    ("2025-02-15T00:00:00.000Z", "datetime"), ("2025-02-15T09:00:00.000+09:00", "datetime"),
    ("PT15H0M3.15S", "duration"), ("2025-02-15junk", None), ("2025-02-29", None),
    ("12:50:82", None), ("2025-02-15T09:00:00+09:82", None), ("PT15Hjunk", None),
])
def test_textual_dates_preserve_complete_original_lexeme(lexeme, typ):
    book = Workbook()
    book.active["A1"] = "placeholder"
    parts = parts_of(workbook_bytes(book))
    name = "xl/worksheets/sheet1.xml"
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sheet = ET.fromstring(parts[name])
    cell = sheet.find(f".//{ns}c")
    cell.set("t", "d")
    cell.remove(cell.find(ns + "is"))
    ET.SubElement(cell, ns + "v").text = lexeme
    parts[name] = ET.tostring(sheet)
    if typ is None:
        with pytest.raises(ValueError):
            read_source(zip_parts(parts), "iso.xlsx")
    else:
        unit, = read_source(zip_parts(parts), "iso.xlsx")["units"]
        assert json.loads(unit["text"])["cells"] == [{"ref": "A1", "type": typ, "value": lexeme}]
