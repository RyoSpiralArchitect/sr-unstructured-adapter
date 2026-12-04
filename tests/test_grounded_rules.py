"""Rule qualifications round-trip through source bytes, typed arguments, search and pinned inspection."""
import json
from contextlib import closing
from io import BytesIO
import sqlite3

import pytest
from openpyxl import Workbook
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.cli import main
from sr_adapter.grounded_rules import RULE_VERSION
from sr_adapter.local_ontology import import_ontology, inspect_ontology, search_ontology
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_ingest import _source_bundle, ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.relation_dataset_store import _save_snapshot
from sr_adapter.rule_passages import passages, pdf_layout_quote
from sr_adapter.semantic_proposals import proposal_request, render_semantic_proposal, verify_semantic_proposal
from test_visual_relations import response
from test_ocr_ontology import Reader


def quote(passage, exact, occurrence=0):
    return {"passage": passage, "exact": exact, "occurrence": occurrence}


def rule(target, *qualifiers, subjects=(), details=()):
    return {"summary": "Opening hours", "modality": "permitted", "status": "asserted", "attributed_to": None,
            "target": target, "subjects": list(subjects), "details": list(details), "qualifiers": list(qualifiers)}


def units(wire, propose):
    context = json.loads(wire["input"][1]["content"][0]["text"])
    return response({"units": [{"source_id": record["source_id"], "rules": propose(record), "unresolved": ""}
                               for record in context["records"]], "notes": []})


def lookup(db, run, text):
    results = search_ontology(db, collection="default", name=run["name"], snapshot_id=run["snapshot_id"],
                              kind="claim", query=text)
    return [inspect_ontology(db, **h["reference"]) for h in results["hits"]]


def test_xlsx_decoded_quotes_in_repeated_cells_remain_in_the_correct_row_after_replay(tmp_path, monkeypatch):
    doc, db = tmp_path / "hours.xlsx", tmp_path / "db"
    wb = Workbook()
    sheet = wb.active
    sheet.title = "夜間窓口"
    sheet.append(["名称", "時間", "備考", "旧欄"])
    note = '😀"夜"\n休止。aaa。aaa。'
    # Identical cell contents in one row; the model nominates the last cell.
    sheet.append(["North", "19:30", note, note])
    sheet.append(["South", "21:00", "other holidays"])
    wb.save(doc)

    def propose(record):
        row = record["locations"]["/row"]
        if row == 1:
            return []
        if row == 2:
            return [rule(quote("B2", "19:30"), {"kind": "exception", **quote("D2", '😀"夜"\n休止')},
                         {"kind": "condition", **quote("D2", "aa", 3)}, subjects=[quote("A2", "North")])]
        return [rule(quote("B3", "21:00"), {"kind": "exception", **quote("C3", "other holidays")},
                     subjects=[quote("A3", "South")])]

    def interrupt(*args, **kwargs):
        raise ValueError("interrupt after saving response")

    with monkeypatch.context() as m:
        m.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupt)
        receipt = ingest_ontology_source(doc, db, proposal_version=9, execute=True, adapter_id="fixture",
                                         complete=lambda wire: units(wire, propose))
    assert receipt["status"] == "failed" and receipt["submitted_requests"] == 1
    doc.unlink()
    recovered = recover_ontology_ingestion(db, receipt["run_id"])
    assert recovered["status"] == "complete" and recovered["submitted_requests"] == 0
    assert recovered["claim_count"] == 2 and recovered["withheld_rule_count"] == 0
    result, = lookup(db, recovered, "North")
    value = result["value"]
    r = value["grounded_rule"]
    a, b = r["qualifiers"]
    assert (a["kind"], a["sheet"], a["cell"], a["row"], a["exact"], a["start"]) == (
        "exception", sheet.title, "D2", 2, '😀"夜"\n休止', 0)
    assert b["exact"] == "aa" and b["start"] == note.rfind("aa") and b["kind"] == "condition"
    assert r["target"]["cell"] == "B2" and r["subjects"][0]["cell"] == "A2"
    read = next(e["record"]["text"] for e in value["source_records"] if e["node_id"] == a["source_span"]["node_id"])
    for q in (a, b):
        span = q["source_span"]
        assert read[span["start"]:span["end"]] == span["exact"]
        assert span["start"] > read.index('"D2"')
    assert value["vocabulary_review"]["archives"][0]["declaration_origin"] == "adapter_fixed_rule_vocabulary"
    assert value["vocabulary_review"]["complete"] and not value["vocabulary_review"]["review_required"]
    south, = lookup(db, recovered, "other holidays")
    assert south["value"]["grounded_rule"]["subjects"][0]["exact"] == "South"
    assert [item["reference"] for item in lookup(db, recovered, '😀"夜"\n休止')] == [result["reference"]]
    chat = tmp_path / "answer"
    chat.mkdir()
    (chat / "receipt.json").write_text(json.dumps({"version": 1, "linked_citations": [result["reference"]]}), encoding="utf-8")
    (chat / "inspections.json").write_text(json.dumps([result]), encoding="utf-8")
    assert read_ontology_answer(chat, citation=1)["citations"][0]["grounded_rule"] == r


@pytest.mark.parametrize("use_ocr", [False, True])
def test_invalid_rule_withheld_as_a_whole_and_coverage_stays_unresolved(tmp_path, use_ocr):
    path, db = tmp_path / "terms.pdf", tmp_path / "db"
    pdf = Canvas(str(path))
    text = pdf.beginText(40, 760)
    for line in ["1. Release", "Only when signed, release the record.", "2. Archive", "Archive unless expired."]:
        text.textLine(line)
    pdf.drawText(text)
    pdf.save()

    def propose(record):
        assert [b["markers"] for b in record["passages"]] == [["1."], ["2."]]
        bad = rule(quote("b2", "Archive"), {"kind": "condition", **quote("b1", "Only when signed")})
        # The phrase exists in the other block; never search that block to repair this quote.
        also_bad = rule(quote("b2", "Archive"), {"kind": "condition", **quote("b2", "Only when signed")})
        return [rule(quote("b1", "release the record"), {"kind": "condition", **quote("b1", "Only when signed")}),
                bad, also_bad]

    ocr_options = {"ocr": "auto", "ocr_reader": Reader()} if use_ocr else {}
    run = ingest_ontology_source(path, db, proposal_version=9, execute=True, adapter_id="fixture",
                                 complete=lambda wire: units(wire, propose), **ocr_options)
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("complete", 1, 2)
    with closing(sqlite3.connect(db)) as con:
        review = json.loads(con.execute("SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'",
                                        (run["archive_id"],)).fetchone()[0])
    assert review["coverage"][0]["disposition"] == "unresolved"
    assert [item["pointer"] for item in review["withheld_rules"]] == ["/units/0/rules/1", "/units/0/rules/2"]
    result, = lookup(db, run, "Only when signed")
    q, = result["value"]["grounded_rule"]["qualifiers"]
    assert q["page"] == 1 and q["markers"] == ["1."] and q["exact"] == "Only when signed"
    assert lookup(db, run, "expired") == []


def test_cell_cannot_borrow_a_matching_phrase_from_another_row(tmp_path):
    path, db = tmp_path / "sites.xlsx", tmp_path / "db"
    wb = Workbook()
    wb.active.append(["Depot", "open"])
    wb.active.append(["Office", "except Sunday"])
    wb.save(path)

    def propose(record):
        if record["locations"]["/row"] == 2:
            return []
        return [rule(quote("B1", "open"), {"kind": "exception", **quote("B2", "except Sunday")})]

    run = ingest_ontology_source(path, db, proposal_version=9, execute=True, adapter_id="fixture",
                                 complete=lambda wire: units(wire, propose))
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("abstained", 0, 1)
    with closing(sqlite3.connect(db)) as con:
        review = json.loads(con.execute("SELECT data FROM sro_ingestion_files WHERE run_id=? AND path='review.json'",
                                        (run["run_id"],)).fetchone()[0])
    assert review["coverage"][0]["disposition"] == "unresolved"
    assert "outside bound source unit" in review["withheld_rules"][0]["reason"]


def test_japanese_markers_keep_section_and_do_not_split_unmarked_wraps():
    text = "前文\n２） 第三者\nア 確\n認する。\nウ API。\n５）準拠法\nア 地域。\n第十条の二本文\n（１）項目\nイ 次。"
    parts = passages({"source_kind": "pdf", "text": text}, "evidence")
    assert [p.location["markers"] for p in parts] == [
        [], ["２）"], ["２）", "ア"], ["２）", "ウ"], ["５）"], ["５）", "ア"],
        ["第十条の二"], ["第十条の二", "（１）"], ["第十条の二", "（１）", "イ"]]
    assert all(text[p.start:p.start + len(p.text)] == p.text for p in parts)
    assert "確\n認する。" in parts[2].text
    text = "第1条の12の規定に従う。\n第2条の12保管"
    parts = passages({"source_kind": "pdf", "text": text}, "evidence")
    assert [p.location["markers"] for p in parts] == [[], ["第2条の12"]]


@pytest.mark.parametrize("reading,quote_text,expected", [
    ("契 約を締\r\n結する。", "契約を締結", "契 約を締\r\n結"),
    ("契 約を締\n結する。", "契 約を締結", "契 約を締\n結"),
    ("手 続は契 約を締 結した時", "契約を締結", "契 約を締 結"),
    ("契 約を締結する", "契約を締 結", None),  # The proposed extra space is absent from the source.
    ("契約を締結 契 約を締 結", "契約を締 結", None),  # Ambiguous folded occurrence.
    ("契  約", "契約", None), ("契\n\n約", "契約", None), ("契\t約", "契約", None),
    ("金額は1 00円", "金額は100円", None), ("ID A B", "ID AB", None),
    ("開 示しない", "開示する", None), ("東 京。都", "東京都", None),
])
def test_pdf_layout_resolution_preserves_every_nonlayout_character(reading, quote_text, expected):
    assert pdf_layout_quote(reading, quote_text, 0) == ((expected, 0) if expected is not None else None)
    assert pdf_layout_quote(reading, quote_text, 1) is None


def test_pdf_layout_resolution_keeps_the_occurrence_selected_after_folding():
    reading = "甲 承 認 乙\nX 承 認 Y"
    exact, occurrence = pdf_layout_quote(reading, " 承認 ", 0)
    passage, = passages({"source_kind": "pdf", "text": reading}, "evidence")
    selector = passage.select(reading, exact, occurrence)
    assert selector == {"kind": "text", "exact": " 承 認 ", "occurrence": 1}


def test_legacy_pdf_proposal_preserves_its_original_passage_in_sqlite(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    lines = pdf.beginText(40, 760)
    lines.textLine("1. Release")
    lines.textLine("2. Archive")
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "policy.pdf", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=9, _legacy_rule_passages=True)
    res = units(wire, lambda _: [rule(quote("b1", "2. Archive"))])
    manifest, files = render_semantic_proposal(inputs, model="fixture", response=res, version=9, _legacy_rule_passages=True)
    folder = tmp_path / "archive"
    _save_snapshot(folder, files, manifest)
    db = tmp_path / "db"
    run = import_ontology(folder, db)
    inspection, = lookup(db, run, "Archive")
    target = inspection["value"]["grounded_rule"]["target"]
    assert target["passage"] == "b1" and target["markers"] == [] and target["start"] == len("1. Release\n")


def test_same_pdf_response_replays_under_its_recorded_matching_policy(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    lines.textLine("１）開示")
    lines.textLine("ア 承 認の時に開示する。")
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "policy.pdf", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=9)
    res = units(wire, lambda _: [rule(quote("b2", "開示する"),
                                      {"kind": "condition", **quote("b2", "承認の時に")})])
    for allowed, legacy in [(False, False), (True, False), (True, True)]:
        manifest, files = render_semantic_proposal(inputs, model="fixture", response=res, version=9,
                                                   allow_pdf_layout=allowed, _legacy_rule_passages=legacy)
        assert manifest["claim_count"] == int(allowed)
        assert manifest["withheld_rule_count"] == int(not allowed)
        report = json.loads(files["review.json"])
        if allowed:
            match, = report["pdf_layout_matches"]
            assert (match["role"], match["proposed_exact"], match["source_exact"]) == ("condition", "承認の時に", "承 認の時に")
            assert json.loads(files["overlay.json"])["expressions"][0]["arguments"][1]["value"]["selector"]["exact"] == match["source_exact"]
        folder = tmp_path / f"{allowed}-{legacy}"
        _save_snapshot(folder, files, manifest)
        assert verify_semantic_proposal(folder) == (manifest, files)


def test_cli_v9_prepares_without_a_provider_and_binds_only_evidence(tmp_path, capsys):
    path, db = tmp_path / "terms.txt", tmp_path / "db"
    path.write_text("When confirmed, publish.\n", encoding="utf-8")
    assert main(["knowledge", "ontology", "ingest", str(path), "--database", str(db),
                 "--proposal-version", str(RULE_VERSION)]) == 0
    run = json.loads(capsys.readouterr().out)
    assert (run["proposal_version"], run["submitted_requests"]) == (9, 0)
    with closing(sqlite3.connect(db)) as con:
        wire = json.loads(con.execute("SELECT data FROM sro_ingestion_files WHERE path='semantics-request.json'").fetchone()[0])
    context = json.loads(wire["input"][1]["content"][0]["text"])
    assert [r["source_id"] for r in context["records"]] == context["coverage_units"]
    assert context["records"][0]["passages"] == [{"id": "text", "text": "When confirmed, publish."}]
