"""Rule qualifications round-trip through source bytes, typed arguments, search and pinned inspection."""
import json
from contextlib import closing
import sqlite3

from openpyxl import Workbook
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.cli import main
from sr_adapter.grounded_rules import RULE_VERSION
from sr_adapter.local_ontology import inspect_ontology, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.rule_passages import passages
from test_visual_relations import response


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
    south, = lookup(db, recovered, "other holidays")
    assert south["value"]["grounded_rule"]["subjects"][0]["exact"] == "South"
    assert [item["reference"] for item in lookup(db, recovered, '😀"夜"\n休止')] == [result["reference"]]


def test_invalid_rule_withheld_as_a_whole_and_coverage_stays_unresolved(tmp_path):
    path, db = tmp_path / "terms.pdf", tmp_path / "db"
    pdf = Canvas(str(path))
    text = pdf.beginText(40, 760)
    for line in ["1)Release", "Only when signed, release the record.", "2)Archive", "Archive unless expired."]:
        text.textLine(line)
    pdf.drawText(text)
    pdf.save()

    def propose(record):
        assert [b["markers"] for b in record["passages"]] == [["1)"], ["2)"]]
        bad = rule(quote("b2", "Archive"), {"kind": "condition", **quote("b1", "Only when signed")})
        # The phrase exists in the other block; never search that block to repair this quote.
        also_bad = rule(quote("b2", "Archive"), {"kind": "condition", **quote("b2", "Only when signed")})
        return [rule(quote("b1", "release the record"), {"kind": "condition", **quote("b1", "Only when signed")}),
                bad, also_bad]

    run = ingest_ontology_source(path, db, proposal_version=9, execute=True, adapter_id="fixture",
                                 complete=lambda wire: units(wire, propose))
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("complete", 1, 2)
    with closing(sqlite3.connect(db)) as con:
        review = json.loads(con.execute("SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'",
                                        (run["archive_id"],)).fetchone()[0])
    assert review["coverage"][0]["disposition"] == "unresolved"
    assert [item["pointer"] for item in review["withheld_rules"]] == ["/units/0/rules/1", "/units/0/rules/2"]
    result, = lookup(db, run, "Only when signed")
    q, = result["value"]["grounded_rule"]["qualifiers"]
    assert q["page"] == 1 and q["markers"] == ["1)"] and q["exact"] == "Only when signed"
    assert lookup(db, run, "expired") == []


def test_japanese_markers_keep_section_and_do_not_split_unmarked_wraps():
    text = "前文\n２） 第三者\nア 確\n認する。\nウ API。\n５）準拠法\nア 地域。\n第十条の二 本文\n（１）項目\nイ 次。"
    parts = passages({"source_kind": "pdf", "text": text}, "evidence")
    assert [p.location["markers"] for p in parts] == [
        [], ["２）"], ["２）", "ア"], ["２）", "ウ"], ["５）"], ["５）", "ア"],
        ["第十条の二"], ["第十条の二", "（１）"], ["第十条の二", "（１）", "イ"]]
    assert all(text[p.start:p.start + len(p.text)] == p.text for p in parts)
    assert "確\n認する。" in parts[2].text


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
