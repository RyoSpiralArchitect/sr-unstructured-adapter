"""Source-only template receipts and directly reusable sheet/row citations."""
import json
import sqlite3

import pytest
from openpyxl import Workbook

from sr_adapter.cli import main
from sr_adapter.local_ontology import inspect_ontology, search_ontology
from sr_adapter.narrative import NarrativeOntology, render_narrative
from sr_adapter.ontology_answer import format_ontology_answer, read_ontology_answer
from sr_adapter.ontology_ingest import ingest_ontology_source, ontology_ingestion_status
from sr_adapter.relation_sources import read_source
from test_ontology_ingest import proposed
from test_visual_relations import response


@pytest.mark.parametrize("execute,empty_records", [(False, 0), (True, 19), (True, 501)])
def test_csv_template_keeps_header_and_original_without_model_request(tmp_path, execute, empty_records):
    source, db = tmp_path / "template.csv", tmp_path / "memory.sqlite"
    source.write_bytes(b'\xef\xbb\xbf"label\nname",name,code\r\n' + b",,\r\n" * empty_records)
    result = ingest_ontology_source(source, db, execute=execute, complete=lambda wire: pytest.fail("unexpected model call"),
                                    adapter_id="offline", proposal_version=8)
    assert result["status"] == "source_only" and result["stage"] == "complete"
    assert result["planned_model_requests"] == result["submitted_requests"] == result["claim_count"] == 0
    assert result["csv_template"] == {"headers": ["label\nname", "name", "code"], "header_line_start": 1,
                                      "header_line_end": 2, "empty_records": empty_records, "populated_records": 0}
    status = ontology_ingestion_status(db, result["run_id"])
    assert status["csv_template"] == result["csv_template"]
    assert [item["path"] for item in status["stored_files"]] == ["source.bin"]
    with sqlite3.connect(db) as connection:
        raw, = connection.execute("SELECT data FROM sro_ingestion_files").fetchone()
        assert raw == source.read_bytes()
        assert connection.execute("SELECT count(*) FROM sro_entries").fetchone() == (0,)


@pytest.mark.parametrize("value", ["0", " ", "n/a"])
def test_even_one_populated_cell_keeps_original_csv_contract(tmp_path, value):
    source = tmp_path / "rows.tsv"
    source.write_text("name\tcount\n\t\n" + value + "\t\n", encoding="utf-8")
    result = ingest_ontology_source(source, tmp_path / "db", proposal_version=8)
    assert result["status"] == "prepared" and result["planned_model_requests"] == 1


def test_template_detection_preserves_width_validation(tmp_path):
    source = tmp_path / "rows.csv"
    source.write_bytes(b"name,count\n,,\n")
    with pytest.raises(ValueError, match="different width"):
        ingest_ontology_source(source, tmp_path / "db", proposal_version=8)


def test_cli_accepts_source_only_completion(tmp_path, capsys):
    source = tmp_path / "template.csv"
    source.write_bytes(b"name,code\n,\n")
    assert main(["knowledge", "ontology", "ingest", str(source), "--database", str(tmp_path / "db")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "source_only"


@pytest.mark.parametrize("value,status", [("", "source_only"), ("0", "prepared")])
def test_unnamed_columns_keep_positions_and_any_actual_values(tmp_path, value, status):
    source = tmp_path / "untitled.csv"
    source.write_text(",,\n," + value + ",\n")
    result = ingest_ontology_source(source, tmp_path / "db")
    assert result["status"] == status
    if status == "source_only":
        assert result["csv_template"]["headers"] == ["", "", ""]


def test_saved_xlsx_row_citation_and_original_after_source_removal(tmp_path):
    source, db = tmp_path / "source.xlsx", tmp_path / "memory.sqlite"
    workbook = Workbook()
    workbook.active.title = "Public facilities"
    workbook.active["C5"] = "Library"
    workbook.save(source)
    original = source.read_bytes()
    # A narrative assertion must ground labels in the source cell, not a generated JSON key.
    unit, = read_source(original, source.name)["units"]
    ontology = NarrativeOntology.model_validate({"namespace": "urn:test:", "classes": {"Site": "Site"},
        "predicates": [{"id": "uses", "label": "uses", "subject_type": "Site", "object_type": "Site", "description": "Facility use"}]})
    def render(label):
        reading = {"subject": label, "predicate": "uses", "object": "Library", "status": "asserted",
                   "evidence": [{"unit_id": unit["id"], "quote": unit["text"]}]}
        return render_narrative(data=original, source_name=source.name, ontology=ontology, model="fixture",
                                response=response({"assertions": [reading]}))
    render("Library")
    with pytest.raises(ValueError, match="labels must occur"):
        render("ref")

    result = ingest_ontology_source(source, db, execute=True, complete=proposed, adapter_id="offline")
    assert result["status"] == "complete"
    source.unlink()
    hit, = search_ontology(db, kind="claim")["hits"]
    inspection = inspect_ontology(db, **hit["reference"])
    run = tmp_path / "run"
    run.mkdir()
    (run / "inspections.json").write_text(json.dumps([inspection]))
    (run / "receipt.json").write_text(json.dumps({"version": 1, "status": "complete", "linked_citations": [hit["reference"]]}))
    restored = tmp_path / "restored.xlsx"
    answer = read_ontology_answer(run, database=db, source_out=restored, citation=1)
    passage, = answer["citations"][0]["passages"]
    assert passage["location"] == {"sheet": "Public facilities", "row": 5}
    assert json.loads(passage["text"])["cells"] == [{"ref": "C5", "type": "string", "value": "Library"}]
    assert "sheet Public facilities, row 5" in format_ontology_answer(answer, full_passages=True)
    assert restored.read_bytes() == original
