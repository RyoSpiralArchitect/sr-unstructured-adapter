"""Opt-in decoding of legacy Japanese tables keeps native source bytes for replay."""
import json
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import inspect_ontology, read_ontology_source, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.relation_sources import read_source
from test_ontology_ingest import proposed
from test_visual_relations import response


@pytest.mark.parametrize("filename,separator", [("table.CSV", ","), ("table.tsv", "\t")])
def test_explicit_cp932_retains_multiline_cells_and_physical_positions(filename, separator):
    data = separator.join(["対象", "件数", "件数"]) + "\r\n"
    data += separator.join(['"部署\r\n①"', "001", "27"]) + "\r\n"
    original = data.encode("cp932")
    with pytest.raises(ValueError, match="UTF-8"):
        read_source(original, filename)
    source = read_source(original, filename, csv_encoding="cp932")
    assert source["csv_encoding"] == "cp932" and source["source_sha256"] == sha256(original)
    unit, = source["units"]
    cells = [{"column": 1, "header": "対象", "value": "部署\r\n①"},
             {"column": 2, "header": "件数", "value": "001"}, {"column": 3, "header": "件数", "value": "27"}]
    assert unit["locator"] == {"kind": "csv", "row": 2, "line_start": 2, "line_end": 3, "cells": cells}
    assert json.loads(unit["text"]) == {"cells": cells}


@pytest.mark.parametrize("filename,data,encoding,error", [
    ("notes.txt", b"plain", "cp932", "only valid for CSV and TSV"),
    ("image.png", b"unused", "utf-8", "only valid for CSV and TSV"),
    ("table.csv", b"x,y\na,b", "latin-1", "must be utf-8 or cp932"),
    ("table.csv", b"x,y\na,\x81", "cp932", "valid CP932"),
    ("table.csv", b"x,y\na,\x00", "cp932", "NUL"),
])
def test_invalid_encoding_rejected_before_preparation(tmp_path, filename, data, encoding, error):
    source, db = tmp_path / filename, tmp_path / "db.sqlite"
    source.write_bytes(data)
    with pytest.raises(ValueError, match=error):
        ingest_ontology_source(source, db, csv_encoding=encoding)
    assert not db.exists()


def test_csv_encoding_incompatible_with_ocr(tmp_path):
    source, db = tmp_path / "table.csv", tmp_path / "db.sqlite"
    source.write_bytes(b"x,y\na,b")
    with pytest.raises(ValueError, match="cannot be used with OCR"):
        ingest_ontology_source(source, db, csv_encoding="cp932", ocr="always")
    assert not db.exists()


def test_explicit_utf8_preserves_old_v8_request_and_generation_identity(tmp_path):
    source, db = tmp_path / "old.csv", tmp_path / "db.sqlite"
    source.write_bytes("\ufeff項目,値\r\n甲,001\r\n".encode())
    for encoding in (None, "utf-8"):
        receipt = ingest_ontology_source(source, db, model="fixture", proposal_version=8, csv_encoding=encoding)
        assert "csv_encoding" not in receipt
    with sqlite3.connect(db) as con:
        keys = con.execute("SELECT DISTINCT request_key FROM sro_ingestions").fetchall()
        requests = con.execute("SELECT DISTINCT data FROM sro_ingestion_files WHERE path='semantics-request.json'").fetchall()
    assert len(keys) == len(requests) == 1
    assert sha256(requests[0][0]) == "2075ac9420ef36a128de7faf41035c08a2dd297033b6bf0b8bb8db71470d8bd5"


def test_same_ascii_bytes_keep_distinct_cp932_generation_identity(tmp_path):
    source, db = tmp_path / "rates.csv", tmp_path / "db.sqlite"
    source.write_bytes(b"Item,Rate\r\nA,1\r\n")
    for encoding in (None, "utf-8", "cp932"):
        receipt = ingest_ontology_source(source, db, csv_encoding=encoding)
        assert receipt.get("csv_encoding") == ("cp932" if encoding == "cp932" else None)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT count(DISTINCT request_key) FROM sro_ingestions").fetchone() == (2,)


def test_cli_and_offline_recovery_keep_cp932_bytes_and_recorded_encoding(tmp_path, monkeypatch, capsys):
    source, db = tmp_path / "table.csv", tmp_path / "db.sqlite"
    data = "識別子,対象\r\n001,部署①\r\n".encode("cp932")
    source.write_bytes(data)
    assert main(["knowledge", "ontology", "ingest", str(source), "--database", str(db), "--proposal-version", "8",
                 "--csv-encoding", "cp932"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["status"], preview["csv_encoding"], preview["submitted_requests"]) == ("prepared", "cp932", 0)
    calls = []

    def complete(wire):
        calls.append(wire)
        payload = json.loads(proposed(wire)["output"][0]["content"][0]["text"])
        payload["overlay"]["paths"] = []
        return response(payload)

    def interrupted(*args, **kwargs):
        raise ValueError("local compilation interrupted")

    with monkeypatch.context() as patch:
        patch.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupted)
        first = ingest_ontology_source(source, db, proposal_version=8, csv_encoding="cp932", adapter_id="fixture",
                                       complete=complete, execute=True)
    assert first["status"] == "failed" and len(calls) == 1 and first["csv_encoding"] == "cp932"
    source.unlink()
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("No provider during recovery"))
    recovered = recover_ontology_ingestion(db, first["run_id"])
    assert recovered["status"] == "complete", recovered
    assert recovered["submitted_requests"] == 0 and recovered["csv_encoding"] == "cp932"
    hit, = search_ontology(db, name=source.name, kind="claim")["hits"]
    trace = inspect_ontology(db, **hit["reference"])["value"]
    native = read_ontology_source(db, collection="default", name=source.name, snapshot_id=recovered["snapshot_id"],
                                  package_id=trace["claims"][0]["package_id"])
    assert native["data"] == data
    with sqlite3.connect(db) as con:
        row = con.execute("SELECT data FROM sro_files WHERE archive_id=? AND path LIKE '%/extraction.json'",
                          (recovered["archive_id"],)).fetchone()
    assert json.loads(row[0])["csv_encoding"] == "cp932"
