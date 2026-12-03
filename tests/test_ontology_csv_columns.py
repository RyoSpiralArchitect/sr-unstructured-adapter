"""Original physical columns and full source bytes survive selected CSV/TSV ingestion."""

from contextlib import closing
import json
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import read_ontology_source
from sr_adapter.ontology_ingest import _source_bundle, ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.proposal_vocabulary import REGISTRY
from sr_adapter.relation_sources import read_source
from sr_adapter.semantic_proposals import proposal_request, render_semantic_proposal
from sr_adapter.tables import canonical_json
from test_ontology_ingest import proposed


def test_cli_keeps_multiline_coordinates_and_warns_about_selected_scope(tmp_path, capsys):
    path, db = tmp_path / "items.tsv", tmp_path / "scope.sqlite"
    data = '"複数\n行"\t除外\t名称\r\n001\t秘密\t"運用\r\n条件"\r\n002\t未読\t-\r\n'.encode("cp932")
    path.write_bytes(data)
    assert (
        main(
            [
                "knowledge",
                "ontology",
                "ingest",
                str(path),
                "--database",
                str(db),
                "--proposal-version",
                "8",
                "--csv-encoding",
                "cp932",
                "--csv-columns",
                "1",
                "3",
            ]
        )
        == 0
    )
    receipt = json.loads(capsys.readouterr().out)
    assert (receipt["csv_columns"], receipt["source_column_count"], receipt["submitted_requests"]) == (
        [1, 3],
        3,
        0,
    )
    with closing(sqlite3.connect(db)) as con:
        files = dict(
            con.execute("SELECT path, data FROM sro_ingestion_files WHERE run_id=?", (receipt["run_id"],))
        )
    assert files["source.bin"] == data
    wire = json.loads(files["semantics-request.json"])
    context_text = wire["input"][1]["content"][0]["text"]
    assert "秘密" not in context_text and "未読" not in context_text and "除外" not in context_text
    context = json.loads(context_text)
    assert any("original columns 1, 3 of 3" in item["description"] for item in context["source_limitations"])
    records = [r for r in context["records"] if r["id"] in context["coverage_units"]]
    assert [
        (r["locations"]["/row"], r["locations"]["/line_start"], r["locations"]["/line_end"]) for r in records
    ] == [(2, 3, 4), (3, 5, 5)]
    assert json.loads(records[0]["record"]["text"])["cells"] == [
        {"column": 1, "header": "複数\n行", "value": "001"},
        {"column": 3, "header": "名称", "value": "運用\r\n条件"},
    ]


@pytest.mark.parametrize("selection", [[], [True], [1.0], "1", [0], [-1], [2, 1], [2, 2], [4]])
def test_invalid_selections_are_rejected_before_writing(tmp_path, selection):
    path, db = tmp_path / "data.csv", tmp_path / "memory"
    path.write_bytes(b"A,A,A\n1,2,3\n")
    with pytest.raises(ValueError, match="csv_columns"):
        ingest_ontology_source(path, db, csv_columns=selection)
    assert not db.exists()


def test_selection_is_specific_to_native_csv(tmp_path):
    path, db = tmp_path / "data.txt", tmp_path / "memory"
    path.write_bytes(b"A,B\n")
    with pytest.raises(ValueError, match="only valid for CSV and TSV"):
        ingest_ontology_source(path, db, csv_columns=[1])
    with pytest.raises(ValueError, match="cannot be used with OCR"):
        ingest_ontology_source(path, db, csv_columns=[1], ocr="always")
    assert not db.exists()


@pytest.mark.parametrize("first_record", [b"yes,b,c\n", b",b,c\n"])
def test_complete_width_required_even_when_only_first_column_selected(tmp_path, first_record):
    path, db = tmp_path / "data.csv", tmp_path / "db"
    path.write_bytes(b"A,B,C\n" + first_record + b"x,y\n")
    with pytest.raises(ValueError, match="row 3 has a different width"):
        ingest_ontology_source(path, db, csv_columns=[1])
    assert not db.exists()


@pytest.mark.parametrize("rows", [b"", b",not-scoped,\n,also-not-scoped,\n"])
def test_selected_template_preserves_headers_ids_and_reports_scope(tmp_path, rows):
    path, db = tmp_path / "data.csv", tmp_path / "db"
    path.write_bytes(b"A,B,A\n" + rows)
    result = ingest_ontology_source(
        path,
        db,
        csv_columns=(1, 3),
        execute=True,
        complete=lambda *_: pytest.fail("unexpected call"),
        adapter_id="local",
    )
    assert (
        result["status"] == "source_only" and result["submitted_requests"] == result["planned_model_requests"] == 0
    )
    assert "Selected CSV columns contain no nonempty data cells." in result["warnings"]
    assert result["csv_template"] == {
        "empty_records": rows.count(b"\n"),
        "populated_records": 0,
        "header_line_start": 1,
        "header_line_end": 1,
        "headers": ["A", "A"],
        "csv_columns": [1, 3],
        "source_column_count": 3,
    }
    with closing(sqlite3.connect(db)) as conn:
        assert dict(conn.execute("SELECT path,data FROM sro_ingestion_files")) == {"source.bin": path.read_bytes()}


def test_recovery_checks_original_width_and_reuses_selected_columns(tmp_path, monkeypatch):
    path, db = tmp_path / "test.csv", tmp_path / "memory"
    path.write_bytes(b"A,B,A\n01,secret,-\n")
    data = path.read_bytes()

    def interrupted(*args, **kwargs):
        raise ValueError("stop after saving response")

    with monkeypatch.context() as m:
        m.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupted)
        failed = ingest_ontology_source(
            path, db, csv_columns=[1, 3], proposal_version=5, execute=True, complete=proposed, adapter_id="fixture"
        )
    assert failed["stage"] == "semantics_validating" and failed["status"] == "failed"
    path.unlink()
    with closing(sqlite3.connect(db)) as con, con:
        (raw,) = con.execute("SELECT receipt FROM sro_ingestions WHERE run_id=?", (failed["run_id"],)).fetchone()
        tampered = json.loads(raw)
        tampered["source_column_count"] = 4
        con.execute("UPDATE sro_ingestions SET receipt=? WHERE run_id=?", (json.dumps(tampered), failed["run_id"]))
    with pytest.raises(ValueError, match="Original CSV width"):
        recover_ontology_ingestion(db, failed["run_id"])
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("UPDATE sro_ingestions SET receipt=? WHERE run_id=?", (raw, failed["run_id"]))
    monkeypatch.setattr("httpx.Client", lambda *_a, **_kw: pytest.fail("unexpected network"))
    replay = recover_ontology_ingestion(db, failed["run_id"])
    assert (
        replay["status"],
        replay["submitted_requests"],
        replay["csv_columns"],
        replay["source_column_count"],
    ) == ("complete", 0, [1, 3], 3)
    with closing(sqlite3.connect(db)) as con:
        archive = dict(con.execute("SELECT path,data FROM sro_files WHERE archive_id=?", (replay["archive_id"],)))
    configs = [json.loads(v) for k, v in archive.items() if k.endswith("/extraction.json")]
    assert configs and all(c["csv_columns"] == [1, 3] and c["source_column_count"] == 3 for c in configs)
    bindings = json.loads(archive["bindings.json"])
    p = next(iter(bindings["records"].values()))["package_id"]
    assert (
        read_ontology_source(
            db, collection="default", name=path.name, snapshot_id=replay["snapshot_id"], package_id=p
        )["data"]
        == data
    )


def test_selection_preserves_prefeature_bundle_and_proposal_bytes(tmp_path):
    inputs = _source_bundle(b"Name,Value,Extra\r\nOne,002,x\r\n", "demo.csv", tmp_path)
    req = proposal_request(inputs, model="fixture", version=5)
    manifest, files = render_semantic_proposal(
        inputs, model="fixture", version=5, response=proposed(req), vocabulary_policy=REGISTRY
    )

    def archive_hash(items):
        return sha256(canonical_json({k: sha256(v) for k, v in items.items()}))

    # Computed on 6034d24 before source column or encoding options existed.
    assert archive_hash(inputs) == "b0b71c83bb3cf1684c278139e627c4aecd00e97d4cdd2f7a36f7e65ab1f02043"
    assert archive_hash(files) == "be54a31659359573f8c42a0e0b1cfcc9510be6bf9b764b022443f8e31a534c39"
    assert sha256(canonical_json(manifest)) == "b70f5f371c18c6655d6efdc4c6bfaffcb6f2ef2e2c4963f6ea4db7e680fe64c8"


def test_selected_read_keeps_source_unit_and_byte_limits():
    with pytest.raises(ValueError, match="500 units or 64 KiB"):
        read_source(b"a,b\n" + b"1,x\n" * 501, "rows.csv", csv_columns=[1])
    with pytest.raises(ValueError, match="500 units or 64 KiB"):
        read_source(b"a,b\n" + b"x" * 65536 + b",z\n", "large.csv", csv_columns=[1])


def test_distinct_selections_have_distinct_generation_keys_even_on_an_empty_template(tmp_path):
    path, db = tmp_path / "empty.csv", tmp_path / "memory.sqlite"
    path.write_bytes(b"A,A,A\n,,\n")
    for columns in (None, [1], [2], [1, 2, 3]):
        result = ingest_ontology_source(path, db, csv_columns=columns)
        assert result["status"] == "source_only"
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT count(DISTINCT request_key) FROM sro_ingestions").fetchone() == (4,)
