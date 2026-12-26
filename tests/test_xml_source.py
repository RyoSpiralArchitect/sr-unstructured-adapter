"""The native reader preserves evidence scope across selection, ingestion and replay."""
from contextlib import closing
import json
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.loaders import read_file_contents
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.parsers import parse_xml
from sr_adapter.pipeline import REGISTRY
from sr_adapter.relation_sources import read_source
from sr_adapter.sniff import detect_type
from sr_adapter.xml_source import xml_fields, xml_root
from test_ontology_ingest import proposed
from test_public_passages import JP, UK

XML = b"""<r xmlns:s="urn:t"><s:x a="01">one<b/> &amp; two</s:x>NEIGHBOR<s:x a="01">one</s:x></r>"""


def test_ordered_fields(tmp_path):
    file = tmp_path / "sample.XML"
    file.write_bytes(XML)
    assert detect_type(file) == "xml"
    for mime in ("application/xml", "text/xml; charset=utf-8"):
        assert REGISTRY.resolve(detected=None, mime=mime) is parse_xml
    fields = [(b.text, b.attrs) for b in parse_xml(file)]
    assert fields == xml_fields(XML)
    assert [v for v, _ in fields] == ["01", "one", "", " & two", "NEIGHBOR", "01", "one"]
    assert fields[3][1] == {"xml_path": "/r[1]/{urn:t}x[1]/b[1]", "kind": "xml_tail"}
    assert fields[5][1] == {"xml_attribute": "a", "kind": "xml_attribute", "xml_path": "/r[1]/{urn:t}x[2]"}
    units = read_source(XML, file.name)["units"]
    assert len({u["id"] for u in units}) == len(fields)
    result = read_source(XML, file.name, xml_selectors=["/r[1]/{urn:t}x[1]"])
    assert [u["text"] for u in result["units"]] == ["01", "one", "", " & two"]
    assert result["warnings"] and result["media_type"] == "application/xml"
    assert xml_fields(b'<r xml:space="preserve"><x> </x></r>')[-1][0] == " "


@pytest.mark.parametrize("selector", [[], ["//b"], ["/r[1]", "/r[1]"], ["/r[1]", "/absent"], "foo", [42]])
def test_missing_or_ambiguous(selector):
    with pytest.raises(ValueError):
        read_source(XML, "x.xml", xml_selectors=selector)
    with pytest.raises(ValueError):
        read_source(b"<x/>", "x.txt", xml_selectors=selector)


@pytest.mark.parametrize("data", [
    b'<!DOCTYPE r [<!ENTITY a "some">]><r>&a;</r>',
    '<!DOCTYPE r SYSTEM "file:///unknown"><r/>'.encode("utf-16"),
    b"<r/>junk", b'<x xmlns="urn:t">', b"<x>"*129 + b"</x>"*129,
    b"<r>" + b"<x/>"*100_000 + b"</r>", b"<r>" + b"x"*(8*1024**2) + b"</r>",
    b'<?xml version="1.0" encoding="unsupported"?><r/>',
])
def test_invalid_documents(data, tmp_path):
    path = tmp_path / "bad.xml"
    path.write_bytes(data)
    for f in [lambda: xml_root(data), lambda: parse_xml(path), lambda: read_file_contents(path, "text/xml")]:
        with pytest.raises(ValueError):
            f()


def test_provisions_scoped(tmp_path, capsys):
    assert xml_fields(JP, selectors=["article-2_3-1-2"])[0][0] == "届出を要す。\nただし次を除く。\n乙"
    path, database = tmp_path / "law.xml", tmp_path / "library.db"
    path.write_bytes(UK)
    args = ["knowledge", "ontology", "ingest", str(path), "--database", str(database)]
    assert main(args + ["--xml-select", "term-amount", "--xml-select", "section-6-2-b"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["xml_selectors"] == ["section-6-2-b", "term-amount"] and not report["submitted_requests"]
    with closing(sqlite3.connect(database)) as con:
        files = dict(con.execute("SELECT path,data FROM sro_ingestion_files"))
    assert files["source.bin"] == UK
    request = json.loads(files["semantics-request.json"])["input"][1]["content"][0]["text"]
    assert "Does not apply to" in request and "rail" in request and "air" not in request
    assert "amount means" in request and "section-6-2-b" in request


def test_saved_selection_replayed_offline(tmp_path, monkeypatch):
    path, db = tmp_path / "raw.xml", tmp_path / "db.sqlite"
    path.write_bytes(XML)
    selection = ["/r[1]/{urn:t}x[2]"]
    with monkeypatch.context() as m:
        def fail(*a, **kw):
            raise ValueError("interrupted")

        m.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", fail)
        failure = ingest_ontology_source(path, db, xml_selectors=selection, execute=True,
                                         complete=proposed, adapter_id="test")
    assert failure["stage"] == "semantics_validating" and failure["status"] == "failed"
    path.unlink()
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("unexpected network"))
    result = recover_ontology_ingestion(db, failure["run_id"])
    assert (result["status"], result["submitted_requests"], result["xml_selectors"]) == ("complete", 0, selection)
    with closing(sqlite3.connect(db)) as con:
        files = dict(con.execute("SELECT path,data FROM sro_files WHERE archive_id=?", (result["archive_id"],)))
    assert any(json.loads(v)["xml_selectors"] == selection for k, v in files.items() if k.endswith("/extraction.json"))


def test_overlapping_selectors_keep_cdata_once_and_respect_parent_space():
    data = ('<r xmlns="urn:procurement" xml:space="preserve">'
            '<step><![CDATA[文書 < A]]><note> </note> or B</step>skip this<step>other</step></r>').encode("utf-16")
    path = "/{urn:procurement}r[1]/{urn:procurement}step[1]"
    fields = xml_fields(data, selectors=[path + "/{urn:procurement}note[1]", path])
    assert [(value, meta["kind"]) for value, meta in fields] == [
        ("文書 < A", "xml_text"), (" ", "xml_text"), (" or B", "xml_tail")]
