"""Exercise WAL snapshot isolation with real archived ontology revisions."""

from contextlib import closing
import sqlite3

import pytest

from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_question import answer_ontology_question
from test_ontology_ask import CURRENT, NEW_TEXT, OLD_TEXT, ingest


def _wal_is_patched():
    version = sqlite3.sqlite_version_info
    return version >= (3, 51, 3) or version in {(3, 44, 6), (3, 50, 7)}


def _journal_mode(database, mode):
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute(f"PRAGMA journal_mode={mode}").fetchone()[0] == mode


def _checkpoint(database):
    with closing(sqlite3.connect(database, timeout=0)) as connection:
        return connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()


@pytest.fixture
def wal_ontology(tmp_path):
    if not _wal_is_patched():
        pytest.skip("WAL snapshot tests require a SQLite runtime with the WAL-reset fix")
    database = tmp_path / "onto.db"
    current = tmp_path / CURRENT
    old = ingest(current, database, OLD_TEXT)
    _journal_mode(database, "wal")
    return database, current, old


def _answer_referencing(request, expected_snapshot):
    history = request["history"]
    if not history:
        return {
            "answer": None,
            "actions": [
                {
                    "name": "search_ontology",
                    "arguments": {
                        "collection": "default",
                        "name": CURRENT,
                        "kind": "claim",
                        "query": "",
                    },
                }
            ],
        }
    hit, = history[0]["result"]["hits"]
    assert hit["reference"]["snapshot_id"] == expected_snapshot
    if len(history) == 1:
        return {"answer": None, "actions": [hit["inspect"]]}
    handles = request["response_contract"]["citation_catalog"]
    handle, = handles
    assert handles[handle]["snapshot_id"] == expected_snapshot
    return {
        "answer": {"text": f"The saved policy says to wait. [{handle}]", "citations": [handle]},
        "actions": [],
    }


def test_wal_question_pins_before_unscoped_callback_and_keeps_archived_citations(
    wal_ontology, tmp_path
):
    database, current, old = wal_ontology
    old_bytes = current.read_bytes()
    new = None

    def update_then_answer(request):
        nonlocal new
        if not request["history"]:
            new = ingest(current, database, NEW_TEXT, expected_snapshot=old)
            assert old != new
        return _answer_referencing(request, old)

    first = tmp_path / "first"
    old_receipt = answer_ontology_question(
        database, collections=("default",), question="Policy?", destination=first,
        complete=update_then_answer, snapshot_mode="wal",
    )
    assert old_receipt["status"] == "complete"
    assert old_receipt["snapshot_mode"] == "wal"
    assert new is not None
    assert old_receipt["linked_citations"][0]["snapshot_id"] == old

    second = tmp_path / "second"
    new_receipt = answer_ontology_question(
        database, collections=("default",), question="Policy?", destination=second,
        complete=lambda request: _answer_referencing(request, new), snapshot_mode="wal",
        target_names=[CURRENT],
    )
    assert new_receipt["status"] == "complete"
    assert new_receipt["target_sources"][0]["snapshot_id"] == new
    assert new_receipt["linked_citations"][0]["snapshot_id"] == new

    new_bytes = current.read_bytes()
    current.unlink()
    for directory, snapshot, text, expected in (
        (first, old, OLD_TEXT, old_bytes),
        (second, new, NEW_TEXT, new_bytes),
    ):
        offline_citation, = read_ontology_answer(directory)["citations"]
        assert offline_citation["reference"]["snapshot_id"] == snapshot
        assert offline_citation["passages"][0]["text"] == text
        exported = directory / "source.md"
        read_ontology_answer(directory, citation=1, database=database, source_out=exported)
        assert exported.read_bytes() == expected


def test_wal_question_releases_snapshot_when_callback_raises(wal_ontology, tmp_path):
    database, current, old = wal_ontology
    checkpoint_while_reading = []

    def fail_after_write(_request):
        ingest(current, database, NEW_TEXT, expected_snapshot=old)
        checkpoint_while_reading.append(_checkpoint(database))
        raise RuntimeError("scripted callback failure")

    result = answer_ontology_question(
        database, collections=("default",), question="Policy?", destination=tmp_path / "run",
        complete=fail_after_write, snapshot_mode="wal",
    )
    assert result["status"] == "failed" and result["error_type"] == "RuntimeError"
    assert result["model_calls"] == 1
    [(busy, frames, _)] = checkpoint_while_reading
    assert busy == 1 and frames > 0
    assert _checkpoint(database) == (0, 0, 0)


@pytest.mark.parametrize("journal_mode, sqlite_version", [
    ("delete", (3, 51, 3)),
    ("wal", (3, 50, 4)),
])
def test_wal_question_rejects_unsupported_storage_before_callback(
    tmp_path, monkeypatch, journal_mode, sqlite_version
):
    database = tmp_path / "onto.db"
    ingest(tmp_path / CURRENT, database, OLD_TEXT)
    _journal_mode(database, journal_mode)
    monkeypatch.setattr(sqlite3, "sqlite_version_info", sqlite_version)
    monkeypatch.setattr(sqlite3, "sqlite_version", ".".join(map(str, sqlite_version)))

    def unexpected(_request):
        pytest.fail("A rejected WAL request must not call the model")

    result = answer_ontology_question(
        database, collections=("default",), question="Policy?", destination=tmp_path / "rejected",
        complete=unexpected, snapshot_mode="wal",
    )
    assert result["status"] == "failed"
    assert result["reason"] == "wal_snapshot_unavailable"
    assert result["model_calls"] == 0
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == journal_mode
