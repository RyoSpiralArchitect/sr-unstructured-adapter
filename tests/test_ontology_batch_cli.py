import io
import json
import sys

from sr_adapter.cli import main
from sr_adapter.local_ontology import import_ontology, inspect_ontology, search_ontology
from sr_adapter.ontology_context import unpack_ontology_context
from test_local_ontology import narrative as narrative, saved as saved


def test_file_and_packed_stdin_return_the_same_ordered_evidence(saved, tmp_path, capsys, monkeypatch):
    db = tmp_path / "memory.sqlite"
    import_ontology(saved[1], db, name="policy")
    import_ontology(saved[1], db, name="例外")
    references = [hit["reference"] for hit in search_ontology(db, kind="claim")["hits"]]
    references.reverse()
    expected = [inspect_ontology(db, **ref) for ref in references]
    args = ["knowledge", "ontology", "inspect-batch", "--database", str(db), "--references"]
    selection = tmp_path / "refs.json"
    selection.write_text(json.dumps(references, ensure_ascii=False), encoding="utf-8")
    assert main(args + [str(selection)]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "complete", "inspections": expected}

    stdin = io.TextIOWrapper(io.BytesIO(selection.read_bytes()))
    monkeypatch.setattr(sys, "stdin", stdin)
    assert main(args + ["-", "--packed"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "complete"
    assert unpack_ontology_context(output["context"]) == expected
    assert not stdin.closed

    selection.write_text(json.dumps([references[0], {**references[-1], "name": "missing"}]))
    assert main(args + [str(selection)]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["status"] == "failed" and "inspections" not in failed and "context" not in failed
