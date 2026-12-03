"""Budgeted path navigation discloses pointers; inspecting the right claim discloses the quotation."""
import json

from sr_adapter.local_ontology import inspect_ontology, inspect_ontology_path, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_tools import OntologyTools
from test_path_proposals import MARKDOWN, path_payload
from test_visual_relations import response


def test_qualified_hop_after_source_removal_and_active_entry_replacement(tmp_path):
    document, db = tmp_path / "route.md", tmp_path / "mem.sqlite"
    document.write_bytes(MARKDOWN)

    def propose(wire):
        payload = path_payload(wire)
        context = json.loads(wire["input"][1]["content"][0]["text"])
        note = next(r["id"] for r in context["records"] if r["record"].get("text") == "The second edge is proposed.")
        steps = payload["overlay"]["paths"][0]["steps"]
        steps[0]["qualifiers"] = []
        steps[1]["qualifiers"] = [{"kind": "status", "node_id": note,
                                    "selector": {"kind": "text", "exact": "The second edge is proposed.", "occurrence": 0}}]
        return response(payload)

    first = ingest_ontology_source(document, db, proposal_version=8, execute=True, complete=propose, adapter_id="test")
    assert first["status"] == "complete", first
    scope = {"collection": "default", "name": document.name, "snapshot_id": first["snapshot_id"]}
    newer = ingest_ontology_source(document, db, proposal_version=7, execute=True, adapter_id="test",
                                   complete=lambda wire: response(path_payload(wire)), expected_snapshot=first["snapshot_id"])
    assert newer["status"] == "complete", newer
    document.unlink()
    path_args = {**scope, "path_id": "route-A-C"}
    result = inspect_ontology_path(db, **path_args)
    assert result["active_snapshot_id"] == newer["snapshot_id"]
    a, b = result["value"]["steps"]
    assert not a["qualifiers"]
    q, = b["qualifiers"]
    record = next(r["record"] for r in result["value"]["source_records"] if r["node_id"] == q["node_id"])
    assert q["kind"] == "status" and record["line_start"] == 6
    assert record[q["field"]][q["start"]:q["end"]] == q["exact"] == "The second edge is proposed."
    for mode in ("auto", "canonical"):
        hits = search_ontology(db, **scope, query=q["exact"], kind="claim", verification=mode)["hits"]
        assert [h["id"] for h in hits] == [b["claim_id"]]
    nav = OntologyTools(db, ("default",)).call("inspect_ontology_path", path_args)
    assert nav["status"] == "complete" and not nav["value"]["evidence_included"]
    assert q["exact"] not in json.dumps(nav)
    assert nav["value"]["steps"][1]["qualifiers"] == [{k: v for k, v in q.items() if k != "exact"}]
    earlier, last = [inspect_ontology(db, **ref)["value"]["paths"][0]["qualified_steps"] for ref in result["references"]]
    assert earlier == []
    assert last == [{"expression_id": b["expression_id"], "position": 1, "qualifiers": [q]}]
