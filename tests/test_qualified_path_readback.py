"""Budgeted path navigation discloses pointers; inspecting the right claim discloses the quotation."""
from copy import deepcopy
import json

from sr_adapter.local_ontology import inspect_ontology, inspect_ontology_path, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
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


def test_claim_tool_can_use_verified_source_spans_when_qualifier_text_repeats(tmp_path):
    doc, db = tmp_path / "route.md", tmp_path / "mem.sqlite"
    line = "The second edge is proposed."
    note = line + " " + "x" * 2048
    doc.write_bytes(MARKDOWN.replace(line.encode(), note.encode()))

    def propose(wire):
        # The fixture locates the status alias using the original short label.
        wire = deepcopy(wire)
        content = wire["input"][1]["content"][0]
        context = json.loads(content["text"])
        row = next(r for r in context["records"] if r["record"].get("text") == note)
        row["record"]["text"] = line
        content["text"] = canonical_json(context).decode()
        payload = path_payload(wire)
        path, = payload["overlay"]["paths"]
        a, b = path["steps"]
        a["qualifiers"] = []
        b["qualifiers"] = [{"kind": "status", "node_id": row["id"],
                            "selector": {"kind": "text", "exact": note, "occurrence": 0}}]
        payload["overlay"]["paths"] = [dict(path, id=f"route-{i}") for i in range(16)]
        return response(payload)

    run = ingest_ontology_source(doc, db, proposal_version=8, execute=True, complete=propose, adapter_id="test")
    assert run["status"] == "complete", run
    scope = {"collection": "default", "name": doc.name, "snapshot_id": run["snapshot_id"]}
    path = inspect_ontology_path(db, **scope, path_id="route-0")
    ref = path["references"][1]
    full = OntologyTools(db, ("default",)).call("inspect_ontology", ref)
    result = OntologyTools(db, ("default",), max_response_bytes=len(canonical_json(full)) - len(note)).call(
        "inspect_ontology", ref)
    assert result["status"] == "complete" and result["reference"] == ref
    value = result["value"]
    records = {r["node_id"]: r["record"] for r in value["source_records"]}
    assert len(value["paths"]) == 16 and "path_qualifier_text" in value
    for related in value["paths"]:
        q, = related["qualified_steps"][0]["qualifiers"]
        assert "exact" not in q and records[q["node_id"]][q["field"]][q["start"]:q["end"]] == note

    summary_tools = OntologyTools(db, ("default",), max_response_bytes=len(canonical_json(result)) - 1500)
    summary = summary_tools.call("inspect_ontology", ref)
    assert summary["status"] == "complete" and summary["reference"] == ref
    related, = [p for p in summary["value"]["paths"] if p["path_id"] == "route-0"]
    assert "qualified_steps" not in related
    action = related["inspect"]
    path_view = summary_tools.call(action["name"], action["arguments"])
    q, = path_view["value"]["steps"][1]["qualifiers"]
    original, = [x["record"] for x in summary["value"]["source_records"] if x["node_id"] == q["node_id"]]
    assert original[q["field"]][q["start"]:q["end"]] == note
