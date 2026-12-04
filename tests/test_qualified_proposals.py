"""Versioned wire, replay and SQLite readback of conditions limited to an exact hop."""
import json
import sqlite3

import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import inspect_ontology_path
from sr_adapter.ontology_ingest import _source_bundle, ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.semantic_proposals import (QUALIFIER_VERSION, proposal_instructions, proposal_request,
    proposal_schema, render_semantic_proposal)
from sr_adapter.tables import canonical_json
from test_path_proposals import MARKDOWN, path_payload
from test_visual_relations import response


ROUTING = "A routes to B only during testing."
REPORTING = "B reports to C except during maintenance."
DOC = MARKDOWN + f"{ROUTING}\n{REPORTING}\nAn unrelated meter is disabled overnight.\n".encode()


def qualified_payload(wire):
    payload = path_payload(wire)
    context = json.loads(wire["input"][1]["content"][0]["text"])
    aliases = {r["record"]["text"]: r["id"] for r in context["records"] if r["id"] in context["coverage_units"]}
    overlay = payload["overlay"]
    selections = [
        [("condition", ROUTING, "only during testing")],
        [("exception", REPORTING, "except during maintenance"), ("status", "The second edge is proposed.", "proposed")],
    ]
    for claim, step, qualifiers in zip(overlay["claims"], overlay["paths"][0]["steps"], selections):
        step["qualifiers"] = [
            {"kind": kind, "node_id": aliases[text], "selector": {"kind": "text", "exact": exact, "occurrence": 0}}
            for kind, text, exact in qualifiers
        ]
        cited = [q["node_id"] for q in step["qualifiers"]]
        claim["evidence"] = list(dict.fromkeys([*claim["evidence"], *cited]))
        step["evidence"] = claim["evidence"][:]
        for entry in payload["coverage"]:
            if entry["source_id"] in cited:
                entry.update(disposition="represented", claim_ids=[claim["id"]])
    return payload


def test_v8_qualifiers_use_strict_wire_fields_and_keep_v7_contract(tmp_path):
    assert QUALIFIER_VERSION == 8
    assert sha256(canonical_json(proposal_schema(version=7))) == "06bb375536ec6aac165afebb3a15fb1e326e030c7995ea67873a259493abecd8"
    assert sha256(proposal_instructions(7).encode()) == "efc7f0335de39f5378c1a4ab779f888e618232ff871bff5b95d6fa19d9c8e36e"
    inputs = _source_bundle(DOC, "notes.md", tmp_path)
    v7 = proposal_request(inputs, version=7, model="fixture")
    v8 = proposal_request(inputs, version=8, model="fixture")
    assert v8["input"][1] == v7["input"][1]  # Same original source, layout, aliases and coverage.
    defs = v8["text"]["format"]["schema"]["$defs"]
    assert "qualifiers" in defs["PathStepV5"]["required"]
    assert defs["PathStepV5"]["properties"]["qualifiers"]["maxItems"] == 32
    assert set(defs["PathQualifier"]["required"]) == {"kind", "node_id", "selector"}
    assert set(defs["PathQualifier"]["properties"]["kind"]["enum"]) == {"condition", "exception", "status"}
    assert defs["PathQualifier"]["properties"]["selector"] == {"$ref": "#/$defs/TextSelector"}
    assert all("paths" in branch["required"] for branch in defs["ProposedOverlayV5"]["anyOf"])


def test_v8_requires_explicit_qualifiers_on_every_proposed_step(tmp_path):
    inputs = _source_bundle(DOC, "notes.md", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=8)
    payload = qualified_payload(wire)
    steps = payload["overlay"]["paths"][0]["steps"]
    steps[0]["qualifiers"] = []
    render_semantic_proposal(inputs, model="fixture", version=8, response=response(payload))
    del steps[1]["qualifiers"]
    with pytest.raises(ValueError, match="must declare qualifiers"):
        render_semantic_proposal(inputs, model="fixture", version=8, response=response(payload))


def test_prepare_recover_and_reopen_v8_hop_qualification(tmp_path, monkeypatch):
    source, db = tmp_path / "notes.md", tmp_path / "ontology.sqlite"
    source.write_bytes(DOC)
    preview = ingest_ontology_source(source, db, proposal_version=8)
    assert preview["submitted_requests"] == 0
    wires = []

    def complete(wire):
        wires.append(wire)
        return response(qualified_payload(wire))

    def interrupted(*args, **kwargs):
        raise ValueError("Simulated interruption after recording the response")

    with monkeypatch.context() as patch:
        patch.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupted)
        first = ingest_ontology_source(source, db, proposal_version=8, adapter_id="fixture", complete=complete, execute=True)
    assert first["status"] == "failed" and first["submitted_requests"] == len(wires) == 1
    assert wires[0]["model"] == "gpt-6-luna"
    source.unlink()
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected network access in offline recovery"))
    saved = recover_ontology_ingestion(db, first["run_id"])
    assert saved["status"] == "complete", saved
    assert saved["submitted_requests"] == 0 and saved["path_count"] == 1
    with sqlite3.connect(db) as connection:
        archive = dict(connection.execute("SELECT path, data FROM sro_files WHERE archive_id=?", (saved["archive_id"],)))
    assert archive["request.json"] == canonical_json(wires[0])
    assert json.loads(archive["overlay.json"])["version"] == 5
    originals = json.loads(archive["bindings.json"])["records"]
    proposed_steps = json.loads(archive["proposal.json"])["overlay"]["paths"][0]["steps"]
    trace = inspect_ontology_path(db, collection="default", name=source.name,
                                  snapshot_id=saved["snapshot_id"], path_id="route-A-C")["value"]
    assert [(s["from_iri"], s["to_iri"]) for s in trace["steps"]] == [
        ("urn:local:A", "urn:local:B"), ("urn:local:B", "urn:local:C")]
    review = archive["review.md"].decode()
    for number, (proposed, saved_step) in enumerate(zip(proposed_steps, trace["steps"]), 1):
        qualifiers = saved_step["qualifiers"]
        assert [q["kind"] for q in qualifiers] == (["condition"] if number == 1 else ["exception", "status"])
        for candidate, actual in zip(proposed["qualifiers"], qualifiers):
            alias = candidate["node_id"]
            expected = originals[alias]
            assert actual["node_id"] == expected["node_id"] and actual["node_id"] in saved_step["evidence_node_ids"]
            assert expected["record"]["text"][actual["start"]:actual["end"]] == actual["exact"] == candidate["selector"]["exact"]
            assert f"| {number} | {actual['kind']} | {alias} | {actual['exact']} | 0 |" in review
    assert "overnight" not in [q["exact"] for s in trace["steps"] for q in s["qualifiers"]]


@pytest.mark.parametrize("bad", ["unknown_alias", "outside_step", "different_unit"])
def test_v8_does_not_fall_back_or_rebind_invalid_qualifiers(tmp_path, bad):
    inputs = _source_bundle(DOC, "notes.md", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=8)
    payload = qualified_payload(wire)
    first, second = payload["overlay"]["paths"][0]["steps"]
    q = second["qualifiers"][0]
    if bad == "unknown_alias":
        q["node_id"] = "s999999"
    elif bad == "outside_step":
        second["evidence"].remove(q["node_id"])  # Claim still cites it.
    else:
        q["selector"]["exact"] = first["qualifiers"][0]["selector"]["exact"]
    with pytest.raises(ValueError):
        render_semantic_proposal(inputs, model="fixture", version=8, response=response(payload))
