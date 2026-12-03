"""Opt-in path proposals retain the source bytes, scoped expressions and ordered references."""
import json
import sqlite3

import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import inspect_ontology_path
from sr_adapter.ontology_ingest import _source_bundle, ingest_ontology_source, ontology_ingestion_status
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.semantic_proposals import (PATH_VERSION, TYPED_VERSION, proposal_request, proposal_schema,
                                          render_semantic_proposal, verify_semantic_proposal)
from sr_adapter.tables import canonical_json
from test_visual_relations import response


MARKDOWN = b"""Endpoint IDs are shared by the table and the diagram.
| Source ID | Target ID | Action |
| --- | --- | --- |
| A | B | routes |

The second edge is proposed.
```mermaid
flowchart LR
B[Review] -->|reports| C[Archive]
```
"""


def path_payload(wire):
    context = json.loads(wire["input"][1]["content"][0]["text"])
    units = {r["record"]["text"]: r for r in context["records"] if r["id"] in context["coverage_units"]}
    row = units["| A | B | routes |"]
    edge = units["B[Review] -->|reports| C[Archive]"]
    shared = units["Endpoint IDs are shared by the table and the diagram."]["id"]
    qualifier = units["The second edge is proposed."]["id"]
    package = row["package_id"]
    cells = row["representation"]["cells"]
    assert [(c["header"], c["value"]) for c in cells] == [("Source ID", "A"), ("Target ID", "B"), ("Action", "routes")]
    assert row["representation"]["header_node_id"] == units["| Source ID | Target ID | Action |"]["id"]
    assert row["representation"]["separator_node_id"] == units["| --- | --- | --- |"]["id"]
    form = edge["representation"]
    diagram = form["diagram_node_id"]
    assert diagram == units["flowchart LR"]["id"]
    arrow, = form["edges"]
    assert (arrow["source_id"], arrow["target_id"], arrow["label"]) == ("B", "C", "reports")
    assert arrow["source_label_node_id"] == arrow["target_label_node_id"] == edge["id"]
    iri = "urn:local:"
    terms = [{"iri": iri + key, "label": key, "kind": kind, "description": ""}
             for key, kind in [("A", "individual"), ("B", "individual"), ("C", "individual"),
                               ("routes", "relation"), ("reports", "relation"),
                               ("source", "role"), ("target", "role"), ("wording", "role")]]

    def atom(key, action, start, end, record):
        return {"id": key, "package_id": package, "operator": "atom", "predicate": iri + action, "operands": [],
                "arguments": [
                    {"role": iri + "wording", "value": {"kind": "source", "node_id": record["id"],
                     "selector": {"kind": "text", "exact": action, "occurrence": 0}}},
                    {"role": iri + "target", "value": {"kind": "term", "iri": iri + end}},
                    {"role": iri + "source", "value": {"kind": "term", "iri": iri + start}}]}

    def claim(key, expression, modality, citations):
        return {"id": key, "package_id": package, "expression_id": expression, "status": "asserted",
                "basis": "source_interpretation", "modality": modality, "attributed_to": "source (speaker unspecified)",
                "context": "", "valid_from": None, "valid_until": None, "evidence": citations}

    claims = [claim("table-claim", "table-edge", "descriptive", [shared, row["representation"]["header_node_id"], row["id"]]),
              claim("diagram-claim", "diagram-edge", "hypothetical", [shared, qualifier, diagram, edge["id"]])]
    steps = [{"claim_id": c["id"], "expression_id": c["expression_id"], "from_position": 2, "to_position": 1}
             for c in claims]
    overlay = {"description": "Proposed route", "roles": [], "axioms": [], "claim_links": [], "terms": terms,
               "expressions": [atom("table-edge", "routes", "A", "B", row), atom("diagram-edge", "reports", "B", "C", edge)],
               "claims": claims, "paths": [{"id": "route-A-C", "package_id": package,
                                             "description": "Includes the proposed second edge.", "steps": steps}]}
    coverage = []
    for alias in context["coverage_units"]:
        cited = [c["id"] for c in claims if alias in c["evidence"]]
        coverage.append({"source_id": alias, "disposition": "represented" if cited else "context_only",
                         "claim_ids": cited, "axiom_ids": [], "note": ""})
    return {"overlay": overlay, "coverage": coverage, "notes": []}


def test_strict_wire_contract_for_paths_and_saved_v6():
    assert (TYPED_VERSION, PATH_VERSION) == (6, 7)
    old = proposal_schema(version=6)
    assert sha256(canonical_json(old)) == "f99c21adc54b946e43e1fb08f60fb6c6af0062102807a564f69d3956be2954b6"
    defs = proposal_schema(version=7)["$defs"]
    for shared in ("ExpressionV3", "AxiomV3", "Claim", "CoverageV6"):
        assert defs[shared] == old["$defs"][shared]
    claimed, declarations_only = defs["ProposedOverlayV4"]["anyOf"]
    assert all("paths" in branch["required"] for branch in (claimed, declarations_only))
    assert claimed["properties"]["paths"]["maxItems"] == 500
    assert declarations_only["properties"]["paths"]["maxItems"] == 0
    assert set(defs["SemanticPath"]["required"]) == {"id", "package_id", "description", "steps"}
    steps = defs["SemanticPath"]["properties"]["steps"]
    assert (steps["minItems"], steps["maxItems"]) == (2, 32)
    assert set(defs["PathStep"]["required"]) == {"claim_id", "expression_id", "from_position", "to_position", "evidence"}
    assert defs["PathStep"]["properties"]["evidence"]["maxItems"] == 1000
    for position in ("from_position", "to_position"):
        assert defs["PathStep"]["properties"][position] == {"type": "integer", "minimum": 0, "maximum": 999}


def test_raw_markdown_paths_survive_offline_recovery_and_archive_replay(tmp_path, monkeypatch):
    source, database = tmp_path / "route.md", tmp_path / "ontology.sqlite"
    source.write_bytes(MARKDOWN)
    calls = []

    def complete(wire):
        calls.append(wire)
        return response(path_payload(wire))

    def interrupt_validation(*args, **kwargs):
        raise ValueError("Simulated failure after saving the response")

    with monkeypatch.context() as patch:
        patch.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupt_validation)
        initial = ingest_ontology_source(source, database, proposal_version=7, adapter_id="fixture",
                                         complete=complete, execute=True)
    assert initial["status"] == "failed" and initial["stage"] == "semantics_validating", initial
    original = ontology_ingestion_status(database, initial["run_id"])
    assert original["submitted_requests"] == len(calls) == 1 and calls[0]["model"] == "gpt-6-luna"
    source.unlink()
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Offline replay called a provider"))
    receipt = recover_ontology_ingestion(database, original["run_id"])
    assert receipt["status"] == "complete", receipt
    assert receipt["proposal_version"] == 7 and receipt["planned_model_requests"] == receipt["submitted_requests"] == 0
    assert ontology_ingestion_status(database, original["run_id"]) == original
    with sqlite3.connect(database) as connection:
        archive = dict(connection.execute("SELECT path, data FROM sro_files WHERE archive_id=?", (receipt["archive_id"],)))
    root = tmp_path / "archive"
    for name, raw in archive.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest, replay = verify_semantic_proposal(root)
    assert replay == {name: raw for name, raw in archive.items() if name != "manifest.json"}
    assert archive["request.json"] == canonical_json(calls[0])
    review = json.loads(replay["review.json"])
    assert receipt["path_count"] == manifest["path_count"] == review["path_count"] == 1
    assert receipt["axiom_count"] == 0 and review["claim_count"] == 2
    assert review["anchor_counts"] == {"selected_text": 2, "whole_record": 0}
    review_text = replay["review.md"].decode()
    assert "経路: 1件" in review_text
    assert review_text.count("Includes the proposed second edge") == 1
    assert json.loads(replay["semantics/manifest.json"])["profile"] == "relation_semantics/4"
    overlay = json.loads(replay["overlay.json"])
    path, = overlay["paths"]
    proposed, = json.loads(replay["proposal.json"])["overlay"]["paths"]
    assert proposed["package_id"] == "p1"
    assert path["package_id"] == json.loads(replay["bindings.json"])["packages"]["p1"]
    assert path["steps"] == proposed["steps"] == [
        {"claim_id": "table-claim", "expression_id": "table-edge", "from_position": 2, "to_position": 1, "evidence": []},
        {"claim_id": "diagram-claim", "expression_id": "diagram-edge", "from_position": 2, "to_position": 1, "evidence": []}]
    assert review_text.count("主張の根拠を継承") == 2
    assert next(c for c in overlay["claims"] if c["id"] == "diagram-claim")["modality"] == "hypothetical"


def test_v7_compound_claim_resolves_each_steps_own_source_aliases(tmp_path):
    source, database = tmp_path / "route.md", tmp_path / "ontology.sqlite"
    condition = "If A routes to B in the table, the proposed next step is for B to report to C in the diagram."
    source.write_bytes(MARKDOWN + condition.encode() + b"\n")

    def complete(wire):
        context = json.loads(wire["input"][1]["content"][0]["text"])
        condition_unit = next(row["id"] for row in context["records"] if row["record"].get("text") == condition)
        payload = path_payload(wire)
        overlay = payload["overlay"]
        first, second = overlay["claims"]
        steps = overlay["paths"][0]["steps"]
        for step, claim in zip(steps, (first, second)):
            step.update(claim_id="conditional-route", evidence=[claim["evidence"][-1]])
        overlay["expressions"].append({"id": "conditional", "package_id": first["package_id"], "operator": "implies",
                                       "predicate": None, "arguments": [], "operands": ["table-edge", "diagram-edge"]})
        combined = list(dict.fromkeys([*first["evidence"], *second["evidence"], condition_unit]))
        overlay["claims"] = [dict(second, id="conditional-route", expression_id="conditional", evidence=combined)]
        for entry in payload["coverage"]:
            if entry["source_id"] in combined:
                entry.update(disposition="represented", claim_ids=["conditional-route"])
        return response(payload)

    receipt = ingest_ontology_source(source, database, proposal_version=7, adapter_id="fixture", complete=complete, execute=True)
    assert receipt["status"] == "complete", receipt
    assert (receipt["claim_count"], receipt["path_count"], receipt["submitted_requests"]) == (1, 1, 1)
    with sqlite3.connect(database) as connection:
        archive = dict(connection.execute("SELECT path, data FROM sro_files WHERE archive_id=?", (receipt["archive_id"],)))
    bindings = json.loads(archive["bindings.json"])["records"]
    aliases = [step["evidence"][0] for step in json.loads(archive["proposal.json"])["overlay"]["paths"][0]["steps"]]
    step_nodes = [bindings[alias]["node_id"] for alias in aliases]
    assert len(set(step_nodes)) == 2
    assert [step["evidence"] for step in json.loads(archive["overlay.json"])["paths"][0]["steps"]] == [[n] for n in step_nodes]
    review = archive["review.md"].decode()
    for position, alias in enumerate(aliases, 1):
        assert any(line.startswith(f"| {position} | conditional-route |") and line.endswith(f"| {alias} |")
                   for line in review.splitlines())
    traced = inspect_ontology_path(database, collection="default", name=source.name,
                                   snapshot_id=receipt["snapshot_id"], path_id="route-A-C")["value"]
    assert [[s["claim_id"], s["root_expression_id"], s["evidence_scope"], s["evidence_node_ids"]] for s in traced["steps"]] == [
        ["conditional-route", "conditional", "step", [node]] for node in step_nodes]
    assert [bindings[a]["record"]["text"] for a in aliases] == ["| A | B | routes |", "B[Review] -->|reports| C[Archive]"]


@pytest.mark.parametrize("wrong", ["other_claim", "unknown_alias"])
def test_v7_step_rejects_other_claims_source_or_unknown_alias(tmp_path, wrong):
    inputs = _source_bundle(MARKDOWN, "route.md", tmp_path)
    payload = path_payload(proposal_request(inputs, model="fixture", version=7))
    overlay = payload["overlay"]
    second_source = overlay["claims"][1]["evidence"][-1]
    assert second_source not in overlay["claims"][0]["evidence"]
    step = overlay["paths"][0]["steps"][0]
    step["evidence"] = [second_source if wrong == "other_claim" else "s9999999"]
    with pytest.raises(ValueError, match="(?i)evidence|unknown package/source alias"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=7)


def test_v7_resolver_keeps_failed_selector_and_exact_path_references(tmp_path):
    inputs = _source_bundle(MARKDOWN, "route.md", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=7)
    payload = path_payload(wire)
    edge = payload["overlay"]["expressions"][0]
    edge["arguments"][0]["value"]["selector"]["exact"] = "reports"  # Only present in the other step.
    manifest, files = render_semantic_proposal(inputs, response=response(payload), model="fixture", version=7)
    review = json.loads(files["review.json"])
    finding, = review["anchor_findings"]
    assert finding["source_id"] == edge["arguments"][0]["value"]["node_id"] and finding["position"] == 0
    assert finding["failure_reason"] == "exact_not_found_in_bound_unit"
    assert review["anchor_counts"]["unresolved"] == manifest["path_count"] == 1
    overlay = json.loads(files["overlay.json"])
    table = next(e for e in overlay["expressions"] if e["id"] == "table-edge")
    assert table["arguments"][0]["value"] == {"kind": "unknown", "reason": "unresolved_text_selector"}

    path, = payload["overlay"]["paths"]
    path["package_id"] = "p2"
    with pytest.raises(ValueError, match="unknown package/source alias"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=7)
    path["package_id"] = "p1"
    path["steps"][0]["from_position"] = 0
    with pytest.raises(ValueError, match="individual terms"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=7)
    del payload["overlay"]["paths"]
    manifest, files = render_semantic_proposal(inputs, response=response(payload), model="fixture", version=7)
    assert manifest["path_count"] == 0 and json.loads(files["overlay.json"])["paths"] == []
    prior = json.loads(proposal_request(inputs, model="fixture", version=6)["input"][1]["content"][0]["text"])
    assert all("representation" not in r for r in prior["records"])


def test_representation_hints_do_not_displace_original_evidence(tmp_path, monkeypatch):
    inputs = _source_bundle(MARKDOWN, "route.md", tmp_path)
    base = proposal_request(inputs, model="fixture", version=6)["input"][1]["content"][0]["text"]
    full = proposal_request(inputs, model="fixture", version=7)["input"][1]["content"][0]["text"]
    assert len(full.encode()) > len(base.encode())
    monkeypatch.setattr("sr_adapter.semantic_proposals.MAX_CONTEXT_BYTES", len(base.encode()))
    assert proposal_request(inputs, model="fixture", version=7)["input"][1]["content"][0]["text"] == base
    monkeypatch.setattr("sr_adapter.semantic_proposals.MAX_CONTEXT_BYTES", len(base.encode()) - 1)
    with pytest.raises(ValueError, match="byte budget"):
        proposal_request(inputs, model="fixture", version=7)


def test_v7_abstention_reports_zero_paths_on_ingest_and_review(tmp_path):
    source, database = tmp_path / "empty.txt", tmp_path / "ontology.sqlite"
    source.write_text("Unresolved.")

    def abstain(wire):
        context = json.loads(wire["input"][1]["content"][0]["text"])
        return response({"overlay": None, "notes": [], "coverage": [
            {"source_id": alias, "disposition": "unresolved", "claim_ids": [], "axiom_ids": [], "note": "Unresolved."}
            for alias in context["coverage_units"]]})

    receipt = ingest_ontology_source(source, database, proposal_version=7, complete=abstain, adapter_id="fixture", execute=True)
    assert receipt["status"] == "abstained" and receipt["path_count"] == receipt["axiom_count"] == receipt["claim_count"] == 0
    with sqlite3.connect(database) as connection:
        raw, = connection.execute("SELECT data FROM sro_ingestion_files WHERE run_id=? AND path='review.json'",
                                  (receipt["run_id"],)).fetchone()
    assert json.loads(raw)["path_count"] == 0
