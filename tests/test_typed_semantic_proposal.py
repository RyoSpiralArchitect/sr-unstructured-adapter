"""Opt-in typed proposals and replay from the original source and response."""
from copy import deepcopy
import json
import sqlite3

import pytest

from sr_adapter.ontology_ingest import _source_bundle, ingest_ontology_source, ontology_ingestion_status
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.semantic_proposals import (TYPED_VERSION, proposal_instructions, proposal_request, proposal_schema,
                                           render_semantic_proposal)
from test_ontology_ingest import proposed
from test_visual_relations import response


SOURCE = b"A or B, exclusively, exactly when C.\nMio is a reviewer."


def typed_payload(wire):
    payload = json.loads(proposed(wire)["output"][0]["content"][0]["text"])
    operator_unit, membership_unit = [entry["source_id"] for entry in payload["coverage"]]
    payload["coverage"][1].update(disposition="represented", axiom_ids=["membership"])
    overlay = payload["overlay"]
    overlay["terms"].extend({"iri": "urn:test:" + label, "kind": kind, "label": label}
                            for label, kind in [("Mio", "individual"), ("Reviewer", "class"), ("Person", "class")])
    overlay["axioms"] = [
        {"id": "membership", "kind": "instance_of", "left": "urn:test:Mio", "right": "urn:test:Reviewer",
         "evidence": [membership_unit]},
        {"id": "vocabulary", "kind": "subclass", "left": "urn:test:Reviewer", "right": "urn:test:Person"}]
    atom = overlay["expressions"][0]
    expressions = []
    for name in ("A", "B", "C"):
        child = deepcopy(atom)
        child["id"] = name
        child["arguments"][0]["value"].update(node_id=operator_unit,
                                              selector={"kind": "text", "exact": name, "occurrence": 0})
        expressions.append(child)
    expressions.extend([
        {"id": "exclusive", "package_id": atom["package_id"], "operator": "xor", "operands": ["A", "B"]},
        {"id": "condition", "package_id": atom["package_id"], "operator": "iff", "operands": ["exclusive", "C"]}])
    overlay["expressions"] = expressions
    overlay["claims"][0]["expression_id"] = "condition"
    return payload


def test_v6_strict_schema_requires_binary_forms_and_membership_evidence():
    assert TYPED_VERSION == 6
    instructions = proposal_instructions(TYPED_VERSION)
    assert "coverage.axiom_ids" in instructions and "coverage.claim_ids" in instructions
    assert "only source-supported declarations" in instructions
    assert "operators are atom,and,or,not,implies,xor,iff." in instructions
    assert "If no supported claim can be proposed" not in instructions
    assert "'represented' requires claim_ids" not in instructions
    definitions = proposal_schema(version=TYPED_VERSION)["$defs"]
    operators = {variant["properties"]["operator"]["enum"][0]: variant["properties"]
                 for variant in definitions["ExpressionV3"]["anyOf"]}
    for name in ("xor", "iff"):
        properties = operators[name]
        assert properties["operands"]["minItems"] == properties["operands"]["maxItems"] == 2
        assert properties["arguments"]["maxItems"] == 0
        assert properties["predicate"] == {"type": "null"}
    assert "axiom_ids" in definitions["CoverageV6"]["required"]
    claimed, declarations_only = (x["properties"] for x in definitions["ProposedOverlayV3"]["anyOf"])
    assert claimed["claims"]["minItems"] == claimed["expressions"]["minItems"] == 1
    assert declarations_only["claims"]["maxItems"] == 0 and declarations_only["axioms"]["minItems"] == 1
    for branch in definitions["AxiomV3"]["anyOf"]:
        properties = branch["properties"]
        assert set(properties) == set(branch["required"])
        assert branch["additionalProperties"] is False
        if "instance_of" in properties["kind"]["enum"]:
            assert properties["kind"]["enum"] == ["instance_of"]
            assert properties["evidence"]["minItems"] == 1
        else:
            assert properties["evidence"].get("minItems", 0) == 0


@pytest.fixture
def prepared(tmp_path):
    inputs = _source_bundle(SOURCE, "document.txt", tmp_path)
    wire = proposal_request(inputs, model="fixture", version=TYPED_VERSION)
    return inputs, wire, typed_payload(wire)


@pytest.mark.parametrize("invalid", ["uncited", "non_coverage_record", "unknown_alias", "coverage_credit", "wrong_claim",
                                       "wrong_axiom", "missing_axiom", "duplicate_axiom", "context_with_axiom"])
def test_invalid_axiom_evidence_and_claim_coverage_are_rejected(prepared, invalid):
    inputs, wire, payload = prepared
    membership = payload["overlay"]["axioms"][0]
    if invalid in {"uncited", "non_coverage_record", "unknown_alias"}:
        # Isolate declaration validation from the independent coverage-ID checks.
        payload["coverage"][1].update(disposition="context_only", axiom_ids=[])
    if invalid == "uncited":
        membership.pop("evidence")
    elif invalid == "non_coverage_record":
        context = json.loads(wire["input"][1]["content"][0]["text"])
        membership["evidence"] = [next(r["id"] for r in context["records"] if r["id"] not in context["coverage_units"])]
    elif invalid == "unknown_alias":
        membership["evidence"] = ["unbound"]
    elif invalid == "coverage_credit":
        payload["coverage"][1].update(disposition="represented", claim_ids=["membership"])
    elif invalid == "wrong_claim":
        payload["coverage"][1].update(disposition="represented", claim_ids=["c1"])
    elif invalid == "wrong_axiom":
        payload["coverage"][0]["axiom_ids"] = ["membership"]
    elif invalid == "missing_axiom":
        payload["coverage"][1]["axiom_ids"] = ["c1"]
    elif invalid == "duplicate_axiom":
        payload["coverage"][1]["axiom_ids"] *= 2
    else:
        payload["coverage"][1]["disposition"] = "context_only"
    with pytest.raises(ValueError, match="evidence|Coverage"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)


def test_valid_v6_record_preserves_aliases_for_replay_and_resolves_them_in_overlay(prepared):
    inputs, _, payload = prepared
    manifest, files = render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)
    assert manifest["version"] == 6
    assert json.loads(files["semantics/manifest.json"])["profile"] == "relation_semantics/3"
    review = json.loads(files["review.json"])
    assert review["coverage_counts"] == {"represented": 2, "context_only": 0, "unresolved": 0}
    assert review["coverage"][1]["claim_ids"] == [] and review["coverage"][1]["axiom_ids"] == ["membership"]
    assert manifest["axiom_count"] == review["axiom_count"] == 2
    assert review["anchor_counts"]["selected_text"] == 3
    alias = review["coverage"][1]["source_id"]
    assert json.loads(files["proposal.json"])["overlay"]["axioms"][0]["evidence"] == [alias]
    assert f"| {alias} | represented |  | membership |" in files["review.md"].decode()
    overlay = json.loads(files["overlay.json"])
    assert overlay["version"] == 3 and manifest["claim_count"] == 1
    axioms = {a["id"]: a for a in overlay["axioms"]}
    assert axioms["membership"]["evidence"] == [json.loads(files["bindings.json"])["records"][alias]["node_id"]]
    assert axioms["vocabulary"]["evidence"] == []
    expressions = {e["id"]: e for e in overlay["expressions"]}
    assert expressions["exclusive"]["operands"] == ["A", "B"]
    assert expressions["condition"]["operands"] == ["exclusive", "C"]
    with pytest.raises(ValueError):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=5)


@pytest.mark.parametrize("recover", [False, True])
def test_raw_v6_ingest_and_offline_recovery_preserve_typed_proposal(tmp_path, monkeypatch, recover):
    source, database = tmp_path / "document.txt", tmp_path / "ontology.sqlite"
    source.write_bytes(SOURCE)
    calls = []

    def complete(wire):
        calls.append(wire)
        return response(typed_payload(wire))

    with monkeypatch.context() as step:
        if recover:
            def fail_once(*args, **kwargs):
                raise ValueError("Simulated local validation failure after the response was saved")
            step.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", fail_once)
        receipt = ingest_ontology_source(source, database, adapter_id="fixture", complete=complete,
                                         execute=True, proposal_version=TYPED_VERSION)
    assert len(calls) == receipt["submitted_requests"] == 1
    assert receipt["model"] == calls[0]["model"] == "gpt-6-luna"
    if recover:
        assert receipt["status"] == "failed" and receipt["stage"] == "semantics_validating"
        original = ontology_ingestion_status(database, receipt["run_id"])
        source.unlink()
        monkeypatch.setattr("httpx.Client", lambda *a, **k: pytest.fail("Recovery called a model"))
        receipt = recover_ontology_ingestion(database, original["run_id"])
        assert receipt["recovered_from_run_id"] == original["run_id"]
        assert receipt["planned_model_requests"] == receipt["submitted_requests"] == 0
        assert ontology_ingestion_status(database, original["run_id"]) == original
    assert receipt["status"] == "complete", receipt
    assert receipt["proposal_version"] == TYPED_VERSION and receipt["readback_verified"]
    with sqlite3.connect(database) as connection:
        archive = dict(connection.execute("SELECT path, data FROM sro_files WHERE archive_id=?", (receipt["archive_id"],)))
        assert json.loads(archive["request.json"]) == calls[0]
        overlay = json.loads(archive["overlay.json"])
        assert overlay["version"] == 3
        assert any(a["kind"] == "instance_of" and a["evidence"] for a in overlay["axioms"])


def test_glossary_only_imports_cited_membership_with_zero_claims(tmp_path):
    source, database = tmp_path / "glossary.txt", tmp_path / "ontology.sqlite"
    source.write_bytes(b"Mio is a reviewer.")

    def glossary(wire):
        context = json.loads(wire["input"][1]["content"][0]["text"])
        unit, = context["coverage_units"]
        return response({"overlay": {"description": "Glossary", "roles": [], "claim_links": [],
            "terms": [{"iri": "urn:test:Mio", "kind": "individual", "label": "Mio"},
                      {"iri": "urn:test:Reviewer", "kind": "class", "label": "Reviewer"}],
            "axioms": [{"id": "entry", "kind": "instance_of", "left": "urn:test:Mio", "right": "urn:test:Reviewer",
                        "evidence": [unit]}], "claims": [], "expressions": []},
            "coverage": [{"source_id": unit, "disposition": "represented", "claim_ids": [], "axiom_ids": ["entry"],
                          "note": "Glossary membership."}], "notes": []})

    receipt = ingest_ontology_source(source, database, proposal_version=TYPED_VERSION, complete=glossary,
                                     adapter_id="fixture", execute=True)
    assert receipt["status"] == "complete", receipt
    assert receipt["claim_count"] == 0 and receipt["axiom_count"] == 1 and receipt["readback_verified"]
    with sqlite3.connect(database) as connection:
        archive = dict(connection.execute("SELECT path,data FROM sro_files WHERE archive_id=?", (receipt["archive_id"],)))
        report = json.loads(archive["review.json"])
        assert report["claim_count"] == 0 and report["axiom_count"] == 1
        assert report["coverage"][0]["claim_ids"] == [] and report["coverage"][0]["axiom_ids"] == ["entry"]
        assert json.loads(archive["overlay.json"])["claims"] == json.loads(archive["overlay.json"])["expressions"] == []


def test_empty_v6_overlay_requires_abstention(prepared):
    inputs, _, payload = prepared
    payload["overlay"].update(axioms=[], claims=[], expressions=[])
    with pytest.raises(ValueError, match="at least one claim or axiom"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)


@pytest.mark.parametrize("field", ["axiom_ids", "claim_ids"])
@pytest.mark.parametrize("disposition", ["context_only", "unresolved", "represented"])
def test_v6_requires_complete_reciprocal_coverage(prepared, field, disposition):
    inputs, _, payload = prepared
    unit = payload["coverage"][1]
    # The same unit is cited independently by an axiom and a claim.
    payload["overlay"]["claims"][0]["evidence"].append(unit["source_id"])
    unit.update(disposition=disposition, claim_ids=["c1"], axiom_ids=["membership"])
    unit[field] = []
    if disposition == "context_only":
        unit.update(claim_ids=[], axiom_ids=[])
    with pytest.raises(ValueError, match="must list every citing ID"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)


def test_v6_declaration_only_overlay_needs_at_least_one_grounded_axiom(prepared):
    inputs, _, payload = prepared
    overlay = payload["overlay"]
    subclass = next(a for a in overlay["axioms"] if a["kind"] == "subclass")
    overlay.update(claims=[], expressions=[], axioms=[subclass])
    for entry in payload["coverage"]:
        entry.update(disposition="context_only", claim_ids=[], axiom_ids=[])
    with pytest.raises(ValueError, match="declaration-only proposal requires original source-unit evidence"):
        render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)

    # A cited structural declaration can ground a declaration-only proposal.
    unit = payload["coverage"][0]
    subclass["evidence"] = [unit["source_id"]]
    unit.update(disposition="represented", axiom_ids=[subclass["id"]])
    manifest, _ = render_semantic_proposal(inputs, response=response(payload), model="fixture", version=TYPED_VERSION)
    assert manifest["axiom_count"] == 1 and manifest["claim_count"] == 0
