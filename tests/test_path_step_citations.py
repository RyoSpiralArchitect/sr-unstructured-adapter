"""Two atoms in one claim can cite distinct original lines along the same path."""
from sr_adapter.local_ontology import inspect_ontology_path
from sr_adapter.ontology_context import unpack_ontology_context
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_question import answer_ontology_question
from test_path_proposals import MARKDOWN, path_payload
from test_visual_relations import response


def test_compound_claim_preserves_each_hops_evidence_from_sqlite_through_question(tmp_path):
    document, database = tmp_path / "route.md", tmp_path / "route.sqlite"
    document.write_bytes(MARKDOWN)

    def propose(wire):
        payload = path_payload(wire)
        overlay = payload["overlay"]
        table, diagram = overlay["claims"]
        claim = {**table, "id": "joint-reading", "expression_id": "both-edges", "modality": "hypothetical",
                 "evidence": list(dict.fromkeys([*table["evidence"], *diagram["evidence"]]))}
        overlay["expressions"].append({"id": "both-edges", "operator": "and", "package_id": claim["package_id"],
                                       "operands": [table["expression_id"], diagram["expression_id"]]})
        overlay["claims"] = [claim]
        for step, atom in zip(overlay["paths"][0]["steps"], overlay["expressions"][:2]):
            wording = next(arg["value"] for arg in atom["arguments"] if arg["role"] == "urn:local:wording")
            step.update(claim_id=claim["id"], evidence=[wording["node_id"]])
        for entry in payload["coverage"]:
            entry["claim_ids"] = [claim["id"]] if entry["source_id"] in claim["evidence"] else []
        return response(payload)

    saved = ingest_ontology_source(document, database, execute=True, proposal_version=7, complete=propose,
                                   adapter_id="joint-reading-fixture")
    assert saved["status"] == "complete", saved
    document.unlink()
    scope = {"collection": "default", "name": document.name, "snapshot_id": saved["snapshot_id"]}
    path_args = {**scope, "path_id": "route-A-C"}
    value = inspect_ontology_path(database, **path_args)["value"]
    enclosing, = value["claims"]
    assert enclosing["id"] == "joint-reading" and enclosing["expression_id"] == "both-edges"
    root = next(expr for expr in value["expressions"] if expr["id"] == enclosing["expression_id"])
    assert root["operator"] == "and" and root["operands"] == ["table-edge", "diagram-edge"]
    steps = value["steps"]
    assert [(s["claim_id"], s["root_expression_id"], s["expression_id"], s["evidence_scope"]) for s in steps] == [
        ("joint-reading", "both-edges", "table-edge", "step"), ("joint-reading", "both-edges", "diagram-edge", "step")]
    (row,), (edge,) = [s["evidence_node_ids"] for s in steps]
    assert row != edge and {row, edge} < set(enclosing["evidence"])
    expected = {row: (4, "| A | B | routes |"), edge: (9, "B[Review] -->|reports| C[Archive]")}

    def check_originals(trace):
        records = {r["node_id"]: r["record"] for r in trace["source_records"]}
        assert {node: (records[node]["line_start"], records[node]["text"]) for node in expected} == expected

    check_originals(value)

    def answer(request):
        history = request["history"]
        if not history:
            return {"actions": [{"name": "inspect_ontology_path", "arguments": path_args}], "answer": None}
        catalog = request["response_contract"]["citation_catalog"]
        if len(history) == 1:
            navigation = history[0]["result"]
            assert not catalog and not navigation["value"]["evidence_included"]
            assert [(s["expression_id"], s["evidence_scope"], s["evidence_node_ids"])
                    for s in navigation["value"]["steps"]] == [
                ("table-edge", "step", [row]), ("diagram-edge", "step", [edge])]
            assert "source_records" not in navigation["value"]
            reference = {**scope, "kind": "claim", "id": "joint-reading"}
            assert navigation["references"] == [reference, reference]
            assert navigation["inspect"] == [{"name": "inspect_ontology", "arguments": reference}]
            return {"actions": navigation["inspect"], "answer": None}
        inspected, = unpack_ontology_context(request["evidence"])
        check_originals(inspected["value"])
        handle, = catalog
        return {"actions": [], "answer": {"text": "The two hops form one hypothetical joint reading.",
                                           "citations": [handle]}}

    receipt = answer_ontology_question(database, collections=("default",), question="Which lines support each step?",
                                       complete=answer, destination=tmp_path / "answer", max_inspections=1)
    assert receipt["status"] == "complete", receipt
    assert receipt["tool_calls"] == 2 and receipt["inspection_count"] == 1
    assert receipt["linked_citations"] == [{**scope, "kind": "claim", "id": "joint-reading"}]
