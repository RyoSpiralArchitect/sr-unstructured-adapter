"""Verify path discovery, original-row syntax, citation boundaries and historical pinning."""
import json

import pytest

from sr_adapter.cli import main
from sr_adapter.local_ontology import inspect_ontology, inspect_ontology_path, list_ontologies, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_question import answer_ontology_question
from sr_adapter.ontology_tools import OntologyTools
from test_path_proposals import MARKDOWN, path_payload
from test_visual_relations import response


@pytest.fixture
def saved_route(tmp_path):
    database, document = tmp_path / "routes.sqlite", tmp_path / "route.md"
    document.write_bytes(MARKDOWN)
    receipt = ingest_ontology_source(document, database, proposal_version=7, execute=True,
                                     complete=lambda wire: response(path_payload(wire)), adapter_id="fixture")
    assert receipt["status"] == "complete", receipt
    return database, document, {"collection": "default", "name": document.name, "snapshot_id": receipt["snapshot_id"]}


def test_sqlite_path_search_historical_read_and_cli(saved_route, capsys):
    database, document, scope = saved_route
    assert list_ontologies(database)["entries"][0]["path_count"] == 1
    for mode in ("auto", "canonical"):
        hits = search_ontology(database, **scope, kind="claim", query="proposed second edge", verification=mode)["hits"]
        assert {h["id"] for h in hits} == {"table-claim", "diagram-claim"}

    # Replace the active entry with the same source bytes and an authored overlay with no path.
    def remove_path(wire):
        payload = path_payload(wire)
        payload["overlay"]["paths"] = []
        return response(payload)

    newer = ingest_ontology_source(document, database, proposal_version=7, execute=True, complete=remove_path,
                                   adapter_id="updated", expected_snapshot=scope["snapshot_id"])
    assert newer["status"] == "complete", newer
    document.unlink()
    assert list_ontologies(database)["entries"][0]["path_count"] == 0
    traced = inspect_ontology_path(database, **scope, path_id="route-A-C")
    assert traced["active_snapshot_id"] == newer["snapshot_id"] != scope["snapshot_id"]
    assert [r["id"] for r in traced["references"]] == ["table-claim", "diagram-claim"]
    assert [s["modality"] for s in traced["value"]["steps"]] == ["descriptive", "hypothetical"]
    records = {r["node_id"]: r["record"]["text"] for r in traced["value"]["source_records"]}
    forms = traced["value"]["source_representations"]
    assert {(form["kind"], records[node]) for node, form in forms.items()} == {
        ("markdown_table_row", "| A | B | routes |"), ("mermaid_edge", "B[Review] -->|reports| C[Archive]")}
    related_records = {r["node_id"]: r["record"]["text"] for r in traced["value"]["representation_source_records"]}
    table = next(form for form in forms.values() if form["kind"] == "markdown_table_row")
    assert related_records[table["separator_node_id"]] == "| --- | --- | --- |"
    assert table["separator_node_id"] not in {n for s in traced["value"]["steps"] for n in s["evidence_node_ids"]}
    assert not traced["inference_performed"]
    for wrong in ({"name": "other"}, {"snapshot_id": newer["snapshot_id"]}, {"path_id": "unknown"}):
        with pytest.raises(ValueError):
            inspect_ontology_path(database, **{**scope, "path_id": "route-A-C", **wrong})
    term = inspect_ontology(database, **scope, kind="term", id="urn:local:B")
    action = term["value"]["paths"][0]["inspect"]
    assert action["arguments"] == {**scope, "path_id": "route-A-C"}
    assert main(["knowledge", "ontology", "inspect-path", "--database", str(database), "--name", scope["name"],
                 "--snapshot-id", scope["snapshot_id"], "--path-id", "route-A-C"]) == 0
    assert json.loads(capsys.readouterr().out) == traced


def test_question_discovers_steps_then_cites_each_inspected_claim(saved_route, tmp_path):
    database, _, scope = saved_route
    tools = OntologyTools(database, ("default",), max_response_bytes=1024)
    path_args = {**scope, "path_id": "route-A-C"}
    assert tools.call("inspect_ontology_path", path_args)["error"]["code"] == "response_too_large"
    assert tools.call("inspect_ontology_path", {**path_args, "collection": "other"})["error"]["code"] == "collection_not_allowed"
    def complete(request):
        history = request["history"]
        if not history:
            actions = [{"name": "search_ontology", "arguments": {**scope, "query": "table-claim", "kind": "claim"}}]
        elif len(history) == 1:
            actions = [history[-1]["result"]["hits"][0]["inspect"]]
        elif len(history) == 2:
            from sr_adapter.ontology_context import unpack_ontology_context
            item, = unpack_ontology_context(request["evidence"])
            actions = [item["value"]["paths"][0]["inspect"]]
        elif len(history) == 3:
            path = history[-1]["result"]
            assert [step["claim_id"] for step in path["value"]["steps"]] == ["table-claim", "diagram-claim"]
            assert not path["value"]["scope_included"] and not path["value"]["evidence_included"]
            assert "source_records" not in path["value"] and "expressions" not in path["value"]
            assert "B[Review] -->|reports| C[Archive]" not in json.dumps(path)
            assert len(request["response_contract"]["citation_catalog"]) == 1
            actions = [path["inspect"][1]]
        else:
            catalog = request["response_contract"]["citation_catalog"]
            assert len(catalog) == 2
            return {"actions": [], "answer": {"text": "A routes to B. B reporting to C is proposed.",
                                               "citations": list(catalog)}}
        return {"actions": actions, "answer": None}

    receipt = answer_ontology_question(database, collections=("default",), question="Trace the proposed route.",
                                       complete=complete, destination=tmp_path / "answer")
    assert receipt["status"] == "complete", receipt
    assert receipt["inspection_count"] == 2 and receipt["tool_calls"] == 4
    assert {r["id"] for r in receipt["linked_citations"]} == {"table-claim", "diagram-claim"}
