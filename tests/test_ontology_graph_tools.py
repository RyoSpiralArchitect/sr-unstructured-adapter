"""Exercise real diagram CLI routes, bounded tools and the citation gate together."""
import json
from pathlib import Path

import pytest

from sr_adapter.cli import main
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_context import unpack_ontology_context
from sr_adapter.ontology_graphs import ingest_ontology_graphs
from sr_adapter.ontology_question import answer_ontology_question
from sr_adapter.ontology_tools import OntologyTools

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "approval-flow.md"


def test_cli_local_and_optional_agent_entrypoints(tmp_path, capsys):
    db = tmp_path / "graphs.db"

    def cli(command, *args, code=0):
        assert main(["knowledge", "ontology", command, "--database", str(db), *args]) == code
        return json.loads(capsys.readouterr().out)

    created = cli("ingest-graphs", str(EXAMPLE))
    assert created["submitted_requests"] == 0
    catalog = cli("graphs", "--name", EXAMPLE.name)
    assert catalog["graphs"] == created["graphs"]
    scope = ["--name", EXAMPLE.name, "--snapshot-id", created["snapshot_id"],
             "--graph-id", created["graphs"][0]["graph_id"]]
    chart = cli("inspect-graph", *scope)
    assert len(chart["nodes"]) == len(chart["edges"]) == 5
    neighbors = cli("neighbors", *scope, "--node-id", "B", "--direction", "incoming")
    assert neighbors["edges"] == chart["edges"][:1]
    assert cli("route", *scope, "--source-id", "A", "--target-id", "C")["route_kind"] == "composed"
    assert cli("route", *scope, "--source-id", "A", "--target-id", "C",
               "--max-hops", "1")["route_kind"] == "not_found_within_limit"
    preview = cli("ask", "--graphs", "--target", EXAMPLE.name, "--json", "どの矢印に条件がある？")
    assert preview["include_graphs"] and preview["model_calls"] == 0
    tools = cli("tools", "--collections", "default", "--graphs")
    assert any(t["name"] == "find_ontology_route" for t in tools["tools"])
    args = tmp_path / "args.json"
    args.write_text(json.dumps({**chart["reference"], "source_id": "A", "target_id": "A"}))
    result = cli("call", "find_ontology_route", "--arguments", str(args), "--collections", "default", "--graphs")
    assert result["hop_count"] == 3 and [n["id"] for n in result["nodes"]] == ["A", "B", "D", "A"]
    bad = tmp_path / "unsupported.md"
    bad.write_text('```mermaid\ngraph LR\nPRIVATE -.-> B\n```')
    failure = cli("ingest-graphs", str(bad), code=1)
    assert "unsupported_statement at line 3" in failure["message"] and "PRIVATE" not in str(failure)


@pytest.fixture
def chart(tmp_path):
    db = tmp_path / "graphs.sqlite"
    receipt = ingest_ontology_graphs(EXAMPLE, db)
    return db, {"name": EXAMPLE.name, "collection": "default", "snapshot_id": receipt["snapshot_id"],
                "graph_id": receipt["graphs"][0]["graph_id"]}


def test_graph_discovery_requires_opt_in_and_pinned_scope(chart):
    db, scope = chart
    name = "find_ontology_route"
    args = {**scope, "source_id": "A", "target_id": "C"}
    assert OntologyTools(db, ("default",)).call(name, args)["error"]["code"] == "unknown_tool"
    with pytest.raises(ValueError):
        OntologyTools(db, ("default",), include_graphs="false")
    tools = OntologyTools(db, ("default",), include_graphs=True)
    for overrides, reason in [({"collection": "elsewhere"}, "collection_not_allowed"),
                              ({"max_hops": True}, "invalid_arguments"), ({"max_hops": 33}, "invalid_arguments"),
                              ({"snapshot_id": None}, "invalid_arguments"), ({"node_id": "X"}, "invalid_arguments"),
                              ({"source_id": "撮影申請"}, "ontology_unavailable")]:
        assert tools.call(name, {**args, **overrides})["error"]["code"] == reason
    tiny = OntologyTools(db, ("default",), include_graphs=True, max_response_bytes=1024)
    assert tiny.call(name, args)["error"]["code"] == "response_too_large"
    lone = tools.call("ontology_graph_neighbors", {**scope, "node_id": "E"})
    assert not lone["edges"] and len(lone["inspect"]) == 1
    assert tools.call(**lone["inspect"][0])["value"]["expressions"][0]["predicate"].endswith("showsNode")


def test_question_routes_to_inspected_edge_claims_only(chart, tmp_path):
    db, scope = chart
    run = tmp_path / "answer"
    raw_lines = EXAMPLE.read_text(encoding="utf-8").splitlines()

    def respond(request):
        history = request["history"]
        assert any(t["name"] == "list_ontology_graphs" for t in request["tools"])
        catalog = request["response_contract"]["citation_catalog"]
        if not history:
            actions = [{"name": "inspect_ontology_graph", "arguments": scope}]
        elif len(history) == 1:
            chart = history[-1]["result"]
            assert not catalog and not chart["evidence_included"]
            assert "inspect_edge" in chart and "inspect" not in chart
            actions = [{"name": "find_ontology_route", "arguments": {**scope, "source_id": "A", "target_id": "C"}}]
        elif len(history) == 2:
            route = history[-1]["result"]
            assert route["route_kind"] == "composed" and not catalog
            assert "references" not in route and raw_lines[4] not in json.dumps(route, ensure_ascii=False)
            actions = route["inspect"]
        else:
            assert len(catalog) == 2
            items = unpack_ontology_context(request["evidence"])
            assert [i["reference"]["id"] for i in items] == [e["id"] for e in history[1]["result"]["edges"]]
            for item in items:
                value = item["value"]
                assert value["context_scope"] == "full_document_lines_and_cited_source_records"
                assert value["source_context"]["document_lines"] == [
                    {"line": i, "text": line} for i, line in enumerate(raw_lines, 1) if line.strip()
                ]
                for record in value["source_records"]:
                    row = record["record"]
                    assert row["text"] == raw_lines[row["line_start"] - 1]
            return {"actions": [], "answer": {"text": "A→B→C。承認時のみはB→Cに付く。", "citations": list(catalog)}}
        return {"actions": actions, "answer": None}

    r = answer_ontology_question(db, collections=("default",), question="A→C?", include_graphs=True,
                                 target_names=[EXAMPLE.name], destination=run, complete=respond)
    assert r["status"] == "complete" and r["inspection_count"] == 2 and r["tool_calls"] == 4
    assert {p["location"]["line_start"] for c in read_ontology_answer(run)["citations"]
            for p in c["passages"]} == {4, 5, 6}


def test_reading_a_route_alone_does_not_authorize_a_citation(chart, tmp_path):
    db, scope = chart

    def respond(request):
        if not request["history"]:
            return {"actions": [{"name": "find_ontology_route", "arguments": {
                **scope, "source_id": "A", "target_id": "C"}}], "answer": None}
        route = request["history"][0]["result"]
        assert not request["response_contract"]["citation_catalog"]
        return {"actions": [], "answer": {"text": "A→B", "citations": [route["inspect"][0]["arguments"]]}}

    result = answer_ontology_question(db, collections=("default",), question="A→C?", include_graphs=True,
                                      destination=tmp_path / "answer", complete=respond)
    assert result["status"] == "needs_review" and not result["linked_citations"]


def test_full_line_budget_chain_fits_default_navigation_tool(tmp_path):
    # 497 statements plus both fences and a header reach the 500-unit reader limit.
    source, db = tmp_path / "chain.md", tmp_path / "chain.sqlite"
    arrows = [f"N{i} --> N{i+1}" for i in range(497)]
    source.write_text("\n".join(["```mermaid", "flowchart LR", *arrows, "```"]), encoding="utf-8")
    saved = ingest_ontology_graphs(source, db)
    ref = {"name": source.name, "collection": "default", "snapshot_id": saved["snapshot_id"],
           "graph_id": saved["graphs"][0]["graph_id"]}
    tools = OntologyTools(db, ("default",), include_graphs=True)
    result = tools.call("inspect_ontology_graph", ref)
    assert result["status"] == "complete"
    assert len(result["edges"]) == len(result["references"]) == len(arrows)
    assert result["inspect_edge"]["scope"] == {**{k: ref[k] for k in ref if k != "graph_id"}, "kind": "claim"}
    assert [r["id"] for r in result["references"]] == [e["id"] for e in result["edges"]]
    first = tools.call("inspect_ontology", result["references"][0])
    assert first["status"] == "complete"
    assert len(first["value"]["source_context"]["document_lines"]) == 500
