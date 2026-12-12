"""Graph policy CLI round trips run entirely against local SQLite."""
import io
import json
from pathlib import Path
import sys

import pytest

from sr_adapter.cli import main


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "approval-flow.md"


@pytest.fixture
def cli(tmp_path, capsys, monkeypatch):
    database = tmp_path / "routes.sqlite"
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected model request"))

    def invoke(command, *args, stdin=None, code=0):
        if stdin is not None:
            stream = io.TextIOWrapper(io.BytesIO(stdin.encode()))
            monkeypatch.setattr(sys, "stdin", stream)
        assert main(["knowledge", "ontology", command, "--database", str(database), *args]) == code
        if stdin is not None:
            assert not stream.closed
        return json.loads(capsys.readouterr().out)

    return invoke


def bind_example(cli, *collection):
    saved = cli("ingest-graphs", str(EXAMPLE), *collection)
    scope = [*collection, "--name", EXAMPLE.name, "--snapshot-id", saved["snapshot_id"],
             "--graph-id", saved["graphs"][0]["graph_id"]]
    graph = cli("inspect-graph", *scope)
    bindings = [{"edge_id": edge["id"], "unconditional": True} for edge in graph["edges"]]
    result = cli("bind-graph", *scope, "--bindings", "-", stdin=json.dumps(bindings))
    assert result["status"] == "committed"
    return result["policy_id"], bindings


def test_policy_and_bounded_route_keep_collection_and_arrow_ids(cli, tmp_path):
    collection = ["--collection", "office"]
    policy, bindings = bind_example(cli, *collection)
    scope = [*collection, "--policy-id", policy]
    inspected = cli("inspect-policy", *scope)
    assert {item["edge_id"] for item in inspected["bindings"]} == {item["edge_id"] for item in bindings}
    assert cli("inspect-policy", "--policy-id", policy, code=1)["status"] == "failed"
    endpoints = ["--source-id", "A", "--target-id", "C"]
    result = cli("guarded-route", *scope, *endpoints, "--facts", "-", stdin="{}")
    assert result["route_state"] == "reachable"
    assert result["route"]["max_hops"] == 8
    assert [e["id"] for e in result["route"]["edges"]] == [b["edge_id"] for b in bindings[:2]]
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    limited = cli("guarded-route", *scope, *endpoints, "--max-hops", "1", "--facts", str(facts))
    assert limited["route_state"] == "not_found_within_limit" and limited["route"] is None


def test_named_scenarios_for_tools_call_and_ask_preview(cli, tmp_path):
    policy, _ = bind_example(cli)
    scenario = {"approved": {"collection": "default", "policy_id": policy,
                              "source_id": "A", "target_id": "C", "facts": {}}}
    scenarios = tmp_path / "scenarios.json"
    scenarios.write_text(json.dumps(scenario))
    options = ["--graphs", "--scenarios", str(scenarios)]
    tools = cli("tools", "--collections", "default", *options)
    assert any(t["name"] == "evaluate_ontology_route" for t in tools["tools"])
    arguments = tmp_path / "args.json"
    arguments.write_text(json.dumps({"collection": "default", "scenario": "approved"}))
    result = cli("call", "evaluate_ontology_route", "--collections", "default", "--arguments", str(arguments),
                 "--graphs", "--scenarios", "-", stdin=json.dumps(scenario))
    assert result["route_state"] == "reachable"
    preview = cli("ask", "--target", EXAMPLE.name, "--json", *options, "承認後の経路は？")
    assert preview["status"] == "prepared" and preview["include_graphs"] and preview["model_calls"] == 0
    assert preview["route_scenarios"] == ["approved"]


@pytest.mark.parametrize("command,args", [
    ("ask", ["--target", EXAMPLE.name, "--json", "経路は？"]),
    ("tools", ["--collections", "default"]),
    ("call", ["evaluate_ontology_route", "--collections", "default", "--arguments", "unused.json"]),
])
def test_scenarios_require_graph_opt_in(cli, command, args):
    failure = cli(command, *args, "--scenarios", "-", stdin="{}", code=1)
    assert failure["error_type"] == "ValueError"


@pytest.mark.parametrize("command,args,raw", [
    ("bind-graph", ["--name", EXAMPLE.name, "--snapshot-id", "0" * 64, "--graph-id", "g", "--bindings", "-"],
     '[{"secret":"PRIVATE","nested":{"edge_id":"x","edge_id":"y"}}]'),
    ("bind-graph", ["--name", EXAMPLE.name, "--snapshot-id", "0" * 64, "--graph-id", "g", "--bindings", "-"],
     " " * (1024 * 1024) + "[]"),
    ("guarded-route", ["--policy-id", "0" * 64, "--source-id", "A", "--target-id", "B", "--facts", "-"],
     '{"PRIVATE":{"x":true,"x":false}}'),
    ("guarded-route", ["--policy-id", "0" * 64, "--source-id", "A", "--target-id", "B", "--facts", "-"],
     " " * 65536 + "{}"),
    ("tools", ["--collections", "default", "--graphs", "--scenarios", "-"], '{"PRIVATE":{"facts":{},"facts":{}}}'),
    ("tools", ["--collections", "default", "--graphs", "--scenarios", "-"], '{"PRIVATE":NaN}'),
    ("tools", ["--collections", "default", "--graphs", "--scenarios", "-"], " " * 65536 + "{}"),
    ("tools", ["--collections", "default", "--graphs", "--scenarios", "-"], "[]"),
], ids=["duplicate-binding", "large-bindings", "duplicate-fact", "large-facts",
        "duplicate-scenario-field", "non-json-number", "large-scenarios", "scenario-array"])
def test_reject_ambiguous_or_oversized_json_before_dispatch(cli, command, args, raw, monkeypatch):
    def unexpected(*a, **kw):
        pytest.fail("Unsafe input passed to the policy or tool layer")

    if command == "tools":
        monkeypatch.setattr("sr_adapter.ontology_tools.OntologyTools", unexpected)
    else:
        method = "bind_ontology_graph" if command == "bind-graph" else "evaluate_ontology_route"
        monkeypatch.setattr(f"sr_adapter.ontology_routes.{method}", unexpected)
    failure = cli(command, *args, stdin=raw, code=1)
    assert failure["error_type"] == "ValueError" and "PRIVATE" not in str(failure)
