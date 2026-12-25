"""Named scenarios are an opt-in, read-only discovery step before citation."""

from copy import deepcopy
import json

import pytest

from guarded_graph_fixture import make_rules
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_ask import ask_ontology
from sr_adapter.ontology_context import unpack_ontology_context
from sr_adapter.ontology_question import answer_ontology_question
from sr_adapter.ontology_routes import bind_ontology_graph
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_ontology_routes import EXAMPLE, _graph, _guard
from test_ontology_wal_snapshot import _journal_mode, _wal_is_patched

TOOL = "evaluate_ontology_route"
ARGS = {"collection": "default", "scenario": "承認待ち"}


@pytest.fixture
def configured(tmp_path):
    db = tmp_path / "rules.sqlite"
    _, refs, ids = make_rules(tmp_path, db)
    scope, (start, normal, detour, special) = _graph(db, EXAMPLE)
    policy = bind_ontology_graph(db, **scope, bindings=[
        {"edge_id": start["id"], "unconditional": True}, _guard(normal, "ordinary", refs, ids),
        {"edge_id": detour["id"], "unconditional": True}, _guard(special, "special", refs, ids),
    ])
    scenario = {"collection": "default", "policy_id": policy["policy_id"], "source_id": "A", "target_id": "C",
                "facts": {"approved": None, "frozen": False, "special": False}}
    return db, {"承認待ち": scenario, "特例": {**scenario, "facts": {"approved": True, "frozen": True, "special": True}}}


def test_host_scenarios_cannot_be_overridden_or_cross_collections(configured):
    db, scenarios = configured
    plain = OntologyTools(db, ("default",), include_graphs=True)
    assert plain.call(TOOL, ARGS)["error"]["code"] == "unknown_tool"
    with pytest.raises(ValueError):
        OntologyTools(db, ("default",), route_scenarios=scenarios)
    tools = OntologyTools(db, ("default", "other"), include_graphs=True, route_scenarios=scenarios)
    scenarios["承認待ち"]["facts"]["approved"] = True
    for overrides in ({"effects": {"approved": True}}, {"policy_id": "f" * 64}, {"facts": {"approved": True}}, {"source_id": "B"},
                      {"scenario": "unknown"}, {"scenario": None}, {"max_hops": 4}, {"database": "other.db"}):
        assert tools.call(TOOL, {**ARGS, **overrides})["error"]["code"] == "invalid_arguments"
    assert tools.call(TOOL, {**ARGS, "collection": "other"})["error"]["code"] == "collection_not_allowed"
    result = tools.call(TOOL, ARGS)
    assert result["route_state"] == "undetermined" and result["route"] is None
    assert result["transition_mode"] == "fixed_inputs" and "trace" not in result
    assert result["witness"] == {"nodes": ["A", "B", "C"], "edge_indices": [0, 1]}
    assert result["facts"]["approved"] is None and result["historical"] is False
    assert "ただし凍結中は対象外" not in json.dumps(result, ensure_ascii=False)
    tiny = OntologyTools(db, ("default",), include_graphs=True, route_scenarios=scenarios, max_response_bytes=1024)
    assert tiny.call(TOOL, ARGS)["error"]["code"] == "response_too_large"


def test_bad_scenario_configuration_fails_before_the_model(tmp_path):
    base = {"collection": "default", "policy_id": "0" * 64, "source_id": "A", "target_id": "B", "facts": {}}
    bad = [{}, [], {"": base}, {str(i): base for i in range(13)}]
    for override in [{"collection": "other"}, {"source_id": ""}, {"target_id": None}, {"policy_id": "x"},
                     {"facts": {"a": 1}}, {"facts": []}, {"max_hops": False}, {"max_hops": 33}, {"other": 1},
                     {"facts": {str(i): True for i in range(9000)}}]:
        bad.append({"one": {**base, **override}})
    for scenarios in bad:
        with pytest.raises(ValueError):
            OntologyTools(tmp_path / "missing", ("default",), include_graphs=True, route_scenarios=scenarios)


def test_discovery_links_only_the_inspected_arrow_and_rule_sources(configured, tmp_path):
    db, scenarios = configured
    destination = tmp_path / "answer"
    original = deepcopy(scenarios)
    refs = []

    def respond(request):
        history = request["history"]
        catalog = request["response_contract"]["citation_catalog"]
        if not history:
            scenarios.clear()
            return {"actions": [{"name": TOOL, "arguments": {**ARGS, "scenario": name}} for name in original],
                    "answer": None}
        if len(history) == 2:
            assert not catalog and history[0]["result"]["route"] is None
            route = history[1]["result"]
            assert "references" not in route and not route["evidence_included"]
            assert route["route"] == {"nodes": ["A", "B", "D", "C"], "edge_indices": [0, 2, 3]}
            for i in route["route"]["edge_indices"]:
                edge = route["edges"][i]
                action = route["inspect"][edge["arrow_inspect_index"]]
                assert action["arguments"]["name"] == EXAMPLE.name and edge["state"] == "open"
            final = route["edges"][3]
            assert route["inspect"][final["rule_inspect_index"]]["arguments"]["name"] == "rules.pdf"
            refs.extend(act["arguments"] for act in route["inspect"])
            return {"actions": route["inspect"], "answer": None}
        assert len(catalog) == len(refs) == 6
        assert [r["reference"] for r in unpack_ontology_context(request["evidence"])] == refs
        return {"actions": [], "answer": {"text": "承認待ちは保留。特例はA→B→D→C。", "citations": list(catalog)}}

    result = answer_ontology_question(db, collections=("default",), question="通常と特例は？",
                                      target_names=[EXAMPLE.name, "rules.pdf"], include_graphs=True,
                                      route_scenarios=scenarios, complete=respond, destination=destination)
    assert result["status"] == "complete" and result["inspection_count"] == 6 and result["tool_calls"] == 8
    assert [item["reference"] for item in read_ontology_answer(destination)["citations"]] == sorted(refs, key=canonical_json)


def test_navigation_alone_cannot_be_cited(configured, tmp_path):
    db, scenarios = configured

    def respond(request):
        if not request["history"]:
            return {"actions": [{"name": TOOL, "arguments": ARGS}], "answer": None}
        ref = request["history"][0]["result"]["inspect"][0]["arguments"]
        return {"actions": [], "answer": {"text": "承認待ち", "citations": [ref]}}

    result = answer_ontology_question(db, collections=("default",), question="通常？", include_graphs=True,
                                      route_scenarios=scenarios, complete=respond, destination=tmp_path / "answer")
    assert result["status"] == "needs_review" and not result["linked_citations"]


def test_distinct_inspection_indices_for_parallel_edges_and_repeated_rule_ids(tmp_path):
    db, path = tmp_path / "versions.db", tmp_path / "arrows.md"
    first, old, old_ids = make_rules(tmp_path, db)
    _, new, new_ids = make_rules(tmp_path, db, expected_snapshot=first["snapshot_id"])
    path.write_text("```mermaid\nflowchart LR\nA --> B\nA --> B\n```", encoding="utf-8")
    scope, (e1, e2) = _graph(db, path)
    b1 = _guard(e1, "ordinary", old, old_ids)
    b2 = _guard(e2, "ordinary", new, new_ids)
    b2["facts"] = {key: "new_" + alias for key, alias in b2["facts"].items()}
    policy = bind_ontology_graph(db, **scope, bindings=[b1, b2])
    scenario = {"collection": "default", "policy_id": policy["policy_id"], "source_id": "A", "target_id": "B",
                "facts": {"approved": False, "new_approved": True, "new_frozen": False}}
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"承認待ち": scenario})
    result = tools.call(TOOL, ARGS)
    assert result["historical"] is True and result["route"]["edge_indices"] == [1]
    for edge, binding in zip(result["edges"], [b1, b2], strict=True):
        assert result["inspect"][edge["rule_inspect_index"]]["arguments"] == binding["rule"]
        assert edge["fact_aliases"] == binding["facts"]
        assert result["inspect"][edge["arrow_inspect_index"]]["arguments"]["id"] == binding["edge_id"]


@pytest.mark.parametrize("mode", ["copy", "wal"])
def test_concurrent_rule_replacement_stays_outside_the_question_snapshot(configured, tmp_path, mode):
    db, scenarios = configured
    if mode == "wal":
        if not _wal_is_patched():
            pytest.skip("WAL snapshot tests require a SQLite runtime with the WAL-reset fix")
        _journal_mode(db, mode)
    actions = [{"name": TOOL, "arguments": ARGS}]

    def respond(request):
        history = request["history"]
        if not history:
            return {"actions": actions, "answer": None}
        if len(history) == 1:
            old = history[0]["result"]["inspect"][0]["arguments"]
            make_rules(tmp_path, db, expected_snapshot=old["snapshot_id"])
            live = OntologyTools(db, ("default",), include_graphs=True, route_scenarios=scenarios)
            assert live.call(TOOL, ARGS)["historical"] is True
            return {"actions": actions, "answer": None}
        if len(history) == 2:
            assert history[0]["result"] == history[1]["result"]
            assert history[1]["result"]["historical"] is False
            return {"actions": history[1]["result"]["inspect"], "answer": None}
        refs = request["response_contract"]["citation_catalog"]
        assert len(refs) == 6
        return {"actions": [], "answer": {"text": "承認待ちは保留", "citations": list(refs)}}

    result = answer_ontology_question(db, collections=("default",), question="通常？", include_graphs=True,
                                      route_scenarios=scenarios, complete=respond, destination=tmp_path / "answer",
                                      target_names=[EXAMPLE.name, "rules.pdf"], snapshot_mode=mode)
    assert result["status"] == "complete" and result["inspection_count"] == 6



@pytest.mark.parametrize("override", [
    {"policy_id": "0" * 64}, {"source_id": "ghost"}, {"target_id": "ghost"}, {"facts": {"typo": True}},
])
def test_unresolvable_host_scenario_prevents_preview_and_provider_calls(configured, tmp_path, override):
    db, scenarios = configured
    scenarios["特例"].update(override)
    args = dict(collection="default", targets=[EXAMPLE.name], include_graphs=True, question="承認？",
                destination=tmp_path / "ask", route_scenarios=scenarios)
    preview = ask_ontology(str(db), **args)
    assert preview == {"status": "failed", "reason": "scenario_unavailable", "model_calls": 0}
    assert not args["destination"].exists()
    result = answer_ontology_question(db, collections=("default",), question="承認？",
                                      target_names=[EXAMPLE.name], include_graphs=True, route_scenarios=scenarios,
                                      complete=lambda _: pytest.fail("invalid host scenario reached the model"),
                                      destination=args["destination"])
    assert result["status"] == "failed" and result["reason"] == "scenario_unavailable"
    assert result["model_calls"] == result["tool_calls"] == 0


def test_host_preflight_reuses_only_pinned_results_and_does_not_disclose_them(configured, tmp_path, monkeypatch):
    from sr_adapter import ontology_route_tools

    db, scenarios = configured
    original = ontology_route_tools.evaluate_ontology_route
    verified = []

    def evaluate(database, **kwargs):
        verified.append(kwargs["facts"])
        return original(database, **kwargs)

    monkeypatch.setattr(ontology_route_tools, "evaluate_ontology_route", evaluate)

    def respond(request):
        assert len(verified) == len(scenarios)
        if not request["history"]:
            assert not request["response_contract"]["citation_catalog"]
            assert scenarios["特例"]["policy_id"] not in str(request)
            return {"actions": [{"name": TOOL, "arguments": ARGS}] * 2, "answer": None}
        first, second = request["history"]
        assert first == second and first["result"]["route_state"] == "undetermined"
        return {"actions": [], "answer": {"text": "原文未確認", "citations": []}}

    result = answer_ontology_question(db, collections=("default",), question="承認？", include_graphs=True,
                                      route_scenarios=scenarios, complete=respond, destination=tmp_path / "cached")
    assert result["tool_calls"] == 2 and result["model_calls"] == 2 and result["inspection_count"] == 0
    assert len(verified) == len(scenarios)
