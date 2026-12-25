"""Host-declared state changes on real SQLite policies and offline v14 PDF guards."""

import json
import shutil
import sqlite3

import pytest

from guarded_graph_fixture import make_rules
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import inspect_ontology, read_ontology_source
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route, inspect_ontology_policy
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_guarded_route_cli import cli as cli
from test_route_consistency_sqlite import workflow as workflow


def _run(db, policy_id, **facts):
    return evaluate_ontology_route(db, policy_id=policy_id, source_id="A", target_id="D", facts=facts)


def _policy(workflow, *arrows):
    db, policy_id = workflow(*arrows)
    original = _run(db, policy_id)
    indexed = {b["edge_id"]: b for b in original["bindings"]}
    return db, original["graph"], [indexed[e["id"]] for e in original["edges"]], policy_id


@pytest.fixture
def approval(workflow):
    # b2 requires NOT x, b4 requires y, and b1 requires x.
    return _policy(workflow, ("A --> B", "b2"), ("B -->|承認処理| C", "b4"), ("C --> D", "b1"))


def test_only_a_declared_and_successful_approval_changes_the_next_guard(approval, cli):
    db, graph, bindings, static_id = approval
    initial = {"x": False, "y": True}
    unchanged = _run(db, static_id, **initial)
    assert unchanged["profile"] == "ontology_route_policy/1"
    assert unchanged["route_state"] == "blocked"
    assert _run(db, static_id, y=True)["route_state"] == "contradictory"

    bindings[1]["effects"] = {"x": True}
    saved = cli("bind-graph", "--name", graph["name"], "--snapshot-id", graph["snapshot_id"],
                "--graph-id", graph["graph_id"], "--bindings", "-", stdin=json.dumps(bindings))
    assert saved["profile"] == "ontology_route_policy/2" and saved["policy_id"] != static_id
    key = saved["policy_id"]
    result = cli("guarded-route", "--policy-id", key, "--source-id", "A", "--target-id", "D",
                 "--facts", "-", stdin=json.dumps(initial))
    assert result["route_state"] == "reachable" and result["facts"] == initial
    walk = result["route"]["edges"]
    ids = [b["edge_id"] for b in bindings]
    assert [e["id"] for e in walk] == ids
    assert [e["state"] for e in walk] == ["open"] * 3
    assert list(walk[-1]["evaluation"]["facts"].values()) == [True]
    trace = result["trace"]
    assert [step["edge_id"] for step in trace] == ids
    approved = {**initial, "x": True}
    assert [step["before"] for step in trace] == [initial, initial, approved]
    assert [step["after"] for step in trace] == [initial, approved, approved]
    assert [step["effects"] for step in trace] == [{}, {"x": True}, {}]
    assert trace[1]["applied"] is True

    denied = _run(db, key, x=False, y=False)
    assert denied["route_state"] == "blocked" and denied["route"] is None
    assert denied["witness"]["edges"][1]["state"] == "blocked"
    assert denied["trace"][1]["applied"] is False
    assert all(step["after"] == denied["facts"] for step in denied["trace"])
    assert _run(db, key, **initial)["trace"] == trace
    assert _run(db, static_id, **initial) == unchanged


def test_example_completes_initial_inputs_only_and_never_grants_a_route(approval):
    db, graph, bindings, _ = approval
    bindings[1]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    for facts, expected in [({}, {"x": False, "y": True}), ({"x": False}, {"y": True}), ({"y": True}, {"x": False})]:
        result = _run(db, key, **facts)
        assert result["route_state"] == "undetermined" and result["route"] is None
        assert result["facts"] == {"x": facts.get("x"), "y": facts.get("y")}
        assert [s["edge_id"] for s in result["trace"]] == [e["id"] for e in result["witness"]["edges"]]
        assert all(step["applied"] is False for step in result["trace"])
        completion = result["consistency"]["example_completion"]
        assert completion == expected
        assert _run(db, key, **facts, **completion)["route_state"] == "reachable"


def test_updating_x_can_introduce_a_conflict_on_unchanged_y(workflow):
    # NOT x, y, x XOR y is feasible until the middle hop overwrites x with true.
    db, graph, bindings, static = _policy(workflow, ("A --> B", "b2"), ("B --> C", "b4"), ("C --> D", "b3"))
    assert _run(db, static)["consistency"]["example_completion"] == {"x": False, "y": True}
    bindings[1]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    result = _run(db, key)
    assert result["route_state"] == "contradictory" and result["route"] is None
    info = result["consistency"]
    assert info["conflict_edge_ids"] == [b["edge_id"] for b in bindings[1:]]
    assert info["conflict_requirements"] == [{"y": True}, {"y": False}]
    assert info["feasible_assignment_count"] == 0 and "example_completion" not in info


def test_atomic_revocation_before_an_exclusion_does_not_rewrite_its_own_guard(workflow):
    # b3 requires x XOR y, b5 requires y and excludes x.
    db, graph, bindings, _ = _policy(workflow, ("A --> B", "b3"), ("B --> D", "b5"))
    bindings[0]["effects"] = {"x": False, "y": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    result = _run(db, key, x=True, y=False)
    assert result["route_state"] == "reachable"
    assert result["trace"][0]["after"] == result["trace"][1]["before"] == {"x": False, "y": True}
    failure = _run(db, key, x=True, y=True)
    assert failure["route_state"] == "blocked" and failure["route"] is None
    assert failure["trace"][0]["applied"] is False
    assert failure["trace"][1]["before"] == {"x": True, "y": True}
    assert failure["witness"]["edges"][1]["reason"] == "excluded"


def test_withheld_rule_freezes_its_own_and_later_effects(workflow, tmp_path):
    db, graph, bindings, _ = _policy(workflow, ("A --> B", "b4"), ("B --> C", "open"), ("C --> D", "b1"))
    _, refs, _ = make_rules(tmp_path, db)
    bindings[0].update(rule=refs["held"], facts={})
    for setter in (0, 1):
        for initial, expected in [(True, "unavailable"), (False, "blocked")]:
            items = [b.copy() for b in bindings]
            items[setter]["effects"] = {"x": not initial}
            key = bind_ontology_graph(db, **graph, bindings=items)["policy_id"]
            result = _run(db, key, x=initial)
            assert result["route_state"] == expected and result["route"] is None and result["review_required"]
            assert result["witness"]["edges"][0]["reason"] == "review_required"
            assert result["trace"][-1]["state"] == ("open" if initial else "blocked")
            for step in result["trace"]:
                assert step["applied"] is False and step["before"] == step["after"] == {"x": initial}


def test_effects_are_strict_and_part_of_the_verified_policy(workflow):
    db, graph, (action, guard), static_id = _policy(workflow, ("A --> B", "open"), ("B --> D", "b1"))
    local_id, = guard["facts"]
    for bad in (None, [], {}, {"x": None}, {"x": 1}, {"x": "false"}, {"x": False, "unknown": True},
                {local_id: True}, {0: False}):
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **graph, bindings=[{**action, "effects": bad}, guard])
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT policy_id FROM sro_route_policies").fetchall() == [(static_id,)]

    action["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=[action, guard])["policy_id"]
    again = bind_ontology_graph(db, **graph, bindings=[guard, action])
    assert not again["inserted"] and again["policy_id"] == key
    assert _run(db, key)["route_state"] == "reachable"
    revoked = bind_ontology_graph(db, **graph, bindings=[{**action, "effects": {"x": False}}, guard])
    assert len({key, static_id, revoked["policy_id"]}) == 3
    assert _run(db, revoked["policy_id"], x=True)["route_state"] == "blocked"

    with sqlite3.connect(db) as con:
        data, = con.execute("SELECT declaration FROM sro_route_policies WHERE policy_id=?", (key,)).fetchone()
        changed = json.loads(data)
        changed["profile"] = "ontology_route_policy/1"
        forged = canonical_json(changed)
        con.execute("UPDATE sro_route_policies SET declaration=? WHERE policy_id=?", (forged, key))
        con.execute("INSERT INTO sro_route_policies VALUES (?,?,?)", (sha256(forged), graph["collection"], forged))
    for invalid in (key, sha256(forged)):
        with pytest.raises(ValueError):
            inspect_ontology_policy(db, policy_id=invalid)


def test_trace_resolves_original_diagram_and_pdf_after_replacement_and_copy(approval, tmp_path):
    db, graph, bindings, _ = approval
    bindings[1]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    pdf, diagram = tmp_path / "conditions.pdf", tmp_path / "routes.md"
    original, arrows = pdf.read_bytes(), diagram.read_text(encoding="utf-8").splitlines()[2:5]
    ref = bindings[1]["rule"]
    latest, _, _ = make_rules(tmp_path, db, name=ref["name"], expected_snapshot=ref["snapshot_id"])
    copy = shutil.copy2(db, tmp_path / "portable.sqlite")
    for path in (db, pdf, diagram):
        path.unlink()
    result = _run(copy, key, x=False, y=True)
    edges = result["route"]["edges"]
    assert [e["anchor"]["text"] for e in edges] == arrows
    assert edges[1]["id"] == result["trace"][1]["edge_id"] == bindings[1]["edge_id"]
    rule = result["rules"][edges[1]["rule_index"]]
    assert rule["reference"] == ref and rule["active_snapshot_id"] == latest["snapshot_id"] != ref["snapshot_id"]
    source, = inspect_ontology(copy, **ref)["value"]["source_records"]
    span = rule["grounded_rule"]["qualifiers"][0]["source_span"]
    assert source["record"]["text"][span["start"]:span["end"]] == "条件「点検済み」を満たす場合に限り"
    scope = {field: ref[field] for field in ("collection", "name", "snapshot_id")}
    assert read_ontology_source(copy, **scope, package_id=source["record"]["package_id"])["data"] == original


def test_named_scenario_revisits_the_same_arrow_with_new_facts(workflow):
    db, graph, bindings, _ = _policy(workflow, ("A --> B", "b4"), ("B --> D", "b1"),
                                     ("B -->|承認処理| C", "b2"), ("C --> A", "open"))
    bindings[2]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    spec = {"collection": "default", "policy_id": key, "source_id": "A", "target_id": "D",
            "facts": {"x": False, "y": True}}
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"approve": spec})
    result = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": "approve"})
    assert result["route_state"] == "reachable" and result["facts"] == spec["facts"]
    assert result["route"]["edge_indices"] == [0, 2, 3, 0, 1]
    assert result["transition_mode"] == "declared_effects"
    assert result["edge_state_scope"] == "initial" and result["edges"][1]["state"] == "blocked"
    trace = result["trace"]
    assert [s["edge_index"] for s in trace] == result["route"]["edge_indices"]
    assert [s["state"] for s in trace] == ["open"] * 5
    assert trace[0]["before"]["x"] is False and trace[3]["before"]["x"] is True
    assert trace[1]["effects"] == {"x": True} and trace[1]["applied"] is True
    for index in (0, 1, 2):
        edge = result["edges"][index]
        assert result["inspect"][edge["rule_inspect_index"]]["arguments"] == bindings[index]["rule"]
        assert result["inspect"][edge["arrow_inspect_index"]]["arguments"]["snapshot_id"] == graph["snapshot_id"]


@pytest.mark.parametrize("limit", ["MAX_STATES", "MAX_ARCS"])
def test_state_expansion_limit_cannot_grant_or_disprove_a_walk(approval, monkeypatch, limit):
    db, graph, bindings, _ = approval
    bindings[1]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    monkeypatch.setattr("sr_adapter.route_transitions." + limit, 1)
    for facts in ({}, {"x": False, "y": True}):
        result = _run(db, key, **facts)
        assert result["route_state"] == "undetermined" and result["review_required"]
        assert result["consistency"]["status"] == "limit_exceeded"
        assert result["route"] is result["witness"] is None
        assert result["trace"] == []


def test_overwritten_unknown_does_not_consume_an_initial_column(workflow, monkeypatch):
    db, graph, bindings, _ = _policy(workflow, ("A --> B", "open"), ("B --> D", "b3"))
    bindings[0]["effects"] = {"x": True}
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    monkeypatch.setattr("sr_adapter.route_consistency.MAX_UNKNOWNS", 1)
    result = _run(db, key)
    info = result["consistency"]
    assert info["unknowns"] == ["y"]
    assert info["example_completion"] == {"y": False}
    assert info["assignment_count"] == 2 and info["feasible_assignment_count"] == 1
    assert _run(db, key, y=False)["route_state"] == "reachable"



def test_unknown_detour_can_defeat_a_contradiction_but_never_write_the_trace(workflow, monkeypatch):
    db, key = workflow(("A --> B", "b1"), ("B --> D", "b2"),
                       ("A --> U", None), ("U --> V", "open"), ("V --> D", "b4"))
    before = _run(db, key, y=False)
    assert before["route_state"] == "contradictory"
    graph = before["graph"]
    items = before["bindings"]
    setter, = (b for b in items if b.get("unconditional"))
    setter["effects"] = {"y": True}
    key = bind_ontology_graph(db, **graph, bindings=items)["policy_id"]
    checked = evaluate_ontology_route(db, policy_id=key, source_id="A", target_id="D", facts={"y": False}, max_hops=3)
    assert checked["route_state"] == checked["consistency"]["status"] == "unavailable"
    assert checked["route"] is None and checked["review_required"]
    assert [row["state"] for row in checked["trace"]] == ["unavailable", "open", "blocked"]
    assert all(not row["applied"] and row["before"] == row["after"] for row in checked["trace"])
    items.append({"edge_id": before["edges"][2]["id"], "unconditional": True})
    control = bind_ontology_graph(db, **graph, bindings=items)["policy_id"]
    assert _run(db, control, y=False)["route_state"] == "reachable"
    # The proof pass shares the original budget. Exhaustion cannot certify a contradiction.
    monkeypatch.setattr("sr_adapter.route_transitions.MAX_ARCS", 5)
    limited = _run(db, key, y=False)
    assert limited["route_state"] == "undetermined" and limited["consistency"]["status"] == "limit_exceeded"


def test_an_opaque_visit_after_a_write_is_reported_even_if_a_later_step_blocks(workflow, tmp_path):
    db, graph, bindings, _ = _policy(workflow, ("A --> B", "open"), ("B --> C", "b1"), ("C --> D", "b1"))
    _, refs, ids = make_rules(tmp_path, db)
    bindings[0]["effects"] = {"x": False}
    bindings[1].update(rule=refs["prohibited"], facts={ids["prohibited"]["停止中"]: "x"})
    key = bind_ontology_graph(db, **graph, bindings=bindings)["policy_id"]
    result = _run(db, key, x=True)
    assert [edge["state"] for edge in result["edges"]] == ["open", "blocked", "open"]
    assert [step["state"] for step in result["trace"]] == ["open", "unavailable", "blocked"]
    assert result["route_state"] == "blocked" and result["review_required"]
