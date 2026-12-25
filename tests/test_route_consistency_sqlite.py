"""Cross-hop consistency using archived v14 PDF formulas and a separate Mermaid source."""

import shutil

import pytest

from guarded_graph_fixture import _write_pdf
from sr_adapter.grounded_rules import BOUNDARY_LOGIC_VERSION
from sr_adapter.local_ontology import inspect_ontology, read_ontology_source
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route
from sr_adapter.ontology_tools import OntologyTools
from test_grounded_rules import lookup, quote, rule, units
from test_ontology_routes import _graph
from test_pdf_condition_logic import guard, stated


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected model request"))
    pdf, db = tmp_path / "conditions.pdf", tmp_path / "routes.sqlite"
    clauses = [
        ("承認済み", guard(0, "承認済み")),
        ("NOT (承認済み)", guard(0, "承認済み", operator="not")),
        ("承認済み XOR 点検済み", guard(0, "承認済み", "点検済み", operator="xor")),
        ("点検済み", guard(0, "点検済み")),
        ("点検済み", guard(0, "点検済み")),
    ]
    articles, proposals = [], []
    for i, (expression, logic) in enumerate(clauses, 1):
        passage, target = f"b{i}", "撮影を許可する"
        articles.append(f"第{i}条 条件「{expression}」を満たす場合に限り、{target}。")
        proposal = rule(quote(passage, target), stated("condition", passage, expression))
        proposal.update(summary=target, logic=[logic])
        proposals.append(proposal)
    articles[-1] += "ただし承認済みは対象外。"
    proposals[-1]["qualifiers"].append(stated("exception", "b5", "ただし承認済みは対象外"))
    proposals[-1]["logic"].append(guard(1, "承認済み"))
    _write_pdf(pdf, articles)
    receipt = ingest_ontology_source(
        pdf, db, proposal_version=BOUNDARY_LOGIC_VERSION, execute=True, adapter_id="route-consistency",
        complete=lambda wire: units(wire, lambda _: proposals),
    )
    assert receipt["status"] == "complete" and receipt["claim_count"] == len(articles)
    rules = {}
    for hit in lookup(db, receipt, ""):
        grounded = hit["value"]["grounded_rule"]
        nodes = grounded["condition_logic"]["nodes"]
        aliases = {"承認済み": "x", "点検済み": "y"}
        facts = {n["id"]: aliases[n["quote"]["exact"]] for n in nodes if n["operator"] == "fact"}
        rules[grounded["target"]["passage"]] = {"rule": hit["reference"], "facts": facts}

    def bind(*arrows):
        chart = tmp_path / "routes.md"
        chart.write_text("\n".join(["```mermaid", "graph LR", *(line for line, _ in arrows), "```"]), encoding="utf-8")
        scope, edges = _graph(db, chart)
        bindings = []
        for edge, (_, passage) in zip(edges, arrows, strict=True):
            if passage is None:
                continue
            binding = {"unconditional": True} if passage == "open" else rules[passage]
            bindings.append({"edge_id": edge["id"], **binding})
        policy = bind_ontology_graph(db, **scope, bindings=bindings)
        return db, policy["policy_id"]

    return bind


def _evaluate(db, policy, *, max_hops=8, **facts):
    return evaluate_ontology_route(db, policy_id=policy, source_id="A", target_id="C",
                                   facts=facts, max_hops=max_hops)


def test_opposing_unknowns_retain_both_sources_in_copied_sqlite(workflow, tmp_path):
    db, policy = workflow(("A --> B", "b1"), ("B --> C", "b2"))
    copy = shutil.copy2(db, tmp_path / "portable.sqlite")
    pdf, chart = tmp_path / "conditions.pdf", tmp_path / "routes.md"
    original, markdown = pdf.read_bytes(), chart.read_bytes()
    for path in (pdf, chart, db):
        path.unlink()
    result = _evaluate(copy, policy, x=None)
    assert [e["state"] for e in result["edges"]] == ["undetermined", "undetermined"]
    assert result["route"] is None and result["route_state"] == "contradictory"
    info = result["consistency"]
    assert info["status"] == "unsatisfiable"
    assert (info["assignment_count"], info["feasible_assignment_count"]) == (2, 0)
    walk = result["witness"]["edges"]
    assert info["conflict_edge_ids"] == [e["id"] for e in walk]
    assert info["conflict_requirements"] == [{"x": True}, {"x": False}]
    assert [e["anchor"]["text"] for e in walk] == markdown.decode().splitlines()[2:4]
    chart_ref = {k: result["graph"][k] for k in ("collection", "name", "snapshot_id")}
    assert read_ontology_source(copy, **chart_ref, package_id=result["source"]["package_id"])["data"] == markdown
    for edge, expression in zip(walk, ("承認済み", "NOT (承認済み)"), strict=True):
        rule_view = result["rules"][edge["rule_index"]]
        ref, grounded = rule_view["reference"], rule_view["grounded_rule"]
        source, = inspect_ontology(copy, **ref)["value"]["source_records"]
        span = grounded["qualifiers"][0]["source_span"]
        assert span["node_id"] == source["node_id"]
        assert source["record"]["text"][span["start"]:span["end"]] == f"条件「{expression}」を満たす場合に限り"
        nodes = grounded["condition_logic"]["nodes"]
        assert any(n["operator"] == "not" for n in nodes) == expression.startswith("NOT")
        scope = {key: ref[key] for key in ("collection", "name", "snapshot_id")}
        assert read_ontology_source(copy, **scope, package_id=source["record"]["package_id"])["data"] == original
    for x in (True, False):
        fixed = _evaluate(copy, policy, x=x)
        assert fixed["route_state"] == "blocked" and fixed["route"] is None


def test_independently_bound_identical_words_have_a_possible_completion(workflow):
    db, shared_id = workflow(("A --> B", "b1"), ("B --> C", "b2"))
    shared = _evaluate(db, shared_id)
    # Change only the second host alias. The local fact IDs and both pinned documents stay identical.
    bindings = shared["bindings"]
    second = next(b for b in bindings if b["edge_id"] == shared["edges"][1]["id"])
    second["facts"] = dict.fromkeys(second["facts"], "y")
    policy = bind_ontology_graph(db, **shared["graph"], bindings=bindings)["policy_id"]
    assert shared_id != policy and _evaluate(db, shared_id)["route_state"] == "contradictory"
    result = _evaluate(db, policy)
    assert result["route_state"] == "undetermined" and result["route"] is None
    info = result["consistency"]
    assert info["status"] == "satisfiable"
    assert (info["assignment_count"], info["feasible_assignment_count"]) == (4, 1)
    completion = info["example_completion"]
    assert completion == {"x": True, "y": False}
    assert result["facts"] == {"x": None, "y": None}
    assert _evaluate(db, policy, **completion)["route_state"] == "reachable"


@pytest.mark.parametrize("last,expected", [("open", "reachable"), ("b4", "undetermined"), (None, "unavailable")])
def test_impossible_shortcut_never_masks_an_alternative(workflow, last, expected):
    db, policy = workflow(("A --> B", "b1"), ("B --> C", "b2"),
                          ("A --> D", "open"), ("D --> E", "open"), ("E --> C", last))
    assert _evaluate(db, policy, max_hops=1)["route_state"] == "not_found_within_limit"
    assert _evaluate(db, policy, max_hops=2)["route_state"] == "contradictory"
    result = _evaluate(db, policy, max_hops=3)
    assert result["route_state"] == expected
    assert (result["route"] is not None) == (expected == "reachable")
    selected = result["route"] or result["witness"]
    assert [n["id"] for n in selected["nodes"]] == ["A", "D", "E", "C"]
    if last == "b4":
        info = result["consistency"]
        assert info["rejected_witness_edge_ids"] == [e["id"] for e in result["edges"][:2]]
        assert info["example_completion"] == {"y": True}
    if last is None:
        assert result["review_required"] and selected["edges"][-1]["reason"] == "unbound"


@pytest.mark.parametrize("middle,last", [("b4", "b3"), ("open", "b5")], ids=["three-way-xor", "exclusion"])
def test_irreducible_conflict_uses_the_formula_and_excludes_unconditional_hops(workflow, middle, last):
    # X, Y and X XOR Y are pairwise satisfiable. Article 5 instead requires Y and excludes X.
    db, policy = workflow(("A --> B", "b1"), ("B --> D", middle), ("D --> C", last))
    result = _evaluate(db, policy)
    assert result["route_state"] == "contradictory" and result["route"] is None
    involved = [e["id"] for e in result["witness"]["edges"] if e["state"] == "undetermined"]
    assert len(involved) == (3 if middle == "b4" else 2)
    assert result["consistency"]["conflict_edge_ids"] == involved


def test_same_pending_hops_change_joint_feasibility_with_one_known_fact(workflow):
    # X followed by X XOR Y requires X=true and Y=false.
    db, policy = workflow(("A --> B", "b1"), ("B --> C", "b3"))
    conflict = _evaluate(db, policy, y=True)
    pending = _evaluate(db, policy, y=False)
    for result in (conflict, pending):
        assert [edge["state"] for edge in result["edges"]] == ["undetermined", "undetermined"]
        assert result["route"] is None
    assert conflict["route_state"] == "contradictory"
    assert pending["route_state"] == "undetermined"
    assert pending["consistency"]["example_completion"] == {"x": True}
    assert _evaluate(db, policy, x=True, y=False)["route_state"] == "reachable"


def test_model_tool_separates_rejected_shortcut_from_pending_alternative(workflow):
    db, policy = workflow(("A --> B", "b1"), ("B --> C", "b2"),
                          ("A --> D", "open"), ("D --> E", "open"), ("E --> C", "b4"))
    spec = {"collection": "default", "policy_id": policy, "source_id": "A", "target_id": "C", "facts": {}}
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={
        "short": {**spec, "max_hops": 2}, "long": {**spec, "max_hops": 3}
    })
    for name, state in [("short", "contradictory"), ("long", "undetermined")]:
        result = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": name})
        assert result["route_state"] == state and result["route"] is None
        info = result["consistency"]
        assert info["conflict_edge_indices"] == info["rejected_witness_edge_indices"] == [0, 1]
        assert "conflict_edge_ids" not in info and "rejected_witness_edge_ids" not in info
        assert info["conflict_requirements"] == [{"x": True}, {"x": False}]
        for i in info["conflict_edge_indices"]:
            edge = result["edges"][i]
            assert list(edge["fact_aliases"].values()) == ["x"]
            assert edge["state"] == "undetermined"
            assert result["inspect"][edge["rule_inspect_index"]]["arguments"]["name"] == "conditions.pdf"
            assert result["inspect"][edge["arrow_inspect_index"]]["arguments"]["name"] == "routes.md"
        assert result["witness"]["edge_indices"] == ([0, 1] if name == "short" else [2, 3, 4])
        assert ("example_completion" in info) == (name == "long")
        assert result["facts"] == {"x": None, "y": None} and not result["evidence_included"]
