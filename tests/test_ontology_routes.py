"""End-to-end guards across a Markdown drawing and independently pinned PDF rules."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from guarded_graph_fixture import _propose, make_review_rule, make_rules
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import evaluate_ontology_claim, inspect_ontology, read_ontology_source
from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route, inspect_ontology_policy
from sr_adapter.tables import canonical_json
from test_grounded_rules import units


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "guarded-approval.md"
ALIASES = {"承認済み": "approved", "凍結中": "frozen", "特別承認済み": "special", "停止中": "stopped"}


def _graph(db, path, **options):
    saved = ingest_ontology_graphs(path, db, **options)
    scope = {k: saved[k] for k in ("collection", "name", "snapshot_id")}
    scope["graph_id"] = saved["graphs"][0]["graph_id"]
    return scope, inspect_ontology_graph(db, **scope)["edges"]


def _guard(edge, key, refs, ids):
    return {"edge_id": edge["id"], "rule": refs[key],
            "facts": {fact: ALIASES[quote] for quote, fact in ids[key].items()}}


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected network call"))
    db = tmp_path / "routes.sqlite"
    _, refs, ids = make_rules(tmp_path, db)
    scope, arrows = _graph(db, shutil.copy2(EXAMPLE, tmp_path / EXAMPLE.name))
    start, ordinary, detour, special = arrows
    bindings = [
        {"edge_id": start["id"], "unconditional": True}, _guard(ordinary, "ordinary", refs, ids),
        {"edge_id": detour["id"], "unconditional": True}, _guard(special, "special", refs, ids),
    ]
    return db, scope, bindings


def _route(db, policy_id, **facts):
    return evaluate_ontology_route(db, policy_id=policy_id, source_id="A", target_id="C", facts=facts)


def test_27_scenarios_prefer_a_known_open_route_and_never_persist_inputs(workflow):
    db, scope, bindings = workflow
    policy = bind_ontology_graph(db, **scope, bindings=bindings)
    assert policy["fact_names"] == ["approved", "frozen", "special"]
    before = db.read_bytes()
    totals = Counter()

    # Independently enumerate Boolean completions of the missing inputs.
    def possible(value):
        return (True, False) if value is None else (value,)

    def status(values):
        return "open" if values == {True} else "blocked" if values == {False} else "undetermined"

    for approved, frozen, special in product((True, False, None), repeat=3):
        result = _route(db, policy["policy_id"], approved=approved, frozen=frozen, special=special)
        ordinary = status({a and not f for a, f in product(possible(approved), possible(frozen))})
        alternate = status(set(possible(special)))
        first, direct, detour, extra = result["edges"]
        assert first["state"] == detour["state"] == "open"
        assert (direct["state"], extra["state"]) == (ordinary, alternate)
        assert direct["evaluation"]["requires"] is approved and direct["evaluation"]["excludes"] is frozen
        assert extra["evaluation"]["requires"] is special and extra["evaluation"]["excludes"] is False
        if frozen is True:
            assert direct["reason"] == "excluded"
        if "open" in (ordinary, alternate):
            assert result["route_state"] == "reachable" and result["witness"] is None
            walk = result["route"]
            totals["ordinary" if ordinary == "open" else "special"] += 1
            assert all(edge["state"] == "open" for edge in walk["edges"])
        else:
            state = "undetermined" if "undetermined" in (ordinary, alternate) else "blocked"
            assert result["route_state"] == state and result["route"] is None
            totals[state] += 1
            walk = result["witness"]
        chosen = walk["edges"][-1]
        via_special = ordinary != "open" and (alternate == "open" or
                                               (ordinary == "blocked" and alternate == "undetermined"))
        assert walk["edges"] == ([first, detour, extra] if via_special else [first, direct])
        assert result["rules"][chosen["rule_index"]]["reference"] == bindings[3 if via_special else 1]["rule"]

    assert totals == {"ordinary": 3, "special": 8, "blocked": 5, "undetermined": 11}
    absent = _route(db, policy["policy_id"])
    assert absent["route_state"] == "undetermined" and set(absent["facts"].values()) == {None}
    assert db.read_bytes() == before


def test_withheld_unbound_and_prohibited_guards_cannot_grant_permission(tmp_path):
    path, db = tmp_path / "mixed.md", tmp_path / "mixed.sqlite"
    path.write_text("```mermaid\ngraph LR\nA --> B\nC --> D\nE --> F\n```", encoding="utf-8")
    _, refs, ids = make_rules(tmp_path, db)
    scope, (held, unbound, prohibited) = _graph(db, path)
    policy = bind_ontology_graph(db, **scope, bindings=[
        _guard(held, "held", refs, ids), _guard(prohibited, "prohibited", refs, ids),
    ])
    assert policy["unbound_edge_ids"] == [unbound["id"]]

    def witness(start, end, stopped, state, reason):
        result = evaluate_ontology_route(db, policy_id=policy["policy_id"], source_id=start,
                                         target_id=end, facts={"stopped": stopped})
        assert result["route"] is None and result["route_state"] == state
        edge, = result["witness"]["edges"]
        assert edge["state"] == state and edge["reason"] == reason
        return edge

    disabled = witness("A", "B", False, "unavailable", "review_required")
    assert disabled["evaluation"]["applicability"] == "unavailable"
    review = policy["rules"][disabled["rule_index"]]["grounded_rule"]["condition_review"]
    assert review["code"] == "missing_exclusion" and review["evidence"][0]["exact"] == "ただし点検中は対象外"
    assert "evaluation" not in witness("C", "D", False, "unavailable", "unbound")
    active = witness("E", "F", True, "blocked", "prohibition_applies")
    assert active["evaluation"]["applicability"] == "applies"
    inactive = witness("E", "F", False, "unavailable", "no_permission")
    assert inactive["evaluation"]["applicability"] == "does_not_apply"


def test_policy_reuses_content_id_across_reordering_but_checks_all_inputs(workflow):
    db, scope, bindings = workflow
    saved = bind_ontology_graph(db, **scope, bindings=bindings)
    repeated = bind_ontology_graph(db, **scope, bindings=bindings[::-1])
    assert saved["inserted"] and not repeated["inserted"] and repeated["policy_id"] == saved["policy_id"]
    other = bind_ontology_graph(db, **scope, bindings=bindings[:-1])
    assert other["policy_id"] != saved["policy_id"]
    assert _route(db, other["policy_id"], frozen=True)["route_state"] == "unavailable"
    assert _route(db, saved["policy_id"], frozen=True, special=True)["route_state"] == "reachable"
    limited = evaluate_ontology_route(db, policy_id=saved["policy_id"], source_id="A", target_id="C",
                                      facts={"frozen": True, "special": True}, max_hops=2)
    assert limited["route_state"] == "blocked" and limited["route"] is None
    # Reusing a scenario input across separate bindings requires an explicit declaration.
    shared = {**bindings[-1], "facts": dict.fromkeys(bindings[-1]["facts"], "approved")}
    together = bind_ontology_graph(db, **scope, bindings=[*bindings[:-1], shared])
    assert together["fact_names"] == ["approved", "frozen"]
    assert _route(db, together["policy_id"], approved=True, frozen=True)["route"]["hop_count"] == 3
    assert _route(db, saved["policy_id"], approved=True, frozen=True)["route_state"] == "undetermined"
    for facts in ({"typo": True}, {"approved": 1}, {"approved": "true"}, {"approved": []}, None):
        with pytest.raises(ValueError):
            evaluate_ontology_route(db, policy_id=saved["policy_id"], source_id="A", target_id="C", facts=facts)


def test_conflicting_aliases_foreign_refs_and_missing_facts_rollback(workflow, tmp_path):
    db, scope, bindings = workflow
    start, ordinary, _, special = bindings
    rule = ordinary["rule"]
    _, foreign, _ = make_rules(tmp_path, db, collection="elsewhere")
    assert foreign["ordinary"]["snapshot_id"] == rule["snapshot_id"]
    prior = ingest_ontology_source(tmp_path / "rules.pdf", db, name="older", proposal_version=13,
                                   execute=True, adapter_id="v13-fixture", complete=lambda wire: units(wire, _propose))
    assert prior["status"] == "complete"
    v13 = {**special["rule"], "name": "older", "snapshot_id": prior["snapshot_id"]}
    assert inspect_ontology(db, **v13)["value"]["grounded_rule"]["condition_logic"]
    arrow_claim = {k: scope[k] for k in ("collection", "name", "snapshot_id")}
    arrow_claim.update(kind="claim", id=start["edge_id"])
    invalid = [
        [start, start], [{**start, "unconditional": 1}], [{**ordinary, "unconditional": True}],
        [{**ordinary, "edge_id": "other-arrow"}], [{**ordinary, "facts": {}}],
        [{**ordinary, "facts": dict.fromkeys(ordinary["facts"], "same")}],
        [{**ordinary, "facts": special["facts"]}], [{**ordinary, "rule": arrow_claim, "facts": {}}],
        [{**ordinary, "rule": foreign["ordinary"]}], [{**special, "rule": v13}],
    ]
    for change in ({"name": "other"}, {"id": "unknown"}, {"snapshot_id": None}, {"kind": "term"}):
        invalid.append([{**ordinary, "rule": {**rule, **change}}])
    for items in invalid:
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=items)
    valid = bind_ontology_graph(db, **scope, bindings=bindings)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT policy_id FROM sro_route_policies").fetchall() == [(valid["policy_id"],)]
    with pytest.raises(ValueError):
        inspect_ontology_policy(db, collection="elsewhere", policy_id=valid["policy_id"])
    with pytest.raises(ValueError):
        evaluate_ontology_route(db, collection="elsewhere", policy_id=valid["policy_id"],
                                source_id="A", target_id="C", facts={})


def test_revisions_keep_old_diagram_and_rule_evidence_together_after_copy(workflow, tmp_path):
    db, scope, bindings = workflow
    saved = bind_ontology_graph(db, **scope, bindings=bindings)
    old_pdf = (tmp_path / "rules.pdf").read_bytes()
    original_ref = bindings[1]["rule"]
    new_rules, refs, _ = make_rules(tmp_path, db, expected_snapshot=original_ref["snapshot_id"])
    assert new_rules["snapshot_id"] != original_ref["snapshot_id"] and refs["ordinary"]["id"] == original_ref["id"]
    path = tmp_path / EXAMPLE.name
    path.write_text("```mermaid\ngraph TD\nA --> C\n```", encoding="utf-8")
    replacement, _ = _graph(db, path, expected_snapshot=scope["snapshot_id"])
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **replacement, bindings=bindings)

    copy = shutil.copy2(db, tmp_path / "portable.sqlite")
    for file in (db, path, tmp_path / "rules.pdf"):
        file.unlink()
    result = _route(copy, saved["policy_id"], approved=True, frozen=False)
    assert result["graph"] == scope and result["active_snapshot_id"] == replacement["snapshot_id"]
    assert [n["id"] for n in result["route"]["nodes"]] == ["A", "B", "C"]
    arrow = result["route"]["edges"][-1]
    assert arrow["anchor"]["text"] == EXAMPLE.read_text(encoding="utf-8").splitlines()[arrow["anchor"]["line"] - 1]
    rule = result["rules"][arrow["rule_index"]]
    assert rule["reference"] == original_ref and rule["active_snapshot_id"] == new_rules["snapshot_id"]
    view = inspect_ontology(copy, **rule["reference"])["value"]
    record, = view["source_records"]
    quotes = rule["grounded_rule"]["qualifiers"]
    assert [q["exact"] for q in quotes] == ["承認済みの場合に限り", "ただし凍結中は対象外"]
    for quote in quotes:
        span = quote["source_span"]
        assert span["node_id"] == record["node_id"]
        assert record["record"]["text"][span["start"]:span["end"]] == span["exact"]
    scope_pdf = {key: original_ref[key] for key in ("collection", "name", "snapshot_id")}
    assert read_ontology_source(copy, **scope_pdf, package_id=record["record"]["package_id"])["data"] == old_pdf


def test_modified_policy_or_its_archived_rule_cannot_be_reused(workflow):
    db, scope, bindings = workflow
    saved = bind_ontology_graph(db, **scope, bindings=bindings)
    key = saved["policy_id"]
    with sqlite3.connect(db) as con:
        raw, = con.execute("SELECT declaration FROM sro_route_policies WHERE policy_id=?", (key,)).fetchone()
        altered = json.loads(raw)
        altered["bindings"] = [{"edge_id": b["edge_id"], "unconditional": True} for b in bindings]
        con.execute("UPDATE sro_route_policies SET declaration=?", (canonical_json(altered),))
    with pytest.raises(ValueError):
        _route(db, key, frozen=True)
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **scope, bindings=bindings)

    with sqlite3.connect(db) as con:
        con.execute("UPDATE sro_route_policies SET declaration=?", (raw,))
        con.execute("UPDATE sro_files SET data=? WHERE path='response.json'", (b"{}",))
    with pytest.raises(ValueError):
        _route(db, key, approved=True, frozen=False)


def test_rehashed_invalid_policies_still_require_a_valid_scope_and_membership(workflow):
    db, scope, bindings = workflow
    saved = bind_ontology_graph(db, **scope, bindings=bindings)
    bad = {"profile": saved["profile"], "graph": scope, "bindings": [{**bindings[0], "edge_id": "other"}]}
    for document in (bad, {}, {**bad, "graph": None}):
        payload = canonical_json(document)
        with sqlite3.connect(db) as con:
            con.execute("INSERT INTO sro_route_policies VALUES (?, ?, ?)", (sha256(payload), scope["collection"], payload))
        with pytest.raises(ValueError):
            inspect_ontology_policy(db, policy_id=sha256(payload))


@pytest.mark.parametrize("outcome,warnings", [
    ("撮影を禁止する。", {"contrary_wording"}),
    ("撮影を許可する。現時点では案である。", {"draft_wording"}),
    ("撮影を許可する。ただし凍結中は撮影を禁止する。", {"contrary_wording", "uncovered_proviso"}),
    ("撮影を許可する。ただ し点検中は保留する。", {"uncovered_proviso"}),
    ("撮影を許可しない。", {"contrary_wording"}),
    ("撮影を許可しません。", {"contrary_wording"}),
], ids=["reversed-modality", "omitted-draft", "omitted-prohibition", "split-proviso", "negative", "negative-polite"])
def test_applied_formula_alone_cannot_open_a_contradicted_permission(tmp_path, outcome, warnings):
    db = tmp_path / "counterexample.sqlite"
    ref, fact = make_review_rule(tmp_path, db, outcome)
    # The input answers the recorded formula. Reusing it as an authorization
    # would silently ignore the wording in the same numbered article.
    claim = evaluate_ontology_claim(db, **{k: v for k, v in ref.items() if k != "kind"}, facts={fact: True})
    assert claim["applicability"] == "applies"
    path = tmp_path / "camera.md"
    path.write_text("```mermaid\ngraph LR\nA[申請] --> C[許可]\n```", encoding="utf-8")
    scope, (edge,) = _graph(db, path)
    saved = bind_ontology_graph(db, **scope, bindings=[
        {"edge_id": edge["id"], "rule": ref, "facts": {fact: "approved"}},
    ])
    result = _route(db, saved["policy_id"], approved=True)
    assert result["route_state"] == "unavailable" and result["route"] is None and result["review_required"]
    witness, = result["witness"]["edges"]
    bound = result["rules"][witness["rule_index"]]
    assert witness["reason"] == "review_required" and bound["reference"] == ref
    assert warnings <= set(bound["warnings"])


@pytest.mark.parametrize("action,state", [("許可", "reachable"), ("禁止", "unavailable")])
def test_prohibition_word_inside_a_fact_does_not_change_the_action(tmp_path, action, state):
    db = tmp_path / "counterexample.sqlite"
    ref, fact = make_review_rule(tmp_path, db, f"撮影を{action}する。", condition="立入禁止区域外")
    scope, edges = _graph(db, EXAMPLE)
    saved = bind_ontology_graph(db, **scope, bindings=[
        {"edge_id": edges[0]["id"], "unconditional": True},
        {"edge_id": edges[1]["id"], "rule": ref, "facts": {fact: "outside"}},
    ])
    result = _route(db, saved["policy_id"], outside=True)
    assert result["route_state"] == state
    assert result["rules"][0]["warnings"] == ([] if action == "許可" else ["contrary_wording"])



def test_target_hidden_inside_a_fact_cannot_grant_permission(tmp_path):
    db = tmp_path / "overlap.sqlite"
    ref, fact = make_review_rule(tmp_path, db, "入口に掲示する。", condition="撮影を禁止する", target="撮影を禁止する")
    scope, arrows = _graph(db, EXAMPLE)
    saved = bind_ontology_graph(db, **scope, bindings=[
        {"edge_id": arrows[0]["id"], "unconditional": True},
        {"edge_id": arrows[1]["id"], "rule": ref, "facts": {fact: "posted"}},
    ])
    result = _route(db, saved["policy_id"], posted=True)
    assert result["route_state"] == "unavailable" and result["route"] is None
    assert set(result["rules"][0]["warnings"]) == {"contrary_wording", "overlapping_target"}
