"""Source actions survive archive readback and drive only their own guarded arrow."""
import shutil

import pytest

from guarded_graph_fixture import _write_pdf
from sr_adapter.local_ontology import inspect_ontology, read_ontology_source, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route, inspect_ontology_policy
from test_grounded_rules import quote, rule, units
from test_ontology_routes import _graph
from test_pdf_condition_logic import guard, stated


_ACTIONS = (
    ("申請を承認できる", "permission", "permitted", None),
    ("申請を承認する", "execution", "required", True),
    ("申請を承認したものとみなす", "deemed", "descriptive", True),
    ("申請の承認を取り消す", "revocation", "required", False),
)


def _book(tmp_path, *extra, revoke_if_approved=False):
    proposals, articles = [], []
    rows = [(target, kind, modality, "asserted", "") for target, kind, modality, _ in _ACTIONS]
    rows += [("発行を許可する", None, "permitted", "asserted", ""), *extra]
    for i, (target, kind, modality, status, suffix) in enumerate(rows, 1):
        passage = f"b{i}"
        number = str(i).translate(str.maketrans("0123456789", "０１２３４５６７８９"))
        fact = "承認済み" if i == 5 or (i == 4 and revoke_if_approved) else "本人確認済み"
        condition = fact + "の場合に限り"
        articles.append(f"第{number}条 {condition}、{target}{suffix}。")
        # A model may quote the object separately and return only the operative verb.
        text = target.removeprefix("申請を") if i <= 3 else target
        subjects = [quote(passage, "申請")] if text != target else []
        proposed = rule(quote(passage, text), stated("condition", passage, condition), subjects=subjects)
        proposed.update(action=kind, summary=target, status=status, modality=modality, logic=[guard(0, fact)])
        proposals.append(proposed)
    return _store(tmp_path, articles, proposals)


def _store(tmp_path, articles, proposals):
    path, db = tmp_path / "actions.pdf", tmp_path / "actions.sqlite"
    _write_pdf(path, articles)
    receipt = ingest_ontology_source(
        path, db, proposal_version=15, execute=True, adapter_id="source-actions-fixture",
        complete=lambda wire: units(wire, lambda _: proposals),
    )
    assert receipt["status"] == "complete" and receipt["claim_count"] == len(articles), receipt
    graph = tmp_path / "flow.md"
    # Deliberately identical labels across policies. No label can supply the operation.
    graph.write_text("```mermaid\ngraph LR\nA -->|処理| B\nB -->|発行| C\n```", encoding="utf-8")
    scope, (start, end) = _graph(db, graph)
    bindings = {}
    for hit in search_ontology(db, name=path.name, kind="claim")["hits"]:
        ref = hit["reference"]
        view = inspect_ontology(db, **ref)["value"]["grounded_rule"]
        passage = view["target"]["passage"]
        names = {"承認済み": "approved", "本人確認済み": "verified"}
        facts = {n["id"]: names.get(n["quote"]["exact"], "excepted")
                 for n in view.get("condition_logic", {}).get("nodes", []) if n["operator"] == "fact"}
        issue = view["target"]["exact"] == "発行を許可する"
        item = {"edge_id": end["id"] if issue else start["id"], "rule": ref, "facts": facts}
        if not issue:
            item["action_fact"] = "approved"
        bindings[passage] = item
    return db, scope, bindings


def _run(db, key, approved, verified, target="C"):
    return evaluate_ontology_route(db, policy_id=key, source_id="A", target_id=target,
                                   facts={"approved": approved, "verified": verified})


def test_source_actions_round_trip_with_exact_pdf_evidence_and_no_manual_writes(tmp_path, monkeypatch):
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected network call"))
    db, scope, bindings = _book(tmp_path)
    keys = []
    for i in range(1, 5):
        pair = [bindings[f"b{i}"], bindings["b5"]]
        saved = bind_ontology_graph(db, **scope, bindings=pair)
        assert saved["profile"] == "ontology_route_policy/3"
        keys.append(saved["policy_id"])
    assert len(set(keys)) == 4
    copy = shutil.copyfile(db, tmp_path / "portable.sqlite")
    original = (tmp_path / "actions.pdf").read_bytes()
    for path in (db, tmp_path / "flow.md", tmp_path / "actions.pdf"):
        path.unlink()
    before = copy.read_bytes()
    for i, (key, (target, kind, _, value)) in enumerate(zip(keys, _ACTIONS, strict=True), 1):
        ref = bindings[f"b{i}"]["rule"]
        inspected = inspect_ontology(copy, **ref)["value"]
        grounded = inspected["grounded_rule"]
        action = grounded["action"]
        assert grounded["proposed_action"] == action["kind"] == kind
        assert action["status"] == "verified" and action["value"] is value
        source, = inspected["source_records"]
        span = grounded["target"]["source_span"]
        assert action["source_span"] == span and action["passage"] == f"b{i}"
        exact = source["record"]["text"][span["start"]:span["end"]]
        assert exact == span["exact"] == target.removeprefix("申請を")
        book = {k: ref[k] for k in ("collection", "name", "snapshot_id")}
        assert read_ontology_source(copy, **book, package_id=source["record"]["package_id"])["data"] == original
        policy = inspect_ontology_policy(copy, policy_id=key)
        initial = kind == "revocation"
        direct = _run(copy, key, initial, True, "B")
        edge, = direct["route"]["edges"]
        step, = direct["trace"]
        pinned = policy["rules"][edge["rule_index"]]
        assert pinned["reference"] == ref and pinned["grounded_rule"]["action"] == action
        assert step["edge_id"] == edge["id"] and step["action_kind"] == kind
        assert step["effects"] == ({} if value is None else {"approved": value})
        assert step["applied"] is (value is not None)
        assert step["before"] == {"approved": initial, "verified": True}
        assert step["after"] == {"approved": initial if value is None else value, "verified": True}
        full = _run(copy, key, initial, True)
        assert full["route_state"] == ("reachable" if value is True else "blocked")
        assert full["trace"][1]["before"] == step["after"]
        assert full["facts"] == direct["facts"] == step["before"]
    assert copy.read_bytes() == before


def test_missing_verification_is_hypothetical_and_failed_verification_freezes_the_action(tmp_path):
    db, scope, bindings = _book(tmp_path)
    for passage in ("b1", "b2", "b3", "b4"):
        key = bind_ontology_graph(db, **scope, bindings=[bindings[passage], bindings["b5"]])["policy_id"]
        initial = passage == "b4"
        denied = _run(db, key, initial, False, "B")
        assert denied["route_state"] == "blocked" and denied["route"] is None
        step, = denied["trace"]
        assert not step["applied"] and step["before"] == step["after"] == denied["facts"]
        pending = _run(db, key, initial, None, "B")
        assert pending["route_state"] == "undetermined" and pending["route"] is None
        assert pending["consistency"]["example_completion"] == {"verified": True}
        assert pending["trace"][0]["hypothetical"] and not pending["trace"][0]["applied"]
        assert pending["facts"] == {"approved": initial, "verified": None}


def test_denied_mismatched_and_truncated_actions_cannot_be_bound(tmp_path):
    db, scope, bindings = _book(
        tmp_path,
        ("申請を承認する", "execution", "required", "denied", ""),
        ("申請を承認する", "execution", "permitted", "asserted", ""),
        ("申請を承認する", "execution", "required", "asserted", "ことはできない"),
        ("申請を承認できる", "execution", "required", "asserted", ""),
        # Permission to revoke never performs revocation, even if proposed as such.
        ("申請の承認を取り消すことができる", "revocation", "permitted", "asserted", ""),
        ("申請の承認を取り消す", "revocation", "required", "asserted", "ことができる"),
    )
    for passage in ("b6", "b7", "b8", "b9", "b10", "b11"):
        item = bindings[passage]
        view = inspect_ontology(db, **item["rule"])["value"]["grounded_rule"]
        assert view["action"]["status"] == "withheld" and view["action"]["value"] is None, passage
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=[item, bindings["b5"]])
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **scope, bindings=[{**bindings["b5"], "action_fact": "approved"}])


def test_manual_effects_cannot_turn_permission_into_execution_or_reverse_an_action(tmp_path):
    db, scope, bindings = _book(tmp_path)
    for passage, forced in (("b1", True), ("b2", False), ("b3", False), ("b4", True)):
        item = {**bindings[passage], "effects": {"approved": forced}}
        for supplied in (item, {k: v for k, v in item.items() if k != "action_fact"}):
            with pytest.raises(ValueError):
                bind_ontology_graph(db, **scope, bindings=[supplied, bindings["b5"]])
    for invalid in (None, "", True, "misspelled", "verified"):
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=[{**bindings["b2"], "action_fact": invalid}, bindings["b5"]])
    # A downstream approved guard cannot legitimize an alias that also means verified.
    mixed = {**bindings["b2"], "facts": dict.fromkeys(bindings["b2"]["facts"], "approved")}
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **scope, bindings=[mixed, bindings["b5"]])


def test_approval_enables_revocation_only_after_the_first_guard(tmp_path):
    db, _, bindings = _book(tmp_path, revoke_if_approved=True)
    drawing = tmp_path / "chain.md"
    drawing.write_text("```mermaid\ngraph LR\nA --> B\nB --> C\nC --> D\n```", encoding="utf-8")
    scope, edges = _graph(db, drawing)
    chain = [{**bindings[p], "edge_id": e["id"]} for p, e in zip(("b2", "b4", "b5"), edges, strict=True)]
    key = bind_ontology_graph(db, **scope, bindings=chain)["policy_id"]
    result = _run(db, key, False, True)
    assert result["route_state"] == "reachable" and result["edges"][1]["state"] == "blocked"
    grant, revoke = result["trace"]
    assert grant["action_kind"] == "execution" and revoke["action_kind"] == "revocation"
    assert grant["applied"] and revoke["applied"]
    assert grant["after"] == revoke["before"] == {"approved": True, "verified": True}
    assert revoke["after"] == result["facts"] == {"approved": False, "verified": True}
    denied = _run(db, key, False, True, "D")
    assert denied["route_state"] == "blocked" and denied["witness"]["edges"][-1]["state"] == "blocked"
    assert denied["trace"][-1]["before"]["approved"] is False


def test_proposal_cannot_erase_modal_endings_or_clip_scoped_facts(tmp_path):
    # The same target substring can be part of a permission or prohibition. The
    # proposal tries to hide the remaining verb ending inside a fictitious exception.
    articles, proposals = [], []
    for i, suffix in enumerate(("", "ことができる", "ことはできない", ""), 1):
        passage = f"b{i}"
        condition = "本人確認済みの場合に限り"
        who = "申請者が" if i == 4 else ""
        articles.append(f"第{i}条 {who}{condition}、申請を承認する{suffix}。")
        item = rule(quote(passage, "申請を承認する"), stated("condition", passage, condition))
        item.update(action="execution", modality="required", logic=[guard(0, "本人確認済み")])
        if suffix:
            item["qualifiers"].append(stated("exception", passage, suffix))
            item["logic"].append(guard(1, suffix))
        proposals.append(item)
    # The source guard is longer than the quoted condition. Ordinary approval
    # cannot be substituted for another party's or another type of approval.
    for i, prefix in enumerate(("", "特別", "他部門の", "申請者が"), 5):
        passage = f"b{i}"
        condition = "承認済みの場合に限り"
        articles.append(f"第{i}条 {prefix}{condition}、発行を許可する。")
        item = rule(quote(passage, "発行を許可する"), stated("condition", passage, condition))
        item.update(action=None, logic=[guard(0, "承認済み")])
        proposals.append(item)

    db, scope, bindings = _store(tmp_path, articles, proposals)
    valid = bind_ontology_graph(db, **scope, bindings=[bindings["b1"], bindings["b5"]])
    assert _run(db, valid["policy_id"], False, True)["route_state"] == "reachable"
    for passage in ("b2", "b3", "b4"):
        item = bindings[passage]
        view = inspect_ontology(db, **item["rule"])["value"]["grounded_rule"]
        assert view["action"]["status"] == "withheld", passage
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=[item, bindings["b5"]])
    for passage in ("b6", "b7", "b8"):
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=[bindings["b1"], bindings[passage]])


def test_unguarded_direct_step_is_distinct_from_an_omitted_condition(tmp_path):
    clauses = ["承認者は申請を承認する。", "点検済みの場合に限り、申請を承認する。", "「申請を承認する」は記載例。"]
    proposals = []
    for index in range(1, 4):
        proposal = rule(quote(f"b{index}", "承認する"))
        proposal.update(action="execution", modality="descriptive", logic=None)
        proposals.append(proposal)
    issue = rule(quote("b4", "発行を許可する"), stated("condition", "b4", "承認済みの場合に限り"))
    issue.update(action=None, logic=[guard(0, "承認済み")])
    clauses.append("承認済みの場合に限り、発行を許可する。")
    articles = [f"第{i}条 {text}" for i, text in enumerate(clauses, 1)]
    db, scope, bindings = _store(tmp_path, articles, [*proposals, issue])
    policy = bind_ontology_graph(db, **scope, bindings=[bindings["b1"], bindings["b4"]])
    result = evaluate_ontology_route(db, policy_id=policy["policy_id"], source_id="A", target_id="C",
                                     facts={"approved": False})
    assert result["route_state"] == "reachable"
    assert result["trace"][0]["after"] == {"approved": True}
    for passage in ("b2", "b3"):
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **scope, bindings=[bindings[passage], bindings["b4"]])


def test_scenario_preserves_deeming_and_cannot_choose_a_write(tmp_path):
    from sr_adapter.ontology_tools import OntologyTools

    db, scope, bindings = _book(tmp_path)
    policy = bind_ontology_graph(db, **scope, bindings=[bindings["b3"], bindings["b5"]])
    case = dict(collection="default", source_id="A", target_id="C", policy_id=policy["policy_id"],
                facts={"approved": False, "verified": True})
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"deem": case})
    args = {"collection": "default", "scenario": "deem"}
    result = tools.call("evaluate_ontology_route", args)
    assert result["transition_mode"] == "source_actions"
    step = result["trace"][0]
    assert step["action_kind"] == "deemed" and step["effects"] == {"approved": True}
    edge = result["edges"][step["edge_index"]]
    assert result["inspect"][edge["rule_inspect_index"]]["arguments"] == bindings["b3"]["rule"]
    for bad in ({"action_fact": "verified"}, {"effects": {"approved": True}}, {"action_kind": "execution"}):
        assert tools.call("evaluate_ontology_route", {**args, **bad})["error"]["code"] == "invalid_arguments"
