"""Exercise recursive grant checks through the public SQLite, CLI and scenario APIs."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3

import httpx
import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_routes import (
    bind_ontology_graph, evaluate_ontology_route, inspect_ontology_history, record_ontology_history,
)
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_ontology_approval_history import make_history_book
from test_ontology_routes import _graph

ROOT = Path(__file__).resolve().parents[1]
LEDGER = (ROOT / "examples" / "approval-grant-chain.md").read_text(encoding="utf-8")
BEFORE = "2026-01-09T23:59:59.999999Z"
AT = "2026-01-10T00:00:00Z"
LATER = "2026-01-11T00:00:00Z"
LOAN = {"principal_id": "A", "object_id": "X", "operation_id": "loan"}
C = {"actor_id": "C", "grant_id": "cx"}
U = {"actor_id": "U", "grant_id": "ux"}


@pytest.fixture
def workflow(tmp_path, monkeypatch, request):
    db, _, bindings, graph = make_history_book(tmp_path, monkeypatch, getattr(request, "param", "取消指示済み"))
    for item in bindings[3:5]:
        item["authorization"] = {"principal_id": "A", "operation_id": "loan"}

    def event(day, name, obj, actor, grant, kind=0):
        binding = bindings[kind]
        return dict(at=f"2026-01-{day:02d}T00:00:00Z", edge_id=binding["edge_id"],
                    facts={k: True for k in binding["facts"].values()},
                    scope=dict(principal_id=name, object_id=obj, operation_id="review" if obj.startswith("grant-") else "loan"),
                    signer=dict(actor_id=actor, grant_id=grant))

    def policy(ledger=LEDGER, dependency="continuous", opt_in=True):
        path = tmp_path / (sha256(ledger.encode())[:10] + ".md")
        path.write_text(ledger, encoding="utf-8")
        ref, _ = _graph(db, path)
        authority = dict(graph=ref, issuer_id="Board", dependency=dependency)
        if opt_in is not None:
            authority["grant_approvals"] = opt_in
        result = bind_ontology_graph(db, **graph, bindings=bindings, authority=authority)
        assert result["profile"] == "ontology_route_policy/6"
        return result["policy_id"]

    def scenario(key, events, as_of=AT, **options):
        saved = record_ontology_history(db, policy_id=key, events=events)
        return dict(collection="default", policy_id=key, history_id=saved["history_id"], as_of=as_of,
                    approval_scope=LOAN, source_id="B", target_id="N", facts={}) | options

    events = [event(2, "H", "grant-go", "H", "seal"), event(4, "G", "grant-rd", "G", "go"),
              event(6, "R", "grant-bx", "D", "rd"), event(9, "A", "X", "C", "cx"),
              event(9, "A", "Y", "A", "ay"), event(10, "G", "grant-rd", "G", "go", 2),
              event(11, "G", "grant-rd", "G", "go")]
    return db, policy, event, scenario, events


def _route(db, case, **changes):
    return evaluate_ontology_route(db, **(case | changes))


def _attempt(db, case, signer=C, **changes):
    return _route(db, case, signer=signer, source_id="E", facts={"verified": True}, **changes)


def _lookup(db, case, root, **filters):
    return inspect_ontology_history(db, **{k: case[k] for k in ("policy_id", "history_id", "as_of")},
                                    depends_on_grant_id=root, **filters)


def test_recursive_paths_revoke_only_dependent_grants_and_decisions(workflow, capsys):
    db, policy, event, scenario, events = workflow
    key = policy()
    case = scenario(key, events)
    before = _route(db, case, as_of=BEFORE)
    assert before["route_state"] == "reachable"
    assert set(before["authority_graph"]["grants"]) == {"seal", "go", "rr", "rd", "ax", "bx", "cx"}
    assert "changed_by" not in json.dumps(before["authority_graph"])
    assert AT not in json.dumps(before["authority_graph"])
    assert before["approval_history"]["events"][0]["authority_at_event"]["allowed"]
    for time in (AT, "2026-01-10T09:00:00+09:00", LATER):
        blocked = _route(db, case, as_of=time)
        assert blocked["route_state"] == "blocked" and blocked["approval_history"]["status"] == "authority_lapsed"
        assert blocked["approval_history"]["events"] == before["approval_history"]["events"]
        grants = blocked["authority_graph"]["grants"]
        assert grants["cx"]["failed_grant_id"] == "bx"
        assert grants["bx"]["chain_status"] == grants["rd"]["chain_status"] == "approval_lapsed"
        assert grants["bx"]["local_status"] == grants["go"]["chain_status"] == "active"
        term, = grants["bx"]["approval_check"]["terms"]
        assert term["decision"]["signer"] == dict(actor_id="D", grant_id="rd")
        assert term["status"] == "authority_lapsed" and term["status_at_issue"] == "active"
        assert term["authority_at_query"]["failed_grant_id"] == "rd"
        term, = grants["rd"]["approval_check"]["terms"]
        assert term["changed_by"]["at"] == AT and term["changed_by"]["action_kind"] == "revocation"
        assert term["status"] == "revoked" and not term["satisfied"]
        assert _attempt(db, case, as_of=time)["trace"][0]["reason"] == "grant_approval_lapsed"
        assert _attempt(db, case, U, as_of=time)["route_state"] == "reachable"
    assert _route(db, case, approval_scope=dict(LOAN, object_id="Y"))["route_state"] == "reachable"
    assert _lookup(db, dict(case, as_of=BEFORE), "rd")["active"] == 2
    affected = _lookup(db, case, "rd")
    assert affected["dependency_paths"] == {"rd": ["rd"], "bx": ["rd", "bx"],
                                            "cx": ["rd", "bx", "cx"], "ex": ["rd", "bx", "ex"]}
    assert affected["active"] == 0 and len(affected["hits"]) == 2
    assert {h["effect"] for h in affected["hits"]} == {"authority_lapsed"}
    assert "ux" not in affected["grants"] and "ay" not in affected["grants"]
    assert _lookup(db, case, "rd", grant_id="rd")["total"] == 1
    assert _lookup(db, case, "rd", actor_id="C")["total"] == 1
    assert _lookup(db, case, "rd", object_id="Y")["grants"] == {}
    assert _lookup(db, case, "seal")["dependency_paths"]["cx"] == ["seal", "go", "rd", "bx", "cx"]
    assert main(["knowledge", "ontology", "inspect-history", "--database", str(db), "--policy-id", key,
                 "--history-id", case["history_id"], "--as-of", AT, "--depends-on-grant-id", "rd"]) == 0
    assert json.loads(capsys.readouterr().out) == affected
    with pytest.raises(ValueError, match="existing grant"):
        _lookup(db, case, "absent")
    # The same declarations in another order across scopes are identical.
    ordered = [events[i] for i in (3, 4, 1, 5, 6, 0, 2)]
    assert scenario(key, ordered) == case
    # A new act by the owner can replace C's lapsed approval without restoring the grant.
    owner = scenario(key, [*events, event(12, "A", "X", "A", "ax")], as_of="2026-01-12T00:00:00Z")
    assert _route(db, owner)["route_state"] == "reachable"
    assert _attempt(db, owner)["route_state"] == "blocked"
    assert _lookup(db, owner, "rd")["hits"][-1]["effect"] == "superseded"


def test_different_lifetime_boundaries_and_permission_do_not_reassign_authority(workflow):
    db, policy, event, scenario, events = workflow
    for holder, action_only, rd, bx in (("G", False, True, True), ("R", False, False, True),
                                        (None, True, False, True), ("H", False, False, False)):
        ledger = LEDGER.replace(f"継続 全て {holder}:", f"成立時 全て {holder}:")
        key = policy(ledger, "at_event" if action_only else "continuous")
        case = scenario(key, events, as_of=LATER)
        result = _route(db, case)
        assert (result["route_state"] == "reachable") is bx
        grants = result["authority_graph"]["grants"]
        assert grants["rd"]["approval_check"]["allowed"] is rd
        assert grants["bx"]["approval_check"]["allowed"] is bx
        assert _lookup(db, case, "rd")["active"] == (2 if action_only or rd else int(bx))
    # A permission after issuance never replaces the qualifying execution.
    key = policy()
    permission = event(10, "G", "grant-rd", "G", "go", 5)
    assert _route(db, scenario(key, events[:5] + [permission]))["route_state"] == "reachable"
    replaced = _route(db, scenario(key, events[:5] + [events[-1]], as_of=LATER))
    term, = replaced["authority_graph"]["grants"]["rd"]["approval_check"]["terms"]
    assert term["status"] == "superseded" and replaced["route_state"] == "blocked"
    # A new grant to D cannot take over the original decision, even for the same principal.
    alt = LEDGER.replace("R -->|委任 rd ", "R -->|委任 rd2 rr grant-bx review 承認 "
                         "2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| D\n    R -->|委任 rd ")
    assert _route(db, scenario(policy(alt), events))["route_state"] == "blocked"


def test_strict_prior_scope_level_and_application_time_without_backfill(workflow):
    db, policy, event, scenario, events = workflow
    key = policy()
    first = events[0]
    required = dict(approval_scope=events[2]["scope"], target_id="B")
    signer = events[2]["signer"]
    for sponsors, expected in (
        ([], "empty"), ([dict(events[1], at="2026-01-06T00:00:00Z")], "empty"),
        ([dict(events[1], at="2026-01-05T09:00:00+09:00")], "not_prior"),
        ([event(4, "G", "grant-rd", "G", "go", 1)], "not_explicit"),
        ([events[1], event(5, "G", "grant-rd", "G", "go", 2)], "revoked"),
    ):
        incomplete = [first, *sponsors]
        case = scenario(key, incomplete, **required)
        result = _attempt(db, case, signer)
        assert result["route_state"] == "blocked"
        assert result["trace"][0]["reason"] == "grant_not_approved"
        check = result["authority_graph"]["grants"]["rd"]["approval_check"]
        assert not check["met_at_issue"] and check["terms"][0]["status_at_issue"] == expected
        with pytest.raises(ValueError, match="grant_not_approved"):
            scenario(key, incomplete + [events[2]])
    prior = dict(events[1], at="2026-01-04T23:59:59.999999Z")
    approved = scenario(key, [first, prior], **required)
    assert _attempt(db, approved, signer, as_of="2026-01-05T00:00:00Z")["route_state"] == "reachable"
    future = _attempt(db, approved, signer, as_of="2026-01-04T12:00:00Z")
    assert future["trace"][0]["reason"] == "grant_not_started"
    assert future["authority_graph"]["grants"]["rd"]["approval_check"]["terms"] == []
    assert _lookup(db, dict(approved, as_of="2026-01-04T12:00:00Z"), "rd")["grants"] == {}
    for change in ({"object_id": "X"}, {"object_id": "grant-bx"}, {"operation_id": "loan"}, {"principal_id": "R"}):
        with pytest.raises(ValueError, match="mismatch"):
            scenario(key, [first, dict(prior, scope=prior["scope"] | change)])
    # Revocation is effective at the exact use time even for a history write.
    with pytest.raises(ValueError, match="grant_approval_lapsed"):
        scenario(key, events + [event(10, "A", "X", "C", "cx")])
    with pytest.raises(ValueError, match="guard"):
        scenario(key, events[:5] + [dict(events[5], facts={})])


@pytest.mark.parametrize("operator,day,allowed", [("全て", 6, False), ("いずれか", 6, True), ("いずれか", 8, False)])
def test_only_alternatives_already_satisfied_at_issuance_can_survive(workflow, operator, day, allowed):
    db, policy, event, scenario, events = workflow
    ledger = LEDGER.replace("全て R:review:明示", f"{operator} R:review:明示,J:review:有効")
    ledger = ledger.rstrip().removesuffix("```") + (
        "Board -->|付与 jr grant-bx review みなし 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| J\n```\n")
    key = policy(ledger)
    case = scenario(key, events + [event(day, "J", "grant-bx", "J", "jr", 1)])
    before, after = _route(db, case, as_of=BEFORE), _route(db, case)
    assert before["route_state"] == "reachable"
    assert (after["route_state"] == "reachable") is allowed
    check = after["authority_graph"]["grants"]["bx"]["approval_check"]
    assert check["met_at_issue"] and check["allowed"] is allowed
    assert not check["terms"][0]["satisfied"]
    assert check["terms"][1]["satisfied_at_issue"] == (day == 6)
    if day == 8:
        assert "jr" not in after["authority_graph"]["grants"]
    lookup = _lookup(db, case, "rd")
    assert lookup["dependency_paths"]["cx"] == ["rd", "bx", "cx"]
    assert lookup["active"] == int(allowed)


def test_expiry_of_an_earlier_prerequisite_and_final_cancellation(workflow):
    db, policy, event, scenario, events = workflow
    key = policy()
    case = scenario(key, events[:5])
    assert _route(db, case, as_of="2026-01-31T23:59:59.999999Z")["route_state"] == "reachable"
    expired = _route(db, case, as_of="2026-02-01T00:00:00Z")
    assert expired["route_state"] == "blocked"
    assert expired["authority_graph"]["grants"]["go"]["approval_check"]["terms"][0]["status"] == "expired"
    assert expired["approval_history"]["expires_at"] == "2026-02-08T00:00:00Z"
    # G revokes the approval of rd. H later revokes G's authority. The cancellation stands.
    case = scenario(key, events[:6] + [event(11, "H", "grant-go", "H", "seal", 2)], as_of=LATER)
    result = _route(db, case)
    assert result["authority_graph"]["grants"]["go"]["chain_status"] == "approval_lapsed"
    term, = result["authority_graph"]["grants"]["rd"]["approval_check"]["terms"]
    assert term["status"] == "revoked" and result["route_state"] == "blocked"
    assert _route(db, case, approval_scope=events[1]["scope"])["approval_history"]["status"] == "revoked"


def test_impact_replays_exactly_one_cancellation_and_keeps_survivors(workflow, capsys):
    db, policy, event, scenario, events = workflow
    for mode, text, expected in (("continuous", LEDGER, (4, 2)), ("at_event", LEDGER, (1, 0)),
                                 ("continuous", LEDGER.replace("継続 全て R:", "成立時 全て R:"), (1, 1)),
                                 ("continuous", LEDGER.replace("継続 全て G:", "成立時 全て G:"), (0, 0))):
        key = policy(text, mode)
        case = scenario(key, events)
        original = db.read_bytes()
        result = _lookup(db, case, "rd", compare_revocation=True)
        impact = result["revocation_impact"]
        assert (impact["lost_grants"], impact["lost_decisions"]) == expected
        assert [g["grant_id"] for g in impact["grants"]] == ["rd", "bx", "cx", "ex"]
        assert impact["revocation"]["scope"] == events[1]["scope"] and impact["revocation"]["at"] == AT
        assert {result["hits"][d["hit_index"]]["scope"]["object_id"] for d in impact["decisions"]} == {"grant-bx", "X"}
        assert all(d["without_revocation"] == "active" for d in impact["decisions"])
        assert main(["knowledge", "ontology", "inspect-history", "--database", str(db), "--policy-id", key,
                     "--history-id", case["history_id"], "--as-of", "2026-01-10T09:00:00+09:00",
                     "--depends-on-grant-id", "rd", "--compare-revocation"]) == 0
        assert json.loads(capsys.readouterr().out) == result
        assert db.read_bytes() == original
    for root, when in (("rd", BEFORE), ("rd", LATER), ("bx", AT), ("ax", AT)):
        with pytest.raises(ValueError):
            _lookup(db, dict(case, as_of=when), root, compare_revocation=True)
    with pytest.raises(ValueError):
        _lookup(db, case, "rd", actor_id="C", compare_revocation=True)
    with pytest.raises(ValueError):
        _lookup(db, case, None, compare_revocation=True)


def test_same_instant_expiry_is_not_attributed_to_revocation(workflow):
    db, policy, event, scenario, events = workflow
    end = "2026-02-01T00:00:00Z"
    # H's decision independently expires at exactly the instant H cancels it.
    cancel = dict(event(10, "H", "grant-go", "H", "seal", 2), at=end)
    case = scenario(policy(), events[:5] + [cancel], as_of=end)
    assert _route(db, case, as_of="2026-01-31T23:59:59.999999Z")["route_state"] == "reachable"
    assert _route(db, case)["route_state"] == "blocked"
    diff = _lookup(db, case, "go", compare_revocation=True)["revocation_impact"]
    assert diff["lost_grants"] == diff["lost_decisions"] == 0
    assert diff["approval_without_revocation"]["terms"][0]["status"] == "expired"
    assert len(diff["grants"]) == 5 and len(diff["decisions"]) == 3
    assert all(g["without_revocation"] == g["observed"] == "approval_lapsed" for g in diff["grants"])


def test_ambiguous_revocations_cannot_be_erased_together(workflow):
    db, policy, event, scenario, events = workflow
    text = LEDGER.replace("全て G:review:明示", "いずれか G:review:明示,J:review:明示")
    text = text.rstrip().removesuffix("```") + (
        "Board -->|付与 jr grant-rd review 承認,取消 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| J\n```\n")
    case = scenario(policy(text), events + [event(4, "J", "grant-rd", "J", "jr"),
                                           event(10, "J", "grant-rd", "J", "jr", 2)])
    with pytest.raises(ValueError, match="exact time of one"):
        _lookup(db, case, "rd", compare_revocation=True)


def test_new_child_at_instant_of_loss_only_appears_in_comparison(workflow):
    db, policy, event, scenario, events = workflow
    ledger = LEDGER.replace("委任 ex bx X loan 承認 2026-01-08", "委任 ex bx X loan 承認 2026-01-10")
    case = scenario(policy(ledger), events)
    comparison = _lookup(db, case, "rd", compare_revocation=True)
    assert "ex" not in comparison["dependency_paths"]
    entry, = [i for i in comparison["revocation_impact"]["grants"] if i["grant_id"] == "ex"]
    assert entry["lost"] and entry["without_revocation"] == "active"
    assert comparison["grants"]["ex"]["failed_grant_id"] == "bx"


def test_opt_in_cannot_be_forged_and_future_suffix_must_validate(workflow):
    db, policy, event, scenario, events = workflow
    for opt_in in (None, 1, False, "true"):
        with pytest.raises(ValueError):
            policy(opt_in=opt_in)
    key = policy()
    case = scenario(key, events, as_of=BEFORE)
    with pytest.raises(ValueError):
        scenario(key, [dict(events[0], approval_check={"allowed": True})])
    with closing(sqlite3.connect(db)) as c, c:
        data, = c.execute("SELECT declaration FROM sro_approval_histories WHERE history_id=?",
                          (case["history_id"],)).fetchone()
        body = json.loads(data)
        # Change a future event on a different scope to an invalid cancellation and rehash it.
        cancel, = [e for e in body["events"] if e["at"] == AT]
        cancel["facts"] = {"cancel": False}
        data = canonical_json(body)
        c.execute("INSERT INTO sro_approval_histories VALUES (?,?,?,?)", (sha256(data), "default", key, data))
    with pytest.raises(ValueError, match="guard"):
        _route(db, case, history_id=sha256(data))
    assert _route(db, case)["route_state"] == "reachable"


def test_copied_database_and_model_navigation_keep_all_dependencies_pinned(workflow, tmp_path):
    db, policy, event, scenario, events = workflow
    case = scenario(policy(), events)
    copy = shutil.copyfile(db, tmp_path / "standalone.sqlite")
    original = copy.read_bytes()
    scenarios = {"before": dict(case, as_of=BEFORE), "after": case}
    tools = OntologyTools(copy, ("default",), include_graphs=True, route_scenarios=scenarios)
    args = {"scenario": "after", "collection": "default"}
    read = tools.call("evaluate_ontology_route", args)
    assert read["transition_mode"] == "grant_approvals" and read["route_state"] == "blocked"
    assert len(read["support_inspect_indices"]) == 14
    grants = read["authority"]["grants"]
    required = set(read["support_inspect_indices"])
    actions = {i: tools.call(**read["inspect"][i]) for i in required}
    assert all(answer["status"] == "complete" for answer in actions.values())
    for grant in grants.values():
        source = grant["source"]
        records = actions[source["arrow_inspect_index"]]["value"]["source_records"]
        line = LEDGER.splitlines()[source["line"] - 1].strip()
        assert any(r["record"].get("text", "").strip() == line for r in records)
    term, = grants["rd"]["approval_check"]["terms"]
    for field, word in (("decision", "申請を承認する"), ("changed_by", "申請の承認を取り消す")):
        entry = term[field]
        edge = read["edges"][entry["edge_index"]]
        assert edge["arrow_inspect_index"] in required
        assert entry["rule_inspect_index"] == edge["rule_inspect_index"]
        rule = actions[entry["rule_inspect_index"]]["value"]["grounded_rule"]
        assert rule["target"]["exact"] == word
    assert term["changed_by"]["guard_at_event"]["facts"] == {"cancel": True}
    before = tools.call("evaluate_ontology_route", dict(args, scenario="before"))
    assert len(before["support_inspect_indices"]) == 12
    for field in ("depends_on_grant_id", "grant_approvals", "approval_check", "max_inspections"):
        injected = tools.call("evaluate_ontology_route", args | {field: True})
        assert injected["error"]["code"] == "invalid_arguments"
    assert copy.read_bytes() == original


def test_local_demo_and_opt_in_deep_citation_budget(tmp_path, monkeypatch, capsys):
    from sr_adapter.ontology_answer import read_ontology_answer
    from sr_adapter.ontology_ask import ask_ontology

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from demo_grant_approvals import LEDGER as filename, WORKFLOW, run

    out = tmp_path / "demo"
    states = run(out)
    assert {k for k, state in states.items() if state == "blocked"} == {
        "cancel", "reapproved", "new_c", "new_d", "late"}
    assert len(states) == 12
    scenarios = json.loads((out / "scenarios.json").read_bytes())
    db = out / "routes.sqlite"
    # Fresh authority alone cannot reconnect C's Jan 9 decision. A new
    # decision using the rebuilt chain can, even with all the same actors.
    fresh = scenarios["reissued"]
    assert _route(db, fresh, as_of="2026-01-17T23:59:59.999999Z")["route_state"] == "blocked"
    audit = _route(db, fresh)["approval_history"]
    assert audit["status"] == "active" and audit["authority_at_query"]["chain"] == ["ax", "bx2", "cx2"]
    assert _lookup(db, fresh, "rd")["active"] == 0
    assert _lookup(db, fresh, "rd2")["active"] == 2
    assert _attempt(db, fresh)["route_state"] == "blocked"
    options = dict(collection="default", targets=[filename, WORKFLOW, "validity.pdf"], question="Why blocked?",
                   destination=tmp_path / "answer", include_graphs=True, route_scenarios={"cancel": scenarios["cancel"]})
    for value in (0, True, "14", 25):
        with pytest.raises(ValueError, match="shared tool budget"):
            ask_ontology(db, **options, max_inspections=value)
    assert ask_ontology(db, **options, max_inspections=2)["reason"] == "target_limit"
    many = dict(options, targets=[f"file-{i}" for i in range(13)])
    assert ask_ontology(db, **many, max_inspections=24)["max_targets"] == 12
    assert main(["knowledge", "ontology", "ask", "--database", str(db), "--json", "--graphs",
                 "--target", filename, "--scenarios", str(out / "scenarios.json"),
                 "--max-inspections", "14", "Why blocked?"]) == 0
    assert json.loads(capsys.readouterr().out)["max_inspections"] == 14

    def offline(request):
        wire = json.loads(request.content)
        prompt = json.loads(wire["input"][1]["content"])
        assert wire["model"] == "gpt-6-luna"
        history = prompt["history"]
        answer = None
        if not history:
            actions = [dict(name="evaluate_ontology_route", arguments=dict(collection="default", scenario="cancel"))]
        else:
            result = history[0]["result"]
            assert result["route_state"] == "blocked"
            refs = [result["inspect"][i] for i in result["support_inspect_indices"]]
            actions = refs[len(history)-1:len(history)+7]
            if not actions:
                catalog = prompt["response_contract"]["citation_catalog"]
                assert len(catalog) == 14
                answer = dict(text="offline citation check", citations=list(catalog))
        content = json.dumps(dict(actions=actions, answer=answer))
        return httpx.Response(200, json={
            "model": wire["model"], "status": "completed", "output": [
                dict(type="message", role="assistant", content=[dict(type="output_text", text=content)])]})

    result = ask_ontology(db, **options, max_inspections=14, execute=True, api_key="fixture",
                          transport=httpx.MockTransport(offline))
    assert result["status"] == "complete" and result["inspection_count"] == 14
    assert result["tool_calls"] == 15 and result["budgets"]["tool_calls"] == 24
    saved = read_ontology_answer(options["destination"])
    assert len(saved["citations"]) == 14 and not saved["citation_issues"]



def _alternative_ledger():
    text = LEDGER.replace("全て R:review:明示", "いずれか R:review:明示,J:review:明示")
    return text.rstrip().removesuffix("```") + (
        "Board -->|付与 jr grant-bx review 承認 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| J\n```\n")


def test_same_instant_independent_approval_retains_signed_decisions_in_the_comparison(workflow):
    db, policy, event, scenario, events = workflow
    # bx starts on Jan 7. R's branch drops out just then. J already approved.
    history = events[:3] + [
        event(6, "J", "grant-bx", "J", "jr"), event(7, "G", "grant-rd", "G", "go", 2),
        event(7, "A", "X", "B", "bx"), event(7, "A", "Y", "A", "ay"),
    ]
    case = scenario(policy(_alternative_ledger()), history, as_of="2026-01-07T00:00:00Z")
    before = db.read_bytes()
    observed = _lookup(db, case, "rd")
    assert observed["total"] == 1 and "bx" not in observed["dependency_paths"]
    result = _lookup(db, case, "rd", compare_revocation=True)
    assert result["dependency_paths"] == observed["dependency_paths"]
    assert result["total"] == 2 and result["active"] == 1
    impact = result["revocation_impact"]
    assert [(g["grant_id"], g["lost"]) for g in impact["grants"]] == [("rd", True), ("bx", False)]
    assert (impact["lost_grants"], impact["lost_decisions"]) == (1, 1)
    lost, survived = impact["decisions"]
    assert lost["lost"] and result["hits"][lost["hit_index"]]["scope"]["object_id"] == "grant-bx"
    assert survived == {"hit_index": 1, "without_revocation": "active", "observed": "active", "lost": False}
    assert result["hits"][survived["hit_index"]]["scope"] == LOAN
    assert db.read_bytes() == before


@pytest.mark.parametrize("mode", ["継続", "成立時"])
def test_failed_qualification_keeps_original_status_and_tracks_first_cancellation(workflow, mode):
    db, policy, event, scenario, events = workflow
    ledger = (_alternative_ledger().replace("grant-bx review 承認,取消,委任", "grant-bx review 承認,みなし,取消,委任")
              .replace("grant-bx review 承認 2026-01-05", "grant-bx review 承認,みなし 2026-01-05")
              .replace("継続 いずれか R:", f"{mode} いずれか R:"))
    history = events[:2] + [
        event(6, "R", "grant-bx", "D", "rd", 1), event(6, "J", "grant-bx", "J", "jr"),
        event(8, "R", "grant-bx", "R", "rr", 2), event(9, "R", "grant-bx", "R", "rr"),
    ]
    case = scenario(policy(ledger), history)
    for day, expected in ((7, "active"), (8, "revoked"), (9, "revoked")):
        result = _attempt(db, case, signer={"actor_id": "B", "grant_id": "bx"},
                          as_of=f"2026-01-{day:02d}T00:00:00Z")
        check = result["authority_graph"]["grants"]["bx"]["approval_check"]
        assert check["met_at_issue"] and check["allowed"]
        rejected, qualified = check["terms"]
        assert qualified["satisfied"]
        assert not rejected["satisfied_at_issue"] and not rejected["satisfied"]
        assert rejected["status_at_issue"] == "not_explicit" and rejected["status"] == expected
        if day == 7:
            assert "changed_by" not in rejected
        else:
            assert rejected["changed_by"]["at"] == history[4]["at"]
            assert rejected["changed_by"]["action_kind"] == "revocation"



@pytest.mark.parametrize("workflow", ["明示承認済み"], indirect=True)
def test_conditional_revocation_at_issue_keeps_the_prerequisite_signers(workflow):
    db, policy, event, scenario, events = workflow
    history = events[:3] + [dict(event(7, "R", "grant-bx", "R", "rr", 2), facts={})]
    case = scenario(policy(), history, as_of=history[-1]["at"])
    comparison = _lookup(db, case, "bx", compare_revocation=True)
    term, = comparison["grants"]["bx"]["approval_check"]["terms"]
    revocation = term["decision"]
    prior, = revocation["guard_support"]
    assert revocation["signer"]["grant_id"] == "rr" and prior["signer"]["grant_id"] == "rd"
    assert {"rd", "rr", "go", "seal"} <= comparison["grants"].keys()
    check = _attempt(db, case, signer={"actor_id": "B", "grant_id": "bx"})
    assert check["route_state"] == "blocked"
    assert {"rd", "rr", "go", "seal"} <= check["authority_graph"]["grants"].keys()
