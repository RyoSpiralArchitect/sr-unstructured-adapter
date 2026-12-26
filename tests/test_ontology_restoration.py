"""Minimum changes to a simulated scope, with immutable sources and exact replay."""
from copy import deepcopy
import json

import pytest

from sr_adapter.approval_search import minimum_changes
from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_proof import validate_proof
from sr_adapter.ontology_routes import evaluate_ontology_route, record_ontology_history
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_ontology_approval_authority import (
    LEGAL, OWNER, PROXY, REISSUED, RISK, START, WITHDRAWN, _event, _scenario, book as book_fixture,
)
from test_ontology_grant_approvals import (
    AT, BEFORE, LATER, LEDGER, LOAN, U, workflow as grant_fixture,
)
from test_ontology_proof import _open, _route, _run, _turn

workflow = grant_fixture
book = book_fixture


def _proof(db, case, **opts):
    return evaluate_ontology_route(db, **case, proof={"restoration": opts})


def _next(events, deadline=LATER):
    return {"events": events, "as_of": deadline}


def _compare(db, case, events, trial):
    identity = record_ontology_history(db, policy_id=case["policy_id"], events=events)["history_id"]
    control = evaluate_ontology_route(db, **dict(case, history_id=identity))
    assert control["route_state"] == trial["outcome"] == "reachable"
    assert trial["declaration_sha256"] == identity
    assert trial["approval_status"] == control["approval_history"]["status"] == "active"
    codes = {edge["id"]: f"arrow:{i}" for i, edge in enumerate(control["edges"])}
    assert trial["route"] == [codes[step["edge_id"]] for step in control["trace"]]


def test_reverse_uses_scoped_signers_excludes_the_future_and_proves_minimum(workflow, capsys, tmp_path):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events)
    original = sha256(db.read_bytes())
    proof = _proof(db, case)
    historical = proof["restoration"]["historical"]
    assert historical["minimum_changes"] == 1 and len(historical["trials"]) == 2
    assert historical["trials"][0] == dict(changes=[], outcome="blocked", approval_status="authority_lapsed")
    ((key,),) = historical["plans"]
    assert proof["events"][key]["at"] == AT
    assert proof["events"][key]["signer"] == events[5]["signer"]
    assert proof["events"][key]["scope"] == events[5]["scope"]
    assert proof["events"][key]["revokes"] == "approval"
    reverse = historical["candidates"][key]
    assert reverse["cancellation"] == dict(
        kind="approval_revocation", origin="simulated_history", actor_id="G", acting_for="G",
        approval_object_id="grant-rd", operation_id="review", prerequisite_for_grant="rd", grant_holder="D",
        ledger_withdrawal=None)
    assert proof["events"][reverse["previous_decision"]]["at"] == events[1]["at"]
    assert [(step["signing_grant"], step["conditional_grant"]) for step in reverse["via"]] == [
        ("cx", "bx"), ("rd", "rd")]
    assert proof["proof_id"] == sha256(canonical_json({k:v for k,v in proof.items() if k != "proof_id"}))
    assert LATER not in json.dumps(proof)
    assert not {"ay", "ux", "ex"} & proof["grants"].keys()
    assert _proof(db, dict(case, as_of="2026-01-10T09:00:00+09:00")) == proof
    before = _proof(db, dict(case, as_of=BEFORE))["restoration"]["historical"]
    assert before["candidates"] == {} and before["minimum_changes"] == 0 and before["plans"] == [[]]
    # After the cancellation, even a valid new approval supersedes the old
    # decision in the counterfactual. It cannot retroactively authorize rd.
    after = _proof(db, dict(case, as_of=LATER))["restoration"]["historical"]
    assert after["status"] == "no_solution" and after["minimum_changes"] is None
    with pytest.raises(ValueError, match="entire recorded"):
        _proof(db, case, forward=_next([events[-1]]))
    facts = tmp_path / "empty.json"
    facts.write_text("{}")
    argv = ["knowledge", "ontology", "guarded-route", "--database", str(db), "--policy-id", case["policy_id"],
            "--history-id", case["history_id"], "--as-of", AT, "--source-id", "B", "--target-id", "N",
            "--facts", str(facts), "--principal-id", "A", "--object-id", "X", "--operation-id", "loan"]
    assert main(argv + ["--restoration"]) == 0
    assert json.loads(capsys.readouterr().out) == proof
    assert sha256(db.read_bytes()) == original
    _compare(db, case, events[:5], historical["trials"][-1])


@pytest.mark.parametrize("operator,minimum", [("全て", 2), ("いずれか", 1)])
def test_independent_cancellations_at_same_time_require_all_or_allow_ties(workflow, operator, minimum):
    db, policy, event, scenario, events = workflow
    text = LEDGER.replace("全て G:review:明示", f"{operator} G:review:明示,J:review:明示")
    text = text.rstrip().removesuffix('```') + (
        "Board -->|付与 jr grant-rd review 承認,取消 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| J\n```\n")
    history = events[:6] + [event(4, "J", "grant-rd", "J", "jr"), event(10, "J", "grant-rd", "J", "jr", 2)]
    case = scenario(policy(text), history)
    proof = _proof(db, case)
    historical = proof["restoration"]["historical"]
    assert historical["minimum_changes"] == minimum and historical["compatible_sets"] == 4
    assert len(historical["plans"]) == 3 - minimum
    assert len(historical["trials"]) == 2 + minimum
    assert {proof["events"][k]["scope"]["principal_id"] for k in historical["candidates"]} == {"G", "J"}
    limited = _proof(db, case, max_checks=2)["restoration"]["historical"]
    assert limited["status"] == "limited" and limited["minimum_changes"] is None and not limited["plans"]
    for trial in historical["trials"]:
        if trial["outcome"] == "reachable":
            scopes = [proof["events"][k]["scope"] for k in trial["changes"]]
            _compare(db, case, [e for e in history if e["at"] != AT or e["scope"] not in scopes], trial)


def test_two_repeated_revocations_require_two_distinct_edits(workflow):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events[:6] + [dict(events[5], at=LATER)], as_of=LATER)
    proof = _proof(db, case)
    historical = proof["restoration"]["historical"]
    assert historical["minimum_changes"] == 2
    assert {proof["events"][k]["at"] for k in historical["plans"][0]} == {AT, LATER}
    assert [t["outcome"] for t in historical["trials"]] == ["blocked"] * 3 + ["reachable"]


def test_append_preserves_old_grants_and_respects_distinct_signed_alternatives(workflow, tmp_path, capsys):
    db, policy, event, scenario, events = workflow
    case = scenario(policy(), events[:6])
    independent = event(11, "A", "X", "U", "ux")
    candidates = [events[-1], dict(independent, signer=events[3]["signer"]), independent,
                  dict(independent, signer=OWNER)]
    original = sha256(db.read_bytes())
    proof = _proof(db, case, forward=_next(candidates))
    assert proof == _proof(db, case, forward=_next(candidates[::-1]))
    assert proof["restoration"]["historical"]["minimum_changes"] == 1
    forward = proof["restoration"]["forward"]
    assert forward["status"] == "minimum" and forward["minimum_changes"] == 1
    assert forward["compatible_sets"] == 8 and len(forward["trials"]) == 5
    assert {forward["candidates"][key]["signer"]["actor_id"] for key, in forward["plans"]} == {"U", "A"}
    assert {t["outcome"] for t in forward["trials"]} == {"reachable", "blocked", "rejected"}
    assert [t["reason"] for t in forward["trials"] if "reason" in t] == ["grant_approval_lapsed"]
    assert "grant:ux" in proof["sources"] and "grant:ay" not in proof["sources"]
    assert all(e["at"] <= AT for e in proof["events"].values())
    opts = tmp_path / "opts.json"
    opts.write_text(json.dumps({"forward": _next(candidates)}))
    facts = tmp_path / "empty.json"
    facts.write_text("{}")
    assert main(["knowledge", "ontology", "guarded-route", "--database", str(db), "--policy-id", case["policy_id"],
                 "--history-id", case["history_id"], "--as-of", AT, "--source-id", "B", "--target-id", "N",
                 "--facts", str(facts), "--principal-id", "A", "--object-id", "X", "--operation-id", "loan",
                 "--restoration", str(opts)]) == 0
    assert json.loads(capsys.readouterr().out) == proof
    assert sha256(db.read_bytes()) == original
    winning = next(t for t in forward["trials"] if t["changes"] and forward["candidates"][t["changes"][0]]["signer"] == U)
    _compare(db, dict(case, as_of=LATER), events[:6] + [independent], winning)


def test_primary_revocation_and_other_named_approvals_under_separation(book):
    db, spec = book
    spec["bindings"][4]["authorization"]["distinct_actors"] = True
    other = {"actor_id": "R", "grant_id": "rx"}
    legal = {"actor_id": "L", "grant_id": "lx"}
    events = [_event(spec, signer=OWNER), _event(spec, RISK, other), _event(spec, LEGAL, legal),
              _event(spec, RISK, other, AT, 2), _event(spec, LEGAL, legal, AT, 2),
              _event(spec, signer=OWNER, at=AT, index=2)]
    case = _scenario(db, spec, events, target_id="K", as_of=AT)
    alt = [_event(spec, RISK, {"actor_id": "C", "grant_id": "cr"}, LATER),
           _event(spec, LEGAL, legal, LATER), _event(spec, signer=PROXY, at=LATER)]
    result = _proof(db, case, forward=_next(alt))
    historical = result["restoration"]["historical"]
    assert historical["minimum_changes"] == 3 and len(historical["trials"]) == 8
    assert all(c["cancellation"]["prerequisite_for_grant"] is None for c in historical["candidates"].values())
    assert len(historical["trials"][-1]["coapprovals"]) == 2
    assert {result["events"][k]["scope"]["operation_id"] for k in historical["plans"][0]} == {"loan", "legal", "risk"}
    assert len(_proof(db, dict(case, target_id="N"))["restoration"]["historical"]["candidates"]) == 1
    # C cannot both approve the loan and independently sign for Risk.
    assert result["restoration"]["forward"]["status"] == "no_solution"
    alt.append(_event(spec, RISK, other, LATER))
    repaired = _proof(db, case, forward=_next(alt))["restoration"]["forward"]
    assert repaired["minimum_changes"] == 3 and len(repaired["plans"]) == 1
    winner, = [t for t in repaired["trials"] if t["outcome"] == "reachable"]
    assert {t["decision"] for t in winner["coapprovals"]} == set(winner["changes"]) - {winner["approval_decision"]}
    assert {repaired["candidates"][k]["signer"]["actor_id"] for k in repaired["plans"][0]} == {"C", "R", "L"}


def test_expiry_and_withdrawal_do_not_become_editable_events(book):
    db, spec = book
    case = _scenario(db, spec, [_event(spec)], as_of=WITHDRAWN)
    replacement = {"actor_id": "B", "grant_id": "bx2"}
    forward = _next([_event(spec, signer=signer, at=REISSUED) for signer in (PROXY, replacement)], REISSUED)
    result = _proof(db, case, forward=forward)
    historical = result["restoration"]["historical"]
    assert historical["status"] == "no_solution" and historical["candidates"] == {}
    assert "withdrawal:bx" in result["sources"]
    assert result["restoration"]["forward"]["minimum_changes"] == 1
    assert {t.get("reason") for t in result["restoration"]["forward"]["trials"]} == {None, "grant_withdrawn"}
    expired = _proof(db, dict(case, as_of="2026-02-02T00:00:00Z"))
    assert expired["approval"]["status"] == "expired" and expired["restoration"]["historical"]["plans"] == []


def test_no_grant_selection_by_model_or_unrelated_append(book):
    db, spec = book
    case = _scenario(db, spec, [])
    good = _event(spec, signer=OWNER, at=AT)
    for bad in [dict(good, at=START), dict(good, facts={"approved": True}), dict(good, signer=U),
                dict(good, scope=RISK), dict(good, edge_id="unbound"),
                _event(spec, dict(LOAN, object_id="Y"), {"actor_id": "A", "grant_id": "ay"}, AT),
                _event(spec, RISK, {"actor_id": "R", "grant_id": "rx"}, AT),
                _event(spec, signer=OWNER, at=AT, index=2), _event(spec, signer=OWNER, at=AT, index=5)]:
        with pytest.raises(ValueError):
            _proof(db, case, forward=_next([bad]))
    with pytest.raises(ValueError, match="Duplicate"):
        _proof(db, case, forward=_next([good, dict(good, at="2026-01-10T09:00:00+09:00")]))
    unavailable = _proof(db, case, forward=_next([dict(good, facts={})]))
    assert unavailable["restoration"]["forward"]["status"] == "undetermined"
    invalid = dict(good, facts={"verified": False})
    assert _proof(db, case, forward=_next([invalid]))["restoration"]["forward"]["status"] == "no_solution"
    scenario = dict(case, proof={"restoration": {"forward": _next([good])}})
    tool = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"loan": scenario})
    good["facts"].clear()
    args = {"collection": "default", "scenario": "loan"}
    assert tool.call("evaluate_ontology_route", args)["restoration"]["forward"]["minimum_changes"] == 1
    for key in ("proof", "restoration", "events", "max_checks", "signer"):
        assert tool.call("evaluate_ontology_route", dict(args, **{key: {}}))["status"] == "failed"


@pytest.mark.parametrize("options", [
    None, True, {"events": []}, {"max_checks": False}, {"max_checks": 0}, {"max_checks": 1025},
    {"forward": {}}, {"forward": _next([])}, {"forward": _next([{}])},
])
def test_reject_noncanonical_options(options):
    with pytest.raises(ValueError):
        validate_proof({"restoration": options})


def test_forward_does_not_discard_unrelated_history_at_the_event_limit(book):
    db, spec = book
    y = _event(spec, dict(LOAN, object_id="Y"), {"actor_id": "A", "grant_id": "ay"})
    history = [dict(y, at=f"2026-01-02T00:00:00.{i:06d}Z") for i in range(256)]
    full = _scenario(db, spec, history)
    almost = _scenario(db, spec, history[:-1])
    proposal = _next([_event(spec, signer=OWNER, at=AT)])
    original = sha256(db.read_bytes())
    result = _proof(db, full, forward=proposal)
    assert "ay" not in result["grants"]
    forward = result["restoration"]["forward"]
    assert forward["trials"][-1]["reason"] == "history_limit"
    assert forward["status"] == "undetermined" and forward["minimum_changes"] is None
    assert _proof(db, almost, forward=proposal)["restoration"]["forward"]["minimum_changes"] == 1
    assert sha256(db.read_bytes()) == original


def test_search_does_not_depend_on_monotonicity_or_guess_at_limits():
    groups = [["a", "A"], ["b"], ["c"]]
    def checked(names):
        return {"outcome": "reachable" if names in {("a", "b"), ("A", "b"), ("b", "c")} else "blocked"}

    result = minimum_changes(groups, checked, 10)
    assert result["minimum_changes"] == 2 and result["plans"] == [["a", "b"], ["A", "b"], ["b", "c"]]
    assert len(result["trials"]) == 10 and result["compatible_sets"] == 12
    assert minimum_changes(groups, checked, 9)["status"] == "limited"
    assert minimum_changes(groups, lambda _: dict(outcome="undetermined"), 12)["status"] == "undetermined"
    assert minimum_changes(groups, lambda _: dict(outcome="blocked"), 12)["status"] == "no_solution"
    assert minimum_changes([], lambda _: dict(outcome="reachable"), 1)["plans"] == [[]]
    states = iter(["blocked", "reachable", "undetermined"])
    tied = minimum_changes([["a", "b"]], lambda _: dict(outcome=next(states)), 3)
    assert tied["status"] == "undetermined" and tied["minimum_changes"] is None and not tied["plans"]


def test_restore_in_question_loop_never_issues_uninspected_evidence(workflow, tmp_path):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events[:6], proof={"restoration": {"forward": _next([events[-1]])}})
    destination = tmp_path / "answer"

    def respond(request):
        assert "restoration.historical" in request["guidance"]
        history = request["history"]
        if not history:
            return _turn(_route())
        if len(history) == 1:
            assert not request["response_contract"]["citation_catalog"]
            result = history[0]["result"]
            assert not result["traversable"] and "sources" not in result
            assert result["restoration"]["historical"]["minimum_changes"] == 1
            assert result["restoration"]["forward"]["status"] == "no_solution"
            assert "委任 rd" not in json.dumps(result, ensure_ascii=False)
            return _turn(_open("grant:rd"))
        handles = list(request["response_contract"]["citation_catalog"])
        assert len(handles) == 1
        return {"actions": [], "answer": {"text": "fixture", "citations": handles}}

    receipt = _run(db, destination, {"cancel": case}, respond, max_inspections=1, max_tool_calls=2)
    assert receipt["status"] == "complete" and receipt["tool_calls"] == 2
    assert "委任 rd" in read_ontology_answer(destination)["citations"][0]["passages"][0]["text"]
    path = destination / "route-proofs.json"
    original = json.loads(path.read_bytes())
    changed = deepcopy(original)
    changed["cancel"]["restoration"]["forward"]["minimum_changes"] = 1
    path.write_bytes(canonical_json(changed))
    with pytest.raises(ValueError, match="proofs have changed"):
        read_ontology_answer(destination)


def test_forward_horizon_can_cross_a_future_ledger_withdrawal(book):
    db, spec = book
    case = _scenario(db, spec, [_event(spec)])
    early = _proof(db, case, forward=_next([_event(spec, signer=OWNER, at=AT)]))
    assert "withdrawal:bx" not in early["sources"]
    promoted = _proof(db, case, forward=_next([_event(spec, signer=OWNER, at=AT)], WITHDRAWN))
    assert "withdrawn_at" not in promoted["grants"]["bx"] and promoted["traversable"]
    forward = promoted["restoration"]["forward"]
    assert forward["withdrawals"] == {"withdrawal:bx": WITHDRAWN}
    assert "withdrawal:bx" in promoted["sources"] and forward["minimum_changes"] == 1
    assert forward["trials"][0]["approval_status"] == "authority_lapsed"
    assert forward["trials"][1]["approval_decision"] == "proposal:0"


def test_reissued_authority_needs_the_entire_new_chain_and_prior_approvals(workflow):
    db, policy, event, scenario, events = workflow
    extra = (
        "Board -->|付与 seal2 grant-go2 review 承認 2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| H\n"
        "Board -->|付与 go2 grant-rd2 review 承認 2026-01-12T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て H:review:明示| G\n"
        "Board -->|付与 rr2 grant-bx2 review 承認,委任 2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| R\n"
        "R -->|委任 rd2 rr2 grant-bx2 review 承認 2026-01-14T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て G:review:明示| D\n"
        "A -->|委任 bx2 ax X loan 承認 2026-01-16T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て R:review:明示| B\n")
    case = scenario(policy(LEDGER.rstrip()[:-3] + extra + "```\n"), events[:6])
    proposals = [event(11, "H", "grant-go2", "H", "seal2"), event(13, "G", "grant-rd2", "G", "go2"),
                 event(15, "R", "grant-bx2", "D", "rd2"), event(18, "A", "X", "B", "bx2")]
    result = _proof(db, case, forward=_next(proposals, REISSUED))
    forward = result["restoration"]["forward"]
    assert forward["minimum_changes"] == 4 and forward["compatible_sets"] == len(forward["trials"]) == 16
    assert forward["plans"] == [[f"proposal:{i}" for i in range(4)]]
    assert [step["conditional_grant"] for step in forward["candidates"]["proposal:0"]["via"]] == ["bx2", "rd2", "go2"]
    assert not any("2" in e["signer"]["grant_id"] for e in result["events"].values())
    assert all("grant:" + key in result["sources"] for key in ["seal2", "go2", "rd2", "bx2"])
    _compare(db, dict(case, as_of=REISSUED), events[:6] + proposals, forward["trials"][-1])
    simultaneous = [dict(proposals[0], at="2026-01-12T00:00:00Z"), *proposals[1:]]
    late = _proof(db, case, forward=_next(simultaneous, REISSUED))["restoration"]["forward"]
    assert late["status"] == "no_solution" and late["trials"][-1]["failed_proposal"] == "proposal:1"
    # A late *intermediate* signature still connects its upstream proposals
    # to X. Replay must reject the unsatisfied grant, not the whole request.
    for at in ("2026-01-14T00:00:00Z", "2026-01-14T00:00:01Z"):
        middle = [proposals[0], dict(proposals[1], at=at), *proposals[2:]]
        result = _proof(db, case, forward=_next(middle, REISSUED))["restoration"]["forward"]
        assert result["status"] == "no_solution" and len(result["trials"]) == 16
        failed = result["trials"][-1]
        assert failed["reason"] == "grant_not_approved" and failed["failed_proposal"] == "proposal:2"
    independent = event(18, "A", "X", "U", "ux")
    mixed = _proof(db, case, forward=_next([*middle, independent], REISSUED))["restoration"]["forward"]
    ((choice,),) = mixed["plans"]
    assert mixed["minimum_changes"] == 1 and mixed["candidates"][choice]["signer"] == U


def test_restoration_turn_rejects_empty_final_and_never_executes_commentary(workflow, tmp_path):
    from sr_adapter.ontology_question import question_response
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events, proof={"restoration": {}})
    run = tmp_path / "bad-turn"

    def reply(request):
        choices = request["response_contract"]["response_schema"]["oneOf"]
        if not request["history"]:
            assert len(choices) == 2 and "No preliminary document search" in request["guidance"]
            return _turn(_route())
        if len(request["history"]) == 1:
            assert request["next_inspections"] and len(choices) == 2
            return _turn(_open("grant:rd"), _open("grant:rd"))
        assert request["tool_usage"] == {"calls": 3, "distinct_inspections": 1}
        assert not request["next_inspections"] and "No suggested inspections remain" in request["guidance"]

        def message(phase, payload):
            return {"type": "message", "role": "assistant", "phase": phase,
                    "content": [{"type": "output_text", "text": json.dumps(payload)}]}

        return question_response({"status": "completed", "output": [
            message("commentary", _turn(_open("grant:bx"))), message("final_answer", _turn())]})

    receipt = _run(db, run, {"cancel": case}, reply, max_inspections=1, max_tool_calls=4, max_rounds=5)
    assert receipt["status"] == "failed" and receipt["reason"] == "empty_turn"
    assert receipt["model_calls"] == 3 and receipt["tool_calls"] == 3 and receipt["inspection_count"] == 1
    assert "answer" not in receipt
    assert len(json.loads((run / "history.json").read_bytes())) == 3


def test_effective_approval_is_enough_for_the_normal_route_only(book):
    db, spec = book
    events = [_event(spec, RISK, {"actor_id": "R", "grant_id": "rx"}),
              _event(spec, LEGAL, {"actor_id": "L", "grant_id": "lx"})]
    case = _scenario(db, spec, events)
    deemed = _event(spec, signer=OWNER, at=AT, index=1)
    normal = _proof(db, case, forward=_next([deemed]))["restoration"]["forward"]
    contract = _proof(db, dict(case, target_id="K"), forward=_next([deemed]))["restoration"]["forward"]
    assert normal["minimum_changes"] == 1 and contract["status"] == "no_solution"
    explicit = dict(deemed, edge_id=spec["bindings"][0]["edge_id"])
    alternatives = _proof(db, dict(case, target_id="K"), forward=_next([deemed, explicit]))["restoration"]["forward"]
    ((choice,),) = alternatives["plans"]
    assert alternatives["candidates"][choice]["action_kind"] == "execution"


def test_eight_level_demo_verifies_omissions_and_preserves_the_original_db(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demo_route_restoration import evaluate_cases, make_fixture

    directory = tmp_path / "search"
    assert make_fixture(directory)["provider_calls"] == 0
    database = directory / "routes.sqlite"
    original = sha256(database.read_bytes())
    report = evaluate_cases(directory, with_reissue=True)
    assert sha256(database.read_bytes()) == original
    names = ("eight", "alpha", "beta", "gamma")
    assert [report[name]["minimum_omissions"] for name in names] == [1, 1, 0, 2]
    assert [report[name]["minimum_approvals"] for name in names] == [None, None, 0, None]
    assert [report[name]["forward_checks"] for name in names] == [18, 18, 1, 36]
    assert [report[name]["separate_ledger"]["minimum_approvals"] for name in names] == [9, 9, 0, 10]
    assert all(report[name]["separate_ledger"]["confirmed"] == "reachable" for name in names)
    gamma = json.loads((directory / "restoration/gamma-proof.json").read_bytes())
    past = gamma["restoration"]["historical"]
    ((left, right),) = past["plans"]
    assert {gamma["events"][i]["signer"]["actor_id"] for i in (left, right)} == {"J", "P8D7"}
    assert {len(past["candidates"][i]["via"]) for i in (left, right)} == {4, 8}
    assert all(trial["outcome"] == "blocked" for trial in past["trials"][:-1])
    assert report["gamma"]["separate_ledger"]["trials"] == 1024


def test_future_grant_recovers_prefix_dependencies_but_not_future_history(workflow):
    db, policy, _, scenario, events = workflow
    earlier = "2026-01-06T12:00:00Z"
    extra = "Board -->|撤回 seal 2026-01-08T00:00:00Z| H\n"
    proposed = _next([events[3]], BEFORE)
    control = _proof(db, scenario(policy(), events[:3], as_of=earlier), forward=proposed)
    assert control["restoration"]["forward"]["status"] == "minimum"
    key = policy(LEDGER.rstrip()[:-3] + extra + "```\n")
    result = _proof(db, scenario(key, events[:3], as_of=earlier), forward=proposed)
    forward = result["restoration"]["forward"]
    assert forward["status"] == "no_solution"
    assert forward["withdrawals"] == {"withdrawal:seal": "2026-01-08T00:00:00Z"}
    assert {"withdrawal:seal", "grant:seal", "grant:go", "grant:rd"} <= result["sources"].keys()
    assert "withdrawn_at" not in result["grants"]["seal"]
    assert result["gates"]["bx"]["reason"] == "not_started"
    assert forward["prefix_gates"]["bx"]["reason"] == "approval_lapsed"
    # The same supporting event recorded only after the observed cutoff
    # must never leak into the proposal or into its supporting sources.
    cutoff = "2026-01-05T12:00:00Z"
    short = _proof(db, scenario(key, events[:2], as_of=cutoff), forward=proposed)
    assert "withdrawal:seal" not in short["sources"]
    with pytest.raises(ValueError, match="entire recorded history"):
        _proof(db, scenario(key, events[:3], as_of=cutoff), forward=proposed)


def test_dependency_candidates_stop_at_first_arrival():
    from types import SimpleNamespace
    from sr_adapter.ontology_restoration import _roots

    edges = [dict(id=a+b, source_id=a, target_id=b) for a, b in (("B", "N"), ("N", "K"), ("K", "N"))]
    proof = SimpleNamespace(
        result=dict(edges=edges, source_id="B", target_id="N", max_hops=3),
        consumers={edge["id"]: dict(principal_id="A", operation_id="loan",
                                    requires={"all": [dict(principal_id=edge["id"], operation_id="review")]})
                   for edge in edges})
    assert _roots(proof, LOAN) == {("A", "X", "loan"): None, ("BN", "X", "review"): "BN"}
    proof.result.update(source_id="N", max_hops=2)
    assert set(_roots(proof, LOAN).values()) == {None, "NK", "KN"}
