"""SQLite approval proofs and question-local, inspect-before-cite addresses."""

from contextlib import closing
import json
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_proof import _Proof, _support
from sr_adapter.ontology_question import answer_ontology_question
from sr_adapter.ontology_routes import evaluate_ontology_route
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_ontology_approval_authority import WITHDRAWN, _event, _scenario, book as book_fixture
from test_ontology_grant_approvals import AT, BEFORE, LATER, LEDGER, LOAN, workflow as grant_fixture

workflow = grant_fixture
book = book_fixture
COMPARE = {"compare_revocation_of": "rd"}


def _route(name="cancel"):
    return {"name": "evaluate_ontology_route", "arguments": {"scenario": name, "collection": "default"}}


def _open(code, name="cancel", **changes):
    return {"name": "inspect_route_evidence", "arguments": {"scenario": name, "source": code, **changes}}


def _turn(*actions):
    return {"actions": list(actions), "answer": None}


def _run(db, destination, scenarios, callback, **opts):
    return answer_ontology_question(db, collections=["default"], destination=destination,
                                    complete=callback, question="Why did X stop?", include_graphs=True,
                                    route_scenarios=scenarios, **opts)


def _read(path):
    return json.loads(path.read_bytes())


def test_proof_keeps_condition_and_exception_inputs_apart_on_parallel_arrows():
    bindings = [{"edge_id": "a", "facts": {"condition": "x", "exception": "y"}},
                {"edge_id": "b", "facts": {"condition": "y", "exception": "x"}}]
    proof = _Proof(dict(bindings=bindings, rules=[{"reference": {}, "warnings": []}], source_actions={},
                        edges=[dict(id=i, source_id="B", target_id="C", rule_index=0) for i in "ab"]), [])
    for binding in bindings:
        assert proof.arrows[proof.arrow(binding["edge_id"])]["fact_aliases"] == binding["facts"]


def test_recurrence_handles_shared_inputs_and_independent_grants():
    with closing(sqlite3.connect(":memory:")) as con:
        entries = {str(i): {"parent_id": str(i-1) if i % 8 else None} for i in range(128)}
        for i in range(0, 128, 8):
            entries[str(i)]["approval_check"] = {"terms": [
                {"decision": {"signer": {"grant_id": str(j)}}} for j in range(max(0, i-8), i)
            ]}
        assert _support(con, entries, set()) == []
        assert set(_support(con, entries, {"127"})) == entries.keys()
        assert set(_support(con, entries, {"15", "7"})) == {str(i) for i in range(16)}
        assert _support(con, {"solo": {"parent_id": None}}, {"solo"}) == ["solo"]
        with pytest.raises(ValueError, match="Incomplete"):
            _support(con, entries, {"missing"})


def test_cancellation_proof_follows_the_exact_prefix_and_replays_the_route(workflow, tmp_path, capsys):
    db, policy, _, scenario, events = workflow
    key = policy()
    case = scenario(key, events)
    control = scenario(key, events[:5])
    original = sha256(db.read_bytes())
    observed = evaluate_ontology_route(db, **case, proof=COMPARE)
    identity = observed["proof_id"]
    assert sha256(canonical_json({k: v for k, v in observed.items() if k != "proof_id"})) == identity
    assert evaluate_ontology_route(db, **dict(case, as_of="2026-01-10T09:00:00+09:00"), proof=COMPARE) == observed
    assert observed["profile"] == "ontology_route_proof/1"
    assert not observed["historical"] and not observed["traversable"] and observed["trace"][0]["hypothetical"]
    assert observed["approval"]["scope"] == LOAN and observed["approval"]["status"] == "authority_lapsed"
    assert observed["events"][observed["approval"]["decision"]]["signer"] == {"actor_id": "C", "grant_id": "cx"}
    assert observed["grants"]["cx"]["failed_grant_id"] == "bx"
    assert observed["grants"]["cx"]["local_status"] == "active"
    assert "ex" in observed["grants"] and "ux" not in observed["grants"] and "ay" not in observed["grants"]
    assert LATER not in json.dumps(observed)
    impact = observed["impact"]
    assert impact["predecessors"] == {"bx": "rd", "cx": "bx", "ex": "bx"}
    assert (impact["lost_grants"], impact["lost_decisions"]) == (4, 2)
    assert impact["cancellation"] == {
        "kind": "approval_revocation", "origin": "simulated_history", "actor_id": "G", "acting_for": "G",
        "approval_object_id": "grant-rd", "operation_id": "review", "prerequisite_for_grant": "rd",
        "grant_holder": "D", "ledger_withdrawal": None,
    }
    reversal = impact["revocation"]
    assert observed["gates"]["rd"]["terms"][0]["changed_by"] == reversal
    assert observed["events"][reversal]["revokes"] == "approval"
    assert "withdrawal:rd" not in observed["sources"]
    assert impact["without_revocation"]["traversable"] and "history_id" not in impact["without_revocation"]
    independent = evaluate_ontology_route(db, **control, proof={})
    for field in ("trace", "facts", "approval", "route_state"):
        assert impact["without_revocation"][field] == independent[field]
    assert not observed["evidence_included"] and "委任 rd" not in json.dumps(observed, ensure_ascii=False)
    assert "impact" not in independent and "ex" not in independent["grants"]
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    argv = ["knowledge", "ontology", "guarded-route", "--database", str(db), "--policy-id", key, "--history-id",
            case["history_id"], "--as-of", AT, "--source-id", "B", "--target-id", "N", "--facts", str(facts),
            "--principal-id", "A", "--object-id", "X", "--operation-id", "loan"]
    assert main(argv + ["--compare-revocation-of", "rd"]) == 0
    assert json.loads(capsys.readouterr().out) == observed
    assert main(argv + ["--proof"]) == 0
    assert json.loads(capsys.readouterr().out) == evaluate_ontology_route(db, **case, proof={})
    assert sha256(db.read_bytes()) == original


def test_withdrawal_is_an_independent_source_and_does_not_leak_before_its_time(book):
    db, spec = book
    case = _scenario(db, spec, [_event(spec)])
    before = evaluate_ontology_route(db, **case, proof={})
    assert "withdrawal:bx" not in before["sources"]
    after = evaluate_ontology_route(db, **dict(case, as_of=WITHDRAWN), proof={})
    assert before["traversable"] and not after["traversable"]
    assert after["sources"]["withdrawal:bx"] != after["sources"]["grant:bx"]
    assert after["grants"]["bx"]["withdrawn_at"] == WITHDRAWN
    assert after["proof_id"] != before["proof_id"]
    with pytest.raises(ValueError, match="grant approval policy"):
        evaluate_ontology_route(db, **case, proof=COMPARE)


@pytest.mark.parametrize("mode,dependency,lost,active", [
    ("継続", "continuous", (4, 2), False), ("成立時", "continuous", (1, 1), True),
    ("継続", "at_event", (1, 0), True),
])
def test_routes_and_counts_have_distinct_lifetime_boundaries(workflow, mode, dependency, lost, active):
    db, policy, _, scenario, events = workflow
    key = policy(LEDGER.replace("継続 全て R:", f"{mode} 全て R:"), dependency)
    case = scenario(key, events)
    proof = evaluate_ontology_route(db, **case, proof=COMPARE)
    change = proof["impact"]
    assert (change["lost_grants"], change["lost_decisions"]) == lost
    assert proof["traversable"] is active and change["without_revocation"]["traversable"]
    y = evaluate_ontology_route(db, **dict(case, approval_scope={**LOAN, "object_id": "Y"}), proof={})
    assert y["traversable"] and set(y["grants"]) == {"ay"}
    assert not y["gates"] and len(y["events"]) == 1
    signer = {"grant_id": "rd", "actor_id": "D"}
    requirement = {"principal_id": "R", "object_id": "grant-bx", "operation_id": "review"}
    new = evaluate_ontology_route(db, **dict(case, source_id="E", target_id="B", facts={"verified": True},
                                              signer=signer, approval_scope=requirement), proof=COMPARE)
    assert not new["traversable"] and new["impact"]["without_revocation"]["traversable"]
    assert new["trace"][0]["authority_check"]["failed_grant_id"] == "rd"


def test_empty_approval_and_prior_approval_in_the_selected_scope(workflow):
    db, policy, _, scenario, events = workflow
    key = policy()
    empty = evaluate_ontology_route(db, **scenario(key, []), proof={})
    assert empty["grants"] == empty["gates"] == empty["events"] == {}
    assert not empty["traversable"]
    case = scenario(key, events, approval_scope=events[5]["scope"])
    proof = evaluate_ontology_route(db, **case, proof=COMPARE)
    assert proof["approval"]["status"] == "revoked"
    control = proof["impact"]["without_revocation"]
    assert control["approval"]["status"] == "active"
    assert control["facts"]["approved"] and not control["traversable"]  # wrong principal for issuance
    assert proof["events"][control["approval"]["decision"]]["at"] == events[1]["at"]


def test_only_the_host_can_ask_for_an_exact_cancellation(workflow):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events)
    for options in (True, None, "rd", ["rd"], {"compare_revocation_of": None},
                    {"compare_revocation_of": "bad id"}, {"compare_revocation_of": "rd", "facts": {}}):
        with pytest.raises(ValueError):
            OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"cancel": dict(case, proof=options)})
    for at in (BEFORE, LATER):
        with pytest.raises(ValueError, match="exact time"):
            evaluate_ontology_route(db, **dict(case, as_of=at), proof=COMPARE)
    with pytest.raises(ValueError, match="existing grant"):
        evaluate_ontology_route(db, **case, proof={"compare_revocation_of": "missing"})
    with pytest.raises(ValueError, match="exclusively"):
        evaluate_ontology_route(db, **dict(case, facts={"approved": True}), proof=COMPARE)
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"cancel": dict(case, proof={})})
    assert tools.call(_route()["name"], dict(_route()["arguments"], proof=COMPARE))["status"] == "failed"
    result = tools.call(_route()["name"], _route()["arguments"])
    assert result["status"] == "complete" and "impact" not in result
    assert tools.call("inspect_ontology", result["sources"]["grant:rd"])["status"] == "complete"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE sro_approval_histories SET declaration=x'00'")
    assert tools.call(_route()["name"], _route()["arguments"])["status"] == "failed"


def test_aliases_require_prior_delivery_and_exact_scope_and_consume_shared_budget(workflow, tmp_path):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events, proof=COMPARE)
    run = tmp_path / "run"

    def respond(request):
        history = request["history"]
        if not history:
            return _turn(_open("grant:rd"), _route(), _open("grant:rd"))
        catalog = request["response_contract"]["citation_catalog"]
        if len(history) == 3:
            assert not catalog and history[1]["result"]["proof_id"]
            assert all(history[i]["result"]["error"]["code"] == "route_source_not_discovered" for i in (0, 2))
            assert "委任 rd" not in json.dumps(request, ensure_ascii=False)
            return _turn(_open("grant:rd", "other"), _open("withdrawal:rd"), _open("grant:rd", id="other"),
                         _open("grant:rd"), _open("grant:rd"), _open("grant:bx"))
        assert len(catalog) == 1 and not request["next_inspections"]
        assert all(step["result"]["status"] == "failed" for step in history[3:6])
        assert history[-1]["result"]["error"]["code"] == "inspection_budget"
        assert history[-2]["result"]["handle"] == history[-3]["result"]["handle"] == next(iter(catalog))
        assert "委任 rd" in json.dumps(request, ensure_ascii=False) and "委任 bx" not in json.dumps(request, ensure_ascii=False)
        return {"actions": [], "answer": {"text": "fixture", "citations": list(catalog)}}

    receipt = _run(db, run, {"cancel": case, "other": case}, respond, max_inspections=1, max_tool_calls=9)
    assert (receipt["status"], receipt["tool_calls"], receipt["inspection_count"]) == ("complete", 9, 1)
    assert set(receipt["route_proofs"]) == {"cancel"}
    assert len(read_ontology_answer(run)["citations"][0]["passages"]) == 1
    second = _run(db, tmp_path / "budget", {"cancel": case, "other": case}, respond, max_inspections=1, max_tool_calls=8)
    assert (second["status"], second["reason"], second["tool_calls"]) == ("incomplete", "tool_budget", 3)


def test_reuse_shared_rules_keep_same_named_grants_separate_and_replay_citations(workflow, tmp_path):
    db, policy, _, scenario, events = workflow
    other = LEDGER.replace("継続 全て R:", "成立時 全て R:")
    cases = {"cancel": scenario(policy(), events, proof=COMPARE),
             "locked": scenario(policy(other), events, proof=COMPARE)}
    proof = evaluate_ontology_route(db, **cases["cancel"])
    rule = proof["arrows"][proof["trace"][0]["arrow"]]["rule"]
    run = tmp_path / "read"
    targets = [evaluate_ontology_route(db, **case)["sources"]["grant:bx"]["name"] for case in cases.values()]

    def respond(request):
        history = request["history"]
        if not history:
            return _turn(_route(), _route("locked"))
        if len(history) == 2:
            assert not request["response_contract"]["citation_catalog"]
            assert sum(q["source"] == "arrow:2" for q in request["next_inspections"]) == 1
            return _turn(_open("grant:bx"), _open("grant:bx", "locked"), _open(rule))
        assert all(q["source"] not in ("grant:bx", rule) for q in request["next_inspections"])
        assert history[2]["result"]["handle"] != history[3]["result"]["handle"]
        assert "成立時" in history[3]["result"]["passages"][0]["text"]
        assert history[-1]["result"]["passages"][0]["text"].strip() == "第4条 承認済みの場合に限り、通常発行を許可する。"
        contract = request["response_contract"]
        return {"actions": [], "answer": {"text": "fixture", "citations": list(contract["citation_catalog"]),
                                         "supplemental_citations": list(contract["supplemental_catalog"])}}

    receipt = _run(db, run, cases, respond, target_names=targets)
    assert receipt["status"] == "complete" and receipt["tool_calls"] == 5
    assert len(receipt["linked_citations"]) == 2 and len(receipt["supplemental_citations"]) == 1
    output = tmp_path / "archived.pdf"
    answer = read_ontology_answer(run, citation=3, database=db, source_out=output)
    assert output.read_bytes() == (tmp_path / "history.pdf").read_bytes()
    assert answer["citations"][0]["passages"][0]["location"]["markers"] == ["第4条"]
    path = run / "inspections.json"
    original = path.read_bytes()
    assert sha256(original) == receipt["inspections_sha256"]
    inspections = _read(path)
    inspections[-1].pop("route_focus")
    path.write_bytes(canonical_json(inspections))
    with pytest.raises(ValueError, match="inspections have changed"):
        read_ontology_answer(run, citation=3)
    path.write_bytes(original)
    saved = _read(run / "route-proofs.json")
    saved["cancel"]["route_state"] = "reachable"
    (run / "route-proofs.json").write_bytes(canonical_json(saved))
    with pytest.raises(ValueError, match="proofs have changed"):
        read_ontology_answer(run)


def test_proof_ids_and_unopened_source_codes_are_never_citations(workflow, tmp_path):
    db, policy, _, scenario, events = workflow
    case = scenario(policy(), events, proof={})

    def respond(request):
        if not request["history"]:
            return _turn(_route())
        return {"actions": [], "answer": {"text": "fixture", "citations": [
            request["history"][0]["result"]["proof_id"], "grant:rd",
        ]}}

    receipt = _run(db, tmp_path / "not-opened", {"cancel": case}, respond)
    assert receipt["status"] == "needs_review" and not receipt["linked_citations"]
    assert receipt["inspection_count"] == 0 and len(receipt["unlinked_citations"]) == 2



def test_eight_levels_fit_the_question_budget_without_opening_every_arrow(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demo_route_proofs import run

    out = tmp_path / "eight"
    assert run(out) == {"tool_calls": 18, "citations": 17, "provider_calls": 0}
    saved = _read(out / "offline/route-proofs.json")["eight"]
    assert len(saved["sources"]) == 79 and len(saved["grants"]) == 72
    assert saved["impact"]["lost_grants"] == 64 and saved["impact"]["lost_decisions"] == 8
    assert saved["impact"]["cancellation"]["acting_for"] == "P8"
    assert saved["impact"]["cancellation"]["approval_object_id"] == "grant-g7r0"
    assert saved["impact"]["cancellation"]["actor_id"] == "P8D7"
    citations = read_ontology_answer(out / "offline")["citations"]
    assert sum("要承認 継続" in c["passages"][0]["text"] for c in citations) == 8
    scenarios = _read(out / "scenarios.json")
    for name, without, observed in [("alpha", True, False), ("beta", True, True), ("gamma", False, False)]:
        proof = evaluate_ontology_route(out / "routes.sqlite", **scenarios[name])
        impact = proof["impact"]
        assert (impact["lost_grants"], impact["lost_decisions"]) == (32, 4)
        assert impact["without_revocation"]["traversable"] == without
        assert proof["traversable"] == observed


def test_provider_proof_labels_bind_in_first_open_order_and_preserve_failed_references(tmp_path, monkeypatch):
    import httpx
    from pathlib import Path

    from sr_adapter.ontology_ask import ask_ontology

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demo_grant_approvals import LEDGER as filename, run

    out = tmp_path / "demo"
    run(out)
    case = dict(_read(out / "scenarios.json")["cancel"], proof=COMPARE)
    raw = []

    def respond(request):
        envelope = json.loads(request.content)
        assert envelope["model"] == "gpt-6-luna"
        prompt = json.loads(envelope["input"][1]["content"])
        history = prompt["history"]
        if not history:
            reply = _turn(_route())
        elif len(history) == 1:
            reply = _turn(_open("grant:rd"))
        else:
            contract = prompt["response_contract"]
            assert contract["citation_catalog"]["cite_001"]["name"] == filename
            assert history[1]["result"]["handle"] == "cite_001"
            if len(history) == 2:
                reply = _turn(_open("arrow:2"), _open("grant:rd"))
            else:
                assert list(contract["supplemental_catalog"]) == ["cite_002"]
                assert history[-1]["result"]["handle"] == "cite_001"
                reply = {"actions": [], "answer": {"text": "Source [cite_001] [cite_002]"},
                         "citations": ["cite_001"], "supplemental_citations": ["cite_002"]}
                if mode == "typo":
                    reply["citations"].append("cite_001b")
                elif mode == "inline":
                    reply["answer"]["text"] += " [cite_999]"
                elif mode == "suffix":
                    reply["answer"]["text"] += " [cite_001-extra]"
                elif mode == "identifier":
                    reply["answer"]["text"] += " grant:cite_001 の承認"
                elif mode == "conflict":
                    reply["answer"]["citations"] = ["cite_002"]
        raw.append(reply)
        return httpx.Response(200, json={"model": envelope["model"], "status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(reply)}]}
        ]})

    for mode in ("clean", "typo", "inline", "suffix", "identifier", "conflict"):
        dest = tmp_path / mode
        result = ask_ontology(out / "routes.sqlite", collection="default", targets=[filename], question="Approval?",
                              destination=dest, route_scenarios={"cancel": case}, include_graphs=True,
                              execute=True, api_key="unused", transport=httpx.MockTransport(respond))
        assert result["tool_calls"] == 4 and result["inspection_count"] == 2
        if mode == "conflict":
            assert result["status"] == "failed"
            continue
        assert _read(dest / "provider-calls.json")[-1]["citation_arrays_moved_into_answer"]
        assert len(result["linked_citations"]) == len(result["supplemental_citations"]) == 1
        assert len(read_ontology_answer(dest)["citations"]) == 2
        assert result["answer"]["text"].startswith("Source [ref_")
        if mode == "identifier":
            assert result["status"] == "complete" and result["answer"]["text"].endswith("grant:cite_001 の承認")
        elif mode == "suffix":
            assert result["status"] == "needs_review" and result["answer"]["text"].endswith("[cite_001-extra]")
            assert result["citation_issues"][0] == {"code": "unlinked_inline_label", "citation": "cite_001-extra"}
        elif mode == "clean":
            assert result["status"] == "complete"
        elif mode == "typo":
            assert result["status"] == "needs_review" and result["unlinked_citations"] == ["cite_001b"]
        else:
            assert result["status"] == "needs_review" and result["citation_issues"][0]["code"] == "unlinked_inline_label"



@pytest.mark.parametrize("workflow", ["取消指示済み", "明示承認済み"], indirect=True)
def test_control_signer_at_issue_has_a_complete_chain_and_inspectable_sources(workflow, tmp_path):
    db, policy, event, scenario, events = workflow
    cancel = event(7, "R", "grant-bx", "R", "rr", 2)
    derived = "explicit" in cancel["facts"]
    if derived:
        cancel["facts"] = {}
    case = scenario(policy(), [*events[:3], cancel], as_of=cancel["at"], proof={"compare_revocation_of": "bx"})
    before = sha256(db.read_bytes())
    proof = evaluate_ontology_route(db, **case)
    change = proof["impact"]
    revoked = proof["events"][change["revocation"]]
    original = change["gate_without_revocation"]["terms"][0]["decision"]
    assert revoked["signer"]["grant_id"] == "rr" and proof["events"][original]["signer"]["grant_id"] == "rd"
    assert revoked.get("guard_decision") == (original if derived else None)
    assert set(proof["grants"]) == {"ax", "bx", "rr", "rd", "go", "seal"}
    assert set(proof["gates"]) == {"bx", "rd", "go"}
    assert {"grant:" + e["signer"]["grant_id"] for e in proof["events"].values()} <= proof["sources"].keys()
    for row in proof["events"].values():
        assert row["arrow"] in proof["sources"]
        assert proof["arrows"][row["arrow"]]["rule"] in proof["sources"]
    assert "grant:ay" not in proof["sources"]

    def respond(request):
        if not request["history"]:
            return _turn(_route())
        if len(request["history"]) == 1:
            return _turn(*(_open("grant:" + key) for key in ("rd", "go", "seal")))
        for step, key in zip(request["history"][1:], ("rd", "go", "seal"), strict=True):
            assert f" {key} " in step["result"]["passages"][0]["text"]
        return {"actions": [], "answer": {"text": "D → G → H", "citations": list(request["response_contract"]["citation_catalog"])}}

    run = tmp_path / "control"
    receipt = _run(db, run, {"cancel": case}, respond)
    assert receipt["status"] == "complete" and receipt["tool_calls"] == 4
    assert len(read_ontology_answer(run)["citations"]) == 3
    assert sha256(db.read_bytes()) == before
