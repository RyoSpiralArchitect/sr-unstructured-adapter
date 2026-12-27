"""A Pareto frontier must survive SQLite readback, scoped authority and clock boundaries."""
from copy import deepcopy
import json

import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_proof import validate_proof
from sr_adapter.ontology_routes import evaluate_ontology_route, record_ontology_history
from sr_adapter.recovery_analysis import explain_recovery
from sr_adapter.recovery_archive import read_recovery_archive, write_recovery_archive
from sr_adapter.recovery_plans import verify_recovery
from sr_adapter.tables import canonical_json
from test_ontology_approval_authority import (
    OWNER, PROXY, REISSUED, WITHDRAWN, _event, _scenario, book as book_fixture,
)
from test_ontology_grant_approvals import AT, LEDGER, workflow as grant_fixture
from test_ontology_proof import _open, _route, _run, _turn

book = book_fixture
workflow = grant_fixture


def _work(event, minutes, *tags):
    return {**event, "work": {"minutes": minutes, "affects": list(tags)}}


def _options(events, **limits):
    return {"restoration": {"forward": {"as_of": REISSUED, "events": events, "planning": limits}}}


def _plans(db, case, offers, **limits):
    return evaluate_ontology_route(db, **case, proof=_options(offers, **limits))


def test_route_pareto_keeps_a_useful_longer_chain_and_replays_each_plan(workflow, tmp_path, capsys):
    db, policy, event, scenario, events = workflow
    extra = (
        "Board -->|付与 rr2 grant-bx2 review 承認 2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| R\n"
        "A -->|委任 bx2 ax X loan 承認 2026-01-12T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て R:review:明示| B\n")
    case = scenario(policy(LEDGER.rstrip()[:-3] + extra + "```\n"), events[:6])
    offers = [
        _work(event(14, "A", "X", "A", "ax"), 60, "desk"),
        _work(event(11, "A", "X", "U", "ux"), 75, "shared"),
        _work(event(11, "R", "grant-bx2", "R", "rr2"), 15, "desk"),
        _work(event(13, "A", "X", "B", "bx2"), 20, "desk"),
        _work(event(11, "A", "X", "C", "cx"), 1),
    ]
    limits = {"impact_edges": [["shared", "ops"], ["ops", "audit"]]}
    before = sha256(db.read_bytes())
    proof = _plans(db, case, offers, **limits)
    forward = proof["restoration"]["forward"]
    assert verify_recovery(forward)["search_id"] == forward["search_id"]
    assert proof == _plans(db, case, offers[::-1], **limits)
    assert proof["restoration"]["historical"]["minimum_changes"] == 1
    assert forward["minimum_changes"] == 1 and len(forward["plans"]) == 2
    assert forward["status"] == "minimum" and len(forward["frontier"]) == 3
    assert forward["pruned"] and forward["unchecked"] == 0
    assert any(t.get("reason") == "grant_approval_lapsed" for t in forward["trials"])
    assert {"grant:rr2", "grant:bx2", "grant:ux", "grant:ax"} <= set(proof["suggested_sources"])
    assert all("work" not in event for event in proof["events"].values())
    alternatives = {tuple(p["load_minutes"]): p for p in forward["frontier"]}
    assert alternatives["U",]["affected"] == ["audit", "ops", "shared"]
    assert alternatives["R", "B"]["cost"] == dict(changes=2, elapsed_us=259200000000,
                                                  peak_minutes=20, impact_count=1)
    reduced = _plans(db, case, offers, max_actor_minutes=30, protected=["audit"])["restoration"]["forward"]
    assert reduced["minimum_changes"] == 2 and len(reduced["frontier"]) == 1
    different = deepcopy(offers)
    different[0]["work"]["minutes"] += 1
    assert _plans(db, case, different, **limits)["proof_id"] != proof["proof_id"]

    options = tmp_path / "plan.json"
    options.write_bytes(canonical_json(_options(offers, **limits)["restoration"]))
    facts = tmp_path / "empty.json"
    facts.write_text("{}")
    assert main(["knowledge", "ontology", "guarded-route", "--database", str(db), "--policy-id", case["policy_id"],
                 "--history-id", case["history_id"], "--as-of", AT, "--source-id", "B", "--target-id", "N",
                 "--facts", str(facts), "--principal-id", "A", "--object-id", "X", "--operation-id", "loan",
                 "--restoration", str(options)]) == 0
    assert json.loads(capsys.readouterr().out) == proof
    assert sha256(db.read_bytes()) == before

    for plan in forward["frontier"]:
        chosen = [forward["candidates"][k]["signer"] for k in plan["changes"]]
        additions = [{k: v for k, v in e.items() if k != "work"} for e in offers if e["signer"] in chosen]
        key = record_ontology_history(db, policy_id=case["policy_id"], events=events[:6]+additions)["history_id"]
        trial, = [t for t in forward["trials"] if t["changes"] == plan["changes"]]
        assert key == trial["declaration_sha256"] == trial["ready_result"]["declaration_sha256"]
        for at in (plan["ready_at"], REISSUED):
            direct = evaluate_ontology_route(db, **dict(case, as_of=at, history_id=key))
            assert direct["route_state"] == "reachable"


def test_earlier_recovery_can_lapse_and_offers_must_keep_exact_actor(book, tmp_path):
    db, spec = book
    case = _scenario(db, spec, [])
    offers = [_work(_event(spec, signer=PROXY, at=AT), 10, "counter"),
              _work(_event(spec, signer=OWNER, at=WITHDRAWN), 60, "hq")]
    proof = _plans(db, case, offers)
    search = proof["restoration"]["forward"]
    assert "withdrawal:bx" in search["withdrawals"]
    standalone = verify_recovery(search)
    assert "withdrawals" not in standalone and "withdrawal:bx" in search["withdrawals"]
    (winner,) = search["frontier"]
    assert explain_recovery(search, winner["changes"])["search_id"] == standalone["search_id"]
    path = tmp_path / "recovery.sqlite"
    cases = {"future": {"search": search, "inputs": {}, "evidence": ["proof"]}}
    identifier = write_recovery_archive(path, cases=cases, evidence={"proof": proof})
    saved = read_recovery_archive(path, expected_id=identifier)
    assert saved["cases"]["future"]["search"] == standalone
    assert saved["evidence"]["proof"] == proof
    with pytest.raises(ValueError):
        verify_recovery(dict(standalone, withdrawals={}))
    assert winner["load_minutes"] == {"A": 60}
    proxy, = [t for t in search["trials"] if t["load_minutes"] == {"C": 10}]
    assert proxy["ready_result"]["outcome"] == "reachable"
    assert proxy["outcome"] == "blocked" and proxy["approval_status"] == "authority_lapsed"
    assert proxy["checked_at"] == REISSUED
    conflict = _plans(db, case, offers, deadline=AT)["restoration"]["forward"]
    assert conflict["status"] == "no_solution" and conflict["frontier"] == []
    for bad in [dict(offers[0], work={"minutes": 2, "affects": [], "actor_id": "A"}),
                _event(spec, signer=OWNER, at=AT)]:
        with pytest.raises(ValueError):
            validate_proof(_options([bad]))
    with pytest.raises(ValueError, match="Duplicate proposed"):
        _plans(db, case, [offers[0], _work(offers[0], 22, "other")])
    with pytest.raises(ValueError):
        _plans(db, case, offers, capacity_minutes={"Z": 15})


def test_required_approval_uses_pinned_proposal_ids_and_still_checks_authority(book):
    db, spec = book
    case = _scenario(db, spec, [])
    offers = [_work(_event(spec, signer=OWNER, at=WITHDRAWN), 12, "office"),
              _work(_event(spec, signer=PROXY, at=AT), 10, "counter")]
    selected = _plans(db, case, offers, requires_any=[["proposal:1"]])["restoration"]["forward"]
    assert "withdrawal:bx" in selected["withdrawals"]
    assert verify_recovery(selected)["plans"] == [["proposal:1"]]
    assert selected["candidates"]["proposal:1"]["signer"] == OWNER
    # Mandating the lapsed signer cannot renew that authority.
    stale = _plans(db, case, offers[::-1], requires_any=[["proposal:0"]],
                   max_changes=1)["restoration"]["forward"]
    assert stale["status"] == "no_solution"
    assert any(t.get("approval_status") == "authority_lapsed" for t in stale["trials"])


def test_frontier_in_named_question_is_auditable_and_truncated_only_in_projection(book, tmp_path):
    db, spec = book
    case = _scenario(db, spec, [])
    # Equal costs but distinct opportunities. not_before gives all of them the same readiness.
    offers = [_work(_event(spec, signer=OWNER, at=f"2026-01-10T{i:02d}:00:00Z"), 10, "desk") for i in range(18)]
    question = dict(case, proof=_options(offers, not_before=WITHDRAWN))
    destination = tmp_path / "answer"

    def reply(request):
        if not request["history"]:
            assert "peak_minutes" in request["guidance"]
            return _turn(_route())
        if len(request["history"]) == 1:
            search = request["history"][0]["result"]["restoration"]["forward"]
            assert search["frontier_count"] == 18 and len(search["frontier"]) == 16
            return _turn(_open("grant:ax"))
        handles = list(request["response_contract"]["citation_catalog"])
        return {"actions": [], "answer": {"text": "Synthetic", "citations": handles}}

    result = _run(db, destination, {"cancel": question}, reply, max_inspections=1, max_tool_calls=2)
    assert result["status"] == "complete"
    proof = json.loads((destination / "route-proofs.json").read_bytes())["cancel"]
    assert len(proof["restoration"]["forward"]["frontier"]) == 18
    assert read_ontology_answer(destination)["citations"]
