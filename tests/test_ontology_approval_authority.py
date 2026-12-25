"""End-to-end checks for scoped authority in a copied, offline SQLite ontology."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from sr_adapter.cli import main
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import read_ontology_source
from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_routes import (
    bind_ontology_graph, evaluate_ontology_route, inspect_ontology_policy, record_ontology_history,
)
from sr_adapter.ontology_tools import OntologyTools
from sr_adapter.tables import canonical_json
from test_ontology_approval_history import make_history_book
from test_ontology_routes import _graph

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "approval-authority.md"
LOAN = {"principal_id": "A", "object_id": "X", "operation_id": "loan"}
RISK = {**LOAN, "principal_id": "R", "operation_id": "risk"}
LEGAL = {**LOAN, "principal_id": "L", "operation_id": "legal"}
START = "2026-01-03T00:00:00Z"
WITHDRAWN = "2026-01-15T00:00:00Z"
REISSUED = "2026-01-18T00:00:00Z"
OWNER = {"actor_id": "A", "grant_id": "ax"}
PROXY = {"actor_id": "C", "grant_id": "cx"}


def _condition(scope, level):
    return {"principal_id": scope["principal_id"], "operation_id": scope["operation_id"], "level": level}


@pytest.fixture
def book(tmp_path, monkeypatch, request):
    guard = getattr(request, "param", "取消指示済み")
    db, _, bindings, workflow = make_history_book(tmp_path, monkeypatch, guard)
    path = tmp_path / "authority.md"
    text = EXAMPLE.read_text(encoding="utf-8")
    # C can act on behalf of multiple principals. The signer still counts only once.
    text = text.replace("rx X risk 承認,みなし,取消 ", "rx X risk 承認,みなし,取消,委任 ")
    text = text.replace("lx X legal 承認,取消 ", "lx X legal 承認,取消,委任 ")
    text = text.rstrip().removesuffix("```") + (
        "R -->|委任 cr rx X risk 承認 2026-01-03T00:00:00Z 2026-03-01T00:00:00Z| C\n"
        "L -->|委任 cl lx X legal 承認 2026-01-03T00:00:00Z 2026-03-01T00:00:00Z| C\n```\n")
    path.write_text(text, encoding="utf-8")
    authority, _ = _graph(db, path)
    config = dict(graph=authority, issuer_id="Board", dependency="continuous")
    bindings[3]["authorization"] = dict(principal_id="A", operation_id="loan")
    bindings[4]["authorization"] = dict(principal_id="A", operation_id="loan",
                                         requires={"all": [_condition(RISK, "explicit"), _condition(LEGAL, "effective")]})
    return db, dict(**workflow, bindings=bindings, authority=config)


def _event(spec, scope=LOAN, signer=PROXY, at=START, index=0):
    action = spec["bindings"][index]
    return dict(scope=scope, signer=signer, at=at, edge_id=action["edge_id"],
                facts={key: True for key in action["facts"].values()})


def _record(db, policy_id, events):
    return record_ontology_history(db, policy_id=policy_id, events=events)["history_id"]


def _scenario(db, spec, events, **options):
    policy = bind_ontology_graph(db, **spec)
    assert policy["profile"] == "ontology_route_policy/5"
    key = policy["policy_id"]
    return dict(collection="default", policy_id=key, history_id=_record(db, key, events), as_of=START,
                approval_scope=LOAN, source_id="B", target_id="N", facts={}) | options


def _check(db, case, **changes):
    return evaluate_ontology_route(db, **(case | changes))


def test_separate_principal_object_and_operation_and_stable_identity(book):
    db, spec = book
    event = _event(spec)
    y = _event(spec, dict(LOAN, object_id="Y"), {"actor_id": "A", "grant_id": "ay"}, WITHDRAWN)
    case = _scenario(db, spec, [event, y])
    assert _record(db, case["policy_id"], [y, event]) == case["history_id"]
    assert _record(db, case["policy_id"], [dict(event, at="2026-01-03T09:00:00+09:00"), y]) == case["history_id"]
    for different in (dict(principal_id="R"), dict(object_id="Y"), dict(operation_id="guarantee")):
        result = _check(db, case, approval_scope=LOAN | different)
        assert result["route_state"] == "blocked"
        assert not result["facts"]["approved"] and not result["approval_history"]["events"]
        assert result["authority_graph"]["grants"] == {}
    assert _check(db, case, approval_scope=y["scope"], as_of=WITHDRAWN)["route_state"] == "reachable"
    before = _check(db, case)
    assert before["route_state"] == "reachable"
    assert before["approval_history"]["events"][0]["signer"] == PROXY
    assert set(before["authority_graph"]["grants"]) == {"ax", "bx", "cx"}
    assert "withdrawal" not in before["authority_graph"]["grants"]["bx"]
    assert "ay" not in before["authority_graph"]["grants"]


def test_same_logged_approval_two_lifetime_rules_and_no_automatic_revival(book):
    db, spec = book
    event = _event(spec)
    ongoing = _scenario(db, spec, [event])
    assert _check(db, ongoing, as_of="2026-01-14T23:59:59.999999Z")["route_state"] == "reachable"
    for when in (WITHDRAWN, REISSUED):
        stopped = _check(db, ongoing, as_of=when)
        audit = stopped["approval_history"]
        assert stopped["route_state"] == "blocked" and audit["status"] == "authority_lapsed"
        assert audit["events"][0]["after"] == {"approved": True, "explicit": True}
        assert audit["authority_at_query"]["chain"] == ["ax", "bx", "cx"]
        assert audit["authority_at_query"]["failed_grant_id"] == "bx"
        assert stopped["authority_graph"]["grants"]["bx"]["withdrawal"]["at"] == WITHDRAWN
        assert "bx2" not in stopped["authority_graph"]["grants"]
    new = _event(spec, signer={"actor_id": "B", "grant_id": "bx2"}, at=REISSUED)
    renewed = _scenario(db, spec, [event, new], as_of=REISSUED)
    restored = _check(db, renewed)
    assert restored["route_state"] == "reachable" and restored["approval_history"]["decision_index"] == 1
    assert restored["approval_history"]["authority_at_query"]["chain"] == ["ax", "bx2"]
    assert _check(db, renewed, as_of=WITHDRAWN)["route_state"] == "blocked"
    assert len(_check(db, renewed, as_of=WITHDRAWN)["approval_history"]["events"]) == 1
    spec["authority"]["dependency"] = "at_event"
    fixed = _scenario(db, spec, [event], as_of=REISSUED)
    assert fixed["policy_id"] != ongoing["policy_id"]
    assert _check(db, fixed)["route_state"] == "reachable"
    assert _check(db, fixed)["approval_history"]["authority_at_query"]["allowed"] is False
    assert _check(db, fixed, as_of="2026-02-02T00:00:00Z")["approval_history"]["status"] == "expired"
    with pytest.raises(ValueError):
        _check(db, fixed, history_id=ongoing["history_id"])
    with pytest.raises(ValueError, match="grant_withdrawn"):
        _record(db, fixed["policy_id"], [dict(event, at=WITHDRAWN)])


def test_wrong_actor_chain_object_right_time_and_grant_fail_closed(book):
    db, spec = book
    base = _event(spec)
    case = _scenario(db, spec, [], source_id="E", facts={"verified": True})
    assert _check(db, case)["route_state"] == "blocked"
    assert _check(db, case, signer=PROXY)["route_state"] == "reachable"
    assert _check(db, case, signer=PROXY, facts={})["route_state"] == "undetermined"
    assert _check(db, case, signer=PROXY, facts={"verified": False})["route_state"] == "blocked"
    for event, reason in (
        (dict(base, signer=dict(PROXY, actor_id="B")), "actor_mismatch"),
        (dict(base, signer=dict(PROXY, grant_id="absent")), "unknown_grant"),
        (dict(base, scope=dict(LOAN, principal_id="B")), "principal_mismatch"),
        (dict(base, scope=dict(LOAN, object_id="Y")), "object_mismatch"),
        (dict(base, scope=dict(LOAN, operation_id="risk")), "operation_mismatch"),
        (dict(base, at="2026-01-02T23:59:59Z"), "grant_not_started"),
        (dict(base, at=WITHDRAWN), "grant_withdrawn"),
        (_event(spec, signer={"actor_id": "D", "grant_id": "dx"}, at="2026-01-12T00:00:00Z"), "grant_expired"),
        (_event(spec, index=1), "right_missing"),
        (_event(spec, index=2), "right_missing"),
    ):
        with pytest.raises(ValueError, match=reason):
            _record(db, case["policy_id"], [event])
        source = {b["edge_id"]: start for b, start in zip(spec["bindings"], ("E", "M", "R"))}
        result = _check(db, case, signer=event["signer"], approval_scope=event["scope"],
                        source_id=source[event["edge_id"]], target_id="B", as_of=event["at"], facts=event["facts"])
        assert result["route_state"] == "blocked"
        assert result["trace"][0]["reason"] == reason and not result["trace"][0]["applied"]
    with closing(sqlite3.connect(db)) as c:
        assert c.execute("SELECT count(*) FROM sro_approval_histories").fetchone() == (1,)


def test_scope_and_coapprovals_are_additional_requirements_even_after_a_write(book):
    db, spec = book
    events = [_event(spec), _event(spec, LEGAL, {"actor_id": "L", "grant_id": "lx"}),
              _event(spec, dict(RISK, object_id="Y"), {"actor_id": "R", "grant_id": "ry"})]
    case = _scenario(db, spec, events, target_id="K")
    result = _check(db, case)
    assert result["facts"]["explicit"] and result["route_state"] == "blocked"
    assert [a["status"] for a in result["related_approvals"]] == ["empty", "active"]
    assert _check(db, case, source_id="E", signer=OWNER, facts={"verified": True})["route_state"] == "blocked"
    risk = _event(spec, RISK, {"actor_id": "R", "grant_id": "rx"}, index=1)
    case = _scenario(db, spec, events + [risk], target_id="K")
    assert _check(db, case)["route_state"] == "blocked"  # Deeming is insufficient.
    assert _check(db, case, approval_scope=RISK, target_id="N")["route_state"] == "blocked"
    requirement = spec["bindings"][4]["authorization"]["requires"]
    requirement["any"] = requirement.pop("all")
    assert _check(db, _scenario(db, spec, events, target_id="K"))["route_state"] == "reachable"
    assert _check(db, _scenario(db, spec, [_event(spec)], target_id="K"))["route_state"] == "blocked"
    assert _check(db, _scenario(db, spec, events[1:], target_id="K"))["route_state"] == "blocked"


def test_distinct_actual_actors_include_an_in_route_replacement_with_unchanged_flags(book):
    db, spec = book
    risk = _event(spec, RISK, {"actor_id": "C", "grant_id": "cr"})
    legal = _event(spec, LEGAL, {"actor_id": "L", "grant_id": "lx"})
    events = [_event(spec), risk, legal]
    assert _check(db, _scenario(db, spec, events, target_id="K"))["route_state"] == "reachable"
    spec["bindings"][4]["authorization"]["distinct_actors"] = True
    case = _scenario(db, spec, events, target_id="K")
    blocked = _check(db, case)
    assert blocked["route_state"] == "blocked"
    assert blocked["trace"][0]["reason"] == "actor_not_independent"
    repaired = _check(db, case, source_id="E", signer=OWNER, facts={"verified": True})
    assert repaired["route_state"] == "reachable"
    assert repaired["trace"][0]["before"] == repaired["trace"][0]["after"]
    assert repaired["trace"][1]["authority_check"]["primary_actor_id"] == "A"
    owner = _event(spec, signer=OWNER)
    independent = _scenario(db, spec, [owner, risk, legal], target_id="K")
    assert _check(db, independent)["route_state"] == "reachable"
    assert _check(db, independent, source_id="E", signer=PROXY, facts={"verified": True})["route_state"] == "blocked"
    assert _check(db, independent, source_id="E", signer=PROXY, facts={})["route_state"] == "blocked"
    both_c = [owner, risk, dict(legal, signer={"actor_id": "C", "grant_id": "cl"})]
    assert _check(db, _scenario(db, spec, both_c, target_id="K"))["route_state"] == "blocked"
    requirement = spec["bindings"][4]["authorization"]["requires"]
    requirement["any"] = requirement.pop("all")
    assert _check(db, _scenario(db, spec, events, target_id="K"))["route_state"] == "reachable"
    assert _check(db, _scenario(db, spec, [_event(spec), *both_c[1:]], target_id="K"))["route_state"] == "blocked"


def test_tampered_future_or_unrelated_event_cannot_validate(book):
    db, spec = book
    other = _event(spec, RISK, {"actor_id": "R", "grant_id": "rx"}, WITHDRAWN)
    case = _scenario(db, spec, [_event(spec), other])
    key = case["history_id"]
    with closing(sqlite3.connect(db)) as c, c:
        raw, = c.execute("SELECT declaration FROM sro_approval_histories WHERE history_id=?", (key,)).fetchone()
        declaration = json.loads(raw)
        assert declaration["profile"] == "ontology_approval_history/2"
        declaration["events"][1]["signer"]["actor_id"] = "C"
        altered = canonical_json(declaration)
        c.execute("INSERT INTO sro_approval_histories VALUES (?, ?, ?, ?)",
                  (sha256(altered), "default", case["policy_id"], altered))
    with pytest.raises(ValueError, match="actor_mismatch"):
        _check(db, case, history_id=sha256(altered))
    assert _check(db, case)["route_state"] == "reachable"


def test_query_and_event_arguments_cannot_substitute_authority(book):
    db, spec = book
    case = _scenario(db, spec, [])
    for change in ({"approval_scope": None}, {"approval_scope": dict(LOAN, object_id="*")},
                   {"approval_scope": dict(LOAN, actor_id="A")}, {"approval_scope": dict(LOAN, object_id="X ")},
                   {"signer": {"grant_id": "ax"}}, {"signer": dict(PROXY, allowed=True)},
                   {"facts": {"approved": None}}, {"facts": {"explicit": False}}):
        with pytest.raises(ValueError):
            _check(db, case, **change)
    event = _event(spec)
    for changes in ({"scope": None}, {"signer": None}, {"actor_id": "C"}, {"facts": {"approved": True}},
                    {"scope": dict(LOAN, principal_id=True)}, {"signer": dict(PROXY, grant_id="cx ")},
                    {"authority_at_event": {"allowed": True}}):
        with pytest.raises(ValueError):
            _record(db, case["policy_id"], [event | changes])
    with pytest.raises(ValueError):
        _record(db, case["policy_id"], [event, dict(event, signer=OWNER)])
    legacy = deepcopy(spec)
    del legacy["authority"]
    for b in legacy["bindings"]:
        b.pop("authorization", None)
    old = bind_ontology_graph(db, **legacy)
    assert old["profile"] == "ontology_route_policy/4"
    with pytest.raises(ValueError):
        _record(db, old["policy_id"], [event])
    with pytest.raises(ValueError):
        _check(db, case, policy_id=old["policy_id"], history_id=_record(db, old["policy_id"], []))


def test_unsupported_scope_or_dependency_cannot_be_bound(book):
    db, spec = book
    required = _condition(RISK, "explicit")
    for change in ({"requires": {"any": []}}, {"requires": {"xor": [required]}}, {"distinct_actors": 1},
                   {"requires": {"all": [required, required]}}, {"requires": {"all": [dict(required, object_id="Y")]}},
                   {"requires": {"all": [_condition(LOAN, "effective")]}}, {"principal_id": None},
                   {"requires": {"all": [_condition(LEGAL, "approximate")]}}, {"operation_id": ""}):
        altered = deepcopy(spec)
        altered["bindings"][4]["authorization"].update(change)
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **altered)
    for change in ({"issuer_id": "B"}, {"dependency": "maybe"},
                   {"graph": dict(spec["authority"]["graph"], collection="elsewhere")}):
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **(spec | {"authority": spec["authority"] | change}))
    legacy = deepcopy(spec)
    del legacy["authority"]
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **legacy)
    del spec["bindings"][3]["authorization"]
    with pytest.raises(ValueError):
        bind_ontology_graph(db, **spec)


def test_portable_evidence_cli_and_tool_references_pin_each_link(book, tmp_path, capsys):
    db, spec = book

    def write(name, data):
        path = tmp_path / (name + ".json")
        path.write_bytes(canonical_json(data))
        return str(path)

    def invoke(command, *args):
        assert main(["knowledge", "ontology", command, "--database", str(db), *args]) == 0
        return json.loads(capsys.readouterr().out)

    policy = invoke("bind-graph", "--name", spec["name"], "--snapshot-id", spec["snapshot_id"],
                    "--graph-id", spec["graph_id"], "--bindings", write("bindings", spec["bindings"]),
                    "--authority", write("authority", spec["authority"]))
    key = policy["policy_id"]
    events = [_event(spec), _event(spec, RISK, {"actor_id": "R", "grant_id": "rx"})]
    history = invoke("record-history", "--policy-id", key, "--events", write("events", events))["history_id"]
    cli_args = ["--policy-id", key, "--as-of", WITHDRAWN, "--history-id", history,
                "--principal-id", "A", "--operation-id", "loan", "--object-id", "X", "--target-id", "N"]
    assert invoke("guarded-route", *cli_args, "--source-id", "B", "--facts", write("facts", {}))["route_state"] == "blocked"
    assert invoke("guarded-route", *cli_args, "--source-id", "E", "--actor-id", "A", "--grant-id", "ax",
                  "--facts", write("verified", {"verified": True}))["route_state"] == "reachable"
    ledger = tmp_path / "authority.md"
    original = ledger.read_bytes()
    ledger.write_text(EXAMPLE.read_text(encoding="utf-8").replace("撤回 bx ", "撤回 bx2 "), encoding="utf-8")
    updated = ingest_ontology_graphs(ledger, db, expected_snapshot=spec["authority"]["graph"]["snapshot_id"])
    assert updated["snapshot_id"] != spec["authority"]["graph"]["snapshot_id"]
    copied = shutil.copyfile(db, tmp_path / "copy.sqlite")
    for path in (ledger, db, tmp_path / "history.pdf", tmp_path / "flow.md"):
        path.unlink()
    before = copied.read_bytes()
    stored = inspect_ontology_policy(copied, policy_id=key)
    assert stored["authority_graph"]["active_snapshot_id"] == updated["snapshot_id"]
    graph = spec["authority"]["graph"]
    package = inspect_ontology_graph(copied, **graph)["source"]["package_id"]
    source = read_ontology_source(copied, **{k: v for k, v in graph.items() if k != "graph_id"}, package_id=package)
    assert source["data"] == original
    case = dict(collection="default", history_id=history, policy_id=key, as_of=WITHDRAWN,
                approval_scope=LOAN.copy(), source_id="B", target_id="N", facts={})
    tools = OntologyTools(copied, ("default",), include_graphs=True, route_scenarios={"closed": case})
    case["approval_scope"]["object_id"] = "Y"
    args = {"collection": "default", "scenario": "closed"}
    result = tools.call("evaluate_ontology_route", args)
    assert result["historical"] and result["transition_mode"] == "scoped_approval"
    assert result["approval_history"]["scope"] == LOAN
    assert result["route_state"] == "blocked"
    assert result["authority"]["dependency"] == "continuous"
    assert result["approval_history"]["events"][0]["signer"] == PROXY
    assert result["approval_history"]["authority_at_query"]["failed_grant_id"] == "bx"
    grants = result["authority"]["grants"]
    pointers = [g["source"] for g in grants.values()] + [grants["bx"]["withdrawal"]["source"]]
    for pointer in pointers:
        action = result["inspect"][pointer["arrow_inspect_index"]]
        assert action["arguments"]["snapshot_id"] == graph["snapshot_id"]
        inspection = tools.call(**action)
        assert inspection["status"] == "complete"
        line = original.decode().splitlines()[pointer["line"] - 1].strip()
        assert any(r["record"].get("text", "").strip() == line for r in inspection["value"]["source_records"])
    related = result["related_approvals"][0]["decision"]
    assert result["inspect"][related["rule_inspect_index"]]["arguments"] == spec["bindings"][0]["rule"]
    assert result["edges"][related["edge_index"]]["action_kind"] == "execution"
    assert related["guard_at_event"] == {"facts": {"verified": True}, "reason": "action_applies", "derived": []}
    assert result["approval_history"]["events"][0]["guard_at_event"] == related["guard_at_event"]
    for injected in ({"signer": OWNER}, {"approval_scope": LOAN}, {"authority": {}}, {"dependency": "at_event"}):
        assert tools.call("evaluate_ontology_route", args | injected)["error"]["code"] == "invalid_arguments"
    assert copied.read_bytes() == before


@pytest.mark.parametrize("sentence,expected", [
    ("担当者CはAに代わり、申請Xのloanを承認する", {"actor_id": "C", **LOAN}),
    ("CがAに代わり申請Xのloanを承認する", {"actor_id": "C", **LOAN}),
    ("Cは申請Xを承認する", {"actor_id": "C", "object_id": "X"}),
    ("担当者Cが申請を承認する", {"actor_id": "C"}),
    ("申請Xを承認する", {"object_id": "X"}),
    ("担当部長は申請を承認する", None),
])
def test_verb_only_quotation_cannot_hide_original_participants(book, tmp_path, sentence, expected):
    from guarded_graph_fixture import _write_pdf
    from sr_adapter.local_ontology import inspect_ontology, search_ontology
    from sr_adapter.ontology_ingest import ingest_ontology_source
    from test_grounded_rules import quote, rule, units
    from test_pdf_condition_logic import guard, stated

    db, spec = book
    doc = tmp_path / "signed.pdf"
    condition = "本人確認済みの場合に限り"
    _write_pdf(doc, ["第1条 " + condition + "、" + sentence + "。"])
    proposed = rule(quote("b1", "承認する"), stated("condition", "b1", condition))
    proposed.update(action="execution", summary=sentence, modality="required", logic=[guard(0, "本人確認済み")])
    ingest_ontology_source(doc, db, proposal_version=15, execute=True, adapter_id="participants",
                           complete=lambda wire: units(wire, lambda _: [proposed]))
    hit, = search_ontology(db, name=doc.name, kind="claim")["hits"]
    ref = hit["reference"]
    value = inspect_ontology(db, **ref)["value"]
    grounded = value["grounded_rule"]
    assert grounded["action"]["status"] == "verified"
    fact, = [n for n in grounded["condition_logic"]["nodes"] if n["operator"] == "fact"]
    spec["bindings"][0].update(rule=ref, facts={fact["id"]: "verified"})
    if expected is None:
        with pytest.raises(ValueError, match="participant"):
            bind_ontology_graph(db, **spec)
        return
    event = _event(spec)
    case = _scenario(db, spec, [event])
    result = _check(db, case)
    constraints = result["source_actions"][event["edge_id"]]["source_constraints"]
    assert expected.items() <= constraints.items()
    source, = value["source_records"]
    assert source["record"]["text"][constraints["start"]:constraints["end"]] == sentence
    if "actor_id" in expected:
        with pytest.raises(ValueError, match="source_actor_mismatch"):
            _record(db, case["policy_id"], [dict(event, signer=OWNER)])
        attempt = _check(db, case, source_id="E", target_id="B", signer=OWNER, facts={"verified": True})
        assert attempt["trace"][0]["reason"] == "source_actor_mismatch"
    if "principal_id" in expected:
        assert grounded["action"]["requires_authority"]
        for field, other in (("principal", "R"), ("operation", "guarantee")):
            with pytest.raises(ValueError, match="source_" + field + "_mismatch"):
                _record(db, case["policy_id"], [dict(event, scope=LOAN | {field + "_id": other})])
        unscoped = deepcopy(spec)
        del unscoped["authority"]
        for binding in unscoped["bindings"]:
            binding.pop("authorization", None)
        with pytest.raises(ValueError, match="scoped authority"):
            bind_ontology_graph(db, **unscoped)
        passive = deepcopy(spec)
        for key in ("action_fact", "explicit_fact", "validity_rule"):
            del passive["bindings"][0][key]
        with pytest.raises(ValueError, match="each scoped action"):
            bind_ontology_graph(db, **passive)
    if "object_id" in expected:
        with pytest.raises(ValueError, match="source_object_mismatch"):
            _record(db, case["policy_id"], [dict(event, scope=dict(LOAN, object_id="Y"))])


def test_history_discovery_matches_actual_signer_and_chain_without_resurrecting_old_events(book, capsys):
    from sr_adapter.ontology_routes import inspect_ontology_history

    db, spec = book
    events = [_event(spec), _event(spec, RISK, {"actor_id": "C", "grant_id": "cr"}),
              _event(spec, signer=OWNER, at=REISSUED),
              _event(spec, signer=OWNER, at="2026-01-19T00:00:00Z", index=5)]
    case = _scenario(db, spec, events)
    trace = {key: case[key] for key in ("policy_id", "history_id")}

    def matches(at, **filters):
        return inspect_ontology_history(db, **trace, as_of=at, **filters)

    assert matches(START, actor_id="C")["active"] == 2
    assert matches(START, actor_id="B")["total"] == 0
    assert matches(START, principal_id="A", actor_id="C", operation_id="loan")["total"] == 1
    assert matches(START, object_id="Y")["total"] == 0
    first = matches(START, grant_id="bx")
    assert first["active"] == first["total"] == 1
    assert set(first["grants"]) == {"ax", "bx", "cx"} and "withdrawal" not in first["grants"]["bx"]
    after = matches(WITHDRAWN, grant_id="bx")
    assert after["hits"][0]["effect"] == "authority_lapsed"
    assert after["grants"]["cx"]["local_status"] == "active"
    assert after["grants"]["cx"]["chain_status"] == "withdrawn"
    assert after["grants"]["cx"]["failed_grant_id"] == "bx"
    stale = matches(REISSUED, grant_id="bx")
    assert stale["active"] == 0 and stale["hits"][0]["effect"] == "superseded"
    current = matches("2026-01-19T00:00:00Z", actor_id="A")
    assert current["active"] == 1 and [h["effect"] for h in current["hits"]] == ["active", "permission_only"]
    assert main(["knowledge", "ontology", "inspect-history", "--database", str(db),
                 "--policy-id", trace["policy_id"], "--history-id", trace["history_id"],
                 "--as-of", WITHDRAWN, "--grant-id", "bx"]) == 0
    assert json.loads(capsys.readouterr().out) == after
    with pytest.raises(ValueError):
        matches(START, object_id="*")


def test_support_set_fits_one_question_across_modes(book):
    from sr_adapter.ontology_ask import MAX_INSPECTIONS

    db, spec = book
    events = [_event(spec), _event(spec, RISK, {"actor_id": "R", "grant_id": "rx"}),
              _event(spec, LEGAL, {"actor_id": "L", "grant_id": "lx"})]
    modes = {}
    for mode in ("continuous", "at_event"):
        spec["authority"]["dependency"] = mode
        modes[mode] = _scenario(db, spec, events, target_id="K", as_of=WITHDRAWN)
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios=modes)
    seen = {}
    for name in modes:
        result = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": name})
        for index in result["support_inspect_indices"]:
            action = result["inspect"][index]
            seen[canonical_json(action)] = action
        grant = result["authority"]["grants"]["bx"]
        assert grant["withdrawal"]["source"]["arrow_inspect_index"] in result["support_inspect_indices"]
    assert len(seen) == 11 <= MAX_INSPECTIONS
    assert all(tools.call(**action)["status"] == "complete" for action in seen.values())


def test_pdf_coapprovals_follow_the_whole_article_and_must_match_the_permission(book, tmp_path):
    from guarded_graph_fixture import _write_pdf
    from sr_adapter.local_ontology import inspect_ontology, search_ontology
    from sr_adapter.ontology_ingest import ingest_ontology_source
    from test_grounded_rules import quote, rule, units

    db, spec = book
    statement = "重要契約には、同一申請について、Aの明示承認（loan）に加え、Rの明示承認（risk）とLの承認（legal）の両方を要する。"
    alternatives = [
        statement, statement.replace("両方", "いずれか"), statement + "実行者は全員異なるものとする。",
        statement.replace("同一申請", "別の申請"), statement + "ただし、休日は不要とする。",
        statement.replace("重要契約", "別契約"), statement.replace("Aの明示", "Aの"),
        statement.replace("両方", "片方のみ"), statement.replace("Lの承認（legal）", "Rの承認（risk）"),
        statement.replace("Rの明示承認（risk）", "Aの承認（loan）"), statement + "（案）",
    ]
    path = tmp_path / "joint.pdf"
    _write_pdf(path, [f"第{i}条 {article}" for i, article in enumerate(alternatives, 1)])
    proposals = [dict(rule(quote(f"b{i}", "要する")), summary=article, action=None, modality="required", logic=None)
                 for i, article in enumerate(alternatives, 1)]
    result = ingest_ontology_source(path, db, proposal_version=15, execute=True, adapter_id="joint",
                                    complete=lambda wire: units(wire, lambda _: proposals))
    assert result["claim_count"] == len(proposals)
    refs = {}
    for hit in search_ontology(db, name=path.name, kind="claim", limit=len(proposals))["hits"]:
        grounded = inspect_ontology(db, **hit["reference"])["value"]["grounded_rule"]
        refs[grounded["target"]["passage"]] = hit["reference"]
    consumer = spec["bindings"][4]
    consumer["requirement_rule"] = refs["b1"]
    with pytest.raises(ValueError, match="override"):
        bind_ontology_graph(db, **spec)
    del consumer["authorization"]
    loan = _event(spec)
    legal = _event(spec, LEGAL, {"actor_id": "L", "grant_id": "lx"})
    risk = _event(spec, RISK, {"actor_id": "C", "grant_id": "cr"})
    for i, expected in enumerate(("blocked", "reachable", "blocked"), 1):
        consumer["requirement_rule"] = refs[f"b{i}"]
        case = _scenario(db, spec, [loan, legal], target_id="K")
        assert _check(db, case)["route_state"] == expected
        case = _scenario(db, spec, [loan, legal, risk], target_id="K")
        read = _check(db, case)
        assert read["route_state"] == ("blocked" if i == 3 else "reachable")
        source = read["source_requirements"][consumer["edge_id"]]
        assert source["source_span"]["exact"] == f"第{i}条 " + alternatives[i-1]
        assert source["authorization"]["distinct_actors"] == (i == 3)
        assert read["rules"][source["rule_index"]]["reference"] == consumer["requirement_rule"]
    for i in range(4, len(alternatives) + 1):
        consumer["requirement_rule"] = refs[f"b{i}"]
        with pytest.raises(ValueError):
            bind_ontology_graph(db, **spec)


def test_offline_demo_preserves_source_versus_host_choice_and_all_evidence(tmp_path, monkeypatch):
    from runpy import run_path

    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected network call"))
    demo = run_path(str(EXAMPLE.parents[1] / "scripts" / "demo_approval_authority.py"))
    out = tmp_path / "demo"
    states = demo["run"](out)
    assert states == {"other_object": "blocked", "either": "reachable", "all": "reachable",
                      "new_grant": "blocked", "continuous": "blocked", "at_event": "reachable",
                      "same_actor": "blocked", "separate_actors": "reachable",
                      "named_proxy": "reachable", "wrong_signer": "blocked"}
    db = out / "routes.sqlite"
    scenarios = json.loads((out / "scenarios.json").read_bytes())
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios=scenarios)
    for name, expected in states.items():
        result = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": name})
        assert result["route_state"] == expected
        edge = result["edges"][result["trace"][0]["edge_index"]]
        if name in ("named_proxy", "wrong_signer"):
            assert edge["source_constraints"].items() >= {"actor_id": "C", "principal_id": "A",
                                                         "operation_id": "融資", "object_id": "X"}.items()
            action = result["inspect"][edge["rule_inspect_index"]]
            assert action["arguments"]["name"] == "delegated.pdf"
            assert edge["rule_inspect_index"] in result["support_inspect_indices"]
            if name == "wrong_signer":
                assert result["trace"][0]["reason"] == "source_actor_mismatch"
            continue
        if name not in ("same_actor", "separate_actors"):
            assert edge["authorization_origin"] == "host"
            assert "requirement_rule_inspect_index" not in edge
            continue
        assert edge["authorization_origin"] == "source_rule"
        index = edge["requirement_rule_inspect_index"]
        assert index in result["support_inspect_indices"]
        ref = result["inspect"][index]
        assert ref["arguments"]["name"] == "joint.pdf"
        source, = tools.call(**ref)["value"]["source_records"]
        assert demo["JOINT"] in source["record"]["text"]
        assert len(result["support_inspect_indices"]) <= 12


@pytest.mark.parametrize("book", ["明示承認済み"], indirect=True)
def test_past_guards_explain_only_their_own_inputs_and_separate_derived_state(book):
    from sr_adapter.ontology_routes import inspect_ontology_history

    db, spec = book
    initial = _event(spec)
    cancel = dict(_event(spec, LOAN, OWNER, "2026-01-05T00:00:00Z", index=2), facts={})
    case = _scenario(db, spec, [initial, cancel], as_of="2026-01-06T00:00:00Z", facts={"verified": False})
    result = _check(db, case)
    assert result["route_state"] == "blocked" and result["approval_history"]["status"] == "revoked"
    assert not result["facts"]["verified"]
    first, last = result["approval_history"]["events"]
    assert first["guard_at_event"] == {"reason": "action_applies", "facts": {"verified": True}, "derived": []}
    assert last["guard_at_event"] == {"reason": "action_applies", "facts": {"explicit": True}, "derived": ["explicit"]}
    assert not last["after"]["explicit"]
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"cancel": case})
    view = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": "cancel"})
    support = view["support_inspect_indices"]
    issued = view["edges"][view["approval_history"]["events"][0]["edge_index"]]
    assert {issued["arrow_inspect_index"], issued["rule_inspect_index"]} <= set(support)
    assert all(view["authority"]["grants"][key]["source"]["arrow_inspect_index"] in support
               for key in ("bx", "cx"))
    lookup = inspect_ontology_history(db, policy_id=case["policy_id"], history_id=case["history_id"],
                                      as_of=case["as_of"], actor_id="A")
    assert lookup["hits"][0]["guard_at_event"] == last["guard_at_event"]
    assert "guard_at_event" not in initial
    with pytest.raises(ValueError):
        _record(db, case["policy_id"], [dict(initial, guard_at_event={})])



@pytest.mark.parametrize(("prefix", "suffix", "kind"), [
    ("", "", None), ("草案", "", "execution"), ("", "（１）ただし、申請Xは対象外。", "execution"),
])
def test_omitted_proxy_classification_and_nonoperative_provisions_cannot_bypass_scope(book, tmp_path, prefix, suffix, kind):
    from guarded_graph_fixture import _write_pdf
    from sr_adapter.local_ontology import inspect_ontology, search_ontology
    from sr_adapter.ontology_ingest import ingest_ontology_source
    from test_grounded_rules import quote, rule, units
    from test_pdf_condition_logic import guard, stated

    db, spec = book
    doc = tmp_path / "delegate.pdf"
    condition = "本人確認済みの場合に限り"
    verb = "承認する" if kind else "承認できる"
    sentence = f"第１条 {condition}、担当者CはAに代わり、申請Xのloanを{verb}。"
    _write_pdf(doc, list(filter(None, (prefix, sentence, suffix))))
    passage = "b2" if prefix else "b1"
    proposed = rule(quote(passage, verb), stated("condition", passage, condition))
    proposed.update(action=kind, modality="required" if kind else "permitted", logic=[guard(0, "本人確認済み")])
    saved = ingest_ontology_source(doc, db, proposal_version=15, execute=True, adapter_id="missing-proxy",
                                   complete=lambda wire: units(wire, lambda _: [proposed]))
    assert saved["status"] == "complete"
    hit, = search_ontology(db, name=doc.name, kind="claim")["hits"]
    ref = hit["reference"]
    grounded = inspect_ontology(db, **ref)["value"]["grounded_rule"]
    fact, = (n for n in grounded["condition_logic"]["nodes"] if n["operator"] == "fact")
    binding = spec["bindings"][0]
    if kind:
        assert grounded["action"]["status"] == "withheld"
    else:
        assert "action" not in grounded
        for key in ("action_fact", "explicit_fact", "validity_rule"):
            del binding[key]
    binding.update(rule=ref, facts={fact["id"]: "verified"})
    with pytest.raises(ValueError, match="delegated"):
        bind_ontology_graph(db, **spec)


@pytest.mark.parametrize("book", ["明示承認済み"], indirect=True)
def test_related_cancellation_traces_the_guard_to_its_prior_signer_but_skips_permission(book):
    db, spec = book
    officer = {"actor_id": "R", "grant_id": "rx"}
    events = [
        _event(spec), _event(spec, RISK, {"actor_id": "C", "grant_id": "cr"}),
        _event(spec, RISK, officer, "2026-01-04T00:00:00Z", 5),
        dict(_event(spec, RISK, officer, "2026-01-05T00:00:00Z", 2), facts={}),
    ]
    case = _scenario(db, spec, events, target_id="K", as_of="2026-01-06T00:00:00Z")
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"cancel": case})
    view = tools.call("evaluate_ontology_route", {"collection": "default", "scenario": "cancel"})
    prior, = view["related_approvals"][0]["decision"]["guard_support"]
    assert prior["signer"] == events[1]["signer"]
    assert view["authority"]["grants"]["cr"]["source"]["arrow_inspect_index"] in view["support_inspect_indices"]
    assert view["edges"][5]["arrow_inspect_index"] not in view["support_inspect_indices"]
