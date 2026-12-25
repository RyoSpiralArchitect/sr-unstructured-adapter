"""Replay dated v15 approvals from a portable SQLite archive without a model."""

from contextlib import closing
import json
import shutil
import sqlite3

import pytest

from guarded_graph_fixture import _write_pdf
from sr_adapter import ontology_routes as routes
from sr_adapter.knowledge import sha256
from sr_adapter.local_ontology import inspect_ontology, read_ontology_source, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.tables import canonical_json
from test_grounded_rules import quote, rule, units
from test_ontology_routes import _graph
from test_pdf_condition_logic import guard, stated


_START = "2026-01-01T00:00:00Z"
_END = "2026-01-31T00:00:00Z"
_EXPIRY = "承認の効力は承認時点から30日後に失効する"
_RULES = (
    ("本人確認済み", "申請を承認する", "execution", "required"),
    ("本人確認済み", "申請を承認したものとみなす", "deemed", "descriptive"),
    ("取消指示済み", "申請の承認を取り消す", "revocation", "required"),
    ("承認済み", "通常発行を許可する", None, "permitted"),
    ("明示承認済み", "重要契約を許可する", None, "permitted"),
    (None, "失効する", None, "descriptive"),
    ("本人確認済み", "申請を承認できる", "permission", "permitted"),
)
_ALIASES = {"本人確認済み": "verified", "取消指示済み": "cancel", "承認済み": "approved", "明示承認済み": "explicit"}


@pytest.fixture
def book(tmp_path, monkeypatch, request):
    return make_history_book(tmp_path, monkeypatch, getattr(request, "param", "取消指示済み"))


def make_history_book(tmp_path, monkeypatch, revocation_guard="取消指示済み"):
    monkeypatch.setattr("httpx.Client", lambda *a, **kw: pytest.fail("Unexpected network call"))
    articles, proposals, guards = [], [], []
    for i, (fact, target, kind, modality) in enumerate(_RULES, 1):
        if kind == "revocation":
            fact = revocation_guard
        passage = f"b{i}"
        if fact is None:
            articles.append(f"第{i}条 {_EXPIRY}。")
            proposals.append(dict(rule(quote(passage, target)), summary=_EXPIRY,
                                  action=None, modality=modality, logic=None))
            continue
        guards.append((passage, kind))
        condition = fact + "の場合に限り"
        articles.append(f"第{i}条 {condition}、{target}。")
        proposed = rule(quote(passage, target), stated("condition", passage, condition))
        proposed.update(action=kind, summary=target, modality=modality, logic=[guard(0, fact)])
        proposals.append(proposed)
    path, db = tmp_path / "history.pdf", tmp_path / "history.sqlite"
    _write_pdf(path, articles)
    receipt = ingest_ontology_source(
        path, db, proposal_version=15, execute=True, adapter_id="history-fixture",
        complete=lambda wire: units(wire, lambda _: proposals),
    )
    assert receipt["status"] == "complete" and receipt["claim_count"] == len(_RULES), receipt
    refs, mappings = {}, {}
    for hit in search_ontology(db, name=path.name, kind="claim")["hits"]:
        ref = hit["reference"]
        grounded = inspect_ontology(db, **ref)["value"]["grounded_rule"]
        passage = grounded["target"]["passage"]
        refs[passage] = ref
        mappings[passage] = {n["id"]: _ALIASES[n["quote"]["exact"]]
                             for n in grounded.get("condition_logic", {}).get("nodes", []) if n["operator"] == "fact"}
    graph = tmp_path / "flow.md"
    # Two branches reach B with approval. Only the second reaches B with explicit approval.
    graph.write_text("```mermaid\ngraph LR\nE --> B\nM --> B\nR --> B\nB --> N\nB --> K\n"
                     "P --> B\nA --> M\nA --> E\n```", encoding="utf-8")
    scope, edges = _graph(db, graph)
    bindings = []
    for edge, (passage, kind) in zip(edges[:-2], guards, strict=True):
        item = dict(edge_id=edge["id"], rule=refs[passage], facts=mappings[passage])
        if kind:
            item.update(action_fact="approved", explicit_fact="explicit", validity_rule=refs["b6"])
        bindings.append(item)
    bindings.extend({"edge_id": edge["id"], "unconditional": True} for edge in edges[-2:])
    policy = routes.bind_ontology_graph(db, **scope, bindings=bindings)
    assert policy["profile"] == "ontology_route_policy/4"
    return db, policy["policy_id"], bindings, scope


def _event(bindings, kind, at=_START):
    binding = bindings[{"execution": 0, "deemed": 1, "revocation": 2, "permission": 5}[kind]]
    guard_name = "cancel" if kind == "revocation" else "verified"
    return {"at": at, "edge_id": binding["edge_id"], "facts": {guard_name: True}}


def _record(db, key, events):
    return routes.record_ontology_history(db, policy_id=key, events=events)["history_id"]


def _run(db, key, history, at=_START, source="B", target="N", **facts):
    return routes.evaluate_ontology_route(db, policy_id=key, source_id=source, target_id=target,
                                          facts=facts, history_id=history, as_of=at)


def test_grant_inclusive_expiry_exclusive_and_offsets_compare_instants(book):
    db, key, bindings, _ = book
    for kind in ("execution", "deemed"):
        history = _record(db, key, [_event(bindings, kind, "2026-01-01T09:00:00+09:00")])
        for at, status in (
            ("2025-12-31T23:59:59Z", "empty"),
            (_START, "active"),
            ("2026-01-31T08:59:59+09:00", "active"),
            (_END, "expired"),
            ("2026-01-30T19:00:01-05:00", "expired"),
        ):
            ordinary = _run(db, key, history, at)
            important = _run(db, key, history, at, target="K")
            assert ordinary["approval_history"]["status"] == important["approval_history"]["status"] == status
            assert ordinary["route_state"] == ("reachable" if status == "active" else "blocked")
            explicit = status == "active" and kind == "execution"
            assert important["route_state"] == ("reachable" if explicit else "blocked")


def test_portable_history_replays_only_the_prefix_and_restarts_the_clock(book, tmp_path):
    db, key, bindings, _ = book
    steps = [
        ("execution", _START),
        ("revocation", "2026-01-09T00:00:00Z"),
        ("deemed", "2026-01-15T00:00:00Z"),
        ("execution", "2026-01-20T00:00:00Z"),
    ]
    history = _record(db, key, [_event(bindings, *step) for step in steps])
    copy = shutil.copyfile(db, tmp_path / "portable.sqlite")
    original = (tmp_path / "history.pdf").read_bytes()
    for path in (db, tmp_path / "flow.md", tmp_path / "history.pdf"):
        path.unlink()
    before = copy.read_bytes()
    # Query backward as well as forward, including both previous grants' deadlines.
    for at, count, status, ordinary, important in (
        ("2026-02-19T00:00:00Z", 4, "expired", "blocked", "blocked"),
        (_START, 1, "active", "reachable", "reachable"),
        (steps[1][1], 2, "revoked", "blocked", "blocked"),
        ("2025-12-31T23:59:59Z", 0, "empty", "blocked", "blocked"),
        (steps[2][1], 3, "active", "reachable", "blocked"),
        (steps[3][1], 4, "active", "reachable", "reachable"),
        ("2026-02-18T23:59:59Z", 4, "active", "reachable", "reachable"),
    ):
        result = _run(copy, key, history, at)
        assert result["route_state"] == ordinary
        assert _run(copy, key, history, at, target="K")["route_state"] == important
        audit = result["approval_history"]
        assert audit["status"] == status
        assert [(event["action_kind"], event["at"]) for event in audit["events"]] == steps[:count]
    ref = bindings[0]["validity_rule"]
    inspected = inspect_ontology(copy, **ref)["value"]
    source, = inspected["source_records"]
    assert inspected["grounded_rule"]["target"]["exact"] == "失効する"
    validity = result["validity"]
    assert validity["days"] == 30 and result["rules"][validity["rule_index"]]["reference"] == ref
    span = validity["source_span"]
    assert source["record"]["text"][span["start"]:span["end"]] == span["exact"] == f"第6条 {_EXPIRY}。"
    scope = {k: ref[k] for k in ("collection", "name", "snapshot_id")}
    assert read_ontology_source(copy, **scope, package_id=source["record"]["package_id"])["data"] == original
    assert copy.read_bytes() == before


def test_simulated_branches_preserve_origin_without_mutating_history(book):
    db, key, bindings, _ = book
    history = _record(db, key, [])
    result = _run(db, key, history, source="A", target="K", verified=True)
    assert result["route_state"] == "reachable"
    assert result["route"]["edges"][1]["id"] == bindings[0]["edge_id"]
    assert _run(db, key, history, source="M", verified=True)["route_state"] == "reachable"
    assert _run(db, key, history, source="M", target="K", verified=True)["route_state"] == "blocked"
    denied = _run(db, key, history, source="A", target="K", verified=False)
    assert denied["route_state"] == "blocked"
    pending = _run(db, key, history, source="A", target="K", verified=None)
    assert pending["route_state"] == "undetermined"
    assert pending["consistency"]["example_completion"] == {"verified": True}
    unchanged = _run(db, key, history)
    assert unchanged["approval_history"]["events"] == []
    assert unchanged["route_state"] == "blocked"


def test_reject_invalid_events_failed_guards_and_forged_state(book):
    db, key, bindings, _ = book
    first = _event(bindings, "execution")
    for facts in (
        {}, {"verified": None}, {"verified": False}, {"verified": 1},
        {"verified": True, "approved": True}, {"verified": True, "explicit": None},
    ):
        with pytest.raises(ValueError):
            _record(db, key, [dict(first, facts=facts)])
    for events in (
        [dict(first, action_kind="deemed")],
        [first, dict(first, at=_END, facts={})],  # No carryover of an earlier successful guard.
        [dict(first, edge_id=bindings[3]["edge_id"])],
        [dict(first, at="2026-01-01T00:00:00")],
        [dict(first, at="2026-02-30T00:00:00Z")],
        [first, _event(bindings, "revocation", "2026-01-01T09:00:00+09:00")],
        [first, _event(bindings, "revocation", "2026-01-01T08:59:59+09:00")],
    ):
        with pytest.raises(ValueError):
            _record(db, key, events)
    history = _record(db, key, [first])
    for name in ("approved", "explicit"):
        for value in (None, False, True):
            with pytest.raises(ValueError):
                _run(db, key, history, **{name: value})
    with pytest.raises(ValueError):
        _run(db, key, history, "2026-01-01")
    with pytest.raises(ValueError):
        _run(db, key, "missing")
    for missing in ({"history_id": history}, {"as_of": _START}, {}):
        with pytest.raises(ValueError):
            routes.evaluate_ontology_route(db, policy_id=key, source_id="B", target_id="N", facts={}, **missing)


def test_history_cannot_cross_policies_or_lose_its_deadline(book):
    db, key, bindings, scope = book
    history = _record(db, key, [_event(bindings, "execution")])
    wrong = [dict(bindings[0], edge_id=bindings[1]["edge_id"]),
             dict(bindings[1], edge_id=bindings[0]["edge_id"]), *bindings[2:]]
    other = routes.bind_ontology_graph(db, **scope, bindings=wrong)
    with pytest.raises(ValueError):
        _run(db, other["policy_id"], history)
    bad = [dict(b, validity_rule=bindings[3]["rule"]) if "validity_rule" in b else b for b in bindings]
    with pytest.raises(ValueError):
        routes.bind_ontology_graph(db, **scope, bindings=bad)


def test_permission_neither_grants_approval_nor_renews_its_term(book):
    db, key, bindings, _ = book
    permission = _event(bindings, "permission", "2026-01-30T00:00:00Z")
    alone = _record(db, key, [permission])
    result = _run(db, key, alone, permission["at"])
    assert result["route_state"] == "blocked"
    assert result["approval_history"]["status"] == "empty"
    assert result["approval_history"]["expires_at"] is None
    history = _record(db, key, [_event(bindings, "execution"), permission])
    active = _run(db, key, history, permission["at"], target="K")
    assert active["route_state"] == "reachable"
    audit = active["approval_history"]
    assert audit["origin"] == "execution" and audit["expires_at"] == _END
    step = audit["events"][-1]
    assert step["action_kind"] == "permission" and step["before"] == step["after"]
    expired = _run(db, key, history, _END)
    assert expired["route_state"] == "blocked" and expired["approval_history"]["status"] == "expired"


def test_deeming_replaces_active_explicit_approval_and_renews_ordinary_only(book):
    db, key, bindings, _ = book
    deemed = _event(bindings, "deemed", "2026-01-02T00:00:00Z")
    history = _record(db, key, [_event(bindings, "execution"), deemed])
    assert _run(db, key, history, target="K")["route_state"] == "reachable"
    result = _run(db, key, history, deemed["at"], target="K")
    assert result["route_state"] == "blocked"
    step = result["approval_history"]["events"][-1]
    assert step["before"] == {"approved": True, "explicit": True}
    assert step["after"] == {"approved": True, "explicit": False}
    assert _run(db, key, history, _END)["route_state"] == "reachable"
    assert _run(db, key, history, "2026-02-01T00:00:00Z")["route_state"] == "blocked"


def test_pre_history_policies_reject_timed_inputs_and_recording(book):
    db, key, bindings, scope = book
    history = _record(db, key, [])
    ordinary = bindings[3]
    unconditional = {"edge_id": bindings[0]["edge_id"], "unconditional": True}
    legacy = {k: v for k, v in bindings[0].items() if k not in ("validity_rule", "explicit_fact")}
    for version, entry in enumerate((unconditional, dict(unconditional, effects={"approved": True}), legacy), 1):
        prior = routes.bind_ontology_graph(db, **scope, bindings=[entry, ordinary])
        assert prior["profile"] == f"ontology_route_policy/{version}"
        args = dict(policy_id=prior["policy_id"], source_id="B", target_id="N", facts={"approved": True})
        assert routes.evaluate_ontology_route(db, **args)["route_state"] == "reachable"
        for timing in ({"history_id": history}, {"as_of": _START}, {"history_id": history, "as_of": _START}):
            with pytest.raises(ValueError):
                routes.evaluate_ontology_route(db, **args, **timing)
        with pytest.raises(ValueError):
            _record(db, prior["policy_id"], [])


def test_hash_consistent_invalid_future_guard_cannot_authorize_a_prefix(book):
    db, key, bindings, _ = book
    valid = _record(db, key, [_event(bindings, "execution"), _event(bindings, "revocation", _END)])
    with closing(sqlite3.connect(db)) as connection, connection:
        raw, = connection.execute("SELECT declaration FROM sro_approval_histories WHERE history_id=?", (valid,)).fetchone()
        altered = json.loads(raw)
        altered["events"][1]["facts"]["cancel"] = False
        payload = canonical_json(altered)
        forged = sha256(payload)
        connection.execute("INSERT INTO sro_approval_histories VALUES (?, ?, ?, ?)", (forged, "default", key, payload))
    assert _run(db, key, valid)["route_state"] == "reachable"
    with pytest.raises(ValueError):
        _run(db, key, forged)


def test_hash_tampering_and_duplicate_insert_are_checked(book):
    db, key, bindings, _ = book
    events = [_event(bindings, "execution")]
    result = routes.record_ontology_history(db, policy_id=key, events=events)
    assert result["inserted"] and result["event_count"] == 1
    equivalent = [dict(events[0], at="2026-01-01T09:00:00.000+09:00")]
    assert routes.record_ontology_history(db, policy_id=key, events=equivalent) == dict(result, inserted=False)
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE sro_approval_histories SET declaration=?", (b"{}",))
    with pytest.raises(ValueError):
        _run(db, key, result["history_id"])
    with pytest.raises(ValueError):
        _record(db, key, events)


def test_temporal_precision_limits_and_atomic_rejection(book):
    db, key, bindings, _ = book
    history = _record(db, key, [_event(bindings, "execution", "2026-01-01T00:00:00.1Z")])
    assert _run(db, key, history, "2026-01-31T00:00:00.099999Z")["route_state"] == "reachable"
    assert _run(db, key, history, "2026-01-31T00:00:00.100000Z")["route_state"] == "blocked"
    for at in ("2026-01-01T00:00:00-00:00", "2026-01-01T00:00:00.0000001Z", "2026-01-01T00:00:00+10:60",
               "9999-12-31T00:00:00Z", "0001-01-01T00:00:00+09:00"):
        with pytest.raises(ValueError):
            _record(db, key, [_event(bindings, "execution", at)])
    with pytest.raises(ValueError, match="256"):
        _record(db, key, [_event(bindings, "deemed")] * 257)
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT count(*) FROM sro_approval_histories").fetchone() == (1,)


def test_timed_roles_and_validity_are_one_policy_wide_declaration(book):
    db, _, bindings, scope = book
    action = bindings[0]
    for change in (
        {"explicit_fact": "approved"}, {"explicit_fact": "alternate"},
        {"validity_rule": bindings[3]["rule"]}, {"validity_rule": {"days": 90}},
        {"validity_rule": dict(action["validity_rule"], collection="other")},
        {"effects": {"explicit": True}},
    ):
        with pytest.raises(ValueError):
            routes.bind_ontology_graph(db, **scope, bindings=[action | change, *bindings[1:]])
    for fields in ({"validity_rule", "explicit_fact"}, {"explicit_fact"}, {"action_fact"}, {"validity_rule"}):
        partial = {k: v for k, v in action.items() if k not in fields}
        with pytest.raises(ValueError):
            routes.bind_ontology_graph(db, **scope, bindings=[partial, *bindings[1:]])


def test_cli_and_named_scenarios_use_only_pinned_history_and_time(book, tmp_path, capsys):
    from sr_adapter.cli import main
    from sr_adapter.ontology_tools import OntologyTools

    db, key, bindings, _ = book
    events = tmp_path / "events.json"
    events.write_text(json.dumps([_event(bindings, "deemed"), _event(bindings, "revocation", _END)]))
    args = ["--database", str(db), "--policy-id", key]
    assert main(["knowledge", "ontology", "record-history", *args, "--events", str(events)]) == 0
    history = json.loads(capsys.readouterr().out)["history_id"]
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    assert main(["knowledge", "ontology", "guarded-route", *args, "--facts", str(facts),
                 "--history-id", history, "--as-of", _START, "--source-id", "B", "--target-id", "K"]) == 0
    local = json.loads(capsys.readouterr().out)
    assert local["route_state"] == "blocked" and local["approval_history"]["origin"] == "deemed"
    spec = dict(collection="default", policy_id=key, facts={}, history_id=history, as_of=_START,
                source_id="B", target_id="K")
    for missing in ("history_id", "as_of"):
        with pytest.raises(ValueError):
            OntologyTools(db, ("default",), include_graphs=True,
                          route_scenarios={"demo": {k: v for k, v in spec.items() if k != missing}})
    tools = OntologyTools(db, ("default",), include_graphs=True, route_scenarios={"demo": spec})
    spec["as_of"] = _END
    arguments = {"scenario": "demo", "collection": "default"}
    result = tools.call("evaluate_ontology_route", arguments)
    assert result["transition_mode"] == "approval_history"
    assert "approval_history" in result["route_guidance"]
    assert result["route_state"] == "blocked" and result["approval_history"]["as_of"] == _START
    event, = result["approval_history"]["events"]
    assert event["action_kind"] == "deemed"
    assert result["edges"][event["edge_index"]]["action_kind"] == "deemed"
    assert result["inspect"][event["rule_inspect_index"]]["arguments"] == bindings[1]["rule"]
    assert result["validity"]["days"] == 30
    action = result["inspect"][result["validity"]["rule_inspect_index"]]
    assert action["arguments"] == bindings[1]["validity_rule"]
    inspected = tools.call(**action)
    assert _EXPIRY in inspected["value"]["source_records"][0]["record"]["text"]
    for change in ({"as_of": _END}, {"history_id": "0" * 64}, {"events": []}, {"facts": {"explicit": True}}):
        assert tools.call("evaluate_ontology_route", arguments | change)["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("book", ["明示承認済み"], indirect=True)
def test_history_guard_reads_prior_origin_at_event_time(book):
    db, key, bindings, _ = book
    explicit, deemed = (_event(bindings, kind) for kind in ("execution", "deemed"))
    cancel = dict(_event(bindings, "revocation", "2026-01-30T23:59:59Z"), facts={})
    valid = _record(db, key, [explicit, cancel])
    assert _run(db, key, valid, cancel["at"])["approval_history"]["status"] == "revoked"
    for sequence in ([cancel], [deemed, cancel], [explicit, dict(cancel, at=_END)],
                     [deemed, dict(cancel, facts={"explicit": True})]):
        with pytest.raises(ValueError):
            _record(db, key, sequence)
