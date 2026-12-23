"""Check expiry text and approval role boundaries before replaying a timed policy."""
from copy import deepcopy

import pytest

from guarded_graph_fixture import _write_pdf
from sr_adapter.approval_actions import approval_validity, resolve_actions
from sr_adapter.local_ontology import inspect_ontology, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.relation_semantics import resolve_text_selector
from test_grounded_rules import quote, rule, units


def _expiry(days):
    return f"承認の効力は承認時点から{days}日後に失効する。"


def _read(tmp, articles, proposals):
    path, db = tmp / "validity.pdf", tmp / "validity.sqlite"
    _write_pdf(path, articles)
    receipt = ingest_ontology_source(
        path, db, proposal_version=15, execute=True, adapter_id="validity-fixture",
        complete=lambda wire: units(wire, lambda _: proposals),
    )
    assert receipt["status"] == "complete" and receipt["claim_count"] == len(proposals), receipt
    items = {}
    for hit in search_ontology(db, name=path.name, kind="claim", limit=len(proposals))["hits"]:
        inspection = inspect_ontology(db, **hit["reference"])
        items[inspection["value"]["grounded_rule"]["target"]["passage"]] = inspection
    return items


@pytest.fixture(scope="module")
def provisions(tmp_path_factory):
    rows = [
        _expiry(1), _expiry("３６５０"), _expiry(30),
        _expiry(0), _expiry(3651), _expiry("０３"), _expiry("3.5"), _expiry("1～3"),
        _expiry(30)[:-1] + "予定である。", "「" + _expiry(30)[:-1] + "」は記載例である。",
        "登録済みの場合、" + _expiry(30), _expiry(30) + "ただし、休日は除く。",
        _expiry(30), _expiry(30), _expiry(30), _expiry(30),
    ]
    articles = [f"第{i}条 {row}" for i, row in enumerate(rows, 1)]
    proposals = []
    for i, row in enumerate(rows, 1):
        exact = {2: row, 13: "承認の効力", 14: "する", 15: "30日後", 16: "0日後に失効する"}.get(i, "失効する")
        proposal = rule(quote(f"b{i}", exact))
        proposal.update(action=None, logic=None, modality="required" if i == 2 else "descriptive")
        proposals.append(proposal)
    return _read(tmp_path_factory.mktemp("validity"), articles, proposals)


def test_expiry_evidence_reopens_the_whole_numbered_provision(provisions):
    for i, days in enumerate((1, 3650, 30), 1):
        inspection = provisions[f"b{i}"]
        duration, span = approval_validity(inspection)
        assert duration == days
        records = inspection["value"]["source_records"]
        source = next(r for r in records if r["node_id"] == span["node_id"])
        reading = source["record"][span["field"]]
        expected = f"第{i}条 " + _expiry("３６５０" if i == 2 else days)
        assert span["exact"] == expected
        selector = {"kind": "text", "exact": expected, "occurrence": span["occurrence"]}
        assert resolve_text_selector(reading, selector).items() <= span.items()


def test_invalid_durations_modifiers_and_target_fragments_are_held(provisions):
    for i in range(4, 17):
        with pytest.raises(ValueError):
            approval_validity(provisions[f"b{i}"])


@pytest.mark.parametrize("prefix,suffix", [
    ("規約（案）", ""), ("", "（１）休日の場合は延長する。"), ("", "第６条 " + _expiry(60)),
    ("", "第6条 " + _expiry(60)), ("", "第六条 " + _expiry(1)), ("", "第06条 " + _expiry(1)),
])
def test_draft_headings_and_non_standalone_articles_are_held(tmp_path, prefix, suffix):
    articles = list(filter(None, (prefix, "第６条 " + _expiry(30), suffix)))
    passage = "b2" if prefix else "b1"
    proposal = rule(quote(passage, "失効する"))
    proposal.update(action=None, logic=None, modality="descriptive")
    inspection = _read(tmp_path, articles, [proposal])[passage]
    with pytest.raises(ValueError):
        approval_validity(inspection)


def test_timing_is_limited_to_asserted_unqualified_v15_text(provisions):
    for change in ({"status": "ambiguous"}, {"basis": "hypothesis"}, {"modality": "permitted"},
                   {"valid_from": "2020-01-01"}, {"valid_until": "2030-01-01"}):
        inspection = deepcopy(provisions["b3"])
        value = inspection["value"]
        next(c for c in value["claims"] if c["id"] == value["grounded_rule"]["claim_id"]).update(change)
        with pytest.raises(ValueError):
            approval_validity(inspection)
    for key in ("qualifiers", "scope", "condition_review", "condition_logic", "proposed_action"):
        inspection = deepcopy(provisions["b3"])
        inspection["value"]["grounded_rule"][key] = ["unresolved"]
        with pytest.raises(ValueError):
            approval_validity(inspection)
    inspection = deepcopy(provisions["b3"])
    inspection["value"]["author"] = "semantic-proposal/14 model:fixture"
    with pytest.raises(ValueError):
        approval_validity(inspection)


def _timed_actions(guards):
    rules, bindings, inspections, links = [], [], [], {}
    for kind, value in (("execution", True), ("deemed", True), ("revocation", False), ("permission", None)):
        links[kind] = len(rules)
        bindings.append({"edge_id": kind, "rule": {}, "facts": {}, "action_fact": "approved",
                         "explicit_fact": "explicit", "validity_rule": {}})
        action = {"status": "verified", "kind": kind, "value": value}
        rules.append({"grounded_rule": {"action": action}, "warnings": []})
        inspections.append({"value": {"source_records": []}})
    for alias, original, atom in guards:
        edge = f"read-{len(rules)}"
        links[edge] = len(rules)
        bindings.append({"edge_id": edge, "rule": {}, "facts": {"f": alias}})
        text = f"第２条 {original}の場合に限り、発行を許可する。"
        start = text.index(atom)
        span = {"node_id": edge, "exact": atom, "start": start, "end": start + len(atom)}
        node = {"id": "f", "operator": "fact", "quote": span}
        rules.append({"grounded_rule": {"condition_logic": {"nodes": [node]}}, "warnings": []})
        record = {"node_id": edge, "table": "evidence", "record": {"source_kind": "pdf", "text": text}}
        inspections.append({"value": {"source_records": [record]}})
    return resolve_actions(bindings, links, rules, inspections)


_ORDINARY = ("approved", "承認済み", "承認済み")
_EXPLICIT = ("explicit", "明示承認済み", "明示承認済み")


def test_effects_write_both_distinct_approval_roles():
    actions = _timed_actions([_ORDINARY, _EXPLICIT, ("verified", "本人確認済み", "本人確認済み")])
    assert all(a["explicit_fact"] == "explicit" for a in actions.values())
    assert {k: a["effects"] for k, a in actions.items()} == {
        "execution": {"approved": True, "explicit": True},
        "deemed": {"approved": True, "explicit": False},
        "revocation": {"approved": False, "explicit": False},
        "permission": {},
    }


@pytest.mark.parametrize("guards", [
    [_ORDINARY], [_EXPLICIT],
    [_ORDINARY, ("explicit", "本人確認済み", "本人確認済み")],
    [_ORDINARY, ("explicit", "特別明示承認済み", "明示承認済み")],
    [_EXPLICIT, ("approved", "明示承認済み", "承認済み")],
    [_EXPLICIT, ("approved", "承認済み仮登録", "承認済み")],
    [_EXPLICIT, ("approved", "承認済", "承認済")],
    [("explicit", "承認済み", "承認済み"), ("approved", "明示承認済み", "明示承認済み")],
    [_ORDINARY, _EXPLICIT, ("approved", "明示承認済み", "明示承認済み")],
    [_ORDINARY, _EXPLICIT, ("other", "明示承認済み", "明示承認済み")],
    [_ORDINARY, _EXPLICIT, ("other", "明示承認済み", "承認済み")],
    [_ORDINARY, _EXPLICIT, ("other", "承認済", "承認済")],
    [_ORDINARY, _EXPLICIT, ("other", "明示承認済", "明示承認済")],
    [_ORDINARY, _EXPLICIT, ("other", "明示承認済み", "済み")],
    [_ORDINARY, _EXPLICIT, ("other", "承\n認済み", "認済み")],
    [_ORDINARY, _EXPLICIT, ("other", "明示承認済み", "明示")],
    [_ORDINARY, _EXPLICIT, ("explicit", "本人確認済み", "本人確認済み")],
])
def test_partial_misbound_and_colliding_approval_roles_are_rejected(guards):
    with pytest.raises(ValueError):
        _timed_actions(guards)



@pytest.mark.parametrize("prefix,body,suffix,expected", [
    ("", "緊急時は、", "", "withheld"), ("", "休日は", "", "withheld"),
    ("", "受付後は", "", "withheld"), ("", "特別な場合は、", "", "withheld"),
    ("規約（案）", "", "", "withheld"), ("草案", "", "", "withheld"),
    ("", "", "（１）ただし、未成年者は対象外とする。", "withheld"),
    ("", "", "第01条 緊急時は承認できない。", "withheld"),
    ("", "承認者は、", "", "verified"), ("", "担当者Cは、", "", "verified"),
    ("", "", "第１条の２ 追加の記録を保存する。", "verified"),
])
def test_approval_must_come_from_a_complete_standalone_provision(tmp_path, prefix, body, suffix, expected):
    articles = list(filter(None, (prefix, f"第１条 {body}申請を承認する。", suffix, "第６条 " + _expiry(30))))
    passage = "b2" if prefix else "b1"
    proposal = dict(rule(quote(passage, "申請を承認する")), action="execution", logic=None, modality="required")
    expiry = f"b{len(articles)}"
    deadline = dict(rule(quote(expiry, "失効する")), action=None, logic=None, modality="descriptive")
    inspections = _read(tmp_path, articles, [proposal, deadline])
    assert inspections[passage]["value"]["grounded_rule"]["action"]["status"] == expected
    if not prefix:
        assert approval_validity(inspections[expiry])[0] == 30


def test_equivalent_kanji_and_decimal_articles_are_ambiguous(tmp_path):
    proposal = dict(rule(quote("b1", "失効する")), action=None, logic=None, modality="descriptive")
    inspection = _read(tmp_path, ["第百二十三条 " + _expiry(30), "第０１２３条 " + _expiry(3)], [proposal])["b1"]
    with pytest.raises(ValueError, match="unique"):
        approval_validity(inspection)
