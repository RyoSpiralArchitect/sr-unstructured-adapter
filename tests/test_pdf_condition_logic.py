"""Evaluate guarded PDF rules with exact fact IDs and original span readback."""

from contextlib import closing
import json
import sqlite3

import pytest
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.cli import main
from sr_adapter.condition_logic import LOGIC_VERSION, SCOPED_LOGIC_VERSION
from sr_adapter.local_ontology import evaluate_ontology_claim
from sr_adapter.ontology_ingest import ingest_ontology_source
from test_grounded_rules import lookup, quote, rule, units


def guard(index, *quoted, operator=None):
    facts = [{"id": f"f{i}", "label": exact, "exact": exact, "occurrence": 0}
             for i, exact in enumerate(quoted, 1)]
    groups = [{"id": "g", "operator": operator, "operands": [f["id"] for f in facts]}] if operator else []
    return {"qualifier_index": index, "facts": facts, "formulas": groups, "root": "g" if operator else "f1"}


def stated(kind, passage, text):
    return {"kind": kind, **quote(passage, text)}


def test_pdf_logic_roundtrip_and_three_valued_evaluation(tmp_path, capsys):
    path, db = tmp_path / "conditions.pdf", tmp_path / "ontology.sqlite"
    pdf = Canvas(str(path))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    text = pdf.beginText(40, 760)
    text.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 以下の記録については、持出を許可する。",
        "（１）以下の記録については、平日に限る。",
        "ア 甲と乙の両方が承認した記録。ただし凍結中は除外する。",
        "イ 写真または配信用の記録。このイの運用は現時点では案である。",
        "第２条 受領を記録する。",
    ):
        text.textLine(line)
    pdf.drawText(text)
    pdf.save()

    def propose(record):
        action = quote("b1", "持出を許可する")
        branch = stated("condition", "b2", "平日に限る")
        approval = stated("condition", "b3", "甲と乙の両方が承認した")
        exception = stated("exception", "b3", "凍結中は除外する")
        alternative = stated("condition", "b4", "写真または配信用")
        both = rule(action, branch, approval, exception, subjects=[quote("b3", "甲と乙の両方が承認した記録")])
        both["logic"] = [guard(0, "平日"), guard(1, "甲", "乙", operator="and"), guard(2, "凍結中")]
        draft = rule(action, branch, alternative, subjects=[quote("b4", "写真または配信用の記録")])
        draft["logic"] = [guard(0, "平日"), guard(1, "写真", "配信", operator="or")]
        missing = {**both, "summary": "例外なし", "logic": both["logic"][:-1]}
        split = rule(action, branch, stated("condition", "b4", "写真"), stated("condition", "b4", "配信"),
                     subjects=draft["subjects"])
        split["logic"] = [guard(0, "平日"), guard(1, "写真"), guard(2, "配信")]
        dropped = {**both, "summary": "除外を落とした", "qualifiers": both["qualifiers"][:-1], "logic": both["logic"][:-1]}
        weakened = guard(1, "甲", "乙", operator="and")
        weakened["formulas"].append({"id": "loose", "operator": "or", "operands": ["f1", "g"]})
        weakened["root"] = "loose"
        wrong_and = {**both, "logic": [both["logic"][0], weakened, both["logic"][2]]}
        wrong_exception = {**both, "logic": [*both["logic"][:-1], guard(2, "凍結中", operator="not")]}
        partial = {**both, "logic": [guard(0, "平"), *both["logic"][1:]]}
        wrong_alternative = {**draft, "logic": [draft["logic"][0], guard(1, "写", "真", operator="or")]}
        return [both, draft, missing, split, dict(rule(quote("b5", "受領を記録する")), logic=None),
                dropped, wrong_and, wrong_exception, partial, wrong_alternative]

    run = ingest_ontology_source(path, db, proposal_version=LOGIC_VERSION,
                                 execute=True, complete=lambda wire: units(wire, propose), adapter_id="fixture")
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("complete", 10, 0), run
    path.unlink()
    rules = {hit["reference"]["id"]: hit for hit in lookup(db, run, "")}

    def assessment(n, facts):
        ref = dict(rules[f"s2-rule-{n}"]["reference"])
        del ref["kind"]
        return evaluate_ontology_claim(db, **ref, facts=facts)

    def fact_ids(n):
        value = rules[f"s2-rule-{n}"]["value"]
        logic = value["grounded_rule"]["condition_logic"]
        source, = value["source_records"]
        for node in logic["nodes"]:
            if "quote" in node:
                span = node["quote"]
                assert node["quote"]["node_id"] == source["node_id"]
                assert source["record"]["text"][span["start"]:span["end"]] == span["exact"]
        return {n["label"]: n["id"] for n in logic["nodes"] if n["operator"] == "fact"}

    weekday, first, second, frozen = (fact_ids(1)[key] for key in ("平日", "甲", "乙", "凍結中"))
    assert assessment(1, {weekday: True, first: True, second: True, frozen: False})["applicability"] == "applies"
    assert assessment(1, {weekday: True, first: True, second: False, frozen: False})["condition_result"] is False
    assert assessment(1, {weekday: True, first: True, frozen: False})["applicability"] == "undetermined"
    assert assessment(1, {frozen: True})["applicability"] == "does_not_apply"
    day, photograph, streaming = (fact_ids(2)[key] for key in ("平日", "写真", "配信"))
    for picture, stream in ((True, False), (False, True), (True, True), (True, None)):
        result = assessment(2, {day: True, photograph: picture, streaming: stream})
        assert result["condition_result"] is True and result["applicability"] == "hypothetical"
    assert assessment(2, {day: True, photograph: False})["condition_result"] is None
    with pytest.raises(ValueError, match="this claim's fact IDs"):
        assessment(1, {photograph: True})
    with pytest.raises(ValueError, match="true, false or null"):
        assessment(1, {weekday: 1})
    assert all(assessment(i, {})["applicability"] == "unavailable" for i in range(3, 11))
    with closing(sqlite3.connect(db)) as connection:
        review = json.loads(connection.execute(
            "SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'", (run["archive_id"],)
        ).fetchone()[0])
    assert [finding["rule_id"] for finding in review["logic_findings"]] == [
        "s2-rule-3", "s2-rule-4", "s2-rule-6", "s2-rule-7", "s2-rule-8", "s2-rule-9", "s2-rule-10",
    ]
    assert "exclusion is missing" in review["logic_findings"][2]["reason"]
    assert "reuse a fact" in review["logic_findings"][3]["reason"]
    assert "Negation" in review["logic_findings"][4]["reason"]
    assert "fragment" in review["logic_findings"][5]["reason"]
    assert "alternative after" in review["logic_findings"][6]["reason"]
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({frozen: True}), encoding="utf-8")
    assert main(["knowledge", "ontology", "evaluate", "--database", str(db), "--snapshot-id", run["snapshot_id"],
                 "--name", run["name"], "--id", "s2-rule-1", "--facts", str(facts)]) == 0
    assert json.loads(capsys.readouterr().out)["applicability"] == "does_not_apply"


def test_pdf_logic_requires_every_conjunct_and_exclusion_in_a_standalone_provision(tmp_path):
    path, db = tmp_path / "policy.pdf", tmp_path / "policy.sqlite"
    pdf = Canvas(str(path))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    lines.textLine("第１条 甲かつ乙かつ丙を満たす場合に持出を許可する。ただし凍結中は対象外。")
    pdf.drawText(lines)
    pdf.save()

    def propose(_):
        target = quote("b1", "持出を許可する")
        requirement = stated("condition", "b1", "甲かつ乙かつ丙")
        exception = stated("exception", "b1", "凍結中は対象外")
        complete = guard(0, "甲", "乙", "丙", operator="and")
        exclusion = guard(1, "凍結中")
        return [
            dict(rule(target, requirement, exception), logic=[complete, exclusion]),
            dict(rule(target, requirement, exception), logic=[guard(0, "甲", "乙", operator="and"), exclusion]),
            dict(rule(target, requirement), logic=[complete]),
        ]

    run = ingest_ontology_source(path, db, proposal_version=LOGIC_VERSION,
                                 execute=True, complete=lambda wire: units(wire, propose), adapter_id="fixture")
    value = {hit["reference"]["id"]: hit["value"]["grounded_rule"] for hit in lookup(db, run, "")}
    assert len(value) == 3 and "condition_logic" in value["s2-rule-1"]
    assert all("condition_logic" not in value[id] for id in ("s2-rule-2", "s2-rule-3"))
    with closing(sqlite3.connect(db)) as connection:
        review = json.loads(connection.execute(
            "SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'", (run["archive_id"],)
        ).fetchone()[0])
    assert [f["reason"] for f in review["logic_findings"]] == [
        "A conjunct after a connective is missing", "An explicit item or provision exclusion is missing from the formula",
    ]


def test_pdf_logic_checks_cues_on_the_selected_path_and_in_standalone_rules(tmp_path):
    path, db = tmp_path / "policy.pdf", tmp_path / "policy.sqlite"
    pdf = Canvas(str(path))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 以下の記録については、甲または乙の確認を得て監査期間に限り閲覧および複写を許可する。",
        "別の記録は週末のみ保存する。",
        "（１）以下の記録については、平日かつ開館中に限るが、返却待ちは対象外。",
        "ア 承認済みの記録。利用は予約済みに限る。凍結中は対象外。",
        "イ 研究中または展示中の記録。",
        "第２条 監査期間に限り閲覧を許可する。凍結中は適用外。",
        "第３条 平日に限り申請書は公開の対象外です。",
        "第４条 平日に限り申請書は公開の対象外です。凍結中は適用外。",
        "第５条 平日に限り、甲または乙が承認した場合に持出を許可する。",
        "第６条 平日に限り持出を許可する。ただし、凍結中は対象外の扱いとする。",
        "第７条 以下の記録については、監査期間に限り甲または乙が承認した場合に閲覧を許可する。",
        "ア 電子記録。",
    ):
        lines.textLine(line)
    pdf.drawText(lines)
    pdf.save()

    def propose(_):
        requirements = [
            (stated("condition", "b1", "甲または乙の確認"), ("甲", "乙"), "or"),
            (stated("condition", "b1", "監査期間に限り"), ("監査期間",), None),
            (stated("condition", "b2", "平日かつ開館中に限る"), ("平日", "開館中"), "and"),
            (stated("exception", "b2", "返却待ちは対象外"), ("返却待ち",), None),
            (stated("condition", "b3", "予約済みに限る"), ("予約済み",), None),
            (stated("exception", "b3", "凍結中は対象外"), ("凍結中",), None),
        ]

        def proposal(target, qualifiers, subjects=()):
            return dict(rule(target, *(q for q, _, _ in qualifiers), subjects=subjects),
                        logic=[guard(i, *facts, operator=operator) for i, (_, facts, operator) in enumerate(qualifiers)])

        target = quote("b1", "閲覧および複写を許可する")
        subject = [quote("b3", "承認済みの記録")]
        standalone = [(stated("condition", "b5", "監査期間に限り"), ("監査期間",), None)]
        complete = proposal(target, requirements, subject)
        omissions = [proposal(target, requirements[:i] + requirements[i + 1:], subject) for i in (0, 1, 3, 4, 5)]
        broad = quote("b1", "甲または乙の確認を得て監査期間に限り閲覧および複写を許可する")
        prohibition = [
            dict(proposal(quote(block, action), [(stated("condition", block, "平日に限り"), ("平日",), None)]),
                 modality="prohibited")
            for block, action in (("b6", "公開の対象外です"), ("b7", "公開の対象外です。凍結中は適用外"))
        ]
        return [complete, *omissions, proposal(broad, requirements[1:], subject),
                proposal(quote("b5", "閲覧を許可する"), standalone), *prohibition,
                proposal(quote("b8", "甲または乙が承認した場合に持出を許可する"),
                         [(stated("condition", "b8", "平日に限り"), ("平日",), None)]),
                proposal(quote("b9", "持出を許可する"),
                         [(stated("condition", "b9", "平日に限り"), ("平日",), None)]),
                proposal(quote("b10", "甲または乙が承認した場合に閲覧を許可する"),
                         [(stated("condition", "b10", "監査期間に限り"), ("監査期間",), None)],
                         [quote("b11", "電子記録")])]

    run = ingest_ontology_source(path, db, proposal_version=LOGIC_VERSION,
                                 execute=True, complete=lambda wire: units(wire, propose), adapter_id="fixture")
    hits = lookup(db, run, "")
    assert len(hits) == 13
    for hit in hits:
        ref = hit["reference"].copy()
        del ref["kind"]
        logic = hit["value"]["grounded_rule"].get("condition_logic")
        expected_facts = {"s2-rule-1": 8, "s2-rule-9": 1}.get(ref["id"])
        if expected_facts is None:
            assert logic is None
            assert evaluate_ontology_claim(db, **ref, facts={})["applicability"] == "unavailable"
            continue
        facts = {node["id"]: node["label"] not in ("返却待ち", "凍結中") for node in logic["nodes"]
                 if node["operator"] == "fact"}
        assert len(facts) == expected_facts
        assert evaluate_ontology_claim(db, **ref, facts=facts)["applicability"] == "applies"
    with closing(sqlite3.connect(db)) as connection:
        review = json.loads(connection.execute(
            "SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'", (run["archive_id"],)
        ).fetchone()[0])
    assert [f["reason"] for f in review["logic_findings"]] == [
        "An explicit connective in the item is missing from the formula",
        "An explicit scope limit is missing from the formula",
        "An explicit item or provision exclusion is missing from the formula",
        "An explicit scope limit is missing from the formula",
        "An explicit item or provision exclusion is missing from the formula",
        "An explicit connective in the item is missing from the formula",
        "An explicit item or provision exclusion is missing from the formula",
        "An explicit item or provision exclusion is missing from the formula",
        "An explicit connective in the item is missing from the formula",
        "An explicit item or provision exclusion is missing from the formula",
        "An explicit connective in the item is missing from the formula",
    ]


def test_scoped_logic_withholds_wrong_groups_split_conditions_and_negated_limits(tmp_path):
    source, db = tmp_path / "scope.pdf", tmp_path / "scope.sqlite"
    pdf = Canvas(str(source))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 条件「（甲または乙）かつ丙」を満たす場合に限り、撮影を許可する。",
        "第２条 条件「甲または乙かつ丙」を満たす場合に限り、撮影を許可する。",
        "第３条 条件「甲または乙」を満たす場合に限りません。撮影を許可する。",
        "第４条 甲または乙の場合に限り、撮影を許可する。",
        "第５条 甲かつ乙並びに丙で撮影を許可する。",
        "第６条 条件「甲または乙」を満たす場合に限るものではありません。撮影を許可する。",
        "第７条 甲∨乙∧丙に限り、撮影を許可する。",
        "第８条 条件「（甲∨乙）∧丙」を満たす場合に限り、撮影を許可する。",
    ):
        lines.textLine(line)
    pdf.drawText(lines)
    pdf.save()

    def propose(_):
        grouped = guard(0, "甲", "乙", "丙", operator="or")
        grouped["formulas"] = [
            {"id": "inner", "operator": "or", "operands": ["f1", "f2"]},
            {"id": "g", "operator": "and", "operands": ["inner", "f3"]},
        ]
        grouped["facts"][0]["label"] = "甲ではない"
        reversed_group = {**grouped, "formulas": [
            {"id": "inner", "operator": "and", "operands": ["f2", "f3"]},
            {"id": "g", "operator": "or", "operands": ["f1", "inner"]},
        ]}

        def proposal(block, expression, *guards):
            expressions = (expression,) if isinstance(expression, str) else expression
            return dict(rule(quote(block, "撮影を許可する"), *(stated("condition", block, part) for part in expressions)),
                        logic=list(guards))

        return [
            proposal("b1", "（甲または乙）かつ丙", grouped),
            proposal("b1", "（甲または乙）かつ丙", reversed_group),
            proposal("b1", ("（甲または乙）", "丙"), guard(0, "甲", "乙", operator="or"), guard(1, "丙")),
            proposal("b2", "甲または乙かつ丙", reversed_group),
            proposal("b3", "甲または乙", guard(0, "甲", "乙", operator="or")),
            proposal("b4", "甲または乙", guard(0, "甲", "乙", operator="or")),
            proposal("b5", "甲かつ乙並びに丙", guard(0, "甲", "乙", operator="and")),
            proposal("b6", "甲または乙", guard(0, "甲", "乙", operator="or")),
            proposal("b7", "甲∨乙∧丙に限り", guard(0, "甲∨乙∧丙")),
            proposal("b8", "（甲∨乙）∧丙", grouped),
        ]

    receipt = ingest_ontology_source(source, db, proposal_version=SCOPED_LOGIC_VERSION,
                                     execute=True, complete=lambda wire: units(wire, propose), adapter_id="fixture")
    assert receipt["status"] == "complete" and receipt["claim_count"] == 10
    results = {hit["reference"]["id"]: hit for hit in lookup(db, receipt, "")}
    eligible = {"s2-rule-1": "条件「（甲または乙）かつ丙」を満たす場合に限り", "s2-rule-6": "甲または乙の場合に限り",
                "s2-rule-10": "条件「（甲∨乙）∧丙」を満たす場合に限り"}
    for id, hit in results.items():
        rule_value = hit["value"]["grounded_rule"]
        ref = {key: value for key, value in hit["reference"].items() if key != "kind"}
        logic = rule_value.get("condition_logic")
        if id not in eligible:
            assert logic is None and evaluate_ontology_claim(db, **ref, facts={})["applicability"] == "unavailable"
            continue
        outer = next(node for node in logic["nodes"] if node["id"] == logic["requires"])
        assert outer["quote"]["exact"] == rule_value["qualifiers"][0]["exact"] == eligible[id]
        facts = {node["id"]: True for node in logic["nodes"] if node["operator"] == "fact"}
        assert all(node["label"] == node["quote"]["exact"] for node in logic["nodes"] if node["operator"] == "fact")
        assert evaluate_ontology_claim(db, **ref, facts=facts)["applicability"] == "applies"
