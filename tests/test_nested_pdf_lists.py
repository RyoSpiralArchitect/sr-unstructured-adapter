"""A terminal item inherits only the introducing statements on its verified path."""

import json
import sqlite3
from contextlib import closing

import pytest
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.grounded_rules import NESTED_ENUMERATION_VERSION
from sr_adapter.local_ontology import search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.rule_passages import passages, pdf_enumerations
from test_grounded_rules import lookup, quote, rule, units


@pytest.mark.parametrize("draft_quote, proposed_modality, repeated_draft", [
    ("", "permitted", False),
    ("このアの運用は現時点では案である。", "permitted", False),
    ("このアの運用は現時点では案で\nある。", "permitted", False),
    ("", "permitted", True),
    ("", "required", True),
    ("", "prohibited", True),
])
def test_nested_list_keeps_the_parent_and_intermediate_scopes_in_sqlite(
    tmp_path, draft_quote, proposed_modality, repeated_draft,
):
    pdf_path, db = tmp_path / "nested.pdf", tmp_path / "db"
    canvas = Canvas(str(pdf_path))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    text = canvas.beginText(40, 760)
    text.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 以下の資料については、閲覧を許可する。",
        "台帳を保管する。",
        "（１）以下の資料については、平日に限る。",
        "ア 青の資料。このアの運用は現時点では案で",
        "ある。このイの運用は現在は案である。"
        + ("このアの運用は現在は未承認である。" if repeated_draft else ""),
        "イ 白の資料。「このイの運用は現時点では案である」と誤記されている。",
        "（２）以下の資料については、休日に限る。",
        "ア 赤の資料",
        "イ 緑の資料",
        "第２条 返却時刻を記録する。",
    ):
        text.textLine(line)
    canvas.drawText(text)
    canvas.save()

    def propose(record):
        assert [(e["parent"], e["items"]) for e in record["enumerations"]] == [
            ("b1", ["b2", "b5"]), ("b2", ["b3", "b4"]), ("b5", ["b6", "b7"]),
        ]
        action = quote("b1", "閲覧を許可する")
        independent = quote("b1", "台帳を保管する")
        a, b = quote("b3", "青の資料"), quote("b6", "赤の資料")
        wrong_day = {"kind": "condition", **quote("b5", "休日に限る")}
        middle = quote("b2", "平日に限る")
        supplied = [{"kind": "status", **quote("b3", draft_quote)}] if draft_quote else []
        return [
            # Inherited scope survives even when unquoted by the model. An item
            # explicitly stated to be a draft is outside the permission filter.
            rule(action, *supplied, subjects=[a]) | {"modality": proposed_modality},
            rule(action, subjects=[b]),
            rule(independent),
            rule(action, wrong_day, subjects=[a]),  # Sibling branch.
            rule(action, subjects=[a, b]),  # Multiple leaves.
            rule(middle, subjects=[a]),  # Missing the root action.
            rule(independent, subjects=[a]),  # Beside the root lead.
            rule(independent, {"kind": "condition", **quote("b1", "以下の資料については")}),
            rule(action, subjects=[quote("b2", "平日に限る")]),  # Middle-only citation.
            rule(a),  # Isolated listed item.
            rule(action, subjects=[quote("b8", "返却時刻")]),  # Neighboring article.
            rule(action, {"kind": "status", **quote("b3", "このイの運用は現在は案である。")}, subjects=[a]),
            rule(action, {"kind": "status", **quote("b4", "このイの運用は現時点では案である")}, subjects=[quote("b4", "白の資料")]),
            rule(action, subjects=[quote("b4", "白の資料")]),  # Reported wording does not qualify this rule.
        ]

    run = ingest_ontology_source(pdf_path, db, proposal_version=NESTED_ENUMERATION_VERSION,
                                 execute=True, adapter_id="fixture", complete=lambda wire: units(wire, propose))
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("complete", 4, 10)
    scope = {"collection": "default", "name": run["name"], "snapshot_id": run["snapshot_id"], "kind": "claim"}
    for phrase, own, middle, leaf in (("青の資料", "平日", "b2", "b3"), ("赤の資料", "休日", "b5", "b6")):
        result, = lookup(db, run, phrase)
        value = result["value"]
        rule_view = value["grounded_rule"]
        assert rule_view["enumeration"]["path"] == ["b1", middle, leaf]
        outer, inherited = rule_view["scope"]
        assert outer["exact"] == "以下の資料については、閲覧を許可する。"
        assert inherited["passage"] == middle and f"{own}に限る" in inherited["exact"]
        record, = value["source_records"]
        for quote_view in (outer, inherited):
            span = quote_view["source_span"]
            assert record["record"]["text"][span["start"]:span["end"]] == quote_view["exact"]
        assert result["reference"] in [h["reference"] for h in search_ontology(db, **scope, query=f"{own}に限る")["hits"]]
    independent, = lookup(db, run, "台帳を保管する")
    assert "scope" not in independent["value"]["grounded_rule"]
    permitted = search_ontology(db, **scope, query="閲覧を許可する", modality="permitted")["hits"]
    hypothetical, = search_ontology(db, **scope, query="閲覧を許可する", modality="hypothetical")["hits"]
    assert {h["id"] for h in permitted} == {"s2-rule-2", "s2-rule-14"} and hypothetical["id"] == "s2-rule-1"
    assert not search_ontology(db, **scope, query="閲覧を許可する", modality="prohibited")["hits"]
    drafted, = lookup(db, run, "青の資料")
    q, = drafted["value"]["grounded_rule"]["qualifiers"]
    assert q["kind"] == "status" and q["exact"] == "このアの運用は現時点では案で\nある。"
    with closing(sqlite3.connect(db)) as connection:
        review = json.loads(connection.execute(
            "SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'", (run["archive_id"],)
        ).fetchone()[0])
    assert [x["pointer"] for x in review["withheld_rules"]] == [f"/units/0/rules/{i}" for i in range(3, 13)]
    assert [x["reason"] for x in review["withheld_rules"][-2:]] == [
        "Draft statement explicitly names a different item", "Draft quotation is outside an asserted item sentence"]
    draft, = review["draft_scope_matches"]
    assert draft["rule_id"] == hypothetical["id"] and draft["proposed_modality"] == proposed_modality


def test_nested_group_uses_block_identity_and_keeps_ambiguous_branch_unresolved():
    text = ("第１条 以下の資料については、許可する。\n"
            "（１）以下の資料については、平日に限る。\nア 甲\nア 乙\n"
            "第１条 以下の資料については、別途確認する。\n"
            "（１）以下の資料については、休日に限る。\nア 丙\n")
    blocks = passages({"source_kind": "pdf", "text": text}, "evidence")
    groups = pdf_enumerations(blocks, nested=True)
    assert {parent: items for parent, (_, items) in groups.items()} == {
        "b1": ["b2"], "b2": [], "b5": ["b6"], "b6": ["b7"],
    }


def test_missing_members_leave_their_introducing_statements_unresolved(tmp_path):
    pdf_path, db = tmp_path / "missing-members.pdf", tmp_path / "db"
    canvas = Canvas(str(pdf_path))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    text = canvas.beginText(40, 760)
    text.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 以下の資料については、閲覧を許可する。",
        "台帳を保管する。",
        "（１）以下の資料については、平日に限る。",
        "（２）以下の資料については、休日に限る。",
        "ア 赤の資料",
        "第２条 以下の資料については、館外搬出を許可する。",
        "第３条 以下の資料については、複製を許可する。",
        "次の資料については、廃棄を許可する。",
        "申請書を保管する。",
        "ア 青の資料",
    ):
        text.textLine(line)
    canvas.drawText(text)
    canvas.save()

    def propose(record):
        assert [(item["parent"], item["items"]) for item in record["enumerations"]] == [
            ("b1", ["b2", "b3"]), ("b2", []), ("b3", ["b4"]), ("b5", []), ("b6", []),
        ]
        action = quote("b1", "閲覧を許可する")
        return [
            rule(action, subjects=[quote("b2", "以下の資料")]),
            rule(quote("b2", "平日に限る")),
            rule(quote("b5", "館外搬出を許可する")),
            rule(action, subjects=[quote("b4", "赤の資料")]),
            rule(action, subjects=[quote("b4", "ア")]),
            rule(quote("b1", "台帳を保管する")),
            rule(quote("b6", "複製を許可する")),
            rule(quote("b6", "申請書を保管する")),
            rule(quote("b6", "申請書を保管する"), {"kind": "condition", **quote("b6", "次の資料については")}),
        ]

    run = ingest_ontology_source(pdf_path, db, proposal_version=NESTED_ENUMERATION_VERSION,
                                 execute=True, adapter_id="fixture", complete=lambda wire: units(wire, propose))
    assert (run["status"], run["claim_count"], run["withheld_rule_count"]) == ("complete", 3, 6)
    surviving, = lookup(db, run, "赤の資料")
    assert surviving["value"]["grounded_rule"]["enumeration"]["path"] == ["b1", "b3", "b4"]
    independent, = lookup(db, run, "台帳を保管する")
    assert "scope" not in independent["value"]["grounded_rule"]
    other_independent, = lookup(db, run, "申請書を保管する")
    assert "scope" not in other_independent["value"]["grounded_rule"]
    assert not lookup(db, run, "館外搬出を許可する")
    assert not lookup(db, run, "複製を許可する")


def test_ambiguous_child_hierarchies_keep_their_physical_members_for_validation():
    text = ("第１条 以下の資料については、許可する。\n"
            "（１）以下の資料については、平日に限る。\n"
            "次の資料については、月末に限る。\nア 甲\n"
            "第２条 以下の資料については、確認する。\n"
            "（１）以下の資料については、平日に限る。\nア 乙\n"
            "（１）以下の資料については、休日に限る。\nア 丙\n"
            "第３条 以下の資料については、照合する。\n（１）区分\nア 丁\n")
    blocks = passages({"source_kind": "pdf", "text": text}, "evidence")
    unresolved = set()
    groups = pdf_enumerations(blocks, nested=True, unresolved_items=unresolved)
    assert groups["b1"][1] == ["b2"] and groups["b2"] == (None, [])
    assert groups["b4"][1] == [] and groups["b9"][1] == ["b10"] and groups["b10"] == (None, [])
    assert unresolved == {"b3", "b5", "b6", "b7", "b8", "b11"}
