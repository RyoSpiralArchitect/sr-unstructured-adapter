"""Keep a PDF list's lead statement and one item in each stored rule."""

import json
import sqlite3
from contextlib import closing

import pytest
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.grounded_rules import ENUMERATION_VERSION, RuleProposal, compile_rules
from sr_adapter.local_ontology import read_ontology_source, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_recovery import recover_ontology_ingestion
from sr_adapter.rule_passages import passages, pdf_enumerations, pdf_layout_quote
from test_grounded_rules import lookup, quote, rule, units


def test_one_enumerated_item_and_its_lead_survive_offline_recovery(tmp_path, monkeypatch):
    document, db = tmp_path / "rules.pdf", tmp_path / "rules.sqlite"
    pdf = Canvas(str(document))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    text = pdf.beginText(40, 760)
    text.setFont("HeiseiMin-W3", 12)
    for line in (
        "３） 期間",
        "期間は一年です。",
        "４） 対象",
        "以下の資料",
        "については、公開の対象外です。",
        "問い合わせは窓口まで。",
        "ア 紋章の資料",
        "イ 明示的に許諾された",
        "資料",
        "４） 別の定義",
        "ア 追加資料",
        "５） 準拠法",
        "ア 国内法に従う。",
    ):
        text.textLine(line)
    pdf.drawText(text)
    pdf.save()
    original = document.read_bytes()

    def propose(record):
        assert record["enumerations"] == [{
            "parent": "b2", "lead": "以下の資料\nについては、公開の対象外です。",
            "items": ["b3", "b4"],
        }]
        lead = quote("b2", "公開の対象外です")
        first = quote("b3", "紋章の資料")
        second = quote("b4", "許諾された 資料")
        condition = {"kind": "condition", **quote("b4", "明示的に許諾された")}
        return [
            rule(lead, subjects=[first]),
            rule(lead, condition, subjects=[second]),
            rule(lead, condition, subjects=[first]),  # Other item's condition.
            rule(lead, subjects=[first, second]),  # Two items in one claim.
            rule(lead, subjects=[quote("b6", "追加資料")]),  # Same section number at another position.
            rule(lead, subjects=[quote("b8", "国内法")]),  # Same kana under the next section.
            rule(quote("b2", "問い合わせは窓口まで"), subjects=[first]),  # Different sentence.
            rule(lead, details=[first]),  # Missing the item as a subject.
            rule(lead),  # Unbound lead.
            rule(quote("b2", "公開の対象外です。\n問い合わせは窓口まで。")),  # Target straddles the lead.
            rule(quote("b3", "紋章の資料"), details=[lead]),  # Reverse borrowing.
            rule(quote("b1", "期間は一年です"), subjects=[first]),  # Previous section.
            rule(quote("b5", "別の定義"), subjects=[quote("b6", "追加資料")]),  # No announcing sentence.
            rule(lead, subjects=[quote("b3", "ア")]),  # Marker alone does not name the subject.
            rule(lead, subjects=[quote("b3", " ")]),  # An item-space quote carries no subject text.
            rule(quote("b2", "問い合わせは窓口まで"), details=[lead]),  # Unbound detail from the lead.
        ]

    def interrupt(*args, **kwargs):
        raise ValueError("interrupt after response")

    with monkeypatch.context() as patch:
        patch.setattr("sr_adapter.ontology_ingest.render_semantic_proposal", interrupt)
        failed = ingest_ontology_source(document, db, proposal_version=ENUMERATION_VERSION, execute=True,
                                        adapter_id="fixture", complete=lambda wire: units(wire, propose))
    assert failed["stage"] == "semantics_validating"
    document.unlink()
    run = recover_ontology_ingestion(db, failed["run_id"])
    assert (run["status"], run["submitted_requests"], run["claim_count"], run["withheld_rule_count"]) == (
        "complete", 0, 2, 14,
    )
    first, = lookup(db, run, "紋章")
    second, = lookup(db, run, "許諾")
    assert first["reference"]["id"] != second["reference"]["id"]
    assert not lookup(db, run, "国内法") and not lookup(db, run, "追加資料")
    assert len(search_ontology(db, kind="claim", query="公開の対象外")["hits"]) == 2
    for inspected, item, label in ((first, "b3", "ア"), (second, "b4", "イ")):
        value = inspected["value"]
        result = value["grounded_rule"]
        assert result["enumeration"] == {"parent_passage": "b2", "item_passage": item}
        assert result["target"]["markers"] == ["４）"] and result["subjects"][0]["markers"] == ["４）", label]
        records = {source["node_id"]: source["record"] for source in value["source_records"]}
        for quoted in (result["target"], *result["subjects"], *result["qualifiers"]):
            span = quoted["source_span"]
            text = records[span["node_id"]]["text"]
            assert text[span["start"]:span["end"]] == span["exact"] == quoted["exact"]
        ref = inspected["reference"]
        raw = read_ontology_source(db, package_id=result["target"]["source_span"]["source_package_id"],
                                   **{key: ref[key] for key in ("name", "collection", "snapshot_id")})
        assert raw["data"] == original
    assert first["value"]["grounded_rule"]["qualifiers"] == []
    condition, = second["value"]["grounded_rule"]["qualifiers"]
    assert condition["passage"] == "b4"
    subject, = second["value"]["grounded_rule"]["subjects"]
    assert subject["exact"] == "許諾された\n資料"
    with closing(sqlite3.connect(db)) as connection:
        review = json.loads(connection.execute(
            "SELECT data FROM sro_files WHERE archive_id=? AND path='review.json'", (run["archive_id"],)
        ).fetchone()[0])
    assert [item["pointer"] for item in review["withheld_rules"]] == [f"/units/0/rules/{i}" for i in range(2, 16)]


def test_repeated_item_labels_and_ambiguous_intro_do_not_define_an_enumeration():
    text = ("４） 対象\n以下の資料については、公開の対象外です。\nア 一件目\nア 二件目\n"
            "５） 別の対象\n次の資料については、保管する。\n以下の資料については、再審査する。\nア 一件目\n")
    assert pdf_enumerations(passages({"source_kind": "pdf", "text": text}, "evidence")) == {}


def compile_pdf_rules(text, rules, *, nested=False):
    proposal = RuleProposal.model_validate({"units": [{"source_id": "s1", "rules": rules, "unresolved": ""}], "notes": []})
    result, withheld, _, _ = compile_rules(
        proposal, {"coverage_units": ["s1"], "records": [{"source_id": "s1", "package_id": "p1"}]},
        {"s1": {"record": {"source_kind": "pdf", "text": text}, "table": "evidence"}},
        allow_pdf_layout=True, legacy=False, enumerate_pdf=True, nested=nested,
    )
    return result["coverage"][0]["claim_ids"], [item["pointer"] for item in withheld]


@pytest.mark.parametrize("tail", [
    "ア 一件目\nア 二件目\n",
    "次の資料については、再審査する。\nア 一件目\nイ 二件目\n",
    "次の資料\n　については、再審査する。\nア 一件目\nイ 二件目\n",
    "",
])
def test_unresolved_items_withhold_lead_and_preserve_independent_rule(tail):
    text = "４） 対象\n以下の資料については、公開の対象外です。\n問い合わせは窓口まで。\n" + tail
    candidates = [rule(quote("b1", "公開の対象外です")), rule(quote("b1", "問い合わせは窓口まで"))]
    if tail:
        candidates.append(rule(quote("b1", "公開の対象外です"), subjects=[quote("b2", "一件目")]))
    if "再審査" in tail:
        candidates.append(rule(quote("b1", "再審査する")))
    claim_ids, withheld = compile_pdf_rules(text, candidates)
    assert claim_ids == ["s1-rule-2"]
    assert withheld == [f"/units/0/rules/{i}" for i in range(len(candidates)) if i != 1]


@pytest.mark.parametrize("nested", [False, True])
def test_unmarked_items_require_an_explicit_list_cue(nested):
    text = ("４） 定例会議\n次の定例会議については、開始時刻を前日までに通知する。\n"
            "次の各資料については、公開の対象外です。\n")
    claim_ids, withheld = compile_pdf_rules(text, [
        rule(quote("b1", "開始時刻を前日までに通知する")),
        rule(quote("b1", "公開の対象外です")),
    ], nested=nested)
    assert claim_ids == ["s1-rule-1"]
    assert withheld == ["/units/0/rules/1"]


@pytest.mark.parametrize("lead", [
    "以下の\nISO資料については、対象外とする。",
    "以下の資料  \r\n　については、対象外とする。",
    "以\n　下の資料については\n\t、対象外とする。",
])
def test_wrapped_lead_keeps_its_original_interval(lead):
    text = f"４） 対象\n{lead}\nア 一件目\nイ 二件目\n"
    blocks = passages({"source_kind": "pdf", "text": text}, "evidence")
    (start, end), items = pdf_enumerations(blocks)["b1"]
    assert text[start:end] == lead
    assert items == ["b2", "b3"]


def test_inline_numbered_lead_keeps_its_original_character_start():
    for marker in ("４）", "第４条", "（４）"):
        lead = "以下の資料については、対象外とする。"
        line = f"　{marker}  {lead}\n"
        text = line + "ア 第一の資料\nイ 第二の資料"
        blocks = passages({"source_kind": "pdf", "text": text}, "evidence")
        (start, end), items = pdf_enumerations(blocks)["b1"]
        assert start == line.index("以下の") and text[start:end] == lead
        assert items == ["b2", "b3"]


def test_pdf_line_space_policy_requires_a_unique_original_line_ending():
    assert pdf_layout_quote("許諾済\r\n資料", "許諾済 資料", 0) is None
    assert pdf_layout_quote("許諾済\r\n資料", "許諾済 資料", 0, allow_line_space=True) == ("許諾済\r\n資料", 0)
    for original in ("許諾済資料", "許諾済\t資料", "許諾済\n資料。許諾済\n資料"):
        assert pdf_layout_quote(original, "許諾済 資料", 0, allow_line_space=True) is None
