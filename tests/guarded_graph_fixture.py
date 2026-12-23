"""Offline v14 rulebook for testing graph routes across pinned document versions."""

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.grounded_rules import BOUNDARY_LOGIC_VERSION
from sr_adapter.local_ontology import inspect_ontology, search_ontology
from sr_adapter.ontology_ingest import ingest_ontology_source
from test_grounded_rules import quote, rule, units
from test_pdf_condition_logic import guard, stated


_ARTICLES = (
    "第１条 承認済みの場合に限り、撮影を許可する。ただし凍結中は対象外。",
    "第２条 特別承認済みの場合に限り、撮影を許可する。",
    "第３条 申請済みの場合に限り、撮影を許可する。ただし点検中は対象外。",
    "第４条 停止中の場合に限り、撮影を禁止する。",
)
_KEYS = {"b1": "ordinary", "b2": "special", "b3": "held", "b4": "prohibited"}


def _propose(_record):
    rules = []
    for passage, fact in zip(_KEYS, ("承認済み", "特別承認済み", "申請済み", "停止中"), strict=True):
        target = "撮影を禁止する" if passage == "b4" else "撮影を許可する"
        qualifiers = [stated("condition", passage, fact + "の場合に限り")]
        logic = [guard(0, fact)]
        # Deliberately omit article 3's exception to exercise the v14 review path.
        if passage == "b1":
            qualifiers.append(stated("exception", passage, "ただし凍結中は対象外"))
            logic.append(guard(1, "凍結中"))
        proposed = rule(quote(passage, target), *qualifiers)
        proposed.update(summary=target, logic=logic)
        if passage == "b4":
            proposed["modality"] = "prohibited"
        rules.append(proposed)
    return rules


def _write_pdf(path, articles, expected_snapshot=None):
    pdf = Canvas(str(path), invariant=1)
    # A replacement has distinct source bytes while preserving all article wording.
    pdf.setSubject("Synthetic rulebook revision " + (expected_snapshot or "initial"))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12, leading=22)
    for article in articles:
        lines.textLine(article)
    pdf.drawText(lines)
    pdf.save()


def make_rules(tmp_path, db, *, name="rules.pdf", collection="default", expected_snapshot=None):
    """Return the committed receipt, pinned claim references and exact quote → fact ID maps."""
    path = tmp_path / (name if name.lower().endswith(".pdf") else name + ".pdf")
    _write_pdf(path, _ARTICLES, expected_snapshot)
    receipt = ingest_ontology_source(
        path, db, collection=collection, name=name, expected_snapshot=expected_snapshot,
        proposal_version=BOUNDARY_LOGIC_VERSION, execute=True, adapter_id="guarded-graph-fixture",
        complete=lambda wire: units(wire, _propose),
    )
    assert receipt["status"] == "complete" and receipt["claim_count"] == 4, receipt
    claims = search_ontology(db, collection=collection, name=name, snapshot_id=receipt["snapshot_id"], kind="claim")
    references, facts = {}, {}
    for hit in claims["hits"]:
        view = inspect_ontology(db, **hit["reference"])
        grounded = view["value"]["grounded_rule"]
        key = _KEYS[grounded["target"]["passage"]]
        references[key] = view["reference"]
        nodes = grounded.get("condition_logic", {}).get("nodes", [])
        facts[key] = {n["quote"]["exact"]: n["id"] for n in nodes if n["operator"] == "fact"}
        if key == "held":
            assert not nodes and grounded["condition_review"]["code"] == "missing_exclusion"
    assert {key: set(index) for key, index in facts.items()} == {
        "ordinary": {"承認済み", "凍結中"}, "special": {"特別承認済み"}, "held": set(), "prohibited": {"停止中"},
    }
    return receipt, references, facts


def make_review_rule(tmp_path, db, outcome, *, condition="承認済み", target=None):
    """A proposed permission quotes the first action, ignoring polarity and later restrictions."""
    path = tmp_path / "candidate.pdf"
    _write_pdf(path, ["第１条 " + condition + "の場合に限り、" + outcome])
    target = target or outcome.split("。", 1)[0]
    proposed = rule(quote("b1", target), stated("condition", "b1", condition + "の場合に限り"))
    proposed.update(summary="撮影を許可する", logic=[guard(0, condition)])
    receipt = ingest_ontology_source(
        path, db, proposal_version=BOUNDARY_LOGIC_VERSION, execute=True, adapter_id="guarded-route-review",
        complete=lambda wire: units(wire, lambda _: [proposed]),
    )
    assert receipt["status"] == "complete", receipt
    item, = search_ontology(db, name=path.name, snapshot_id=receipt["snapshot_id"], kind="claim")["hits"]
    value = inspect_ontology(db, **item["reference"])["value"]
    assert value["claims"][0]["modality"] == "permitted" and value["claims"][0]["status"] == "asserted"
    logic = value["grounded_rule"]["condition_logic"]
    approval, = [n for n in logic["nodes"] if n["operator"] == "fact"]
    assert approval["quote"]["exact"] == condition
    return item["reference"], approval["id"]
