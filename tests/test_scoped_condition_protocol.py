"""Preserve wire and archive contracts while opting into v13 condition scope."""

from io import BytesIO

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.grounded_rules import LOGIC_VERSION, SCOPED_LOGIC_VERSION
from sr_adapter.local_ontology import evaluate_ontology_claim, import_ontology
from sr_adapter.ontology_ingest import _source_bundle
from sr_adapter.relation_dataset_store import _save_snapshot
from sr_adapter.semantic_proposals import proposal_request, render_semantic_proposal, verify_semantic_proposal
from test_grounded_rules import lookup, quote, rule, units
from test_pdf_condition_logic import guard, stated


def test_explicit_condition_scope_roundtrips_under_its_version(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    expression = "（写真撮影申請ありまたは館内配信申請あり）が成立しない"
    condition = f"条件「{expression}」を満たす場合に限り"
    target = "資料の館外貸出を許可する"
    lines.textLine(f"第１条 {condition}、{target}。")
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "policy.pdf", tmp_path)
    legacy_request = proposal_request(inputs, model="fixture", version=LOGIC_VERSION)
    scoped_request = proposal_request(inputs, model="fixture", version=SCOPED_LOGIC_VERSION)
    assert scoped_request["text"] == legacy_request["text"]
    assert scoped_request["input"][1] == legacy_request["input"][1]
    assert scoped_request["input"][0] != legacy_request["input"][0]

    formula = guard(0, "写真撮影申請あり", "館内配信申請あり", operator="or")
    formula["formulas"].append({"id": "none", "operator": "not", "operands": ["g"]})
    formula["root"] = "none"
    proposed = dict(rule(quote("b1", target), stated("condition", "b1", expression)), logic=[formula])
    response = units(scoped_request, lambda _: [proposed])
    for version in (LOGIC_VERSION, SCOPED_LOGIC_VERSION):
        manifest, files = render_semantic_proposal(inputs, model="fixture", response=response, version=version)
        folder = tmp_path / f"v{version}"
        _save_snapshot(folder, files, manifest)
        assert verify_semantic_proposal(folder) == (manifest, files)

        db = tmp_path / f"v{version}.sqlite"
        run = import_ontology(folder, db)
        inspection, = lookup(db, run, "")
        ref = {k: v for k, v in inspection["reference"].items() if k != "kind"}
        logic = inspection["value"]["grounded_rule"].get("condition_logic")
        if version == LOGIC_VERSION:
            assert logic is None
            assert evaluate_ontology_claim(db, **ref, facts={})["applicability"] == "unavailable"
            continue
        guarded = next(node for node in logic["nodes"] if node["id"] == logic["requires"])
        assert guarded["quote"]["exact"] == condition
        facts = {node["id"]: False for node in logic["nodes"] if node["operator"] == "fact"}
        assert len(facts) == 2
        assert evaluate_ontology_claim(db, **ref, facts=facts)["applicability"] == "applies"
        assert evaluate_ontology_claim(db, **ref, facts={})["applicability"] == "undetermined"
