"""Preserve wire and archive contracts while opting into v13 condition scope."""

from io import BytesIO

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.grounded_rules import BOUNDARY_LOGIC_VERSION, LOGIC_VERSION, SCOPED_LOGIC_VERSION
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


def test_boundary_logic_roundtrips_exclusive_choice_and_withheld_evidence(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    expression = "甲 XOR 乙"
    condition = f"条件「{expression}」を満たす場合に限り"
    target = "資料の館外貸出を許可する"
    lines.textLine(f"第１条 {condition}、{target}。")
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "boundary.pdf", tmp_path)
    scoped = proposal_request(inputs, model="fixture", version=SCOPED_LOGIC_VERSION)
    boundary = proposal_request(inputs, model="fixture", version=BOUNDARY_LOGIC_VERSION)

    def operators(request):
        schema = request["text"]["format"]["schema"]
        return {operator for definition in schema["$defs"].values()
                for operator in definition.get("properties", {}).get("operator", {}).get("enum", [])}

    assert operators(boundary) == operators(scoped) | {"xor"}
    assert boundary["input"][1] == scoped["input"][1]

    def propose(_):
        return [dict(rule(quote("b1", target), stated("condition", "b1", expression)),
                     logic=[guard(0, "甲", "乙", operator=operator)]) for operator in ("xor", "or")]

    response = units(boundary, propose)
    manifest, files = render_semantic_proposal(inputs, model="fixture", response=response, version=BOUNDARY_LOGIC_VERSION)
    folder = tmp_path / "boundary"
    _save_snapshot(folder, files, manifest)
    assert verify_semantic_proposal(folder) == (manifest, files)

    db = tmp_path / "boundary.sqlite"
    run = import_ontology(folder, db)
    claims = sorted(lookup(db, run, ""), key=lambda item: item["reference"]["id"])
    valid, rejected = claims
    for item in claims:
        assert item["value"]["grounded_rule"]["qualifiers"][0]["exact"] == condition
    ref = {k: v for k, v in valid["reference"].items() if k != "kind"}
    logic = valid["value"]["grounded_rule"]["condition_logic"]
    a, b = sorted(node["id"] for node in logic["nodes"] if node["operator"] == "fact")
    assert evaluate_ontology_claim(db, **ref, facts={a: True, b: False})["applicability"] == "applies"
    assert evaluate_ontology_claim(db, **ref, facts={a: True, b: True})["applicability"] == "does_not_apply"
    assert evaluate_ontology_claim(db, **ref, facts={a: True})["applicability"] == "undetermined"

    ref = {k: v for k, v in rejected["reference"].items() if k != "kind"}
    view = rejected["value"]
    review = view["grounded_rule"]["condition_review"]
    assert review["status"] == "withheld" and review["code"] and review["reason"]
    assert review["evidence"]
    records = {row["node_id"]: row["record"]["text"] for row in view["source_records"]}
    for quote_view in review["evidence"]:
        span = quote_view["source_span"]
        assert records[span["node_id"]][span["start"]:span["end"]] == span["exact"]
    evaluated = evaluate_ontology_claim(db, **ref, facts={})
    assert evaluated["applicability"] == "unavailable" and evaluated["condition_review"] == review


def test_boundary_logic_requires_full_secondary_clauses_and_preserves_raw_wraps(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 甲の場合に限り、撮影を許可する。責任者の承認を得ることを条件とする。ただし凍結中は対",
        "象外。",
        "第２条 甲、乙、丙のいずれかに限り、撮影を許可する。",
        "第３条 （甲または乙）の一方のみとまでは言えない、二人そろうときも撮影を許可する。",
        "第４条 甲の場合に限り、撮影を許可する。ただし、（乙または丙）の一方のみは対象外。",
        "第５条 祝日の場合に限り、新料金を適用しない。",
    ):
        lines.textLine(line)
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "boundary.pdf", tmp_path)
    request = proposal_request(inputs, model="fixture", version=BOUNDARY_LOGIC_VERSION)
    approved = "責任者の承認を得る"

    def propose(_):
        first = stated("condition", "b1", "甲の場合に限り")
        limited = stated("condition", "b1", approved + "ことを条件とする。")
        frozen = stated("exception", "b1", "ただし凍結中は対\n象外。")
        target = quote("b1", "撮影を許可する")
        return [
            dict(rule(target, first, limited, frozen), logic=[guard(0, "甲"), guard(1, approved), guard(2, "凍結中")]),
            dict(rule(target, first, stated("condition", "b1", "得ることを条件とする。"), frozen),
                 logic=[guard(0, "甲"), guard(1, "得る"), guard(2, "凍結中")]),
            dict(rule(target, first, limited), logic=[guard(0, "甲"), guard(1, approved)]),
            dict(rule(target, first), logic=None),
            dict(rule(quote("b2", "撮影を許可する"), stated("condition", "b2", "甲、乙、丙のいずれかに限り")),
                 logic=[guard(0, "甲", "乙", operator="or")]),
            dict(rule(quote("b3", "撮影を許可する"), stated("condition", "b3", "（甲または乙）の一方のみ")),
                 logic=[guard(0, "甲", "乙", operator="xor")]),
            dict(rule(quote("b4", "撮影を許可する"), stated("condition", "b4", "甲の場合に限り"),
                      stated("exception", "b4", "（乙または丙）の一方のみは対象外")),
                 logic=[guard(0, "甲"), guard(1, "乙", "丙", operator="xor")]),
            dict(rule(quote("b5", "新料金を適用しない"), stated("condition", "b5", "祝日の場合に限り")),
                 modality="prohibited", logic=[guard(0, "祝日")]),
        ]

    response = units(request, propose)
    manifest, files = render_semantic_proposal(inputs, model="fixture", response=response, version=BOUNDARY_LOGIC_VERSION)
    folder, db = tmp_path / "scopes", tmp_path / "scopes.sqlite"
    _save_snapshot(folder, files, manifest)
    run = import_ontology(folder, db)
    claims = sorted(lookup(db, run, ""), key=lambda item: item["reference"]["id"])
    assert len(claims) == 8
    active = claims[0]["value"]["grounded_rule"]["condition_logic"]
    assert "ただし凍結中は対\n象外。" in {n["quote"]["exact"] for n in active["nodes"] if "quote" in n}
    facts = {n["label"]: n["id"] for n in active["nodes"] if n["operator"] == "fact"}
    ref = {k: v for k, v in claims[0]["reference"].items() if k != "kind"}
    assert evaluate_ontology_claim(db, **ref, facts={facts["甲"]: True, facts[approved]: True, facts["凍結中"]: False})[
        "applicability"] == "applies"
    assert evaluate_ontology_claim(db, **ref, facts={facts["甲"]: True, facts[approved]: True, facts["凍結中"]: True})[
        "applicability"] == "does_not_apply"
    expected = [
        ("missing_requirement", "責任者の承認を得ることを条件とする"),
        ("missing_exclusion", "ただし凍結中は対\n象外"),
        ("no_formula_proposed", "甲の場合に限り"),
        ("source_scope_unverified", "いずれか"),
        ("source_scope_unverified", "のみとまでは言えない"),
    ]
    for claim, (code, exact) in zip(claims[1:-2], expected, strict=True):
        view = claim["value"]["grounded_rule"]
        assert "condition_logic" not in view
        review = view["condition_review"]
        assert review["code"] == code
        assert review["status"] == ("not_proposed" if code == "no_formula_proposed" else "withheld")
        assert [q["exact"] for q in review["evidence"]] == [exact]
    exception_claim, prohibition = claims[-2:]
    exception_logic = exception_claim["value"]["grounded_rule"]["condition_logic"]
    exception_facts = {n["label"]: n["id"] for n in exception_logic["nodes"] if n["operator"] == "fact"}
    ref = {k: v for k, v in exception_claim["reference"].items() if k != "kind"}
    assert evaluate_ontology_claim(db, **ref, facts=dict.fromkeys(exception_facts.values(), True))["applicability"] == "applies"
    assert evaluate_ontology_claim(db, **ref, facts={exception_facts["甲"]: True, exception_facts["乙"]: True,
                                                       exception_facts["丙"]: False})["applicability"] == "does_not_apply"
    ref = {k: v for k, v in prohibition["reference"].items() if k != "kind"}
    rule_view = prohibition["value"]["grounded_rule"]
    holiday, = (n["id"] for n in rule_view["condition_logic"]["nodes"] if n["operator"] == "fact")
    evaluated = evaluate_ontology_claim(db, **ref, facts={holiday: True})
    assert evaluated["modality"] == "prohibited" and evaluated["applicability"] == "applies"


def test_scoped_readback_keeps_clause_prefixes_and_connectives_across_line_wraps(tmp_path):
    buffer = BytesIO()
    pdf = Canvas(buffer)
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    lines = pdf.beginText(40, 760)
    lines.setFont("HeiseiMin-W3", 12)
    for line in (
        "第１条 未承認の場合に限り、撮影を許可する。",
        "第２条 甲の場合に限るとは言えません。撮影を許可する。",
        "第３条 条件「甲または乙か", "つ丙」を満たす場合に限り、撮影を許可する。",
        "第４条 条件「（甲または乙）か", "つ丙」を満たす場合に限り、撮影を許可する。",
        "第５条 （甲または乙）の一方のみとは限らない。二人そろうときも撮影を許可する。",
        "第６条 責任者の承認を得ることを条件とする。撮影を許可する。",
    ):
        lines.textLine(line)
    pdf.drawText(lines)
    pdf.save()
    inputs = _source_bundle(buffer.getvalue(), "written.pdf", tmp_path)

    def case(block, condition, formula):
        return dict(rule(quote(block, "撮影を許可する"), stated("condition", block, condition)), logic=[formula])

    grouped = guard(0, "甲", "乙", "丙")
    grouped["root"] = "all"
    grouped["formulas"] = [{"id": "either", "operator": "or", "operands": ["f1", "f2"]},
                           {"id": "all", "operator": "and", "operands": ["either", "f3"]}]
    for version in (SCOPED_LOGIC_VERSION, BOUNDARY_LOGIC_VERSION):
        request = proposal_request(inputs, model="fixture", version=version)
        proposed = [
            case("b1", "承認", guard(0, "承認")),
            case("b1", "承認の場合に限り", guard(0, "承認")),
            case("b1", "未承認", guard(0, "未承認")),
            case("b2", "甲", guard(0, "甲")),
            case("b3", "甲または乙か\nつ丙", guard(0, "甲", "乙か\nつ丙", operator="or")),
            case("b4", "（甲または乙）か\nつ丙", grouped),
        ]
        if version == BOUNDARY_LOGIC_VERSION:
            proposed.extend([
                case("b5", "（甲または乙）の一方のみ", guard(0, "甲", "乙", operator="xor")),
                case("b6", "責任者の承認を得ることを条件とする。", guard(0, "責任者の承認を得る")),
            ])
        response = units(request, lambda _: proposed)
        manifest, files = render_semantic_proposal(inputs, model="fixture", response=response, version=version)
        folder, db = tmp_path / f"v{version}", tmp_path / f"v{version}.sqlite"
        _save_snapshot(folder, files, manifest)
        assert verify_semantic_proposal(folder) == (manifest, files)
        run = import_ontology(folder, db)
        claims = sorted(lookup(db, run, ""), key=lambda item: item["reference"]["id"])
        assert len(claims) == len(proposed)
        for index, item in enumerate(claims):
            view = item["value"]["grounded_rule"]
            ref = {k: v for k, v in item["reference"].items() if k != "kind"}
            if index in (2, 5, 7):
                nodes = view["condition_logic"]["nodes"]
                facts = {node["id"]: True for node in nodes if node["operator"] == "fact"}
                assert evaluate_ontology_claim(db, **ref, facts=facts)["applicability"] == "applies"
                if index == 5:
                    assert "（甲または乙）か\nつ丙" in {n["quote"]["exact"] for n in nodes if "quote" in n}
            else:
                assert "condition_logic" not in view, index
                assert evaluate_ontology_claim(db, **ref, facts={})["applicability"] == "unavailable"
                if version == BOUNDARY_LOGIC_VERSION:
                    assert view["condition_review"]["status"] == "withheld"
