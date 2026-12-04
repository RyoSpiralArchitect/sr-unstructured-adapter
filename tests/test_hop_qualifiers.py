"""A path qualifier belongs to one hop and selects a verbatim span of a cited original unit."""
from copy import deepcopy
import sqlite3

import pytest

from sr_adapter.narrative import save_narrative
from sr_adapter.relation_dataset_store import (
    export_relation_dataset, export_relation_semantics, load_relation_dataset, write_dataset_sqlite,
)
from sr_adapter.relation_semantics import _Semantics, normalize_overlay
from sr_adapter.relation_views import project_relation_view
from test_narrative import bundle, ontology as ontology
from test_semantic_paths import path_declaration, source as source, visual as visual


def qualifier(kind, node_id, exact, occurrence=0):
    return {"kind": kind, "node_id": node_id, "selector": {"kind": "text", "exact": exact, "occurrence": occurrence}}


@pytest.fixture
def qualifier_document(ontology, tmp_path):
    data = (b"A is managed by B.\nB to C applies only after approval.\n"
            b"Except during maintenance.\nThe B to C handoff is proposed.")
    manifest, files = bundle(ontology, data=data)
    directory = tmp_path / "qualifier-document"
    save_narrative(directory, manifest, files)
    return directory


@pytest.fixture
def qualified(qualifier_document):
    dataset = load_relation_dataset([qualifier_document], profile="narrative")[0]
    overlay = path_declaration(dataset)
    overlay["version"] = 5
    nodes = project_relation_view(dataset, view="graph").rows()["nodes"]
    units = {n["label"]: n["node_id"] for n in nodes if n["source_table"] == "evidence"}
    edge = units["A is managed by B."]
    condition = units["B to C applies only after approval."]
    exception = units["Except during maintenance."]
    status = units["The B to C handoff is proposed."]
    claim = overlay["claims"][0]
    overlay["expressions"].append(dict(id="joint", package_id=claim["package_id"], operator="and", operands=["negative", "quote"]))
    claim.update(expression_id="joint", evidence=[edge, condition, exception, status])
    steps = overlay["paths"][0]["steps"]
    steps[0].update(evidence=[edge])
    steps[1].update(claim_id=claim["id"], evidence=[condition, exception, status], qualifiers=[
        qualifier("condition", condition, "only after approval"), qualifier("exception", exception, "Except during maintenance"),
        qualifier("status", status, "proposed")])
    # A return walk through the same atom/claim is declared without the qualifiers.
    steps.append({**steps[1], "from_position": 0, "to_position": 1, "qualifiers": []})
    return dataset, overlay


def test_step_qualifiers_roundtrip_without_spreading_across_a_compound_claim(qualified, qualifier_document, tmp_path):
    dataset, overlay = qualified
    semantics = _Semantics(dataset, overlay)
    trace = semantics.path_trace("p")
    first, last, returned = trace["steps"]
    assert {s["claim_id"] for s in trace["steps"]} == {"first"}
    assert last["expression_id"] == returned["expression_id"]
    assert first["qualifiers"] == returned["qualifiers"] == []
    qualifiers = last["qualifiers"]
    texts = {s["node_id"]: s["record"]["text"] for s in trace["source_records"] if s["table"] == "evidence"}
    assert [(q["kind"], q["exact"]) for q in qualifiers] == [
        ("condition", "only after approval"), ("exception", "Except during maintenance"), ("status", "proposed")]
    for position, q in enumerate(qualifiers):
        assert q["position"] == position and q["occurrence"] == 0 and q["field"] == "text"
        assert q["source_package_id"] == dataset.package_ids[0]
        assert texts[q["node_id"]][q["start"]:q["end"]] == q["exact"]
    assert semantics.step_qualifiers("p", 1, include_text=False) == [
        {k: v for k, v in q.items() if k != "exact"} for q in qualifiers]
    assert not trace["inference_performed"] and trace["semantic_validation"] == "not_performed"

    export_relation_dataset([qualifier_document], tmp_path / "source", profile="narrative")
    export_relation_semantics(tmp_path / "source", tmp_path / "bundle", overlay=overlay)
    db = tmp_path / "qualifiers.sqlite"
    receipt = write_dataset_sqlite(tmp_path / "bundle", db)
    assert write_dataset_sqlite(tmp_path / "bundle", db)["inserted_rows"] == 0
    table = receipt["tables"]["path_step_qualifiers"]["name"]
    with sqlite3.connect(db) as connection:
        rows = connection.execute(f'SELECT path_id, step_position, position, kind, node_id, source_package_id, '
                                  f'field, exact, occurrence, start, end FROM "{table}" ORDER BY position').fetchall()
    assert rows == [
        ("p", 1, i, q["kind"], q["node_id"], q["source_package_id"], "text", q["exact"], 0, q["start"], q["end"])
        for i, q in enumerate(qualifiers)]


@pytest.mark.parametrize("invalid", ["uncited", "excluded_step_unit", "wrong_field", "false_quote", "occurrence", "extra_kind",
                                     "duplicate", "over_limit"])
def test_qualifier_rejects_invalid_source_and_scope(qualified, invalid):
    dataset, overlay = qualified
    step = overlay["paths"][0]["steps"][1]
    q = step["qualifiers"][0]
    if invalid == "uncited":
        overlay["claims"][0]["evidence"].remove(q["node_id"])
        step["evidence"] = []
        overlay["paths"][0]["steps"][2]["evidence"] = []
    elif invalid == "excluded_step_unit":
        step["evidence"].remove(q["node_id"])
    elif invalid == "wrong_field":
        q["selector"]["field"] = "label"
    elif invalid == "false_quote":
        q["selector"]["exact"] = "proposed"  # Present in another direct unit of the same claim.
    elif invalid == "occurrence":
        q["selector"]["occurrence"] = 1
    elif invalid == "extra_kind":
        q["kind"] = "inferred"
    elif invalid == "duplicate":
        step["qualifiers"].append(deepcopy(q))
    else:
        step["qualifiers"] = [q] * 33
    with pytest.raises(ValueError):
        _Semantics(dataset, overlay)


def test_qualifiers_preserve_inventory_label_identity_when_evidence_is_inherited(visual):
    dataset = load_relation_dataset([visual], profile="visual")[0]
    overlay = path_declaration(dataset)
    overlay["version"] = 5
    nodes = project_relation_view(dataset, view="graph").rows()["nodes"]
    matched = [n["node_id"] for n in nodes if n["source_table"] == "items" and n["label"] == "共通システム"]
    left, right = matched
    claim = overlay["claims"][1]
    claim["evidence"] = [right]
    step = overlay["paths"][0]["steps"][1]
    step["qualifiers"] = [qualifier("status", right, "システム")]
    trace = _Semantics(dataset, overlay).path_trace("p")
    assert trace["steps"][1]["evidence_scope"] == "claim"
    q, = trace["steps"][1]["qualifiers"]
    assert (q["field"], q["node_id"], q["exact"], q["start"], q["end"]) == ("label", right, "システム", 2, 6)
    step["qualifiers"][0]["node_id"] = left
    with pytest.raises(ValueError, match="evidence scope"):
        _Semantics(dataset, overlay)


def test_v4_rejects_qualifiers_and_keeps_legacy_shape(qualified):
    dataset, overlay = qualified
    overlay["version"] = 4
    with pytest.raises(ValueError, match="qualifiers"):
        normalize_overlay(overlay)
    for step in overlay["paths"][0]["steps"]:
        step.pop("qualifiers", None)
    legacy = _Semantics(dataset, overlay)
    assert "path_step_qualifiers" not in legacy.project().rows()
    assert all("qualifiers" not in s for s in legacy.path_trace("p")["steps"])
    overlay["version"] = 5
    explicit = _Semantics(dataset, overlay)
    assert explicit.project().rows()["path_step_qualifiers"] == []
    assert all(s["qualifiers"] == [] for s in explicit.path_trace("p")["steps"])
