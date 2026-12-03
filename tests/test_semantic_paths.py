"""A declared traversal keeps each hop tied to its own evidence and expression scope."""
from copy import deepcopy

import pytest

from sr_adapter.relation_dataset_store import load_relation_dataset
from sr_adapter.relation_semantics import SemanticOverlayV4, _Semantics, normalize_overlay, trace_semantic_claim
from sr_adapter.relation_views import project_relation_view
from test_relation_semantics import narrative as narrative, source as source, two_documents as two_documents, visual as visual


NS = "urn:path:"


def term_argument(role, name):
    return {"role": NS + role, "value": {"kind": "term", "iri": NS + name}}


def path_declaration(dataset):
    nodes = project_relation_view(dataset, view="graph").rows()["nodes"]
    unit_table = "items" if dataset.profile.startswith("visual") else "evidence"
    first, second = [n for n in nodes if n["source_table"] == unit_table][:2]
    context = next(n for n in nodes if n["source_table"] == "relations")
    owner, other = dataset.package_ids[0], dataset.package_ids[-1]
    def claim(key, root, status, citations, pid):
        return dict(id=key, package_id=pid, expression_id=root, status=status, modality="possible",
            basis="source_interpretation", attributed_to="reviewer", context="provisional", evidence=citations)

    return dict(version=4, source_snapshot_id=dataset.snapshot_id, author="operator",
        terms=[{"iri": NS + name, "label": label, "kind": kind} for name, label, kind in [
            ("a", "Same label", "individual"), ("b", "Same label", "individual"), ("c", "C", "individual"),
            ("kind", "Class", "class"), ("rel", "Relation", "relation"), ("left", "Left", "role"),
            ("right", "Right", "role"), ("context", "Context", "role")]],
        axioms=[dict(id="type", kind="instance_of", left=NS+"a", right=NS+"kind", evidence=[first["node_id"]])],
        expressions=[
            dict(id="a-b", package_id=other, operator="atom", predicate=NS+"rel", arguments=[
                {"role": NS+"context", "value": {"kind": "source", "node_id": first["node_id"],
                    "selector": {"kind": "text", "exact": first["label"], "occurrence": 0}}},
                term_argument("left", "a"), term_argument("right", "b")]),
            dict(id="negative", package_id=owner, operator="not", operands=["a-b"]),
            dict(id="c-b", package_id=owner, operator="atom", predicate=NS+"rel",
                 arguments=[term_argument("left", "c"), term_argument("right", "b")]),
            dict(id="quote", package_id=other, operator="atom", predicate=NS+"rel",
                 arguments=[dict(role=NS+"context", value={"kind": "expression", "expression_id": "c-b"})])],
        claims=[claim("first", "negative", "denied", [context["node_id"], first["node_id"]], other),
                claim("second", "quote", "unknown", [second["node_id"], second["node_id"]], owner)],
        claim_links=[dict(id="peer", source_claim="first", target_claim="second", kind="qualifies")],
        paths=[dict(id="p", package_id=owner, steps=[
            dict(claim_id="first", expression_id="a-b", from_position=1, to_position=2),
            dict(claim_id="second", expression_id="c-b", from_position=1, to_position=0)])])


@pytest.fixture
def path_case(narrative):
    dataset = load_relation_dataset([narrative], profile="narrative")[0]
    return dataset, path_declaration(dataset)


@pytest.mark.parametrize("profile,unit_table,field", [("narrative", "evidence", "text"), ("visual", "items", "label")])
def test_ordered_path_selects_nested_and_reverse_arguments_with_direct_evidence(profile, unit_table, field, request):
    dataset = load_relation_dataset([request.getfixturevalue(profile)], profile=profile)[0]
    overlay = path_declaration(dataset)
    semantics = _Semantics(dataset, SemanticOverlayV4.model_validate(overlay))
    trace = semantics.path_trace("p")
    assert trace["profile"] == "relation_semantics/4" and trace["source_snapshot_id"] == dataset.snapshot_id
    assert not trace["inference_performed"] and trace["semantic_validation"] == "not_performed"
    assert [(s["position"], s["root_expression_id"], s["expression_id"], s["status"], s["modality"],
             s["from_iri"], s["to_iri"], s["from_role"], s["to_role"]) for s in trace["steps"]] == [
        (0, "negative", "a-b", "denied", "possible", NS+"a", NS+"b", NS+"left", NS+"right"),
        (1, "quote", "c-b", "unknown", "possible", NS+"b", NS+"c", NS+"right", NS+"left")]
    scopes = {e["id"]: e for e in trace["expressions"]}
    assert scopes["negative"]["operands"] == ["a-b"] and scopes["negative"]["operator"] == "not"
    assert scopes["quote"]["arguments"][0]["value"] == {"kind": "expression", "expression_id": "c-b"}
    terms = {t["iri"]: t["label"] for t in trace["terms"]}
    assert set(terms) == {NS + name for name in ["rel", "left", "right", "context", "a", "b", "c"]}
    assert terms[NS+"a"] == terms[NS+"b"] == "Same label"
    assert {c["context"] for c in trace["claims"]} == {"provisional"}
    assert len(trace["argument_anchors"]) == 1
    first, second = overlay["claims"]
    assert [s["evidence_node_ids"] for s in trace["steps"]] == [first["evidence"][1:], second["evidence"]]
    catalog = {r["node_id"]: r for r in trace["source_records"]}
    assert len(catalog) == len(trace["source_records"]) == 3
    assert catalog[first["evidence"][0]]["table"] == "relations"
    for step in trace["steps"]:
        for node in step["evidence_node_ids"]:
            assert catalog[node]["table"] == unit_table and catalog[node]["record"][field]
    if profile == "narrative":
        units = {v["record"]["unit_id"] for v in catalog.values() if v["table"] == unit_table}
        assert trace["source_context"]["locations"] == [r for r in dataset.rows()["locations"] if r["unit_id"] in units]
    else:
        assert trace["source_context"]["images"] == dataset.rows()["images"]
    rows = semantics.project().rows()
    assert len(rows["claims"]) == len(rows["path_steps"]) == 2 and len(rows["paths"]) == 1
    assert sorted(rows["path_steps"], key=lambda s: s["position"]) == [
        {**semantics.common(dataset.package_ids[0]), **{k: v for k, v in step.items() if k != "evidence_node_ids"}}
        for step in trace["steps"]]
    assert [r["axiom_id"] for r in trace_semantic_claim(dataset, overlay, claim_id="first")["axiom_citations"]] == ["type"]


def test_paths_have_one_owner_and_independent_claim_and_atom_packages(two_documents):
    overlay = path_declaration(two_documents)
    semantics = _Semantics(two_documents, overlay)
    rows = semantics.project().rows()
    owner, other = two_documents.package_ids
    assert [r["package_id"] for r in rows["paths"]] == [owner]
    assert [(r["package_id"], r["claim_package_id"], r["root_package_id"], r["expression_package_id"])
            for r in sorted(rows["path_steps"], key=lambda r: r["position"])] == [
        (owner, other, owner, other), (owner, owner, other, owner)]


def test_repeated_hops_and_closed_paths_preserve_order_without_duplicating_scope(path_case):
    dataset, overlay = path_case
    first = overlay["paths"][0]["steps"][0]
    reverse = dict(first, from_position=2, to_position=1)
    overlay["paths"][0]["steps"] = [first, reverse] * 16
    overlay["paths"].append(dict(id="a", package_id=dataset.package_ids[0], steps=[reverse, first]))
    assert [p["id"] for p in normalize_overlay(overlay)["paths"]] == ["a", "p"]
    semantics = _Semantics(dataset, overlay)
    trace = semantics.path_trace("p")
    assert len(trace["steps"]) == 32 and len(trace["claims"]) == 1 and len(trace["expressions"]) == 2
    assert trace["claim_links"][0]["target_claim"] == "second" and trace["claims"][0]["id"] == "first"
    assert len(trace["source_records"]) == 2 and len(trace["argument_anchors"]) == 1
    assert [s["from_position"] for s in trace["steps"]] == [1, 2] * 16
    assert set(semantics.paths) == {"a", "p"}
    overlay["paths"].reverse()
    assert _Semantics(dataset, overlay).overlay_id == semantics.overlay_id
    overlay["paths"][1]["steps"].reverse()
    assert _Semantics(dataset, overlay).overlay_id != semantics.overlay_id
    with pytest.raises(ValueError, match="Unknown semantic path"):
        semantics.path_trace("missing")


@pytest.mark.parametrize("change", [
    "dangling_claim", "dangling_atom", "logical", "linked_claim_only", "position_outside_atom", "join_same_label",
    "source_endpoint", "class_endpoint", "unknown_endpoint", "missing_unit", "argument_only", "wrong_owner", "duplicate",
    "too_short", "too_long", "too_many_paths", "same_position", "position_bool", "position_negative", "position_1000",
])
def test_invalid_paths_fail_before_projection(path_case, change):
    dataset, overlay = path_case
    path = overlay["paths"][0]
    first, second = path["steps"]
    if change == "dangling_claim":
        first["claim_id"] = "absent"
    elif change == "dangling_atom":
        first["expression_id"] = "absent"
    elif change == "logical":
        first["expression_id"] = "negative"
    elif change == "linked_claim_only":
        first["claim_id"] = "second"
    elif change == "position_outside_atom":
        first["from_position"] = 3
    elif change == "join_same_label":
        overlay["expressions"][2]["arguments"][1] = term_argument("right", "a")
    elif change == "source_endpoint":
        first["from_position"] = 0
    elif change == "class_endpoint":
        overlay["expressions"][0]["arguments"][1] = term_argument("left", "kind")
    elif change == "unknown_endpoint":
        overlay["expressions"][0]["arguments"][1]["value"] = {"kind": "unknown", "reason": "missing"}
    elif change == "missing_unit":
        overlay["claims"][0]["evidence"].pop()
    elif change == "argument_only":
        overlay["claims"][0].update(basis="hypothesis", evidence=[])
    elif change == "wrong_owner":
        path["package_id"] = "missing"
    elif change == "duplicate":
        overlay["paths"].append(deepcopy(path))
    elif change == "too_short":
        path["steps"] = [first]
    elif change == "too_long":
        path["steps"] = [first] * 33
    elif change == "too_many_paths":
        overlay["paths"] = [dict(path, id=str(i)) for i in range(501)]
    elif change == "same_position":
        first["from_position"] = first["to_position"]
    else:
        second["to_position"] = {"position_bool": False, "position_negative": -1, "position_1000": 1000}[change]
    with pytest.raises(ValueError):
        _Semantics(dataset, overlay)


def test_paths_are_optional_and_versioned(path_case):
    dataset, overlay = path_case
    overlay.pop("paths")
    semantics = _Semantics(dataset, overlay)
    assert semantics.paths == {} and semantics.project().rows()["path_steps"] == []
    overlay.update(paths=[], axioms=[])
    for version in (1, 2, 3):
        overlay["version"] = version
        with pytest.raises(ValueError, match="paths"):
            normalize_overlay(overlay)
