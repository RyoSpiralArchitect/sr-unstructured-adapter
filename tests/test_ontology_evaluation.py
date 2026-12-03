from copy import deepcopy
import json
from pathlib import Path

import pytest

from sr_adapter.local_ontology import import_ontology, list_ontologies, search_ontology
from sr_adapter.ontology_evaluation import (
    BUDGETS,
    MODEL,
    ProviderRefusal,
    prepare_evaluation,
    run_evaluation_cell,
    score_evaluation,
)
from sr_adapter.ontology_response import source_scope
from test_local_ontology import saved as saved_fixture, narrative  # noqa: F401

saved = saved_fixture


@pytest.fixture
def prepared(saved, tmp_path):
    db = tmp_path / "source.sqlite"
    import_ontology(saved[1], db)
    entry = list_ontologies(db)["entries"][0]
    refs = [h["reference"] for h in search_ontology(db, kind="claim")["hits"]]
    suite = {
        "version": 1,
        "id": "test-suite",
        "collection": "default",
        "corpus": [
            {
                "name": entry["name"],
                "snapshot_id": entry["snapshot_id"],
                "source_sha256": entry["sources"][0]["source_sha256"],
            }
        ],
        "source_units": {"X1": "Fixture source unit"},
        "questions": [
            {
                "id": f"q-{i}",
                "category": category,
                "question": "Who handles it?",
                "evidence_groups": [
                    {
                        "label": ref["id"],
                        "source_unit": "X1",
                        "acceptable_references": [ref],
                    }
                    for ref in refs
                ],
                "rubric": [
                    {"id": "r1", "kind": "required", "description": "GOLD_SENTINEL"},
                    {
                        "id": "f1",
                        "kind": "forbidden",
                        "description": "FALSE_MERGE_SENTINEL",
                    },
                    {
                        "id": "grounding",
                        "kind": "required",
                        "description": "Cited context supports material assertions",
                    },
                ],
            }
            for i, category in enumerate(
                ["identity"] * 3
                + ["condition"] * 3
                + ["revision"] * 3
                + ["unknown"] * 3
            )
        ],
    }
    source = tmp_path / "suite.json"
    source.write_text(json.dumps(suite), encoding="utf-8")
    root = tmp_path / "evaluation"
    before = db.read_bytes()
    result = prepare_evaluation(db, source, root)
    assert db.read_bytes() == before
    return root, result["protocol_id"], refs, suite


def envelope(response, usage=True):
    return {
        "model": MODEL,
        "response": response,
        "usage": {"input_tokens": 100, "output_tokens": 10} if usage else None,
    }


def final(refs):
    return {"actions": [], "answer": {"text": "Fixture answer", "citations": refs}}


@pytest.mark.parametrize("mode", ["all_evidence", "retrieval"])
def test_scope_comparison_routes_primary_and_supplemental_evidence(
    saved, prepared, tmp_path, mode
):
    db = tmp_path / "scope.sqlite"
    import_ontology(saved[1], db, name="target.pdf")
    import_ontology(saved[1], db, name="other.docx")
    primary, other = [
        search_ontology(db, name=name, kind="claim")["hits"][0]["reference"]
        for name in ("target.pdf", "other.docx")
    ]
    _, _, _, suite = prepared
    suite["corpus"] = [
        {
            "name": entry["name"],
            "snapshot_id": entry["snapshot_id"],
            "source_sha256": entry["sources"][0]["source_sha256"],
        }
        for entry in list_ontologies(db)["entries"]
    ]
    question = suite["questions"][0]
    question["target_sources"] = [source_scope(primary)]
    question["evidence_groups"] = [
        {"label": role, "source_unit": "X1", "acceptable_references": [ref]}
        for role, ref in [("target", primary), ("other", other)]
    ]
    # Both arms receive the same observed question and evidence. Only the
    # scoped arm requires a target citation plus a separate supplemental slot.
    suite.update(version=2, compare_scope=mode, questions=[question])
    path = tmp_path / "scope-suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    root = tmp_path / "scope"
    plan = prepare_evaluation(db, path, root)
    assert plan["cells"] == 2
    assert plan["max_model_calls"] == (2 if mode == "all_evidence" else 12)

    for arm in (mode, f"{mode}_scoped"):
        scoped = arm.endswith("_scoped")

        def complete(wire):
            request = wire["input"]
            contract = request["response_contract"]
            assert contract["target_sources"] == (
                question["target_sources"] if scoped else None
            )
            assert "GOLD_SENTINEL" not in json.dumps(wire)
            if request["tools"] and not request["history"]:
                return envelope(
                    {
                        "actions": [
                            {
                                "name": "search_ontology",
                                "arguments": {
                                    "collection": "default",
                                    "name": ref["name"],
                                    "kind": "claim",
                                    "query": "",
                                },
                            }
                            for ref in (primary, other)
                        ],
                        "answer": None,
                    }
                )
            if request["tools"] and not request["evidence"]["entries"]:
                return envelope(
                    {
                        "actions": [
                            step["result"]["hits"][0]["inspect"]
                            for step in request["history"]
                        ],
                        "answer": None,
                    }
                )
            catalog = contract["citation_catalog"]
            if scoped:
                assert all(ref["name"] == "target.pdf" for ref in catalog.values())
                supplemental = contract["supplemental_catalog"]
                wrong = next(
                    handle for handle, ref in supplemental.items() if ref == other
                )
                # A valid handle from the wrong file cannot fill the primary
                # slot. The separately supplied supplemental reference survives.
                response = final([wrong])
                response["answer"]["supplemental_citations"] = [wrong]
                return envelope(response)
            assert any(ref == primary for ref in catalog.values())
            wrong = next(handle for handle, ref in catalog.items() if ref == other)
            return envelope(final([wrong]))

        receipt = run_evaluation_cell(
            root, plan["protocol_id"], question["id"], arm, complete=complete
        )
        result = receipt["result"]
        assert result["status"] == ("needs_review" if scoped else "complete")
        assert result["answer"]["text"] == "Fixture answer"
        if scoped:
            assert result["linked_citations"] == []
            assert result["supplemental_citations"] == [other]
            assert {i["code"] for i in result["citation_issues"]} == {
                "primary_outside_target",
                "target_source_not_cited",
            }
    scores = score_evaluation(root, plan["protocol_id"])
    assert set(scores["arms"]) == {mode, f"{mode}_scoped"}
    for row in scores["cells"]:
        scope = row["scope_coverage"]
        assert scope["required_targets"] == 1
        assert scope["cited_targets"] == scope["cited_primary_reference_groups"] == 0
        assert scope["cited_supplemental_reference_groups"] == 1
    assert scores["pairs"][0]["scoped_minus_unscoped_tokens"] is None


def test_retrieval_scope_respects_the_inspection_budget(saved, prepared, tmp_path):
    db = tmp_path / "many.sqlite"
    _, _, refs, suite = prepared
    entry = suite["corpus"][0]
    aliases = [{**entry, "name": f"alias-{i}"} for i in range(BUDGETS["max_inspections"])]
    corpus = [entry, *aliases]
    for document in corpus:
        import_ontology(saved[1], db, name=document["name"])
    targets = [{**source_scope(refs[0]), "name": document["name"]} for document in corpus]
    question = {**suite["questions"][0], "target_sources": targets}
    suite.update(version=2, compare_scope="retrieval", corpus=corpus, questions=[question])
    path = tmp_path / "suite-with-targets.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    rejected = tmp_path / "over-budget"
    with pytest.raises(ValueError, match="at most .* target sources"):
        prepare_evaluation(db, path, rejected)
    assert not rejected.exists()

    suite["compare_scope"] = "all_evidence"
    path.write_text(json.dumps(suite), encoding="utf-8")
    assert prepare_evaluation(db, path, tmp_path / "all")["cells"] == 2

    suite["compare_scope"] = "retrieval"
    question["target_sources"] = targets[:-1]
    path.write_text(json.dumps(suite), encoding="utf-8")
    assert prepare_evaluation(db, path, tmp_path / "at-budget")["cells"] == 2


def test_passing_scoped_pair_scores_signed_input_and_output_token_deltas(prepared, tmp_path):
    frozen, _, refs, suite = prepared
    q = {**suite["questions"][0], "target_sources": [source_scope(refs[0])]}
    suite.update(version=2, compare_scope="all_evidence", questions=[q])
    path = tmp_path / "scoped-suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    root = tmp_path / "paired"
    protocol = prepare_evaluation(frozen / "ontology.sqlite", path, root)["protocol_id"]

    def complete(wire):
        contract = wire["input"]["response_contract"]
        reply = envelope(final(list(contract["citation_catalog"])))
        if contract["target_sources"]:
            reply["usage"] = {"input_tokens": 108, "output_tokens": 7}
        return reply

    for arm in ("all_evidence", "all_evidence_scoped"):
        run_evaluation_cell(root, protocol, q["id"], arm, complete=complete)
    rows = score_evaluation(root, protocol)["cells"]
    checks = {criterion["id"]: "pass" for criterion in q["rubric"]}
    reviews = {
        "protocol_id": protocol,
        "judgments": [
            {
                "arm": row["arm"],
                "question_id": q["id"],
                "receipt_sha256": row["receipt_sha256"],
                "checks": checks,
            }
            for row in rows
        ],
    }
    pair, = score_evaluation(root, protocol, reviews)["pairs"]
    assert pair["quality_matched"]
    assert pair["scoped_minus_unscoped_tokens"] == {"input_tokens": 8, "output_tokens": -3}


def test_scope_comparison_rejects_unpinned_targets(prepared, tmp_path):
    frozen, _, refs, suite = prepared
    question = suite["questions"][0]
    question["target_sources"] = [{**source_scope(refs[0]), "snapshot_id": "0" * 64}]
    suite.update(version=2, compare_scope="all_evidence", questions=[question])
    path = tmp_path / "stale-scope.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    root = tmp_path / "rejected"
    with pytest.raises(ValueError, match="pinned in the corpus"):
        prepare_evaluation(frozen / "ontology.sqlite", path, root)
    assert not root.exists()


@pytest.mark.parametrize("use_handles", [False, True])
def test_frozen_pair_is_gold_blind_ordered_and_preserves_complete_denominator(
    prepared, use_handles
):
    root, identity, refs, suite = prepared
    calls = []

    def complete(wire):
        assert wire["model"] == MODEL and wire["reasoning"] == {"effort": "medium"}
        assert "GOLD_SENTINEL" not in json.dumps(wire)
        assert "FALSE_MERGE_SENTINEL" not in json.dumps(wire)
        calls.append(wire)
        request = wire["input"]
        contract = request["response_contract"]
        if not request["tools"]:
            assert request["evidence"]["entries"]
            assert contract["allowed_actions_this_turn"] == 0
            return envelope(
                final(list(contract["citation_catalog"]) if use_handles else refs)
            )
        if not request["history"]:
            return envelope(
                {
                    "actions": [
                        {
                            "name": "search_ontology",
                            "arguments": {
                                "collection": "default",
                                "query": "",
                                "kind": "claim",
                            },
                        }
                    ],
                    "answer": None,
                }
            )
        if len(request["history"]) == 1:
            return envelope(
                {
                    "actions": [
                        h["inspect"] for h in request["history"][0]["result"]["hits"]
                    ],
                    "answer": None,
                }
            )
        return envelope(
            final(list(contract["citation_catalog"]) if use_handles else refs)
        )

    with pytest.raises(ValueError, match="order"):
        run_evaluation_cell(root, identity, "q-0", "retrieval", complete=complete)
    a = run_evaluation_cell(root, identity, "q-0", "all_evidence", complete=complete)
    b = run_evaluation_cell(root, identity, "q-0", "retrieval", complete=complete)
    assert a["result"]["status"] == b["result"]["status"] == "complete"
    assert (a["model_calls"], b["model_calls"]) == (1, 3)
    scores = score_evaluation(root, identity)
    assert len(scores["cells"]) == 24
    assert scores["arms"]["retrieval"]["statuses"] == {"complete": 1, "not_run": 11}
    assert all(r["semantic_result"] == "unreviewed" for r in scores["cells"])
    assert all(p["retrieval_minus_all_input_tokens"] is None for p in scores["pairs"])
    assert [r["cited_reference_groups"] for r in scores["cells"][:2]] == [2, 2]
    reviews = {
        "protocol_id": identity,
        "judgments": [
            {
                "question_id": r["question_id"],
                "arm": r["arm"],
                "receipt_sha256": r["receipt_sha256"],
                "checks": {"r1": "pass", "f1": "pass", "grounding": "pass"},
            }
            for r in scores["cells"][:2]
        ],
    }
    checked = score_evaluation(root, identity, reviews)
    assert checked["pairs"][0]["retrieval_minus_all_input_tokens"] == 200
    reviews["judgments"][1]["checks"]["grounding"] = "fail"
    assert not score_evaluation(root, identity, reviews)["pairs"][0]["quality_matched"]
    reviews["judgments"][1]["checks"]["grounding"] = "pass"
    reviews["judgments"][1]["checks"]["f1"] = "fail"
    assert (
        score_evaluation(root, identity, reviews)["pairs"][0][
            "retrieval_minus_all_input_tokens"
        ]
        is None
    )
    reviews["judgments"][0]["receipt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stale"):
        score_evaluation(root, identity, reviews)
    with pytest.raises(FileExistsError):
        run_evaluation_cell(root, identity, "q-0", "all_evidence", complete=complete)
    assert len(calls) == 4


@pytest.mark.parametrize(
    "filename", ["suite.json", "ontology.sqlite", "all-evidence.json", "protocol.json"]
)
def test_changed_input_is_rejected_before_any_callback(prepared, filename):
    root, identity, _, _ = prepared
    path = root / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        run_evaluation_cell(
            root,
            identity,
            "q-0",
            "all_evidence",
            complete=lambda _: pytest.fail("called"),
        )


def test_unknown_usage_and_invented_citations_are_not_success_or_zero_tokens(prepared):
    root, identity, refs, _ = prepared
    wrong = {**refs[0], "snapshot_id": "0" * 64}
    r = run_evaluation_cell(
        root,
        identity,
        "q-0",
        "all_evidence",
        complete=lambda _: envelope(final([wrong]), usage=False),
    )
    assert r["result"]["status"] == "needs_review" and r["result"]["answer"]["text"]
    assert r["usage"] is None and r["calls_with_unknown_usage"] == 1
    scores = score_evaluation(root, identity)
    assert scores["cells"][0]["cited_reference_groups"] == 0
    assert scores["arms"]["all_evidence"]["cells_with_known_usage"] == 0


def test_provider_refusal_records_failure_and_stops_later_cells(prepared):
    root, identity, _, _ = prepared
    calls = []

    def reject(wire):
        calls.append(wire)
        raise ProviderRefusal("rejected fixture")

    receipt = run_evaluation_cell(
        root, identity, "q-0", "all_evidence", complete=reject
    )
    assert receipt["result"]["status"] == "failed" and receipt["model_calls"] == 1
    assert (root / "STOP.json").exists()
    with pytest.raises(ValueError, match="stopped"):
        run_evaluation_cell(root, identity, "q-0", "retrieval", complete=reject)
    scores = score_evaluation(root, identity)
    assert scores["arms"]["all_evidence"]["statuses"] == {"failed": 1, "not_run": 11}
    assert len(calls) == 1


def test_unfinished_search_keeps_round_budget_failure_and_token_counts(prepared):
    root, identity, refs, _ = prepared
    run_evaluation_cell(
        root, identity, "q-0", "all_evidence", complete=lambda _: envelope(final(refs))
    )
    receipt = run_evaluation_cell(
        root,
        identity,
        "q-0",
        "retrieval",
        complete=lambda _: envelope(
            {
                "actions": [
                    {
                        "name": "search_ontology",
                        "arguments": {"collection": "default", "query": ""},
                    }
                ],
                "answer": None,
            }
        ),
    )
    assert receipt["result"]["reason"] == "round_budget" and receipt["model_calls"] == 6
    assert receipt["usage"] == {"input_tokens": 600, "output_tokens": 60}
    assert receipt["provided_references"] == []
    assert score_evaluation(root, identity)["cells"][1]["status"] == "incomplete"


def test_interruption_retains_submitted_calls_and_partial_usage(prepared):
    root, identity, refs, _ = prepared
    run_evaluation_cell(
        root, identity, "q-0", "all_evidence", complete=lambda _: envelope(final(refs))
    )
    attempts = []

    def interrupt(wire):
        attempts.append(wire)
        if len(attempts) == 2:
            raise KeyboardInterrupt()
        return envelope(
            {
                "actions": [
                    {
                        "name": "search_ontology",
                        "arguments": {"collection": "default", "query": ""},
                    }
                ],
                "answer": None,
            }
        )

    with pytest.raises(KeyboardInterrupt):
        run_evaluation_cell(root, identity, "q-0", "retrieval", complete=interrupt)
    scores = score_evaluation(root, identity)
    row = scores["cells"][1]
    assert row["status"] == "interrupted" and row["model_calls"] == 2
    assert row["usage"] is None and row["calls_with_unknown_usage"] == 1
    assert row["known_usage"] == {"input_tokens": 100, "output_tokens": 10}
    assert row["tool_calls"] is None and row["known_tool_calls_lower_bound"] == 1
    assert row["receipt_sha256"] is None
    assert scores["arms"]["retrieval"]["statuses"] == {"interrupted": 1, "not_run": 11}
    with pytest.raises(FileExistsError):
        run_evaluation_cell(root, identity, "q-0", "retrieval", complete=interrupt)
    assert len(attempts) == 2


def test_handwritten_suite_matches_original_fixture_units_and_balances_formats():
    import importlib.util

    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "fixtures", repo / "scripts/cross_format_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = json.loads((repo / "evaluations/ontology_questions_v1.json").read_bytes())
    expected = {
        f"{p}{i}": text
        for p, profile in module.PROFILES.items()
        for i, text in enumerate(profile["units"], 1)
    }
    assert suite["source_units"] == expected
    assert len(suite["questions"]) == 12 and len(suite["corpus"]) == 6
    from sr_adapter.ontology_evaluation import _validate_suite

    _validate_suite(suite)
    for q in suite["questions"]:
        assert any(r["kind"] == "forbidden" for r in q["rubric"])
        assert any(
            r["id"] == "grounding" and r["kind"] == "required" for r in q["rubric"]
        )
        names = {
            r["name"] for g in q["evidence_groups"] for r in g["acceptable_references"]
        }
        assert len(names) == 2 and len({Path(n).suffix for n in names}) == 2
        assert all(n in q["question"] for n in names)
    duplicate = deepcopy(suite)
    duplicate["questions"][1]["id"] = duplicate["questions"][0]["id"]
    with pytest.raises(ValueError):
        _validate_suite(duplicate)
