"""Only the host-bound schedule may supply costs, roles, releases and scope."""

import pytest

from sr_adapter.recovery_context import pack_recovery_context, resolve_recovery_selection
from sr_adapter.recovery_plans import plan_recovery
from test_recovery_plans import START, END, act, run

SCOPE = "0" * 64


def test_context_pins_indistinguishable_searches_to_case_and_archive():
    search = run(
        [act("first", "A", 20, 10, "p"), act("second", "B", 45, 20, "p")], {frozenset(["first", "second"])}
    )
    packet = pack_recovery_context({"one": search, "two": search}, scope_id=SCOPE)
    assert packet["columns"][2] == "elapsed_minutes"
    one, two = (packet["cases"][k] for k in ("one", "two"))
    assert one["reference"] != two["reference"]
    assert one["frontier"] == [[["first", "second"], 2, 45, 20, 1]]
    selection = dict(scope_id=SCOPE, case_id="one", reference=one["reference"], changes=["second", "first"])
    result = resolve_recovery_selection(search, **selection)
    assert result["simulation_only"] and result["plan"] == search["frontier"][0]
    assert [offer["actor_id"] for offer in result["offers"]] == ["A", "B"]
    assert resolve_recovery_selection(search, **selection, reported_cost=result["plan"]["cost"]) == result
    for edit in (
        {"scope_id": "a" * 64},
        {"case_id": "two"},
        {"reference": two["reference"]},
        {"changes": []},
        {"changes": ["first", "second", "first"]},
        {"reported_cost": {"changes": 1}},
    ):
        with pytest.raises(ValueError):
            resolve_recovery_selection(search, **dict(selection, **edit))
    for opts in ({"max_plans": 0}, {"max_bytes": 100}, {"scope_id": "other"}):
        with pytest.raises(ValueError):
            pack_recovery_context({"a": search}, **dict({"scope_id": SCOPE}, **opts))


def test_unknown_status_ties_truncation_and_exact_subminute_units():
    offers = [act(k, k, 30, 10, slot="same") for k in "abc"]
    plans = run(offers, {frozenset(k) for k in "abc"})
    waiting = run([], {frozenset()}, planning={"not_before": "2026-01-08T09:00:00.000010Z"})
    unknown = plan_recovery([], observed_at=START, as_of=END, evaluate=lambda *_: {"outcome": "undetermined"})
    packet = pack_recovery_context(
        {"t": plans, "wait": waiting, "unknown": unknown}, scope_id=SCOPE, max_plans=1
    )
    assert packet["columns"][2] == "elapsed_us"
    ties = packet["cases"]["t"]
    assert ties["frontier_count"] == 3 and len(ties["frontier"]) == 1 and ties["truncated"]
    assert packet["cases"]["wait"]["frontier"] == [[[], 0, 10, 0, 0]]
    entry = packet["cases"]["unknown"]
    assert entry["status"] == "undetermined" and entry["frontier"] == []
    with pytest.raises(ValueError, match="certified"):
        resolve_recovery_selection(
            unknown, scope_id=SCOPE, case_id="unknown", reference=entry["reference"], changes=[]
        )


def test_fact_verifier_distinguishes_omission_missing_fields_zero_repeats_and_booleans(tmp_path):
    from sr_adapter.recovery_archive import write_recovery_archive
    from sr_adapter.recovery_context import check_recovery_facts

    path = tmp_path / "archive.sqlite"
    base = {"search": run([], {frozenset()}), "inputs": {}}
    pin = write_recovery_archive(
        path,
        cases={"x": dict(base, evidence=["a"]), "y": dict(base, evidence=["b"])},
        evidence={"a": {"rows": ["1", "1", "3"], "empty": [], "valid": True}, "b": {"rows": ["4"]}},
    )

    def check(report, key="a", component="rows", op="count", **opts):
        return check_recovery_facts(
            path,
            archive_id=opts.get("archive", pin),
            case_id="x",
            fields={"n": {"evidence_id": key, "path": [component], "operation": op}},
            reported=report,
        )

    assert check({"n": 3})["status"] == "matched"
    assert check({"n": 4})["fields"]["n"]["status"] == "mismatch"
    assert check({"n": 0}, component="empty")["status"] == "matched"
    assert check({"n": 1}, component="valid", op="value")["status"] == "review"
    assert check({"n": 0}, component="missing")["fields"]["n"]["status"] == "unavailable"
    assert check({})["fields"]["n"]["status"] == "not_reported"
    report = {"n": ["1", "1", "3"]}
    fields = {"n": {"evidence_id": "a", "path": ["rows"], "operation": "value"}}
    audit = check_recovery_facts(path, archive_id=pin, case_id="x", fields=fields, reported=report)
    assert audit["status"] == "matched"
    report["n"].append("4")
    fields["n"]["path"][0] = "empty"
    assert audit["fields"]["n"]["reported"] == ["1", "1", "3"]
    assert audit["fields"]["n"]["path"] == ["rows"]
    with pytest.raises(ValueError, match="outside"):
        check({"n": 1}, key="b")
    for override in ({"component": True}, {"archive": None}, {"component": -1}, {"op": "sql"}):
        with pytest.raises(ValueError):
            check({"n": 0}, **override)
    for report in ({"k": 1}, {"n": {"path": []}}, {"n": [False] * 65}):
        with pytest.raises(ValueError):
            check(report)
    with pytest.raises(ValueError, match="string keys"):
        write_recovery_archive(
            tmp_path / "bad.db", cases={"x": dict(base, evidence=[])}, evidence={"x": {2: "value"}}
        )


def test_source_and_forecast_citations_are_separate_exact_and_scoped():
    from sr_adapter.recovery_context import check_recovery_citations

    result = run([], {frozenset()})
    searches = {"y": result, "x": result}
    packet = pack_recovery_context(searches, scope_id=SCOPE)
    x, y = (packet["cases"][name]["reference"] for name in "xy")
    opts = dict(scope_id=SCOPE, source_ids=["section-51", "notice"], required_sources=["section-51"],
                required_cases=["x", "y"])
    citations = ["section-51", x, y]
    audit = check_recovery_citations(searches, **opts, citations=citations)
    assert audit["status"] == "matched" and audit["case_references"] == {"x": x, "y": y}
    assert audit["source_ids"] == ["section-51"]
    malformed = x[:42] + x[43:]
    trouble = check_recovery_citations(searches, **opts, citations=[y, y, malformed, "verified_forecast_simulation"])
    assert trouble["status"] == "review" and trouble["missing_cases"] == ["x"]
    assert trouble["missing_sources"] == ["section-51"]
    assert trouble["duplicates"] == [y] and trouble["unknown"] == [malformed, "verified_forecast_simulation"]
    assert trouble["case_references"] == {"y": y}
    foreign = check_recovery_citations(searches, **dict(opts, scope_id="a" * 64), citations=citations)
    assert foreign["missing_cases"] == ["x", "y"] and not foreign["case_references"]
    assert check_recovery_citations({}, scope_id=SCOPE, source_ids=["a"], citations=["a"])["status"] == "matched"
    assert check_recovery_citations({}, scope_id=SCOPE, source_ids=[], citations=[])["status"] == "not_reported"
    for edit in ({"source_ids": [x, "section-51"]}, {"scope_id": "wrong"}, {"required_cases": ["z"]},
                 {"required_sources": ["z"]}, {"source_ids": ["section-51", "section-51"]},
                 {"citations": [None]}, {"citations": ["x"] * 513}, {"citations": "section-51"}):
        with pytest.raises(ValueError):
            check_recovery_citations(searches, **{**opts, "citations": citations, **edit})
    with pytest.raises(ValueError, match="replay"):
        check_recovery_citations(dict(searches, x=dict(result, status="limited")), **opts, citations=citations)
