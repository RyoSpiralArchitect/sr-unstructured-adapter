"""Offline regressions against reviewed public-field projections. No live requests."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from sr_adapter.recovery_analysis import explain_recovery
from sr_adapter.recovery_archive import read_recovery_archive


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import demo_public_recovery
    import public_recovery_cases
    import public_recovery_sources

    facts, evidence = public_recovery_sources.load_snapshot()
    return (demo_public_recovery, public_recovery_cases, public_recovery_sources, facts,
            public_recovery_cases.build_cases(facts, evidence))


def _plans(cases, key):
    return {frozenset(p["changes"]) for p in cases[key]["search"]["frontier"]}


def test_coverage_matches_every_reviewed_scenario_and_never_assumes_missing_facts(demo):
    from compare_recovery_coverage import public_comparison

    rows = public_comparison()
    assert rows.keys() == demo[-1].keys()
    for key, row in rows.items():
        assert row["before_id"] == demo[-1][key]["search"]["search_id"]
        if not row["assumptions"]:
            assert row["before_id"] == row["after_id"]
        if row["status"] == "undetermined":
            assert not row["assumptions"]
    assert rows["jp-decline"]["assumptions"]["requires_any"] == [
        ["desk", "first", "rapid"], ["desk", "rapid", "second"]]
    assert ["trim-total"] in rows["jp-split"]["assumptions"]["requires_any"]
    assert rows["uk-amend"]["checks_after"] < rows["uk-amend"]["checks_before"]
    assert rows["uk-deadline"]["after"] == 1 and rows["uk-deadline"]["checks_after"] == 0


def test_japan_guard_scope_caps_combinations_and_named_resources(demo):
    _, _, _, facts, cases = demo
    award = facts["jp-award.xlsx"]
    assert (award["event"], award["contract_yen"], award["planned_yen"]) == ("repeat_no_winner", 19800000, 20000000)
    fast, desk, part, split = (frozenset(k.split()) for k in ("rapid", "desk", "first", "first second"))
    assert _plans(cases, "jp-repeat") == _plans(cases, "jp-none") == {fast, part}
    assert _plans(cases, "jp-protected") == {fast, desk}
    assert _plans(cases, "jp-unchanged") == {frozenset()}
    assert _plans(cases, "jp-lower-ceiling") == {frozenset(["restore-ceiling"])}
    assert cases["jp-lower-ceiling"]["inputs"]["context"]["simulated_planned_yen"] == 19999999
    assert _plans(cases, "jp-decline") == {fast, desk, split}
    assert _plans(cases, "jp-capped") == {split}
    assert _plans(cases, "jp-overlap") == {fast, desk}
    assert _plans(cases, "jp-one-yen") == {k | {"trim-total"} for k in (fast, desk, split)}
    assert _plans(cases, "jp-split") == _plans(cases, "jp-one-yen")
    assert cases["jp-split"]["inputs"]["context"]["simulated_parts_yen"] == [9900000, 9900001]
    assert cases["jp-split-no"]["search"]["status"] == "no_solution"
    assert cases["jp-split-unknown"]["search"]["status"] == cases["jp-first"]["search"]["status"] == "undetermined"
    assert "jp-rules.xml:article-99_3-1" not in cases["jp-repeat"]["evidence"]
    assert "jp-rules.xml:article-99_2-1" not in cases["jp-decline"]["evidence"]
    assert "jp-rules.xml:article-102_4-1-7" not in cases["jp-first"]["evidence"]
    assert explain_recovery(cases["jp-overlap"]["search"], ["first", "second"])["overlaps"][0]["overlap_us"] == 180000000


def test_uk_actual_notices_exemptions_and_releases(demo):
    _, policy, _, facts, cases = demo
    rapid, desk, pair = (frozenset(k.split()) for k in ("rapid", "desk", "first second"))
    assert _plans(cases, "uk-framework") == {rapid, desk, pair}
    assert _plans(cases, "uk-voluntary") == _plans(cases, "uk-calendar") == {desk, pair}
    assert cases["uk-short"]["search"]["status"] == "undetermined"
    assert cases["uk-deadline"]["search"]["status"] == "no_solution"
    assert cases["uk-wait"]["search"]["frontier"][0]["cost"] == {
        "changes": 0, "impact_count": 0, "peak_minutes": 0, "elapsed_us": 18*86400_000_000}
    for name, day in (("uk-notice", "2026-01-05"), ("uk-later", "2026-01-07"),
                      ("uk-calendar", "2027-01-05"), ("uk-long", "2027-01-07")):
        assert {p["ready_at"] for p in cases[name]["search"]["frontier"]} == {day + "T09:00:00Z"}
    assert all(cases[name]["inputs"]["context"]["reported_end"] == "2025-12-31"
               for name in ("uk-later", "uk-notice"))
    for other in ("084485-2025", "084477-2025", "084444-2025"):
        if other == "084444-2025":
            # Missing a scheduled field must not become an instant release.
            facts = deepcopy(facts)
            next(r for r in facts["hour.json"] if r["id"] == other)["awards"][0]["signature"] = [None]
        with pytest.raises(ValueError, match="reviewed"):
            policy._britain(facts, actual=other)
    with pytest.raises(ValueError, match="winter"):
        policy._day("2026-06-01T00:00:00Z")


def test_duplicated_notice_does_not_expand_the_target_or_leak_the_future(demo):
    _, policy, sources, facts, cases = demo
    observed = facts["notice.json"]
    amendment = observed["amendment"]
    assert amendment["carriers"] == ["1", "2", "3"] and amendment["target_lot"] == "3"
    assert cases["uk-sign"]["search"]["status"] == "undetermined"
    repair = cases["uk-amend"]["search"]
    assert explain_recovery(repair, ["rapid"])["protected_hits"] == ["lot-1", "lot-2"]
    assert all(plan["affected"] == ["lot-3"] for plan in repair["frontier"])
    assert "observed_later" not in str(cases)
    changed = deepcopy(facts)
    del changed["notice.json"]["observed_later"]
    assert cases["uk-amend"] == policy._amendment(changed)
    ambiguous = [{"id": "1", "relatedLots": ["1"], "amendments": [{"id": "new", "description": "Lots 1 and 3"}]}]
    assert sources.amendment_scope(ambiguous, "new")["target_lot"] is None
    changed["notice.json"]["amendment"]["target_lot"] = None
    with pytest.raises(ValueError):
        policy._amendment(changed)


def test_denominators_and_archive_digests(demo, tmp_path):
    script, _, sources, facts, cases = demo
    out = tmp_path / "demo"
    result = script.run(out)
    assert result["source_xml_opened"] is False and len(result["scenarios"]) == len(cases) == 24
    day, hour = (result["calendar"][k] for k in ("day.json", "hour.json"))
    assert (day["releases"], day["awards"], day["comparison"]) == (77, 96, {"missing": 96})
    assert (hour["releases"], hour["without_awards"], hour["awards"]) == (75, 18, 64)
    assert hour["comparison"] == {"before": 3, "same": 4, "after": 6, "missing": 51}
    assert hour["by_group"]["open_above"] == {"same": 1, "after": 3}
    assert hour["observed_ends"] == hour["end_matches_eighth"] == hour["changed_comparisons"] == 5
    stored = read_recovery_archive(out / "recovery.sqlite", expected_id=result["archive_id"])
    assert stored["cases"] == cases
    for k, v in cases.items():
        assert v["search"]["unchecked"] == 0
        assert v["search"]["compatible_sets"] == len(v["search"]["trials"]) + v["search"]["pruned"]
        assert set(v["evidence"]).issubset(stored["evidence"])
    facts["jp-award.xlsx"]["contract_yen"] += 1
    (tmp_path / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        sources.load_snapshot(tmp_path)
    with pytest.raises(ValueError, match="Changed"):
        sources._xml("jp-rules.xml", b"<law/>")
    with pytest.raises(ValueError, match="OGL"):
        sources._releases(b'{"license":"unknown"}')


def test_compare_exact_notice_count_and_scope_against_public_evidence(demo, tmp_path):
    from sr_adapter.recovery_context import check_recovery_facts

    script, _, _, _, _ = demo
    report = script.run(tmp_path / "public")
    fields = {
        name: {"evidence_id": "notice.json:084418-2025", "path": ["facts", "amendment", leaf], "operation": op}
        for name, leaf, op in [("carrier_count", "carriers", "count"), ("target", "target_lot", "value")]
    }
    result = check_recovery_facts(tmp_path / "public/recovery.sqlite", archive_id=report["archive_id"],
                                  case_id="uk-amend", fields=fields, reported={"carrier_count": 4, "target": "3"})
    assert result["status"] == "review"
    assert result["fields"]["carrier_count"]["expected"] == 3
    assert result["fields"]["target"]["status"] == "matched"


def test_notice_rejects_many_contracts_per_projected_award_and_duplicate_awards(demo):
    _, _, sources, facts, _ = demo
    pinned = facts["notice.json"]
    awards = [{"id": key, "relatedLots": lots} for key, lots in pinned["award_lots"].items()]
    contracts = [{"awardID": key, "dateSigned": value, "id": key}
                 for key, value in pinned["observed_later"]["dates_signed"].items()]
    common = {"tag": [], "ocid": sources.OCID, "date": pinned["published"]}
    prior = dict(common, id="078613-2025", awards=awards)
    change = dict(common, id=sources.UPDATE, awards=awards, tender={"specialRegime": []})
    later = dict(common, id="030046-2026", contracts=contracts)

    def project():
        package = {"license": "https://" + sources.OGL, "releases": [prior, change, later]}
        return sources._notice(json.dumps(package).encode())

    assert project()["observed_later"]["dates_signed"] == pinned["observed_later"]["dates_signed"]
    other = dict(contracts[-1], id="4", dateSigned="2026-03-29T09:00:00Z")
    for repeated in ([other, *contracts], [*contracts, other], [*contracts, contracts[-1]]):
        later["contracts"] = repeated
        with pytest.raises(ValueError, match="awardID"):
            project()
    later["contracts"] = contracts
    for release in (prior, change):
        release["awards"] = [*awards, awards[0]]
        with pytest.raises(ValueError, match="Duplicate"):
            project()
        release["awards"] = awards
