"""A relationship role may narrow an evidence lookup without concealing unclassified alternatives."""
import json

import pytest

from sr_adapter.cli import main
from sr_adapter.recovery_requirements import requirement_document, requirement_request
from sr_adapter.relation_sources import read_source
from sr_adapter.requirement_archive import write_requirement_archive
from sr_adapter.requirement_roles import lookup_requirement_role


BASE = dict(run_id="r", document="file.txt", subject="row", predicate="reports", via_document="rule.xml",
            via_predicate="trigger", role="object")


def _example(*, mentions=("yes", "rule"), edges=(("rule", "yes"), ("rule", "other")), layer="primary", bad=False):
    docs = [
        requirement_document(read_source(b"report", "file.txt"), layer="primary"),
        requirement_document(read_source(b"<a><b>rule one</b><b>rule two</b></a>", "rule.xml"), layer=layer),
        requirement_document(read_source(b"unrelated", "other.txt"), layer="primary"),
    ]
    spec = dict(documents=docs, terms=dict(row="record", yes="same", rule="same", other="other", third="third"),
                mode="passage", relations=dict(trigger="Rule S permits condition O", reports="Row S mentions O"))
    claims = [dict(s="row", p="reports", o=value, unit="U001") for value in mentions]
    claims += [dict(s=s, p="trigger", o=o, unit=f"U00{2+i%2}") for i, (s, o) in enumerate(edges)]
    claims += [dict(s="yes", p="trigger", o="rule", unit="U004")]
    if bad:
        claims.append(dict(s="row", p="reports", o="unknown", unit="U001"))
    return dict(spec=spec, answer={"claims": claims, "gaps": ["pending"]},
                request_id=requirement_request(spec)["request_id"], provenance={})


def _save(tmp_path, **kw):
    db = tmp_path/"values.sqlite"
    pin = write_requirement_archive(db, {"r": _example(**kw), "conflicting": _example(edges=[("yes", "rule")])})
    return db, dict(expected_id=pin, **BASE)


def test_distinct_documents_exact_direction_labels_and_witness_multiplicity(tmp_path):
    db, req = _save(tmp_path)
    report = lookup_requirement_role(db, **req)
    assert report["role_status"] == "unique" and report["value"] == "yes"
    assert report["semantic_review"] == "pending" and report["gaps"] == ["pending"]
    assert report["candidates"][0]["witnesses"] == {"subject": [3, 4], "object": []}
    assert [v["label"] for v in report["candidates"]] == ["same", "same"]
    assert [r["claim"] for r in report["claims"]] == [1, 2, 3, 4]
    assert set(report["units"]) == {"U001", "U002", "U003"}
    assert lookup_requirement_role(db, **dict(req, role="subject"))["value"] == "rule"
    assert lookup_requirement_role(db, **dict(req, via_document="other.txt"))["value"] == "rule"
    assert lookup_requirement_role(db, **dict(req, document="other.txt"))["role_status"] == "no_match"
    for change in [dict(role="wrong"), dict(via_document=None), dict(expected_id=""), dict(predicate="trigger"),
                   dict(subject="unknown"), dict(via_predicate="absent"), dict(expected_id="a"*64), dict(run_id="x")]:
        with pytest.raises(ValueError):
            lookup_requirement_role(db, **dict(req, **change))


@pytest.mark.parametrize("kw,status,matches", [
    (dict(mentions=("yes", "third")), "uncertain_role", ["yes"]),
    (dict(mentions=("yes", "other", "rule")), "multiple", ["other", "yes"]),
    (dict(edges=(("rule", "yes"), ("other", "rule"))), "uncertain_role", ["yes"]),
    (dict(edges=(("rule", "yes"), ("yes", "yes"))), "uncertain_role", []),
    (dict(edges=()), "uncertain_role", []),
    (dict(mentions=("rule",)), "no_match", []),
    (dict(bad=True), "needs_review", ["yes"]),
])
def test_missing_ambiguous_or_invalid_cannot_select(tmp_path, kw, status, matches):
    db, req = _save(tmp_path, **kw)
    result = lookup_requirement_role(db, **req)
    assert result["value"] is None and result["role_status"] == status and result["matches"] == matches


def test_no_cross_layer_join(tmp_path):
    db, req = _save(tmp_path, layer="operations")
    with pytest.raises(ValueError, match="layer"):
        lookup_requirement_role(db, **req)


def test_cli_same_value_on_parquet_copy(tmp_path, capsys):
    from sr_adapter.portable_database import export_database

    pytest.importorskip("pyarrow")
    db, req = _save(tmp_path)
    folder = tmp_path/"parquet"
    transfer = export_database(db, folder)
    args = ["knowledge", "ontology", "lookup-role", "--archive-id", req["expected_id"]]
    for key, value in BASE.items():
        args.extend(["--"+key.replace("_", "-"), value])
    for extra in (["--database", str(db)], ["--database", str(folder), "--replica-id", transfer["archive_id"]]):
        assert main(args + extra) == 0
        assert json.loads(capsys.readouterr().out) == lookup_requirement_role(db, **req)


def test_posthoc_host_inputs_and_role_queries_exclude_answers(tmp_path, monkeypatch):
    from pathlib import Path

    from sr_adapter.knowledge import sha256
    from sr_adapter.requirement_archive import read_requirement_archive
    from sr_adapter.tables import canonical_json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import probe_requirement_roles as probe

    host = probe.freeze()
    assert len(host["cases"]) == 24 and sha256(canonical_json(host)) == probe.HOST
    for case in host["cases"].values():
        assert case.keys() == {"context", "offers", "observed_at", "as_of", "limits"}
        assert all(j.keys() == {"actor_id", "minutes", "at"} for j in case["offers"].values())
        assert not set(case["limits"]) - {"deadline", "max_actor_minutes", "protected"}
        assert not set(case["context"]) & {"window", "observed_row", "stated", "target_lot", "consultation"}
        if case["context"].get("case_basis_observed"):
            assert case["context"]["event"] is None
    monkeypatch.setattr(probe, "build_cases", lambda *a: pytest.fail("Reference read at prediction time"))
    monkeypatch.setattr(probe, "load_snapshot", lambda *a: pytest.fail("Snapshot read at prediction time"))
    raw = _example()
    raw["spec"]["documents"][0]["name"] = "jp-award.xlsx"
    raw["spec"]["documents"][1]["name"] = "jp-rules.xml"
    raw["spec"]["terms"]["row6"] = raw["spec"]["terms"].pop("row")
    for claim in raw["answer"]["claims"]:
        if claim["s"] == "row":
            claim["s"] = "row6"
    raw["request_id"] = requirement_request(raw["spec"])["request_id"]
    db = tmp_path/"case.sqlite"
    pin = write_requirement_archive(db, {"r": raw})
    archive = read_requirement_archive(db, expected_id=pin)
    with pytest.raises(probe.EvidenceGap, match="ambiguous"):
        probe.Observed(archive, "r", False).value("row6", "reports")
    obs = probe.Observed(archive, "r", True)
    assert obs.value("row6", "reports") == "yes" and obs.used == {1, 2, 3, 4}
    host["cases"]["jp-repeat"]["expected"] = "injected"
    with pytest.raises(ValueError, match="frozen"):
        probe.predict(host, db, pin, "combined", True)


def test_work_audit_explains_orphans_and_rejects_lost_alternatives(tmp_path, capsys):
    from sr_adapter.requirement_binding import audit_requirement_work, bind_requirement_work
    from test_recovery_requirements import fixture

    db = tmp_path/"audit.sqlite"
    full, reduced = fixture(), fixture()
    del reduced["answer"]["claims"][1]
    pin = write_requirement_archive(db, {"source": fixture("primary"), "full": full, "lost": reduced})
    assert audit_requirement_work(db, expected_id=pin, run_id="full")["coverage"] == "connected"
    with pytest.raises(ValueError, match="operations"):
        audit_requirement_work(db, expected_id=pin, run_id="source")
    out = audit_requirement_work(db, expected_id=pin, run_id="lost")
    assert out["coverage"] == "needs_review"
    assert out["findings"] == [{"reason": "impact_without_option", "term": "a", "claims": [3]},
                               {"reason": "unreachable_propagation", "term": "book", "claims": [5]}]
    args = dict(expected_id=pin, run_id="lost", accepted=[1, 2, 3, 4, 5], active_guards=["fix"],
                offered=["a", "b"], complete=True)
    assert bind_requirement_work(db, **args)["alternatives"] == {"need": ["b"]}
    with pytest.raises(ValueError, match="disconnected"):
        bind_requirement_work(db, **args, require_connected=True)
    with pytest.raises(ValueError):
        bind_requirement_work(db, **args, require_connected=1)
    assert main(["knowledge", "ontology", "audit-work", "--database", str(db), "--archive-id", pin,
                 "--run-id", "lost"]) == 0
    assert json.loads(capsys.readouterr().out) == out


def test_unreachable_impact_cycles_have_no_implicit_seed(tmp_path):
    from sr_adapter.requirement_binding import audit_requirement_work
    from test_recovery_requirements import fixture

    run = fixture()
    rows = run["answer"]["claims"]
    rows += [dict(rows[-1], s="copy", o="book")]
    rows += [dict(rows[-1], s="a", o="b"), dict(rows[-1], s="b", o="a")]
    del rows[0]
    db = tmp_path/"audit.sqlite"
    pin = write_requirement_archive(db, {"x": run})
    report = audit_requirement_work(db, expected_id=pin, run_id="x")
    reasons = [(i["reason"], i.get("term")) for i in report["findings"]]
    assert reasons == [("no_required_work", None), ("option_without_need", "need"),
                       ("unreachable_propagation", "a"), ("unreachable_propagation", "b")]


def test_audit_scope_does_not_join_another_documents_options(tmp_path):
    from copy import deepcopy
    from sr_adapter.requirement_binding import audit_requirement_work, bind_requirement_work
    from test_recovery_requirements import fixture

    run = fixture()
    doc = deepcopy(run["spec"]["documents"][0])
    doc["name"] = "unconnected.txt"
    run["spec"]["documents"].append(doc)
    run["request_id"] = requirement_request(run["spec"])["request_id"]
    for c in run["answer"]["claims"][1:]:
        c["unit"] = "U002"
    db = tmp_path/"audit.sqlite"
    pin = write_requirement_archive(db, {"run": run})
    args = dict(expected_id=pin, run_id="run")
    with pytest.raises(ValueError, match="Select"):
        audit_requirement_work(db, **args)
    assert audit_requirement_work(db, **args, document="tasks.txt")["findings"] == [
        {"term": "need", "reason": "need_without_option", "claims": [1]}]
    with pytest.raises(ValueError, match="one work"):
        bind_requirement_work(db, **args, accepted=[1, 2, 3, 4, 5, 6], active_guards=["fix"],
                              offered=["a", "b"], complete=True, require_connected=True)


def test_single_and_shared_omissions_preserve_original_rows(tmp_path, monkeypatch):
    from pathlib import Path
    from sr_adapter.requirement_archive import read_requirement_archive
    from test_recovery_requirements import fixture

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from probe_work_omissions import _different, _omit, compare_cases

    runs = {"a": fixture()}
    c = runs["a"]["answer"]["claims"][1]
    original, left, right = (tmp_path/name for name in ("original", "left", "right"))
    pin = write_requirement_archive(original, runs)
    lid = _omit(runs, "a", c, pin, left)
    rid = _omit(runs, "a", c, pin, right)
    assert _different(original, left, "a", pin, lid)
    assert not _different(left, right, "a", lid, rid)
    assert read_requirement_archive(original, expected_id=pin)["runs"] == runs
    case = dict(work="a", status="minimum", required=["fix"], review=None, block=None,
                search_id="original", plans=[["desk"]], frontier=[])
    changed = dict(case, search_id="other", plans=[["fast"]])
    result = compare_cases({"x": case}, {"x": changed})
    assert result["visible"] == ["x"] and result["status"] == []
    with pytest.raises(ValueError, match="held case"):
        compare_cases({"x": case}, {"x": dict(changed, hold="late")})
    held = compare_cases({"x": case}, {"x": {"work": "a", "hold": "repeat"}})
    assert held["held"] == ["x"] and held["visible"] == held["search"] == []


def test_work_disagreement_skips_only_the_affected_search(tmp_path, monkeypatch):
    from pathlib import Path
    from test_recovery_requirements import fixture

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import probe_requirement_roles as probe

    def unexpected(*args, **kwargs):
        pytest.fail("A held work run must never enter the search")

    monkeypatch.setattr(probe, "plan_recovery", unexpected)
    # Only Japanese cases can reach a primary record when we lift the
    # corresponding hold. The other two cohorts must stay held.
    db = tmp_path/"work"
    holds = {"passage." + name: "repeat mismatch" for name in ("ja-work", "en-work", "en-lot")}
    runs = {key: fixture() for key in holds}
    runs["passage.ja-source"] = fixture("primary")
    pin = write_requirement_archive(db, runs)
    host = probe.freeze()
    held = probe.predict(host, db, pin, "combined", True, work_holds=holds)["cases"]
    assert len(held) == 24
    assert {v["work"] for v in held.values()} == holds.keys()
    assert all(v == {"hold": "repeat mismatch", "work": v["work"]} for v in held.values())
    with pytest.raises(ValueError, match="held work"):
        probe.predict(host, db, pin, "combined", True, work_holds={"wrong": "repeat"})
    def primary(obs, context):
        assert context["jurisdiction"] == "JP"
        raise probe.EvidenceGap("reached primary")

    monkeypatch.setattr(probe, "_ja", primary)
    del holds["passage.ja-work"]
    partial = probe.predict(host, db, pin, "combined", True, work_holds=holds)["cases"]
    assert {k for k, v in partial.items() if v["hold"] == "reached primary"} == {
        k for k, v in held.items() if v["work"] == "passage.ja-work"}
