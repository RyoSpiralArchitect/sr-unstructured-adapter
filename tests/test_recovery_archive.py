"""The stored result, costs, SQL projections and provenance must agree."""
from contextlib import closing
from copy import deepcopy
import sqlite3

import pytest

from sr_adapter.knowledge import sha256
from sr_adapter.recovery_archive import read_recovery_archive, write_recovery_archive
from sr_adapter.recovery_plans import plan_recovery, verify_recovery
from sr_adapter.tables import canonical_json
from test_recovery_plans import START, END, act, run


def test_replay_freezes_evidence_and_rechecks_evaluator():
    answer = {"reason": {"tested": []}}

    def check(changes, at):
        answer["reason"]["tested"][:] = changes
        answer["outcome"] = "reachable" if changes else "blocked"
        return answer

    search = plan_recovery([act("X", "A", 20, 10)], observed_at=START, as_of=END, evaluate=check)
    assert search["trials"][0]["reason"] == {"tested": []}
    assert verify_recovery(search) == verify_recovery(search, evaluate=check) == search
    with pytest.raises(ValueError, match="replay"):
        verify_recovery(search, evaluate=lambda ids, at: {"outcome": "blocked"})
    for key in ("frontier", "plans", "schedule", "trials"):
        with pytest.raises(ValueError):
            verify_recovery({**search, key: []})
    falsified = deepcopy(search)
    falsified.pop("search_id")
    falsified["frontier"][0]["cost"]["peak_minutes"] += 1
    falsified["search_id"] = sha256(canonical_json(falsified))
    with pytest.raises(ValueError, match="replay"):
        verify_recovery(falsified)
    for bad in ({"note": {1: "x"}}, {"note": {2}}, {"value": float("nan")}):
        with pytest.raises(ValueError, match="JSON"):
            plan_recovery([], observed_at=START, as_of=END, evaluate=lambda *_: dict(bad, outcome="reachable"))


def test_archive_checkpoint_and_readback(tmp_path):
    path = tmp_path / "summary %#試験.db"
    actions = [act("quick", "A", 30, 20, "core", slot="sign"),
               act("slow", "B", 60, 10, "aux", slot="sign")]
    search = run(actions, {frozenset(["quick"]), frozenset(["slow"])},
                 planning={"impact_edges": [["core", "aux"]]})
    cases = {"ja": dict(search=search, inputs={"limit": 55}, evidence=["e"]),
             "zero": dict(search=run([], {frozenset()}), inputs={}, evidence=[]),
             "limited": dict(search=run(actions, set(), max_checks=1), inputs={}, evidence=[])}
    evidence = {"e": {"label": "根拠", "page": 2}}
    pinned = write_recovery_archive(path, cases=cases, evidence=evidence)
    before = path.read_bytes()
    replay = read_recovery_archive(path, expected_id=pinned)
    assert replay["cases"] == cases and replay["evidence"] == evidence
    assert replay["archive_id"] == write_recovery_archive(tmp_path / "b.db", cases=dict(reversed(list(cases.items()))),
                                                         evidence=evidence)
    with pytest.raises(ValueError, match="identifier"):
        read_recovery_archive(path, expected_id="x")
    with pytest.raises(FileExistsError):
        write_recovery_archive(path, cases=cases, evidence=evidence)
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT sum(on_frontier),sum(minimum_count_plan) FROM trial").fetchone() == (3, 3)
        assert conn.execute("SELECT count(*) FROM step").fetchone() == (2,)
        assert conn.execute("SELECT sum(minutes) FROM actor_load").fetchone() == (30,)
        assert conn.execute("SELECT count(*) FROM impact").fetchone() == (3,)
        conn.execute("UPDATE trial SET peak_minutes=1")
        conn.commit()
    with pytest.raises(ValueError, match="projection mismatch in trial"):
        read_recovery_archive(path, expected_id=pinned)
    for invalid in (["bad"], ["e", "e"]):
        with pytest.raises(ValueError, match="reference"):
            write_recovery_archive(tmp_path / "invalid.db",
                                   cases={"ja": dict(cases["ja"], evidence=invalid)}, evidence=evidence)
        assert not (tmp_path / "invalid.db").exists()
