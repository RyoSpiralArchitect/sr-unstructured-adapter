"""Normalized, replayable SQLite schedules. The candidate rows are simulations."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .knowledge import sha256
from .recovery_plans import _id
from .recovery_schedule import verify_schedule
from .tables import canonical_json

_PROFILE = "schedule_archive/1"
_TABLES = {
    "sched_metadata": "profile TEXT PRIMARY KEY, archive_id TEXT",
    "sched_search": """name TEXT PRIMARY KEY, schedule_id TEXT, status TEXT, order_checks INTEGER,
        minimum_changes INTEGER, result_json TEXT""",
    "sched_plan": """name TEXT REFERENCES sched_search, plan_no INTEGER, on_frontier INTEGER,
        is_minimum INTEGER, ready_at TEXT, changes INTEGER, elapsed_us INTEGER,
        peak_minutes INTEGER, impact_count INTEGER, PRIMARY KEY(name,plan_no)""",
    "sched_step": """name TEXT, plan_no INTEGER, action_id TEXT, actor_id TEXT,
        starts_at TEXT, earliest_finish TEXT, latest_finish TEXT, PRIMARY KEY(name,plan_no,action_id),
        FOREIGN KEY(name,plan_no) REFERENCES sched_plan""",
    "sched_impact": """name TEXT, plan_no INTEGER, target_id TEXT, PRIMARY KEY(name,plan_no,target_id),
        FOREIGN KEY(name,plan_no) REFERENCES sched_plan""",
    "sched_load": """name TEXT, plan_no INTEGER, scenario TEXT, actor_id TEXT, minutes INTEGER,
        PRIMARY KEY(name,plan_no,scenario,actor_id), FOREIGN KEY(name,plan_no) REFERENCES sched_plan""",
}


def _project(schedules):
    if type(schedules) is not dict or not 1 <= len(schedules) <= 256:
        raise ValueError("Supply 1..256 named schedules")
    rows = {k: [] for k in _TABLES}
    for name, value in schedules.items():
        result = verify_schedule(value)
        rows["sched_search"].append((_id(name), result["schedule_id"], result["status"], result["order_checks"],
                                     result["minimum_changes"], canonical_json(result).decode()))
        efficient = {tuple(p["changes"]) for p in result["frontier"]}
        plans = {tuple(p["changes"]): p for p in result["plans"] + result["frontier"]}
        for n, (keys, plan) in enumerate(sorted(plans.items()), 1):
            rows["sched_plan"].append((name, n, int(keys in efficient), int(len(keys) == result["minimum_changes"]),
                                       plan["ready_at"], *(plan["cost"][k] for k in result["objectives"])))
            rows["sched_step"].extend((name, n, t["id"], t["actor_id"], t["start"], t["earliest_finish"],
                                       t["latest_finish"]) for t in plan["timeline"])
            rows["sched_impact"].extend((name, n, target) for target in plan["affected"])
            for scenario, loads in plan["actor_minutes"].items():
                rows["sched_load"].extend((name, n, scenario, k, v) for k, v in loads.items())
    for group in rows.values():
        group.sort()
    rows["sched_metadata"] = [(_PROFILE, sha256(canonical_json([_PROFILE, rows])))]
    return rows


def write_schedule_archive(path, schedules):
    """Recompute plans before creating a new, independent file."""
    rows = _project(schedules)
    path = Path(path).absolute()
    with path.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            for name, schema in _TABLES.items():
                db.execute(f"CREATE TABLE {name}({schema}) WITHOUT ROWID")
                if rows[name]:
                    params = ",".join("?" for _ in rows[name][0])
                    db.executemany(f"INSERT INTO {name} VALUES ({params})", rows[name])
            db.commit()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return rows["sched_metadata"][0][1]


def read_schedule_archive(path, *, expected_id=None):
    """Verify the search and every scalar projection against the supplied pin."""
    with closing(sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if (db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                or db.execute("PRAGMA foreign_key_check").fetchone() is not None):
            raise ValueError("Invalid schedule archive structure")
        schedules = {name: json.loads(value) for name, value in db.execute("SELECT name,result_json FROM sched_search")}
        rows = _project(schedules)
        pin = rows["sched_metadata"][0][1]
        if expected_id is not None and pin != expected_id:
            raise ValueError("Schedule archive identifier mismatch")
        for name, expected in rows.items():
            if sorted(db.execute(f"SELECT * FROM {name}")) != expected:
                raise ValueError(f"Schedule projection mismatch in {name}")
    return {"archive_id": pin, "profile": _PROFILE, "schedules": schedules}
