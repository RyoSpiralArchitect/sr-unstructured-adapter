"""Link evidence, human expectations, reviewed searches and calendars in one file.

The host supplies applicability and resource assumptions. Comparison runs are
scored but cannot satisfy a missing statement in the planning inputs.
"""
import json

from . import archive_sqlite, recovery_archive, requirement_archive, schedule_archive
from .knowledge import sha256
from .recovery_plans import _id, validate_planning
from .requirement_binding import _bind
from .requirement_review import checked_rubric, compare, key, near_misses
from .tables import canonical_json

_PROFILE = "recovery_study/1"
_TABLES = {
    "study_metadata": """profile TEXT PRIMARY KEY, archive_id TEXT NOT NULL, requirement_id TEXT NOT NULL,
        planning_input_id TEXT NOT NULL, recovery_id TEXT NOT NULL, schedule_id TEXT NOT NULL""",
    "study_run": "run_id TEXT PRIMARY KEY REFERENCES req_run, cohort TEXT NOT NULL",
    "study_expected": """run_id TEXT REFERENCES study_run, reference_no INTEGER, subject TEXT NOT NULL,
        predicate TEXT NOT NULL, object TEXT NOT NULL, allowed_units_json TEXT NOT NULL,
        cues_json TEXT NOT NULL, verdict TEXT NOT NULL, PRIMARY KEY(run_id, reference_no)""",
    "study_match": """run_id TEXT, reference_no INTEGER, claim_no INTEGER,
        PRIMARY KEY(run_id, reference_no, claim_no),
        FOREIGN KEY(run_id,reference_no) REFERENCES study_expected,
        FOREIGN KEY(run_id,claim_no) REFERENCES req_claim""",
    "study_difference": """run_id TEXT, reference_no INTEGER, claim_no INTEGER, field TEXT NOT NULL,
        PRIMARY KEY(run_id, reference_no, claim_no),
        FOREIGN KEY(run_id,reference_no) REFERENCES study_expected,
        FOREIGN KEY(run_id,claim_no) REFERENCES req_claim""",
    "study_case_claim": """scenario_id TEXT REFERENCES scenario, role TEXT, run_id TEXT, claim_no INTEGER,
        PRIMARY KEY(scenario_id,role,run_id,claim_no),
        FOREIGN KEY(run_id,claim_no) REFERENCES req_claim""",
    "study_schedule": """name TEXT PRIMARY KEY REFERENCES sched_search,
        scenario_id TEXT NOT NULL REFERENCES scenario""",
}


def _match(rows, runs, checked, expectations):
    if type(expectations) is not dict or expectations.keys() != runs.keys():
        raise ValueError("Provide a reference for every run")
    scores = {}
    for name, items in expectations.items():
        rubric = checked_rubric(runs[name], checked[name], items)
        score = scores[name] = compare(checked[name], rubric)
        misses = {tuple(m["triple"]): m["reason"] for m in score["missed"]}
        rows["study_difference"].extend((name, *item) for item in near_misses(checked[name], rubric, score))
        for no, item in enumerate(rubric, 1):
            edge = key(item)
            rows["study_expected"].append((name, no, *edge, canonical_json(item["units"]).decode(),
                                           canonical_json(item["cues"]).decode(), misses.get(edge, "supported")))
            for claim in score["matched"].get(" ".join(edge), []):
                rows["study_match"].append((name, no, claim))
    return scores


def _case_links(cases, checked, primary, input_id, rows):
    matched = {(run, n) for run, _, n in rows["study_match"]}
    for name, case in cases.items():
        inputs, search = case["inputs"], case["search"]
        source, binding = inputs.get("source_run"), inputs.get("binding")
        if (type(binding) is not dict or _id(source) not in primary or _id(binding.get("run_id")) not in primary
                or "guards" not in inputs or "source_claims" not in inputs):
            raise ValueError("Supply a source run and reviewed binding in the planning cohort")
        work = binding["run_id"]
        verified = _bind(checked, input_id, work, binding.get("accepted"), inputs["guards"], list(search["schedule"]))
        if (canonical_json(verified) != canonical_json(binding) or
                {a: t["affects"] for a, t in search["schedule"].items()} != verified["affects"] or
                search["planning"].get("impact_edges", []) != verified["planning"]["impact_edges"] or
                not set(verified["planning"].get("protected", [])) <= set(search["planning"].get("protected", []))):
            raise ValueError("Stored recovery assumptions differ from the reviewed binding")
        for role, run, numbers in (("source", source, inputs["source_claims"]), ("instruction", work, verified["accepted"])):
            if (type(numbers) is not list or any(type(n) is not int or (run, n) not in matched for n in numbers)
                    or len(set(numbers)) != len(numbers)):
                raise ValueError("Reference only distinct supported claims from this run")
            if role == "source":
                index = {r["claim"]: r["unit"] for r in checked[run]["claims"]}
                if any(checked[run]["units"][index[n]]["layer"] != "primary" for n in numbers):
                    raise ValueError("Source links must refer to primary evidence")
            rows["study_case_claim"].extend((name, role, run, n) for n in numbers)


def _schedule_links(cases, schedules, schedule_cases, rows):
    if type(schedule_cases) is not dict:
        raise ValueError("Supply schedule to case links")
    for name, parent in schedule_cases.items():
        if _id(name) not in schedules or _id(parent) not in cases:
            raise ValueError("Unknown schedule or case")
        case, req = cases[parent], schedules[name]["request"]
        search, inputs = case["search"], case["inputs"]
        eligibility = "undetermined" if inputs.get("review") else "blocked" if inputs.get("block") else "reviewed"
        limits = validate_planning({**search["planning"], **inputs["binding"]["planning"]})
        actual = validate_planning(req["planning"])
        jobs = {j["id"]: (j["actor_id"], j["minutes"], j["affects"]) for j in req["actions"]}
        reference = {k: (v["actor_id"], v["minutes"], v["affects"]) for k, v in search["schedule"].items()}
        # Calendars may add constraints, never drop a verified one.
        if (jobs != reference or req["eligibility"] != eligibility
                or any(req[f] != search[f] for f in ("observed_at", "as_of"))
                or any(actual.get(k) != v for k, v in limits.items() if k != "protected")
                or not set(limits.get("protected", [])) <= set(actual.get("protected", []))):
            raise ValueError("Schedule differs from reviewed work, gates or eligibility")
        rows["study_schedule"].append((name, parent))


def _project(runs, checked, comparison_ids, expectations, cases, schedules, schedule_cases, pins):
    rows = {name: [] for name in _TABLES}
    primary = {k: v for k, v in runs.items() if k not in comparison_ids}
    input_id = requirement_archive._project(primary)[0]["req_metadata"][0][1]
    for name in runs:
        rows["study_run"].append((name, "planning" if name in primary else "comparison"))
    scores = _match(rows, runs, checked, expectations)
    _case_links(cases, checked, primary, input_id, rows)
    _schedule_links(cases, schedules, schedule_cases, rows)
    for group in rows.values():
        group.sort()
    links = (pins[0], input_id, *pins[1:])
    rows["study_metadata"].append((_PROFILE, sha256(canonical_json([_PROFILE, links, rows])), *links))
    return rows, scores


def write_recovery_study(path, *, runs, expectations, cases, evidence, schedules, schedule_cases, comparisons=None):
    """Create a fresh study. Keep original run IDs and pin supplemental proposals separately."""
    if comparisons is None:
        comparisons = {}
    if type(runs) is not dict or type(comparisons) is not dict or runs.keys() & comparisons.keys():
        raise ValueError("Use distinct planning and comparison run IDs")
    merged = {**runs, **comparisons}
    req, checked = requirement_archive._project(merged)
    plans = recovery_archive._project(cases, evidence)
    calendar = schedule_archive._project(schedules)
    pins = req["req_metadata"][0][1], plans["metadata"][0][1], calendar["sched_metadata"][0][1]
    links, _ = _project(merged, checked, comparisons, expectations, cases, schedules, schedule_cases, pins)
    tables = {**requirement_archive._TABLES, **recovery_archive._TABLES, **schedule_archive._TABLES, **_TABLES}
    archive_sqlite.create(path, tables, {**req, **plans, **calendar, **links}, requirement_archive._INDEXES.values())
    return links["study_metadata"][0][1]


def _read(db, *, expected_id=None):
    req = requirement_archive._read(db)
    plans = recovery_archive._read(db)
    calendar = schedule_archive._read(db)
    pins = req["archive_id"], plans["archive_id"], calendar["archive_id"]
    comparisons = {k for k, in db.execute("SELECT run_id FROM study_run WHERE cohort='comparison'")}
    expectations = {k: [] for k in req["runs"]}
    for name, _, s, p, o, units, cues, _ in db.execute("SELECT * FROM study_expected ORDER BY run_id, reference_no"):
        expectations[name].append(dict(s=s, p=p, o=o, units=json.loads(units), cues=json.loads(cues)))
    mapping = dict(db.execute("SELECT * FROM study_schedule"))
    links, scores = _project(req["runs"], req["checked"], comparisons, expectations, plans["cases"],
                             calendar["schedules"], mapping, pins)
    archive_sqlite.check_rows(db, links, "Study")
    _, identifier, requirement_id, planning_input_id, recovery_id, schedule_id = links["study_metadata"][0]
    if expected_id is not None and identifier != expected_id:
        raise ValueError("Study identifier mismatch")
    return dict(profile=_PROFILE, archive_id=identifier, requirement_id=requirement_id, planning_input_id=planning_input_id,
                recovery_id=recovery_id, schedule_id=schedule_id, scores=scores, schedule_cases=mapping,
                runs=len(req["runs"]), cases=len(plans["cases"]), schedules=len(calendar["schedules"]))


def read_recovery_study(path, *, expected_id=None):
    """Recompute all three ledgers, reference matches and cross-links in one transaction."""
    with archive_sqlite.snapshot(path, "study") as db:
        return _read(db, expected_id=expected_id)


def trace_recovery(path, *, expected_id, schedule, plan_no=None):
    """Trace one retained calendar plan through the applied work rules into the original passages.

    Without a plan number, list candidates and the source / guard statements.
    All resource costs and computed transitive effects remain simulations.
    """
    if not expected_id or (plan_no is not None and (type(plan_no) is not int or plan_no < 1)):
        raise ValueError("Pin a study and choose a positive plan number")
    with archive_sqlite.snapshot(path, "study") as db:
        study = _read(db, expected_id=expected_id)

        def records(sql, *args):
            cur = db.execute(sql, args)
            keys = [v[0] for v in cur.description]
            return [dict(zip(keys, row)) for row in cur]

        header = records("SELECT name,status AS schedule_status,schedule_id,minimum_changes FROM sched_search "
                         "WHERE name=?", _id(schedule))
        if not header:
            raise ValueError("Unknown schedule")
        parent = study["schedule_cases"].get(schedule)
        report = dict(**header[0], archive_id=expected_id, scenario_id=parent, simulation_only=True,
                      plans=records("SELECT * FROM sched_plan WHERE name=? ORDER BY plan_no", schedule),
                      source=[], instruction=[])
        actions, affected = set(), set()
        if plan_no is not None:
            if plan_no not in {p["plan_no"] for p in report["plans"]}:
                raise ValueError("Unknown plan number for this schedule")
            steps = records("SELECT * FROM sched_step WHERE name=? AND plan_no=? ORDER BY starts_at,action_id",
                            schedule, plan_no)
            actions = {s["action_id"] for s in steps}
            affected = {r[0] for r in db.execute("SELECT target_id FROM sched_impact WHERE name=? AND plan_no=?",
                                                 (schedule, plan_no))}
            report.update(plan_no=plan_no, steps=steps, affected=sorted(affected))
        if parent is None:
            return report
        rec = records("SELECT inputs_json,search_id FROM scenario WHERE scenario_id=?", parent)[0]
        inputs = json.loads(rec["inputs_json"])
        binding = inputs["binding"]
        report.update(search_id=rec["search_id"], active_guards=binding["active_guards"],
                      required=binding["required"], alternatives=binding["alternatives"],
                      gates=inputs.get("gates", {}), block=inputs.get("block"), review=inputs.get("review"))
        claims = records("""
            SELECT l.role,c.*,u.document,u.locator_json,u.passage,d.layer,d.source_sha256,d.origin_json
            FROM study_case_claim l JOIN req_claim c USING(run_id,claim_no)
            JOIN req_unit u USING(run_id,unit_id) JOIN req_document d USING(run_id,document)
            WHERE l.scenario_id=? ORDER BY c.run_id,c.claim_no
        """, parent)
        for row in claims:
            role = row.pop("role")
            if role == "instruction":
                s, p, o = row["subject"], row["predicate"], row["object"]
                if not ((p in ("requires", "protects") and s in binding["active_guards"])
                        or (p == "option" and s in binding["required"] and o in actions)
                        or (p == "affects" and s in actions)
                        or (p == "propagates" and s in affected)):
                    continue
            row["locator"] = json.loads(row.pop("locator_json"))
            row["origin"] = json.loads(row.pop("origin_json"))
            report[role].append(row)
        return report
