# Scheduling reviewed recovery work

Use `schedule-recovery` when work can move in time. The host has already
decided which conditions apply, which actions would cover a need, and which
resources could perform them. The result is a simulation. No approvals are
issued and no reservations are made.

## Reproduce a deadline boundary

From the repository root, install this checkout with `pip install .`.
Use fresh output paths for the example.

```sh
sr-adapt knowledge ontology schedule-recovery examples/public-recovery/requirements/schedule.json \
  --database schedule.sqlite > result.json
PIN=$(python -c 'import json; print(json.load(open("result.json"))["archive_id"])')
sr-adapt knowledge ontology inspect-schedule --database schedule.sqlite --archive-id "$PIN"
```

The [example](../examples/public-recovery/requirements/schedule.json) compares
two ways to issue a document. A desk takes 45 minutes. An approval can take
10–30 minutes, followed by five minutes for issue. A single reservation must
work for every duration. The decision can be ready at minute 35. If approval
finishes at minute 10, validity for 25 minutes expires exactly at that instant.
Reducing `valid_for` from 26 to 25 leaves the desk as the only feasible option.

| Work | Changes | Ready after | Peak workload | Distinct impacts |
|---|---:|---:|---:|---:|
| Desk | 1 | 45 min | 45 min | 3 |
| Approve then issue | 2 | 35 min | 30 min | 3 |

`plans` retains all feasible minimum-count action sets. `frontier` retains
every set where no other set improves at least one of those four costs
without worsening another. Ties are retained across sets. Each set has
one earliest placement. The result makes no preference between objectives.

## Inputs and guarantees

- Set `eligibility` explicitly. `reviewed` allows evaluation. `undetermined`
  holds a question, and `blocked` yields `no_solution`. A missing fact cannot
  create a permission. Keep the reason for an external block with the case.
- Supply `observed_at` and `as_of` as whole minutes with seconds and a
  known UTC offset. The positive horizon can span at most 366 days.
  Use `planning.not_before` for a decision gate. Earlier work can still run.
  Use a job's `earliest` to prevent earlier work.
- An action needs a unique `id`, one `actor_id`, positive `minutes` and a list
  of direct `affects` targets. Each `after` predecessor is required and must
  finish before or at its successor's start. A shared `slot` permits at
  most one of those actions. One actor handles one continuous job at a time.
- `finish_by` and the decision `deadline` are inclusive. `expires_at` is
  an exclusive instant and `valid_for` counts minutes from actual completion.
  Every selected action must remain valid at the common decision instant.
  A short lifetime can force an approval into a later shift.
- `availability` contains UTC or offset-aware [opening, closing) windows for
  every actor. An empty array means absence. Touching windows coalesce.
  In Python, `office_windows(first, last, zone="Europe/London", opens="09:00",
  closes="17:00", holidays=calendar)` takes inclusive dates, optional weekdays
  (Monday = 0), and an optional normalized regional calendar. Any listed
  region's closure closes the office. Out-of-coverage dates and nonexistent
  or ambiguous local clock boundaries fail. The caller selects applicable
  jurisdictions and supplies current calendar data.
- `planning.requires_any` is an AND of OR groups. One action can cover more
  than one need. Omitting this field permits the empty plan. Use only a
  complete reviewed requirement set. `impact_edges` propagate direct effects
  to a fixed point, including cycles. `protected` excludes any such contact.
  Other limits include `max_changes`, `max_impacts`, `max_actor_minutes` and
  individual `capacity_minutes`. See [fixed actions](recovery-planning.md).
- `scenarios` adds up to 16 named sets of overrides to nominal timings.
  Use `minutes` keyed by action with inclusive [minimum, maximum] values
  and/or `availability` keyed by actor. Missing overrides inherit nominal
  inputs. For each actor, workload sums the upper bounds **within** each
  scenario. Peak workload is the maximum across those actor totals.
  Every scenario must allow the **same** actions, starts and release.
  Set `select` to a scenario name or `nominal` to ask a separate conditional
  question after learning which situation holds. Conditional alternatives
  cannot establish that one common plan exists.
- The search covers at most 16 actions. It prunes supersets of feasible sets,
  projects transitive dependencies onto each actor's queue and explores
  compatible serial orders. For each order, starts move forward until
  calendars, precedence, the longest work durations and the earliest possible
  expiries are compatible. No job is split across gaps. A time cap supplied
  as a calendar constraint is distinct from an algorithmic limit. With
  `max_orders` exhausted (default 4,096, maximum 65,536), or more than 1,024
  feasible inclusion-minimal sets, `limited` returns no certified winners.

## Audit and reuse

`verify_schedule` replays the request. `read_schedule_archive` checks every
projected value. In SQL, join `sched_plan`, `sched_step`, `sched_impact`
and `sched_load` by `(name, plan_no)`. Loads include scenario and actor.
Use [portable snapshots](portable-databases.md) for Parquet, Delta or DuckDB,
and [reviewed studies](recovery-requirements.md#compare-a-study) for
source links. To run a separate small-case exhaustive oracle locally, use
`python scripts/check_recovery_schedule.py --seed 1227 --cases 50000`.
The oracle enumerates minute placements on short horizons. It cannot
certify real-world timings, probabilities or decisions outside this model.
