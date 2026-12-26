# Recovery planning

A single urgent approval may restore a route quickly and touch several
shared systems. Two parallel checks may take longer but require less work
from any one signer. The planner returns all alternatives that are efficient
on these four dimensions. It imposes no preference weights.

| Minimise | Definition |
|---|---|
| `changes` | Number of selected offers. Waiting alone is zero. |
| `elapsed_us` | UTC microseconds from observation to readiness, including a release wait. |
| `peak_minutes` | Largest sum assigned to any one actual actor. `total_minutes` is separate. |
| `impact_count` | Distinct declared targets reached from selected seeds, including the seeds. |

The impact graph is directed. Cycles and shared paths count a target once.
These are potential dependencies. An edge carries no measured loss, authority
or probability. Work, targets, desk hours and limits are supplied by the host.
A plan is optimal only among the offers provided.

## Standalone Python

```python
from sr_adapter.recovery_plans import plan_recovery, verify_recovery
from sr_adapter.recovery_analysis import constrain_recovery, explain_recovery

def check(ids, ready_at):
    ok = "central" in ids or {"A", "B"}.issubset(ids)
    return {"outcome": "reachable" if ok else "blocked"}

offers = [
    dict(id="central", actor_id="P", at="2026-11-02T09:30:00Z", minutes=28, affects=["registry"]),
    dict(id="A", actor_id="Q", at="2026-11-02T09:38:00Z", minutes=12, affects=["file"]),
    dict(id="B", actor_id="R", at="2026-11-02T09:45:00Z", minutes=10, affects=["file"]),
]
result = plan_recovery(
    offers, observed_at="2026-11-02T09:00:00Z", as_of="2026-11-02T17:00:00Z",
    planning={"impact_edges": [["registry", "archive"]]}, evaluate=check,
)
assert result["plans"] == [["central"]]
assert len(result["frontier"]) == 2
assert verify_recovery(result, evaluate=check) == result
narrow = constrain_recovery(result, limits={"protected": ["archive"]}, evaluate=check)
assert narrow["plans"] == [["A", "B"]]
why = explain_recovery(narrow, ["central"])
assert why["impact_paths"]["archive"]["via"] == ["registry", "archive"]
```

Offer IDs, actors, slots and targets are case-sensitive. Use 1–96 characters,
starting with a word character and continuing with word characters or `.:-`.
Work takes 1–525600 whole minutes. Use an explicit `affects` list. An empty
list asserts zero targets. Unknown workload or reach needs more input.
Every finish time must be after observation and within the horizon. An actor
works continuously from finish minus effort until finish. Adjacent intervals
can touch. Overlaps or work before observation are infeasible. Simultaneous
work by separate actors is allowed. An optional shared `slot` makes offers
mutually exclusive. No event moves automatically.

The evaluator takes a tuple of IDs ordered by UTC finish and then ID, and
the UTC readiness timestamp. Return a fresh JSON object with `outcome` set
to `reachable`, `blocked`, `rejected` or `undetermined`. Include a reason
or evidence as useful. Keep the check deterministic and read-only.
The evaluator owns domain requirements, including any check at the horizon,
expiry, guards, ordering, special closures or effects that depend on other
actions. A declaration rejected by policy and a physically impossible
schedule have distinct outcomes. No evaluator is called for resource failures.

### Limits and coverage

`planning` can contain any of the following.

| Key | Meaning |
|---|---|
| `not_before` | Earliest readiness. Work may be done earlier. |
| `deadline` | Latest readiness, inclusive. The horizon also applies. |
| `max_changes` | Maximum selected offers. |
| `max_actor_minutes` | Per-person ceiling across the full schedule. |
| `capacity_minutes` | Map from offered actor ID to additional individual ceiling. |
| `protected` | Forbidden targets, including indirect reach. |
| `max_impacts` | Bound on the union of affected targets. |
| `impact_edges` | Up to 512 directed pairs over at most 256 targets including seeds and protected IDs. |
| `requires_any` | One to 64 distinct lists of alternatives. Each must contain at least one selected action ID. |

The search considers 0–32 offers. For `max_checks` use 1–1024, default
256. One trial is one compatible subset, including the empty set and
resource failures. Each expansion adds a fixed, positive-effort job.
No cost decreases and count strictly increases. Every strict superset
of an already feasible subset is dominated. A resource violation also
persists under additions. A failed policy replay alone never excludes
its supersets. The number of compatible subsets can be exponential.

For every search, `compatible_sets = len(trials) + pruned + unchecked`.
Pruned sets did not run. `minimum` certifies both the entire frontier and
all minimum-count ties in `plans`, even if some ties lose on other costs.
Different plans with equal cost vectors remain distinct. `no_solution`
covers only these offers and checks. With work left, `limited` withholds
both lists. A completed traversal with an unresolved trial reports
`undetermined` and also withholds both lists.

`explain_recovery` shows overlapping intervals, busiest actors, release
wait, a shortest impact path per target, and cost deltas against certified
alternatives. Untested combinations can have resource estimates, never an
invented domain verdict. `constrain_recovery` reruns a standalone search
under additional limits. The impact model stays fixed. Filtering a saved
frontier alone is unsafe when different actors or targets were involved.

### Declaring necessary work

In the example above, one job covers both checks, or the team can split
the checks. If the host knows that every valid solution must cover both,
the same requirements can also prune the search before the domain check.

```python
covered = constrain_recovery(
    result, evaluate=check,
    limits={"requires_any": [["central", "A"], ["central", "B"]]},
)
assert covered["plans"] == result["plans"]
assert len(covered["frontier"]) == 2
assert explain_recovery(covered, ["A"])["missing_requirements"] == [["B", "central"]]
```

These are hard inputs. A missing alternative changes the question.
Do not infer mandatory jobs from failed trials, an unresolved source,
or a successful route that might have a substitute. Omit this option
when waiting alone might work. Tightening adds requirements and keeps
the old ones. Each list must contain 1–32 different offered IDs.

The optional traversal processes related slots together and restores
chronological order for each evaluation. It skips branches that can
no longer satisfy every group. Disjoint unmet groups lower-bound how
many more actions are needed. The earliest completion and smallest
effort allowed by each group lower-bound readiness and peak load.
Already reached targets lower-bound the final impact. A known feasible
plan can exclude a branch only if its count is strictly smaller than
that lower bound and its other costs are no larger. This preserves even
minimum-count ties that lose on other costs. `coverage` reports the
number of examined prefixes, uncovered sets and sets dominated before
testing. These skips contribute to `pruned` alongside trial-level skips.
Search stops with `limited` if it still has work at 32,768 prefixes or
needs another trial after `max_checks`. No prefix alone proves authority.

```sh
python scripts/compare_recovery_coverage.py --public
python scripts/compare_recovery_coverage.py
```

The first command compares the [24 public-record examples](../examples/public-recovery/README.md).
It uses necessary work already specified in 17 cases. The other seven,
including unresolved sources, keep their original checks. All decisions,
minimum-count ties and efficient vectors match. Total trials drop from
252 to 122 and domain calls from 243 to 115. Wall time is workload dependent.

The second command tests one to eight **synthetic** lots with four
independent offers each. At four lots the ordinary search exhausts
1,024 trials. With explicit coverage it needs 17. At eight lots, 257
trials and 14,242 prefix visits suffice for 256 minimum-count plans
and three efficient plans. Every lot needs one bundled job or two
specialists. A plan using the rapid option already touches all four
shared targets. Using it everywhere gives the same peak, earliest time
and smallest count. Among the remaining plans any mixture with an
ordinary bundled job loses to using that job everywhere. Splitting
every check achieves the smallest peak. The script checks these closed
forms and every minimum-count combination. Other workloads can still
exceed either limit.

## Approval routes

The [existing restoration example](local-ontology.md#minimum-changes-to-an-approval-route)
produces all inputs for this snippet.

```python
from pathlib import Path
import json
from sr_adapter.ontology_routes import evaluate_ontology_route

root = Path("restoration-demo/reissued")
case = json.loads((root / "eight-scenario.json").read_bytes())
spec = case["proof"]["restoration"]["forward"]
spec["planning"] = {"max_actor_minutes": 30, "impact_edges": [["X", "file"], ["file", "archive"]]}
for event in spec["events"]:
    obj = event["scope"]["object_id"]
    event["work"] = {"minutes": 20 if obj == "X" else 10, "affects": [obj]}
proof = evaluate_ontology_route(root / "routes.sqlite", **case)
search = proof["restoration"]["forward"]
assert search["minimum_changes"] == 9
assert search["frontier"][0]["cost"]["impact_count"] == 11
```

The actor comes from the signer, including a proxy. Offers for the same
scope and instant share a slot. Counts refer to approval events only.
Each physically possible trial checks the complete scoped history at
readiness. A success before the horizon must also pass at the horizon.
This checks two endpoints. It does not assert uninterrupted availability
between them. `max_checks` counts subsets even when a subset requires
two evaluations. Every offered action still needs its original authority.
No estimate creates a grant, changes a signed record or repairs the past.
For mandatory coverage use the `proposal:N` keys of the exact pinned
candidate set. Check `candidates` again whenever any proposed event changes.
Ordinals are local to a scenario. A required signer still needs authority.

Pass the restoration object to `guarded-route --restoration options.json`.
In a named ontology question the host supplies the same scenarios.
The model sees up to 16 frontier rows and a count, along with sampled
trials. Use the full proof to audit all alternatives. The signed declaration
digest excludes the estimates. The proof and search identifiers cover them.

## Storage and provenance

`write_recovery_archive(path, cases=..., evidence=...)` and
`read_recovery_archive(path, expected_id=...)` in `sr_adapter.recovery_archive`
create and verify an independent SQLite file. The destination must be new.
Each named case contains `search`, a JSON object `inputs` and an `evidence`
list of keys in the evidence mapping. The report stores the standalone
search, including its estimates, with relational trial, offer, load, step,
impact and citation projections. Keep the archive ID separately. Readback
recomputes costs and pruning from recorded outcomes. To check policy
decisions, call `verify_recovery(search, evaluate=check)` or replay the
original ontology scenario against its pinned database. Keep the full
proof separately when exporting an embedded forward search. The outer
candidate details and withdrawal citations belong to that proof.

The [public-data examples](../examples/public-recovery/README.md) contain
source terms, timing assumptions, a Japanese workbook control, English
notice amendments, a calendar comparison and runnable SQL. The XML reader
supports selected e-Gov main paragraphs/items, UK primary P2/P3 clauses
and single-term list definitions. It preserves context and refuses
unsupported structures such as interleaved UK leads. The working-day
counter needs explicit coverage through the next working day. Presence
of all years in a holiday feed cannot establish that every date was supplied.

## Returning a model suggestion

The host can give a model a bounded table of certified costs. Every case
reference binds the case name, the search and the host-supplied archive
or proof digest. This distinguishes equal plans from separate cases.
The table uses whole minutes when all elapsed times are exact minutes
and microseconds otherwise. Read the column names. Up to 32 cases and
16 rows per case are shown by default, with truncation reported.

```python
from sr_adapter.recovery_archive import read_recovery_archive
from sr_adapter.recovery_context import pack_recovery_context, resolve_recovery_selection

archive = read_recovery_archive("public-demo/recovery.sqlite")
scope = archive["archive_id"]  # Check against a separately saved ID in a deployment.
case = "jp-decline"
search = archive["cases"][case]["search"]
packet = pack_recovery_context({case: search}, scope_id=scope)
# Simulate a suggestion. Only the reference and action IDs come from the model.
chosen = resolve_recovery_selection(
    search, scope_id=scope, case_id=case,
    reference=packet["cases"][case]["reference"], changes=["first", "second"],
)
assert chosen["plan"]["cost"]["peak_minutes"] == 12
```

Pass `reported_cost` in the original four-key format with `elapsed_us`
for an additional equality check. The resolver reads the authoritative
costs back from the verified search. It never creates an event. Keep
source citations and domain checks separate from this numeric packet.

### Checking citations in a batch

Use the original searches, scope and source catalogue from the host.
Only the citation list comes from the model. The host chooses which
sources and cases, if any, must be cited.

```python
from sr_adapter.recovery_context import check_recovery_citations

ids = archive["cases"][case]["evidence"]
ref = packet["cases"][case]["reference"]
audit = check_recovery_citations(
    {case: search}, scope_id=scope, source_ids=ids, required_cases=[case],
    citations=[ids[0], ref[:-1]],
)
assert audit["status"] == "review"
assert audit["missing_cases"] == [case]
assert audit["unknown"] == [ref[:-1]]
```

Only admit IDs present in the actual request. For a source-only request
use an empty mapping of searches. The audit distinguishes source IDs
from computed case references and flags duplicates, unknown IDs and
missing requirements. It never guesses a damaged ID. A list with no
citations and no requirements returns `not_reported`. Matching every ID
still leaves the link from each claim to its source to be checked.
Use `resolve_recovery_selection` for a particular plan.

### Checking an observation independently of plan selection

A correct plan can accompany an incorrect assertion about the source. Pin
the archive, select a case and declare the field paths on the host. Only
`reported` comes from the model.

```python
from sr_adapter.recovery_context import check_recovery_facts

check = check_recovery_facts(
    "public-demo/recovery.sqlite", archive_id=scope, case_id="uk-amend",
    fields={"carrier_count": {
        "evidence_id": "notice.json:084418-2025",
        "path": ["facts", "amendment", "carriers"], "operation": "count",
    }},
    reported={"carrier_count": 4},
)
assert check["status"] == "review"
assert check["fields"]["carrier_count"]["expected"] == 3
```

Use `value` for small strings, integers, booleans or lists of these.
`count` counts entries in an array including repeated values. An empty
array counts as zero. Paths use literal keys and nonnegative indices.
Missing or unsupported source values remain `unavailable`. An omitted
model claim is `not_reported`. A conflicting typed value is a `mismatch`.
Only a complete match returns `matched`. This checks the pinned evidence
projection, including any field selection the host made before export.
