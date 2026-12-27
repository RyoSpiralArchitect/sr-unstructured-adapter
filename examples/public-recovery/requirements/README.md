# Replaying the bilingual controls

The public evidence has a different role from the three **synthetic** task
instructions in this folder. Agencies have not supplied these instructions,
defects, service timings, actor names, impact graphs or protected queues.
See [data attribution, original sources and scope](../README.md#attribution-and-scope-of-reuse).
The legal clauses and public field projections are reviewed examples. This
experiment makes no determination about an actual procurement.

Prepare from the exact 10 privately preserved files and a verified public
snapshot (see [preparation](../README.md)). A minimised `fields.json` can
replace `--raw originals` with `--fields fields.json`. Rebuilding the latter
from originals uses `requirement_sources.minimize`. No supplier or contract
contact fields are needed. The raw files stay local.

```sh
python scripts/demo_requirement_extraction.py trial/live/quote --snapshot trial/inputs/snapshot --raw originals
python scripts/demo_requirement_extraction.py trial/live/passage --snapshot trial/inputs/snapshot --raw originals --mode passage
python scripts/demo_requirement_extraction.py trial/live/identity --snapshot trial/inputs/snapshot --raw originals --mode identity
```

All three commands are offline. Each folder includes a plan with the exact
wire digests and the independently authored scoring rubric. Only the
`*.request.json` inputs go to the provider upon an explicit submission.
See [CLI](../../../docs/recovery-requirements.md) for single-request and
offline usage. Never include the answers or rubric in the model request.

The `quote` and `passage` cohorts cover identical selected texts and a
shared term list. `passage` adds original captions and locator metadata,
changes instructions, and attaches full passages locally. The comparison
measures the combined protocol, not the isolated effect of a prompt change.
`identity` repeats only the 2025 English cohort and adds a separate synthetic
counterexample. It binds structured field roles while leaving impact scope
to the description. It is a targeted follow-up after examining errors.

The private experiment output can be replayed without sending another
request. The preparation commands keep the minimised `fields.json` in each
mode directory. Earlier bundles can still use `trial/inputs/fields.json`.

For each tag in a mode's `plan.json`, the scorer reads the single-execution
CLI directory `trial/live/MODE/TAG/`. For example, after inspecting the
request, this optional command sends **one live request** and requires a
new output directory.

```sh
sr-adapt knowledge ontology requirements trial/live/passage/ja-work.spec.json \
  --out trial/live/passage/ja-work --execute
```

The scorer verifies the request bytes, response, answer, usage and receipt.
Keep the raw provider envelope private. It also supports the original
flat experiment export with `TAG.answer.json` and `TAG.receipt.json`.
Use one layout per tag. Local imports cannot stand in for model receipts.
The following scoring and replay commands are offline. If all cases are
held, `replay.json` records the reasons and a null `planning_id`, and
no empty plan archive is created.

```sh
python scripts/score_requirements.py trial trial/evidence
python scripts/replay_requirements.py trial trial/planning
```

Each directed triple is counted once per run. Repeated copies in
independent locations remain distinct citations. The strict metric requires
a matching triple, a listed source unit and literal cue coverage. Additional
predictions are shown separately. A real statement omitted from the rubric
can also be unlisted. Twelve UK triples occur in both revisions.

The planner reads only supported statements from SQLite. A human scenario
supplies the changed fields, the applicability policy, the winter calendar,
availability, defects, estimates, limits and whether a correction is open.
The workbook amount used as a hypothetical winning limit is not a reported
winning bid. Without the synthetic instructions the source facts do not
settle who can fix something or what a fast desk touches. Unreviewed or
incomplete work instructions are held as a whole. The replay compares both
the exact unaccelerated search and the complete set of efficient/minimum
plans after alternative-group pruning. Review and block reasons are checked
before pruning, including unknown split eligibility and unresolved midnight.

## One-command replay for a recorded trial

From the checkout or the extracted source distribution, use a directory
containing the previously saved `inputs/` and `live/`. For the December
trial the study pin is
`87344211c0893e667f85e736a080a04473d09240fbc2dfa929f79f3cc97e08c2`.
Supply an independently trusted pin. The following commands work offline.

```sh
python scripts/replay_requirement_study.py recorded replay --study-id "$STUDY_ID"
python scripts/check_study_sql.py replay/study.sqlite --study-id "$STUDY_ID"
sr-adapt knowledge ontology trace-recovery --database replay/study.sqlite \
  --archive-id "$STUDY_ID" --schedule jp-overlap --plan-no 2
```

The recorded answers and primary source copies are separate research
artifacts. They are not distributed in the Python package. For a self-contained
example without them use [schedule.json](schedule.json) and the
[calendar walkthrough](../../../docs/recovery-scheduling.md).

The replay recreates the source selections and exact requests before
importing saved proposals. It checks any deliberate changes to vocabulary
or source roles. In addition to the first 14 runs, `confirmation` contains
six byte-identical requests submitted once more and two unused record
selections. `choices` tests alternative methods and qualified obligations
on further provisions. `scoped` is a post-hoc comparison with extra guard
instructions and a new Japanese example. No comparison run can supply
a missing case input. For a fresh local selection on the frozen originals,
use `confirm_requirement_cases.extra_fields` for `inputs/confirm-fields.json`.
Rebuild each challenge's input files with `--prepare` in
`confirm_requirement_cases.py` or `public_rule_choices.py`. Add `--scoped`
for the last arm.

## Observation on these selected cases

With fixed `gpt-6-luna` the strict numerator went from 103 to 109 on
112 reference statements. The adjusted selection reached 112, with one
additional unlisted triple. The separate identical-request repeat matched
111. Both produced the same 24 search identities. The lost statement about
a voluntary period was unnecessary to those particular scenarios. A
separate hypothetical needing it was held. In the additional public scope
challenge an extra unconditional substitute disappeared but matching fell
from 22/23 to 21/23. The new Japanese provisions scored 7/7. These are
descriptive results under a supplied vocabulary, selected passages and
review rules. Several terms and statements recur across the cohorts.

For all 24 cases, `study_condition` includes 40/43 required work entries,
147/147 option links, 99/99 direct impacts, 94/94 propagations and 6/6
protections. These are counts across cases, so the same instruction can
contribute many times. The three absent work entries all belong to
`jp-first`. No procedure was established for that event. Its hypothetical
reference recorded possible differences, and the reconstruction left the
task list empty. Both held the decision. The 19 applicable cases agreed on
32/32 needs. Use [queries.sql](queries.sql) to inspect the counts, uncredited
near matches, timing, and the different carrier and affected lot roles.

The linked study includes 52 scheduling variants of the 24 cases and two
separate expiry controls. Every calendar and resource estimate is part of
the experiment. See [scheduling](../../../docs/recovery-scheduling.md) and
[storage](../../../docs/portable-databases.md).

## Measuring the role of review

The reviewed replay above checks extractions against the human reference
*before* using them. To quantify that choice, run the following additional,
post-hoc diagnostic. The first command keeps the known scenario inputs,
calendar, eligibility policy, available actors, offers, estimates and host
limits. It leaves out the baseline decisions, outcomes, links, reported
event, time gates derived from the notices and expected tasks. Prediction
uses the preselected vocabulary and case interpretation, all anchored
claims and the supplied inputs. The third step reads the control cases.

```sh
python scripts/probe_requirement_roles.py freeze > host.json
python scripts/probe_requirement_roles.py predict host.json recorded/evidence/requirements.sqlite \
  --archive-id "$PLANNING_INPUT_ID" --join --connected > predictions.json
python scripts/probe_requirement_roles.py compare predictions.json
```

Use the `planning_input_id` for `evidence/requirements.sqlite`. For
`confirmation/requirements.sqlite` use `additional_input_ids.repeat`.
Both are in `recorded/study.json`. Keep the default `--mode combined`
for the confirmation archive. Remove `--join` to ask for a single reported
value without distinguishing roles. The extra `--connected` check accepts
the three intact work instructions on these runs.

| Predictions matching the 24 reference searches | Raw candidates | With the role lookup |
|---|---:|---:|
| Quote | 12 | 12 |
| Passage | 18 | 22 |
| Selected | 20 | 24 |
| Same requests repeated | 20 | 24 |

Four cases depend on the event in a single Japanese row. The extra
`row6 reports A2` makes a single-value lookup ambiguous. The role query
keeps both statements and uses the direction of the separately grounded
`trigger` relation. The application still applies a human-authored
interpretation of these procedures. The 24 scenarios share documents.
Do not interpret this comparison as a blind evaluation on new material.
The diagnostic can accept short quotes that fail the reviewed rubric.
Its results cannot authorize a workflow.

## Removing one citation

Run against the same saved data. This experiment modifies temporary
copies, including replacing their provenance to mark synthetic changes.
Each of 117 citations in the six selected runs is omitted in turn. Each
modified input is tested on all 24 scenarios with the role lookup enabled.
The script compares to the intact reconstruction, allowing the same case
to appear under multiple omissions.

```sh
python scripts/probe_work_omissions.py recorded > omitted.json
python scripts/probe_work_omissions.py recorded --connected > connected.json
python scripts/probe_work_omissions.py recorded --connected --repeat recorded > paired.json
python scripts/probe_work_omissions.py recorded --connected --repeat shared > shared.json
```

| Out of 2,808 | Held before search | Different search | Different required tasks | Different status | Different plan or frontier |
|---|---:|---:|---:|---:|---:|
| No extra check | 308 | 186 | 20 | 2 | 110 |
| Check connected work | 500 | 102 | 0 | 0 | 56 |
| Also compare work with the recorded repeat | 650 | 0 | 0 | 0 | 0 |
| Same work omission in both runs | 500 | 102 | 0 | 0 | 56 |

Holds do not contribute to difference columns. These columns overlap.
The search ID covers the submitted offers, planning options and recorded
trial results. It does not directly include required tasks or effects
supplied to the evaluator. In the intact selected run, all 24 searches
matched the reference including review and block flags. Required task
sets matched in 23 of 24 cases. See `jp-first` above.
The last column compares the minimum action sets and full Pareto plans,
including workloads and affected targets. The repeated comparison checks
only the three operations runs. The script checks for disagreements
before calling the planner and skips every case using a changed
instruction. Differences in free-text gaps remain visible in the separate
comparison report. Agreement alone cannot reveal identical omissions.
