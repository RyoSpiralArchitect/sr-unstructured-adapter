# From passages to reviewed recovery conditions

`knowledge ontology requirements` prepares a single, fixed `gpt-6-luna`
request. It can also archive an offline candidate. A proposal never executes
an action. Keep the returned archive ID separately. The example below uses
a synthetic operations document.

```sh
python - <<'PY'
from pathlib import Path
from sr_adapter.recovery_requirements import RELATIONS, requirement_document, requirement_request
from sr_adapter.relation_sources import read_source
from sr_adapter.tables import canonical_json
doc = read_source(b"<runbook><step>Correction requires checking. Desk can check. "
                  b"Desk touches file.</step></runbook>", "example.xml")
spec = dict(documents=[requirement_document(doc, layer="operations")], mode="passage",
            terms=dict(fix="correction", check="check", desk="Desk", file="file"),
            relations=RELATIONS)
Path("spec.json").write_bytes(canonical_json(spec))
print(requirement_request(spec)["request_id"])
PY
sr-adapt knowledge ontology requirements spec.json --out prepared
```

Review `prepared/request.json`. To submit it once, use a new output directory
and explicitly pass `--execute` with `OPENAI_API_KEY` set. To reuse an existing
answer, use a new directory with `--answer candidate.json --request-id REQUEST_ID`.
The local import checks the caller's request pin. It cannot authenticate who
made a JSON object. Protect the directory, which includes selected source
text, the vocabulary, the answer, and the provider envelope on a live call.

```json
{"claims":[
  {"s":"fix","p":"requires","o":"check","unit":"U001"},
  {"s":"check","p":"option","o":"desk","unit":"U001"},
  {"s":"desk","p":"affects","o":"file","unit":"U001"}
],"gaps":["No duration is specified."]}
```

```sh
sr-adapt knowledge ontology inspect-requirements --database result/requirements.sqlite \
  --archive-id ARCHIVE_ID --term desk
sr-adapt knowledge ontology compare-requirements result/requirements.sqlite repeat/requirements.sqlite \
  --left-id ARCHIVE_ID --right-id REPEAT_ARCHIVE_ID
```

Comparison checks that the complete input, including source identity, is
identical. It reports additions, omissions and changed quote spans separately.
Reordering claims has no effect. Use `--run-id` for a named experiment and
`--right-run-id` if the name changed. Gaps and rejected proposals remain
visible. Do not fill an omission using the other answer.

## What is checked

* The spec includes `documents`, `terms`, `relations` and `mode`. Each
  document has its layer (`primary`, `operations` or `scenario`), name,
  SHA-256 of the original file, local origin metadata, and ordered units
  with locators and text. Selected fields and origin hashes are supplied by
  the host. To attest extraction, rebuild them from the pinned files.
* Every submission includes the document names, locators, text, terms and
  relation descriptions. It excludes the local origin object and scoring
  references. Supply at most 32 documents, 500 units, 512 terms and 64
  relations in 512 KiB of canonical JSON. Large tasks may need shorter
  selections to fit the model output limit.
* `quote` requires one contiguous, unambiguous verbatim quote in each claim.
  `passage` requires only a unit ID. The host uses the full selected unit to
  retain scope and negation. Offsets count Unicode code points from zero
  in normalized text, excluding the end. These are not byte positions in XML.
  Each unit is local to one run, including versions with identical text.
* Optional `identity` maps locator fields to exact term IDs using prefixes.
  For example, `{"prefixes":{"award":"award-","amendment":""},"roles":{"carries":{"s":"award","o":"amendment"}}}`
  prevents a release ID from filling the award role. Each bound field must
  occur in that same source unit. Only exact integer/string IDs are supported.
  A change may affect a different lot from the one associated with a carrier.
* Individual rejected claims remain in `req_rejected` and return
  `needs_review`. Unanchored claims are never materialized as edges.
  A successful lexical check leaves `semantic_review=pending`. A short or
  missing claim can still change the result. An empty list proves nothing.
  Supplying an archive ID checks replay integrity, not truth or authorship.

Use `read_requirement_archive` to recompute all projections. For trusted
read-only SQLite files, this query reopens both the quote and its context.

```sql
SELECT c.run_id, c.claim_no, c.subject, c.predicate, c.object,
       d.layer, d.document, d.source_sha256, u.locator_json, c.quote, u.passage
FROM req_claim c JOIN req_unit u USING(run_id, unit_id)
JOIN req_document d USING(run_id, document)
WHERE c.predicate IN ('requires','option','affects','propagates','protects')
ORDER BY c.run_id, c.claim_no;
```

## Disambiguate a reported event

An award row can mention both the procedure used and the event that
triggered it. Looking up every object of `row6 reports ?` gives two IDs.
In the example, the legislation supplies a second relation,
`procedure trigger event`. Ask for its object to recover the event
or its subject to recover the procedure. The query does not use the
scoring rubric. Use the requirement archive ID, including when reading
the requirement tables inside a combined study.

```sh
sr-adapt knowledge ontology lookup-role --database study.sqlite --archive-id "$REQUIREMENT_ID" \
  --run-id passage.ja-source --document jp-award.xlsx --subject row6 --predicate reports \
  --via-document jp-rules.xml --via-predicate trigger --role object
```

`lookup_requirement_role` in `sr_adapter.requirement_roles` requires named
documents from the same run and layer. Use it when the second predicate
has disjoint endpoint roles for the concepts under study. Matching uses
exact IDs. Every candidate needs positive evidence for its role, including
a candidate rejected for occupying the other endpoint. Both endpoints,
no role evidence or any rejected proposal in the run prevent selection.
Only `role_status=unique` returns a value. Review all candidates, links,
gaps and units. For a claim, `units[row["unit"]]["text"][row["start"]:row["end"]]`
recovers the quoted passage. A unique value is still unreviewed.

## Check a work instruction

```sh
sr-adapt knowledge ontology audit-work --database study.sqlite --archive-id "$REQUIREMENT_ID" \
  --run-id passage.ja-work
```

The optional check is intended for a self-contained operations document.
Name it with `--document` if there are several. The result reports the
claims behind missing needs, alternatives, direct impacts, actions with
no option and propagation starting outside the reachable impact graph.
Cycles cannot establish their own starting point. Rejected proposals
in this run also give `coverage=needs_review`. Both read commands support
`--replica-id`. Check the result fields after a successful CLI read.

In `sr_adapter.requirement_binding`, `audit_requirement_work` checks all
work predicates in one document. `bind_requirement_work` accepts
`require_connected=True` to run the same check on the selected claims.
The binding records this option for study replay. A connected graph can
still omit an alternative, a guard, a protected target or an entire
branch. Reconcile it with the original instruction. Where another
extraction exists, `compare-requirements` can expose disagreements.
See the [omission controls](../examples/public-recovery/requirements/README.md#removing-one-citation).

## Reviewed planning

`bind_requirement_work` accepts only explicitly reviewed operations.
The caller supplies the pinned database, run, accepted claim numbers,
evaluated guard IDs, offered action IDs and an assertion that the work
instruction is complete. All active needs apply together. Alternatives
for one need form one OR group. The result includes the direct seeds and
propagation edges for `plan_recovery`. The host still sets actor, time,
capacity, domain rules, and the final evaluator. If an independent unknown
or block takes precedence, preserve that outcome before pruning by work.
Do not infer an exemption, elapsed time or authority from absent evidence.

The [public controls](../examples/public-recovery/requirements/README.md)
illustrate the boundary between statements, host interpretation and work.

## Compare a study

`review-requirements` scores one archive run against a separate **human**
JSON reference. A row has `s`, `p`, `o`, `units` and `cues`. For example,
one expectation on the initial synthetic document is
`[{"s":"fix","p":"requires","o":"check","units":["U001"],"cues":["requires checking"]}]`.
Every cue must appear in every allowed unit of the pinned input.
A strict match needs the entire directed triple, an allowed unit, and
all cues in the quote. `wrong_unit`, `short_quote` and `missing` have
different meanings. Additional triples are unlisted. A missing edge with
a single differing endpoint, predicate or direction inside the expected
unit can be reopened under `near_misses`. This does not change its score.
Use `--offset` and `--limit` to page through these diagnostic rows.

```sh
sr-adapt knowledge ontology review-requirements rubric.json --database result/requirements.sqlite \
  --archive-id ARCHIVE_ID
```

If your vocabulary includes both permissions and free alternatives,
optionally add `"scope":{"conditional":["permits"],"unconditional":["option"]}`
to the input and declare both relations. Predicates must be disjoint.
The prompt separates ordinary cases from exceptions. If the model emits
both kinds for the same object in a single unit, the unconditional proposal
is held for review as `possible_scope_loss`. This conservative check cannot
find an omitted guard, resolve two clauses automatically or establish a
permission. Test the opt-in instructions on the intended materials.

`write_recovery_study` joins named runs, reference arrays, the reviewed
cases, evidence, schedules, and an explicit schedule-to-case mapping.
The case inputs include the source run and used claim numbers, active guards
and the result of `bind_requirement_work`. Adding a comparison cohort leaves
the original input identity intact. Comparison statements cannot authorize
a plan. Optional controls contain an independently created reference search,
its assumptions and the scenario context. Search identity, applicable work,
alternative coverage, impacts and time gates are compared separately.

A declared gate such as `inputs.gates.not_before` has to match the search
after time normalization. When retiming a study, use
`retiming_limits(search["planning"], binding["planning"])`. Keep every
original exclusion slot on its action. A calendar can add protected
targets or mandatory groups, but it must retain every protected target
and every group from both inputs. Keep the original clauses even when
adding a more restrictive one. `read_recovery_study` checks these
projections in a single read transaction.

Inside the combined database, use the study ID for `trace-recovery`, its
`requirement_id` for evidence readers and its `schedule_id` for
`inspect-schedule`. The initial input ID is for the original planning
cohort only. Supplying `--plan-no` selects one retained action set. The
trace separates consulted primary claims from the applicable instruction
and shows any disagreement with the reference. A scenario can be on hold
even when its source claims are present.

```sh
sr-adapt knowledge ontology trace-recovery --database study.sqlite --archive-id STUDY_ID --schedule jp-overlap
sr-adapt knowledge ontology trace-recovery --database study.sqlite --archive-id STUDY_ID --schedule jp-overlap --plan-no 2
sr-adapt knowledge ontology trace-recovery --database study.sqlite --archive-id STUDY_ID --schedule jp-first
```

See [timing and uncertainty](recovery-scheduling.md), [cross-database replay](portable-databases.md)
and the [eight read-only SQL examples](../examples/public-recovery/requirements/queries.sql).
