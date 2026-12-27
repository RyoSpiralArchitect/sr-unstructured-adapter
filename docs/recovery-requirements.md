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
