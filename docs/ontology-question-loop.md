# Question-driven SQLite evidence retrieval

## Ask by document name

```bash
sr-adapt knowledge ontology ask --database work.sqlite \
  --target refresh-current.md --out answers/refresh-30 --execute \
  "Can the queue restart without confirmation at exactly 30 minutes?"
```

Use the exact entry name from `ontology list`. Repeat `--target` to ask about
up to 12 documents in the same collection. The command defaults to the
`default` collection and saves to a new `ontology-answers/<id>` directory if
`--out` is omitted. It resolves the active versions in the same SQLite snapshot
used for search and inspection. Other documents in that collection can
still appear as supplemental evidence.

Omit `--execute` to preview the current target snapshots without creating a run
or contacting the provider. Execute with `OPENAI_API_KEY` to use
`gpt-6-luna`. The answer shows numbered citations, excerpts and saved page,
line or paragraph locations when available. `--json` emits the structured
answer, citation roles, selected snapshot IDs and actual token usage when known.
The terminal renders linked inline handles as the displayed citation numbers.
The run retains requests, provider responses and the inspections used for the
answer. A provider refusal stops the run and keeps its request ID.

The default `--snapshot-mode copy` creates a private backup during execution.
On a local WAL database, add `--snapshot-mode wal` to hold a read transaction
throughout the question and avoid copying the database. A WAL preview checks
availability and lists the current targets, then releases its read transaction.
Execution pins a fresh view. An unsupported SQLite version or journal mode
returns `wal_snapshot_unavailable` with zero model calls. See the SQLite
requirements below before using WAL with a slow provider.

```bash
sr-adapt knowledge ontology show-answer answers/refresh-30 --citation 1
sr-adapt knowledge ontology show-answer answers/refresh-30 --citation 1 \
  --database work.sqlite --source-out refresh-current-original.md
```

`show-answer` reads saved passages offline, even if the database has been moved.
`--citation` expands the selected passage. Exporting the original file requires
the SQLite database with that snapshot intact. Export resolves the saved
citation, verifies the original bytes and creates a new file. After an update,
it still exports the version cited by the answer. OCR excerpts are saved
readings. Visual evidence passages show the saved label and its review status.
The original file can be opened to check the reading against the page.
Readable answers with incomplete citations stay available with
`needs_review`. They return a nonzero exit code, as do failed runs.

For simulated approvals, [SQLite route proofs](local-ontology.md#sqlite-route-proofs)
let a host pin one scope and optionally one cancellation. The question loop
can then open selected ledger lines and rules using the same tool and
inspection budgets. Only the opened claims enter the citation catalog.

## Call the question loop from Python

`answer_ontology_question` in `sr_adapter.ontology_question` accepts a trusted
`complete(request)` model callback, a SQLite path, allowed collections, a question
and an exclusive output directory. The callback receives tool definitions,
history and losslessly packed inspected evidence. It returns either
`{"actions":[{"name":"search_ontology","arguments":{"collection":"default","query":"approval"}}],"answer":null}`
or `{"actions":[],"answer":{"text":"…","citations":["ref_<issued handle>"]}}`.

By default, a private SQLite backup pins the session. Discovery references gate inspection;
only actually inspected references are linked to the answer. Readable answers
with missing or invalid citations are retained with `needs_review` and
`evidence_status=unlinked`. Linking proves reference consistency, not factual
correctness or that every contrary source was found. Search paging and archive
paging remain explicit model actions. The budgets bound rounds, calls,
inspections and request bytes; exhaustion returns `incomplete`, never silent
truncation or automatic retries. Request/response files and successful tool
results survive later failures. Host callbacks own credentials and network use.

Within a turn, successive inspection and comparison actions on the same
snapshot share its verified SQLite rows. Each action still checks that its
reference belongs to the named collection and document, and uses the existing
operation and inspection budgets. The next turn verifies the data again.
Hosts collecting their own search hits can also [inspect several exact references together](local-ontology.md#read-several-search-hits-together).

Both `answer_ontology_question` and the provider wrapper
`sr_adapter.ontology_ask.ask_ontology` accept `snapshot_mode="wal"` for an already-WAL
database on a local filesystem. The loop starts one read transaction before its
first callback and uses it for every target lookup and tool call. The receipt
records `snapshot_mode: "wal"` once that read view is established. Target and
citation references carry the exact snapshot IDs.

The default `snapshot_mode="copy"` uses the private backup. WAL mode requires
SQLite 3.51.3 or later, or the 3.44.6 or 3.50.7 backport. An unsupported runtime
or journal mode fails with `wal_snapshot_unavailable` before the callback.
Hosts choosing WAL arrange for patched SQLite in all processes using the database,
a stable database path, sidecar access, and bounded callback times. A held read
can delay checkpoint completion until the question ends.
[SQLite WAL concurrency and release fixes](https://sqlite.org/wal.html)

The opt-in `scripts/probe_ontology_question.py` fixes `gpt-6-luna`; without
`--execute` it makes no calls. Provide `--database`, repeatable `--collection`,
`--question`, `--out` and optionally `--max-rounds` (default six). It exits nonzero
on failed/incomplete/unlinked runs and retains raw provider responses.

## 2026-11-13 observations

The previous six-source synthetic SQLite was reused without extraction calls.
The frozen question asks whether Atlas denotes the same target across documents,
who reviews an application below the amount threshold, and which source wins.
An initial six-call run selected eight inspections but stopped because a response
contained commentary plus a final assistant message. Total input was 145,591
tokens; the earlier all-evidence run used 161,296, but had seven questions, so
these runs do not establish an equivalent-task efficiency improvement.

The response adapter now selects one explicit `final_answer` message, rejects
ambiguous final messages, and preserves the original envelope. A separately
recorded follow-up stopped at request five with provider `invalid_prompt` after
15 search/discovery calls. It was not retried. Live final-answer completion and
counterevidence recall remain **unverified**; local deterministic tests cover
successful discovery/inspection/citation flow, backup isolation, budgets and
failure retention. Artifacts are under
`/Users/ryohiga/SpiralReality/artifacts/ontology-four-pr-20261113/`.

## Shared limits and citation handles

Each callback now receives `response_contract`, with the per-turn action ceiling
(eight), `allowed_actions_this_turn` (the smaller of that ceiling and the remaining
tool budget), a `citation_catalog`, and a provider-neutral `response_schema`.
The receiver uses the same ceiling; a nine-action response is retained and fails
with `reason=action_limit`, `requested_actions`, and `allowed_actions`, before
executing any action in that batch. There are still no automatic retries.
Hosts may use the schema for generation; supplying it in the request does not
itself enable a provider's structured-output enforcement. Receiver validation
also enforces that final answers have no actions.

The preferred final response is:

```json
{"actions":[],"answer":{"text":"Source-specific answer","citations":["ref_<copy the complete issued handle>"]}}
```

Copy handles from `response_contract.citation_catalog`. Each maps to an exact
collection, document name, snapshot, kind, and ID. Handles are deterministic
SHA-256 values of canonical references, independent of catalog ordering, and
only resolve against evidence provided in the current session. Search results
alone do not issue citation handles. Identical names/IDs in other documents or
snapshots do not authorize retargeting. Models should select the exact documents
named in the question, even when another format contains similar text.

The saved `answer.citations` and `linked_citations` contain expanded references
for existing consumers. `raw_answer` retains the returned handles. Unknown
handles remain unlinked with `citation_issues` and a readable `needs_review`
answer. Exact legacy reference objects remain supported for old callbacks, even
though the preferred generation schema asks for strings. Neither a valid handle
nor a matching reference establishes semantic support: selecting a valid handle
from the wrong source can still occur and requires review.

The paired evaluator shares this contract and resolver in both arms. The
all-evidence arm issues handles for all provided inspections and advertises zero
available actions. Each revised implementation requires a newly frozen run;
prior inputs, receipts and scores must not be rewritten.

## Explicit target sources

Call `answer_ontology_question(..., target_sources=[{"collection": "local",
"name": "policy.pdf", "snapshot_id": "<exact snapshot>"}])` to constrain primary
citations. The host supplies this scope explicitly; it is not inferred from
question wording. Each target must have a primary citation for completion.
Search and inspection remain available across the allowed collections.

The contract separates `citation_catalog` (target sources) from
`supplemental_catalog` (other inspected sources). The answer may include
`supplemental_citations` for contrary or supporting evidence. Supplemental
citations never satisfy the target citation requirement. Their role describes
provenance, not whether their content truly contradicts the target.
Out-of-scope primary citations and missing target citations retain readable
answers with `needs_review`; the receiver never silently changes their role.
Omitting `target_sources` preserves unrestricted legacy behavior. Luna settings
are unchanged. This scoped entrance has local regression coverage; a new live
comparison has not yet been performed after the prior provider rejection.
