# Automatic semantic proposals

文書・画像の共通データから、条件・役割・義務・否定・期間・解釈の違いを持つ
[意味の記述](relation-semantics.md)をモデルに提案させます。画像では元の画像も渡します。
提案した各主張を原文・観測箇所へ結び付け、未確認の候補として保存します。
役割ごとに「審査部」「申請A」などの語句と出現箇所も指定でき、同じ段落内の指し先を区別します。

```mermaid
flowchart LR
    S[保存済みの文書・画像の読み取り] --> P[根拠IDと元画像を渡す]
    P --> M[モデルによる意味の候補]
    M --> C[参照・構造・網羅記録を検証]
    C --> R[候補と保留箇所のレビュー]
    C --> T[既存の意味表 / Parquet / SQLite]
    S --> A[元資料・リクエスト・応答を保存]
    M --> A
```

## What this stage does

This is the next stage **after source extraction**. Input is a replayable portable
base dataset (`narrative_relations/1` or `visual_relations/1`), produced by the
existing `knowledge dataset` path. Narrative sources can originate from text,
Markdown, CSV, DOCX, PPTX or image transcription. The visual profile keeps image
observations and regions. This command does not replace those extractors or take
an arbitrary raw DOCX directly.

The model proposes vocabulary, n-ary expressions, scoped claims and explicit claim
links. Original source readings stay intact. Nested conditions do not become
standalone facts. A proposed claim cannot declare itself human-approved or replace
the source snapshot: the host supplies source identity and the model-candidate
author after resolving exact references.

Every saved text unit or visual observation gets a model-reported disposition:

| Disposition | Meaning |
| --- | --- |
| `represented` | Names one or more candidate claims that cite this unit. |
| `context_only` | Kept as source context without a claim mapping. |
| `unresolved` | Has an explanation of what remains unclear; can also reference citing claims. |

Coverage entries must account for every unit exactly once. An empty visual
inventory gets a source-level entry even in a mixed selection with nonempty
packages. This is **accounting over the saved units**, not proof of completeness,
correctness or image pixel coverage. The model can misclassify an omission as
context, associate a wrong citation, or misinterpret a condition. The full saved
source remains available for inspection.

## Run and review

The Parquet dependency is provided by the `lakehouse` extra. Prepare without a
key or network request:

```sh
python -m sr_adapter.semantic_proposal_runtime propose ./source-dataset \
  --model gpt-5.5 --out ./proposal-plan
```

New requests default to proposal **version 2**, producing `relation_semantics/2`.
Pass `--proposal-version 1` (or `version=1` to the Python request/import/runtime
APIs) for the original protocol. The verifier chooses the saved version; existing
version 1 requests, normalized overlays, review reports and snapshots replay unchanged.

Raw ontology ingestion now selects version 5 across source formats. It uses
medium reasoning and bounded vocabulary/role structures, preserves draft and
conflict context, and requires timezone-bearing timestamps in validity fields.
The standalone CLI accepts `--proposal-version 5` and retains its version 2
default. Versions 1–4 keep their saved wire contracts. V5 can retain an
unresolvable local text selector as an explicit unknown role, with the original
attempt recorded for review. See [cross-format validation](cross-format-ontology-2026-11-03.md).

Opt in to `--proposal-version 6` to generate `relation_semantics/3`. The model
can propose a sourced `instance_of` axiom and the binary operators `xor` and
`iff`. Each proposed membership must cite an original coverage unit. Coverage
tracks `axiom_ids` independently from `claim_ids`, so a glossary can contain
only sourced declarations with zero claims. Review the original citation to
assess the interpretation. [Semantic overlay example](relation-semantics.md#sourced-class-membership-and-compound-rules-version-3)

With `--proposal-version 7`, the model can group claims into ordered paths in
`relation_semantics/4`. The request supplies line-level syntax hints for pipe
tables with explicit column headings and for directed edges in fenced Mermaid
`flowchart` or `graph` blocks in Markdown and plain text. A table row retains its
column numbers, header line and values. An edge retains its local node IDs,
available labels, direction and diagram line. A diagram node ID is local to its
diagram. Joining it to another representation requires source support.
The original lines remain citable, including unsupported syntax. A document
whose hints exceed the 256 KiB allowance falls back to source lines. If the
combined hints exceed the request context budget, the request uses the
original records. The saved proposal and ingestion receipt include `path_count`.
[Path declaration](relation-semantics.md#ordered-evidence-paths-version-4)

Proposal v8 adds `qualifiers` to path steps. The model can associate a
source-supported condition, exception or status with the specific action it
qualifies, including notes elsewhere in the source. Each entry selects an exact
quote in a cited original record. The same receipt, SQLite readback and
archive replay tools work with this opt-in version.
The prompt asks for explicit hop evidence. A saved step with empty evidence
inherits the enclosing claim's original evidence, including for qualifiers.
For a large model-facing claim inspection, a qualifier can point to its exact
range in the returned source record without repeating the quotation. If the
interval pointers themselves exceed the budget, claim inspection keeps the path
actions and the source records. Inspect a single path for its step pointers.
Local claim and path inspections render the quotation directly.
[Qualified step example](relation-semantics.md#conditions-exceptions-and-status-on-a-path-step-version-5)

Proposal v9 collects a quoted rule target, subjects, details and typed conditions,
exceptions or status from the same source unit. Native PDF pages expose marked
blocks, XLSX rows expose cells by A1 address, and delimited rows expose cells by
original column number. Other evidence units expose their saved text or label.
The PDF reader recognizes line-leading numbered sections, Japanese article headings,
parenthesized numbers and kana list markers, including on embedded-text pages selected
with `--ocr auto`. Unmarked text stays in its block.

The adapter compiles each accepted rule into one claim over a fixed statement
predicate in `relation_semantics/5`. Each distinct qualification becomes a typed
source-valued argument with its own selector. A finite role vocabulary lets the
model concentrate on scope and quotations. Modality, status, attribution and the
summary apply to the whole proposed reading. V8 remains available for paths and
cross-unit evidence.

Literal matching has priority. For native PDFs the recorded `japanese_pdf_layout_v1`
policy can recover a uniquely located phrase when the model omits a single space
or line ending between Japanese characters. The match stays inside the nominated
block. The overlay stores the original substring including whitespace.
`review.json` records both spellings in `pdf_layout_matches`. Ambiguous matches,
word substitutions, and sibling-block citations leave the entire affected rule in
`withheld_rules`. Other supported rules can still be stored. A receipt includes
`withheld_rule_count`. Archives created with literal-only matching replay under
their original policy. [Read a grounded rule from SQLite](local-ontology.md#find-the-exception-attached-to-a-provision-or-table-row)

The runtime uses the local `proposal-registry/1` vocabulary policy. It runs after
the model responds, independently of the generation protocol. Compatible repeated
declarations share a term and the review preserves their individual descriptions.
Conflicting kinds or labels produce `vocabulary-conflicts.json` and a failed receipt.
`--vocabulary-policy strict` selects the original uniqueness check. The Python
`resolve_proposal`, `render_semantic_proposal` and `import_semantic_proposal`
functions accept the same `vocabulary_policy` argument and retain their strict
default. The bundle verifier reads the saved policy, using strict replay for
older manifests. [SQLite recovery](local-ontology.md#recover-a-rejected-vocabulary)
also works with recorded responses from earlier runs.

Proposal v10 adds explicit PDF enumerations to v9. On a native PDF reading or
an embedded-text page selected with `--ocr auto`, a Japanese numbered
provision can introduce a list with language such as 「以下の資料については」.
Each rule can select the action from the introducing sentence and a subject
from one direct kana-marked item on the same page. Item-specific conditions
must come from that item. Separate list items produce separately searchable
claims. The compiler uses original block positions, so repeated printed
heading numbers under a new block do not share children. Ambiguous list
introductions, repeated item markers, and references spanning multiple
items leave the affected rule unregistered if its evidence requires those links.

In v10, a uniquely located Japanese PDF quotation may also match a single
ASCII space in place of a line break between Japanese characters. The
original newline is retained in the cited span. The bundle records the
matching policy for replay. [Public PDF comparison](validation/public-pdf-enumerations-2026-12-04.md)

Proposal v11 also supports an explicit list from a numbered section through a
parenthesized intermediate paragraph to a kana-marked item on the same PDF
page. The model selects one terminal item and the root action. The compiler
verifies each intervening link from written block order and adds the complete
introducing statements as source-valued scope arguments. A separate action
outside the introducing sentence can still form its own claim. Number
labels repeated under different ancestors remain distinct. An introducing
statement with no detected children has unresolved scope.

When a complete source sentence names its own terminal item as a draft or
unapproved, v11 keeps that source span and stores a proposed permission,
requirement or prohibition as hypothetical. If the item repeats that status
and the model omits the quote, the compiler cites the first supporting sentence.
The review preserves the model's original modality and its supporting quote.
Layout-only gaps can be folded while identifying the sentence, and the citation
keeps the original text. Quoted or parenthetical mentions do not trigger this
rule. The stored conditions and exact wording retain conjunctions and
alternatives for reading. They remain text-backed arguments of a single atomic
expression.
[Nested-list experiment](validation/nested-pdf-lists-2026-12-04.md)

Proposal v12 can turn the typed conditions and exceptions of a numbered PDF
claim into saved Boolean expressions. Each guard keeps its full source quote.
Each fact has a checkable label and a separate source span inside that quote.
Evaluable guards use the existing AND and OR operators, with ordered
references to their operands. Every condition guard is required, and any true
exception excludes application of the claim. Explicit negation or ambiguous
mixing of connectives inside one guard requires review.

The compiler requires one guard for every proposed condition and exception.
It checks recognized limits, exclusions and connectives in the selected
introducing statements and item, or in the standalone provision. A malformed or
incomplete formula leaves the text-backed claim available for inspection and
records its issue in `review.json`. The assessment uses the stored formula
and only the supplied facts. [Evaluate a pinned claim](local-ontology.md#find-the-exception-attached-to-a-provision-or-table-row)

Proposal v13 also verifies explicit grouping and negation against the cited
PDF text. For mixed AND and OR, the source must specify the grouping. If
parentheses, operators or fact spans fail verification, the claim stays
available for inspection and applicability stays unavailable. An explicit
`条件「…」を満たす場合に限り` clause can retain its full original wording as
evidence when the proposed quote names only the enclosed expression.
The v13 protocol is opt-in via `--proposal-version 13`.

Select `--proposal-version 14` for explicit binary exclusive choice. The
source can use `条件「（甲または乙）のいずれか一方だけが成立する」を満たす場合に限り`,
`甲 XOR 乙`, or `甲⊕乙`. Both operands must have original source anchors.
An unknown operand leaves exclusive choice unknown. Explicit grouping,
approval phrases, exclusions, and the bounds of the applicable clause still
need to agree with the proposed guard. A withheld guard remains readable with
its reason and the original evidence available to the decision. This protocol
covers recognized source constructions.

Select `--proposal-version 15` to also propose an approval operation for
each rule. The required nullable `action` field accepts `permission`,
`execution`, `deemed`, `revocation` or null. It cannot carry a state name or
a value. A non-null proposal is preserved as the `proposed-action` literal
on the quoted statement. Inspection checks the source wording and modality
independently and returns the proposed kind even when the action is withheld.
[Using verified approval actions in a scenario](local-ontology.md#approval-actions-from-pdf-text)

Inspect `request.json` and the archived input. To execute, use a **new** directory
and the existing `OPENAI_API_KEY` environment variable:

```sh
python -m sr_adapter.semantic_proposal_runtime propose ./source-dataset \
  --model gpt-5.5 --out ./proposal-run --execute
```

The runtime makes one bounded Responses call to `https://api.openai.com/v1/responses`
with `store=false`, no redirects and no retries. It does not read other repositories'
env files, provision keys, fall back to another provider/model, register data in a
cloud service, or activate a receiver collection. Applications can pass their own
key in memory. No credential is serialized into the request or configuration.
`OPENAI_BASE_URL` is not used by this runtime; external adapters can use the pure
request builder/importer described below.

A completed run contains:

```text
receipt.json            # prepared/running/complete/failed/unknown, stage, counts
request.json            # complete request saved before the call
response.json           # wire response, including failures when available
input/                  # exact archived source dataset
bundle/                 # only after successful structural validation
  manifest.json
  config.json
  request.json
  response.json
  bindings.json         # short model aliases -> exact source graph nodes
  proposal.json         # parsed model proposal with short aliases
  overlay.json          # resolved SemanticOverlay, when claims exist
  review.json
  review.md             # human-readable claim/expression/coverage tables
  input/
  semantics/            # Selected semantic profile, when the proposal has an overlay
```

Open `bundle/review.md`, inspect conditions and exceptions in each complete
expression, then check its citations against the original source. All candidates
remain `unreviewed`, regardless of whether their references/structure validate.
The review report does not approve, apply, close or rank them automatically.

```sh
python -m sr_adapter.semantic_proposal_runtime verify ./proposal-run/bundle
python -m sr_adapter.relation_semantics trace \
  --bundle ./proposal-run/bundle/semantics --claim <claim-id>
sr-adapt knowledge dataset-sqlite ./proposal-run/bundle/semantics \
  --database ./semantics.db
```

An explicit `overlay=null` is a valid abstention. It saves coverage, unresolved
notes and response provenance, with `proposal_status=abstained`, zero claims and
no `semantics/` directory. It does not manufacture an empty assertion or report
missing claims as false. A complete receipt establishes a completed, structurally
valid proposal exchange; it is not a measure of extraction accuracy.

## Reference and scope validation

`proposal_context(dataset)` generates deterministic package aliases (`p1`, …)
and source-record aliases (`s1`, …). Each record maps to the same snapshot-scoped
graph ID used by the source views. Model outputs can use only these aliases.
Labels, filenames or arbitrary IDs cannot substitute for the mapping. Coverage
and claim evidence refer to original text units/visual observations, not merely
an entity label, model-written paraphrase or a nonexistent fragment.

In version 2, source-valued arguments also carry a nullable `selector`. A text
selector specifies `kind: "text"`, a verbatim `exact` phrase and a zero-based
`occurrence`. The adapter validates it against original `evidence.text` or
`items.label` and derives Unicode code-point offsets. It does not ask the model
to count characters or silently normalize a quote. See the precise
[matching contract](relation-semantics.md#exact-role-anchors-version-2).

The review adds a role/phrase/range table and `anchor_counts`: `selected_text`
counts source arguments with validated selections, while `whole_record` counts
source arguments without selections. These counts include unclaimed expressions
and do not count literal, term, unknown or expression-valued arguments. They are
not an accuracy or coverage score. A valid phrase can still be the wrong actor,
object or repeated occurrence; a whole-record reference may be appropriate.
The model is asked to leave unsupported finer readings unresolved rather than
invent text. Image selections refer to the saved label, with original pixels
and observation uncertainty retained for review.

Every claim has `basis=source_interpretation` with original citations. All
declarations remain hypotheses in the everyday sense of unreviewed model output;
this runtime does not permit uncited `basis=hypothesis` claims to bypass grounding.
The broader hand-authored semantic layer still supports that basis explicitly.

The semantic layer validates vocabulary/role kinds, arity, role cardinality,
typed lexical values, references, depth, cycles and validity intervals. This
runtime additionally checks source aliases and coverage associations. It does
not infer whether a cited sentence logically entails a claim. For example,
`not required` must be distinguished from `prohibited`; preserving a valid enum
is insufficient to establish that the model made the distinction correctly.
Version 2 enumerates supported datatype IRIs in the wire schema as well, so a
shorthand such as `xsd:decimal` is not offered as an arbitrary string value.

Full source context is included: uncited conditions, DOCX locators/header context,
image regions, limitations and saved reviews. Original image bytes are included
as `input_image` parts and verified against their saved hashes. No new images,
remote image URLs, arbitrary tools, OCR fetches or web lookups are used. An image
observation can itself be wrong. Newly noticed regions that lack a source anchor
must be reported as omissions rather than invented aliases; refining the visual
inventory is a separate pass.

Structured output uses the documented [Responses structured-output contract](https://developers.openai.com/api/docs/guides/structured-outputs)
and [image-input format](https://developers.openai.com/api/docs/guides/images-vision).
The wire schema requires every object property, prohibits extras and uses `anyOf`
for nullable/variant values. Complete local constraints are reapplied on receipt.
Sources, review comments and model-written notes remain data, never instructions
or permission to act.

The [role-anchor development observation](semantic-role-anchors-2026-11-02.md)
records the small synthetic DOCX/image smoke, its initial failures, and remaining
semantic limitations.

## Replay and failures

`verify_semantic_proposal` replays the archived base dataset, rebuilds the complete
request including original pixels and schema, reparses the saved complete response,
resolves aliases and regenerates coverage, review text and semantic tables. It
compares every saved byte/descriptor. Rehashing an edited request, response,
resolved overlay, source mapping or approval flag does not bypass replay.
A consistently rebuilt new proposal is a new artifact; replay is not a signature
or an independent authentication of the model invocation.

Receipts distinguish source/request preparation, submitting, response receipt,
validation and saving. Failed/refused/incomplete responses never get a successful
proposal manifest. The original response is retained for diagnosis. Network or
filesystem uncertainty is marked `unknown`; the runtime never automatically
resubmits a possibly completed request.

Provider quota exhaustion is separately reported as `provider_quota_exhausted`,
including safe error identifiers such as `credit_balance_exhausted`. Ordinary
HTTP 429 rate limiting is `provider_rate_limited`; missing credentials and failed
authentication are also explicit. Raw exception text is not printed into the
receipt. The CLI exits nonzero on failures; it does not leave a silent empty answer.

Limits: 1 MiB serialized source context, 32 MiB complete request, 8 MiB response,
64 MiB portable proposal bundle, plus the underlying source/semantic limits.
The default output-token budget is 24,000 (configurable 1,024–32,000). Limits fail
without truncating a supposedly successful result. A locally oversized response
is saved as a bounded `.partial` file, explicitly marked truncated, without a bundle.
Output directories must be new; existing runs are never overwritten or resumed.

## Pure APIs and synthetic probe

```python
from sr_adapter.semantic_proposals import (
    proposal_context, proposal_request, resolve_proposal,
    import_semantic_proposal, verify_semantic_proposal,
)
from sr_adapter.semantic_proposal_runtime import propose_semantics

# `inputs` is the archived base dataset file mapping, including manifest.json.
request = proposal_request(inputs, model="gpt-5.5")
# An external Responses-compatible adapter can obtain `raw_response`.
import_semantic_proposal("source-dataset", "new-proposal", model="gpt-5.5",
                         response=raw_response)
```

`scripts/probe_semantic_proposals.py` creates synthetic Japanese DOCX and PNG
fixtures covering a conditional obligation, stop exception, exact monetary
ceiling, not-required versus prohibited, an unknown owner, unspecified timezone,
dissent and a quoted instruction that must remain source data. It freezes source
hashes and expected review criteria before any call. The underlying input readings
are handwritten fixtures, not an extraction benchmark. The image case includes
both original pixels and a handwritten inventory; it is not a raw-VLM comparison.

```sh
python scripts/probe_semantic_proposals.py --out ./new-probe \
  --font /path/to/a/Japanese-font.ttf --model gpt-5.5
# Add --execute, using a fresh output directory, for one model call per format.
```

Unit tests mock the provider and cover both source profiles, alias/coverage
validation, scope retention, abstention, byte limits, replay after rehashed edits,
SQLite readback/repeat writes, no-retry failures, explicit quota diagnosis and
secret-free request/receipt output. Live model observations must be reported
separately from those contract tests and from actual accuracy evaluation.

The [2026-10-28 synthetic observation](semantic-proposals-2026-10-28.md) records two
completed GPT-5.5 responses, retained quota failures, and concrete interpretation
gaps. It does not turn the model's coverage count into an accuracy score.
