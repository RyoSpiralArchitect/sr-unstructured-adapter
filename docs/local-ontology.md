# Local ontology memory

`sr-adapt knowledge ontology ingest` takes an original document or image through
source reading, semantic proposal and SQLite registration. One database holds the
original bytes, vocabulary, scoped claims, exact evidence, immutable versions and
model request/response receipts. No graph server, vector service, Fabric or Foundry
is needed. The model does not learn weights: it reuses the stored interpretations
through read-only tools.

The [Luna/OCR development observation](ocr-ontology-2026-11-03.md) records the
original image and mixed-PDF runs. The [recovery example](#recover-a-rejected-vocabulary)
shows how the saved mixed-PDF response was subsequently registered.

## From a raw source

```bash
pip install 'sr-unstructured-adapter[ontology]'

# Prepare and record the request locally. No credential or model call is needed.
sr-adapt knowledge ontology ingest policy.docx --database ontology.sqlite --model gpt-6-luna

# Use the host's existing OPENAI_API_KEY; send this source for extraction.
sr-adapt knowledge ontology ingest policy.docx --database ontology.sqlite --model gpt-6-luna --execute

# All commands below use only the SQLite database, with no model/network call.
sr-adapt knowledge ontology list --database ontology.sqlite
sr-adapt knowledge ontology search 'approval' --kind claim --database ontology.sqlite
sr-adapt knowledge ontology inspect --database ontology.sqlite --collection default \
  --name policy.docx --snapshot-id <snapshot-from-search> --kind claim --id <claim-from-search>
```

Preparation and execution are separate recorded runs. Execution builds the request
again from the supplied file; it does not silently resume a saved plan. If the same
source, model, adapter and protocol are already active, ingestion verifies the SQL
snapshot and returns `already_active` with `submitted_requests_this_call: 0`.
The original receipt retains its historical `submitted_requests` count.

For a source with class memberships or rules involving exclusive choice or
equivalence, add `--proposal-version 6` to the ingest command. The default stays
at version 5. With version 6, `search 'instance_of' --kind term` discovers
class memberships and `search 'xor' --kind claim` discovers claims whose
expression uses an exclusive choice. Both commands use the same `--database`
option as above. Inspect a returned term to recover the cited declaration and
its original passage. [Version 3 storage example](relation-semantics.md#sourced-class-membership-and-compound-rules-version-3)

Use `--collection project-a` to group documents and `--name policy` for a stable
document name. Different entries can hold different source formats and ontologies.
To replace an entry, supply `--expected-snapshot <current-version>` from `list`.
Versions already used in answers remain readable by their exact search reference.
An entry with the same filename is never silently overwritten. Reusing the same
term label or IRI in two documents does not merge their identities or conclusions.

[Ask by document name](ontology-question-loop.md#ask-by-document-name) to get a
saved answer with numbered citations and reopen the cited version later.

| Input | Reading before semantic proposal | Model requests |
| --- | --- | --- |
| TXT / Markdown | Local text units | 1 |
| CSV / TSV | Cells with row/column/header context | 1 |
| CSV / TSV template with only empty records | Original bytes, ordered headers and empty-record count | 0 |
| XLSX | Populated physical rows, including sheet name, visibility, row number and A1 cell references | 1 |
| DOCX | Paragraphs, tables, supported document parts and locators | 1 |
| PPTX | Native text and tables with slide/shape locators | 1 |
| PDF without `--ocr` | Embedded text with physical page number | 1 |
| PNG / JPEG / WebP without `--ocr` | Visual inventory, then semantics with original pixels again | 2 |
| PDF with `--ocr auto` | Per-page embedded text or local OCR, plus every selected page's pixels | 1 |
| PDF with `--ocr always` | Local OCR for every selected page, plus pixels | 1 |
| PNG / JPEG / WebP with `--ocr auto` | Local OCR with normalized image pixels | 1 |

These are maximum planned requests for one successful run; validation can stop
earlier. No automatic retries are made. Ingestion does not interpret embedded
diagrams in DOCX/PPTX; ingest their images as separate entries. Without `--ocr`,
PDF uses the existing embedded-text route: image-only pages produce warnings and
an entirely scanned PDF is rejected. The general conversion pipeline's OCR
settings do not change this ingestion route. The CLI and Python ingestion API
default to `gpt-6-luna`; an explicit `--model` still overrides it.

CSV and TSV default to strict UTF-8. For a known Japanese Windows-encoded
file, pass `--csv-encoding cp932` to ingestion. The same decoder is recorded
for offline recovery. If every field in every data row is empty (or the file
contains only its header), the receipt has `status: source_only` and includes
`csv_template.headers`, the physical header lines and the empty-record count.
The ledger retains the original file. No ontology snapshot is activated.

For a wide table, select columns by their **one-based positions in the
original header**. This invocation prepares a request using four columns.

```sh
sr-adapt knowledge ontology ingest zmi2025aa.csv --database cpi.sqlite \
  --csv-encoding cp932 --csv-columns 1 259 767 775 --proposal-version 8
```

Supply positions once each in increasing order. Every source row must match
the full header width. Only selected cells enter the proposal, with their
original row and column numbers. The request identifies the coverage limit.
SQLite retains the complete input bytes, the selection and the full column
count. When just the selected cells are empty, `source_only` describes that
selection. An unselected column can still contain data.

For XLSX, each populated worksheet row is a citable unit. Read the sheet
and row from its locator and the A1 references from its ordered cells.
Cell strings decode SpreadsheetML escapes once. Formula cells supply the authored
formula text. Multi-cell array and data-table formula ranges are rejected because
their member cells can contain cached values. Extracted dates/times from
numeric cells include their original serial and number format. Blank styled
rows, chart contents, comments and drawings supply no row evidence. Headers
and merged cell values are not propagated. The bounds of 500 source units and
64 KiB of extracted UTF-8 text apply to worksheet data and delimited tables.
The CSV parser's per-field limit applies to all original fields, including
unselected columns (131,072 characters with Python's default setting).

The [public-document evaluation](validation/public-ontology-2026-12-04.md)
records actual workbook and PDF outcomes, plus source-only CSV checks.

## Authored diagrams in SQLite

Start with [the two approval diagrams](../examples/approval-flow.md).
The first draws two arrows from application to permission, with `承認時のみ`
on the second arrow. The other draws a direct arrow with the same endpoint
IDs. A separate node also named `審査` is isolated. The two return arrows
from B to D have different labels.

```sh
pip install 'sr-unstructured-adapter[ontology]'
sr-adapt knowledge ontology ingest-graphs examples/approval-flow.md --database flow.sqlite
sr-adapt knowledge ontology graphs --database flow.sqlite --name approval-flow.md
```

`ingest-graphs` runs locally with zero model requests. It saves the original
bytes, the [four diagram tables](relation-views.md#authored-flowcharts) and
an explicit `local-mermaid/1` overlay. One `showsNode` or `drawsArrow`
claim describes each written element. Use `search` or `inspect` to read a
claim's source, including the diagram header and endpoint label declarations.
The source text surrounding the diagram remains available. The local reader
makes no claims about that prose or the actual eligibility of an applicant.

In `graphs`, copy `reference.snapshot_id` and one `graphs[].graph_id`.
The first pins an ontology version and the second selects one header. The
separate `graph_snapshot_id` identifies the derived tables for the entire
source. Supply the ontology version when navigating.

```sh
sr-adapt knowledge ontology inspect-graph --database flow.sqlite --name approval-flow.md \
  --snapshot-id "$SNAPSHOT" --graph-id "$GRAPH"
sr-adapt knowledge ontology neighbors --database flow.sqlite --name approval-flow.md \
  --snapshot-id "$SNAPSHOT" --graph-id "$GRAPH" --node-id B --direction both
sr-adapt knowledge ontology route --database flow.sqlite --name approval-flow.md \
  --snapshot-id "$SNAPSHOT" --graph-id "$GRAPH" --source-id A --target-id C --max-hops 4
```

The same database works from Python without the original document, Arrow
or a provider key.

```python
from sr_adapter.ontology_graphs import list_ontology_graphs, find_ontology_route

db = "flow.sqlite"
catalog = list_ontology_graphs(db, name="approval-flow.md")
for graph in catalog["graphs"]:
    route = find_ontology_route(db, **catalog["reference"], graph_id=graph["graph_id"],
                                source_id="A", target_id="C", max_hops=4)
    print(route["route_kind"], [n["label"] for n in route["nodes"]])
    for arrow in route["edges"]:
        print(arrow["anchor"]["line"], arrow["anchor"]["text"])
```

- Local IDs are case-sensitive and scoped by diagram and version. Use
  `direction=outgoing`, `incoming` or `both` for neighbors. Each written
  arrow has a distinct ID, including parallel arrows and hops on the same line.
- The route is a shortest **nonempty** directed walk. Ties follow source order.
  A query from A to A needs a loop or cycle. The default is 8 hops, range 1–32.
  `direct` means one arrow, `composed` means several. A bound of 1 returns
  `not_found_within_limit` for the first A to C query. A miss only describes
  the parsed graph within the chosen bound. Traversal never adds a new edge.
- Read `issues` and `review_required`. An unsupported statement can leave
  the chart incomplete. Ambiguous labels fall back to local IDs. A risky
  multiline statement or a chart exceeding its 1 MiB expansion budget withholds
  the chart's topology. No supported nodes in the entire document means no
  local activation. The portable diagram view retains issue-only diagrams.
- The input is a closed, top-level Mermaid flowchart fence in a UTF-8
  `.md` or `.txt` file. The supported subset includes single-line IDs,
  rectangle labels, `-->`, pipe labels and chains. The existing source limits
  apply (500 nonblank units and 64 KiB of extracted text). Local declaration
  mode accepts at most 1,000 nodes and arrows combined. Labels remain literal.
  They do not cause evaluation of a rule or execution of any action.

Ordinary ontology imports also store supported diagrams alongside the
original semantic overlay. They retain the overlay's claim IDs. No claim link
is guessed from a similar label. The diagram projection shares the activation
transaction and is verified against canonical SQLite source rows on reads.
Older entries without a diagram index report `storage=source_replay` and stay
read-only. Use `--expected-snapshot` to replace an existing entry. An old
version remains addressable by its original scope.

### Diagram navigation for models

Use `OntologyTools(database, ("default",), include_graphs=True)` or add
`--graphs` to `tools`, `call` or `ask`. Four additional read-only tools
can list and inspect diagrams, find neighbors and trace a route. A model
can follow a route's `inspect_ontology` actions to obtain exact citation
handles. Full charts and large neighbor sets share one inspection scope.
Combine it with each returned ID using the indicated `id_field`. Chart
navigation alone creates no citation handles. With an
independently authored overlay, search and inspect its own claims for evidence.
The optional question mode preserves all surrounding text lines and the full
cited records while sharing document metadata. The usual response, inspection
and context limits still apply. Inspect large diagrams through the local API
if a tool response exceeds its budget.

```sh
# Preview the pinned question. Adding --execute sends the question and retrieved evidence to Luna.
sr-adapt knowledge ontology ask --database flow.sqlite --target approval-flow.md --graphs \
  '2つの図でAからCへの最短経路はどう違いますか。各矢印の根拠行と条件を示してください。'
```

### Conditional routes with v14 rules

A plain `route` follows the drawing. A `guarded-route` evaluates a policy the
host has explicitly bound to that drawing. Each arrow is either declared
unconditional, bound to one version 14 or 15 claim, or unavailable. A label never
creates a binding. The result describes a scenario on this graph and confers
no real-world authorization.

The [example drawing](../examples/guarded-approval.md) shows two ways to get
from A (application) to C (permission). Use a one-page, selectable-text
`permissions.pdf` with exactly these two lines.

```text
第１条 承認済みの場合に限り、通常経路で撮影を許可する。ただし凍結中は対象外。
第２条 特別承認済みの場合に限り、特例経路で撮影を許可する。
```

From the source tree, ingest the chart and rules once. The PDF command with
`--execute` sends this synthetic document to Luna. For databases that already
contain both sources, start at the Python command.

```sh
sr-adapt knowledge ontology ingest-graphs examples/guarded-approval.md --database routes.sqlite
sr-adapt knowledge ontology ingest permissions.pdf --database routes.sqlite \
  --proposal-version 14 --model gpt-6-luna --execute
python scripts/demo_guarded_routes.py --database routes.sqlite --out demo
```

The [example script](../scripts/demo_guarded_routes.py) checks this specific
drawing, source text, targets, and fact polarities before binding. If extraction
differs, inspect the claims and qualifiers. The script writes the policy to
SQLite and the bindings and four named scenarios to a new folder. Copy the
printed policy ID to `POLICY`. The following commands run locally.

```sh
sr-adapt knowledge ontology inspect-policy --database routes.sqlite --policy-id "$POLICY"
echo '{"approved":true,"frozen":true,"special":true}' | \
  sr-adapt knowledge ontology guarded-route --database routes.sqlite --policy-id "$POLICY" \
    --source-id A --target-id C --facts -
```

| approved | frozen | special | Selected route | Explanation |
|---|---|---|---|---|
| true | false | false | A → B → C | Article 1 applies |
| false | false | false | blocked | Neither permission applies |
| null | false | false | undetermined | Approval is unknown |
| true | true | true | A → B → D → C | Article 1 excludes the case and Article 2 independently applies |
| true | true | false | blocked | The exclusion grants nothing |
| null | false | true | A → B → D → C | The longer route is fully open |

#### Binding other documents

Use `inspect-graph` to select each `edges[].id`. For the rules, use `search`
and `inspect` to copy the exact claim reference and the `operator == "fact"`
node IDs in `value.grounded_rule.condition_logic.nodes`. Check the quotes,
conditions and exclusions. Supply a JSON array shaped like this example,
replacing all placeholders with those IDs.

```json
[
  {"edge_id": "<first arrow>", "unconditional": true},
  {"edge_id": "<second arrow>",
   "rule": {"collection": "default", "name": "rules.pdf", "snapshot_id": "<rule snapshot>",
            "kind": "claim", "id": "<claim>"},
   "facts": {"<approval fact>": "approved", "<freeze fact>": "frozen"}}
]
```

```sh
sr-adapt knowledge ontology bind-graph --database routes.sqlite --name workflow.md \
  --snapshot-id "$SNAPSHOT" --graph-id "$GRAPH" --bindings bindings.json
```

The SHA-256 policy ID pins the drawing, rule references, and mappings within
one collection. Reordering the entries leaves the ID unchanged. After source
revisions, the old ID still selects its historical inputs. Review the new
sources and bind again to use the changes. The limit is 1,000 bindings,
1 MiB and 12 distinct rule claims. Each fact ID in a rule requires a unique
host input name within that binding. Reusing a name across arrows deliberately
shares that scenario value. Omitted and null inputs are unknown. Unknown keys
and non-Boolean values other than null are rejected. Evaluation never writes
scenario values into the ontology.

In Python, use `bind_ontology_graph`, `inspect_ontology_policy` and
`evaluate_ontology_route` from `sr_adapter.ontology_routes`. Each result
retains the pinned graph and `rules`. Follow `edges[].anchor` to the source
line and `edges[].rule_index` to the selected rule's reference, target,
qualifiers and original spans. `evaluation` reports the underlying claim
assessment, while `state` and `reason` describe that arrow under the policy.

- Only applicable asserted permissions or explicitly unconditional arrows
  open. An applicable prohibition blocks. An inactive prohibition supplies
  no permission. A review hold, unsupported modality, or missing binding
  leaves the arrow unavailable. The route layer also flags common contrary,
  draft and unrepresented proviso wording in the selected passages.
  These conservative checks are incomplete and can flag quoted wording.
- Search prefers an entirely open walk, then the shortest length, then source
  order. If none is open, `route` is null. Use `route_state` to interpret the
  diagnostic `witness`. A missing input can leave a possible walk pending
  or reveal a contradiction when considered together with other arrows.
  With no structural walk within `max_hops` (default 8, range 1–32), the state is
  `not_found_within_limit`. Check diagram issues and `review_required`.

#### Distinguishing missing inputs from a contradiction

By default, every occurrence of the same **host input name** keeps one Boolean
value throughout a walk. A repeated label or local fact ID has no such effect.
To change a value, declare an [explicit effect](#state-changes-after-a-guard).

Consider the [application diagram](../examples/consistent-approval.md)
with these synthetic v14 clauses.

```text
第１条 承認済みの場合に限り、受付を許可する。
第２条 条件「（承認済み）が成立しない」を満たす場合に限り、通常発行を許可する。
第３条 条件「（凍結中）が成立しない」を満たす場合に限り、特例審査を許可する。
```

Following the binding procedure above, bind A → B to article 1 and B → C
to article 2, mapping both occurrences of 承認済み to `approved`. Bind B → D
to article 3 with 凍結中 mapped to `frozen`. Mark D → C unconditional.
Use the resulting policy ID and supply no facts to leave both inputs unknown.

```sh
for bound in 2 3; do
  echo '{}' | sr-adapt knowledge ontology guarded-route --database routes.sqlite \
    --policy-id "$POLICY" --source-id A --target-id C --max-hops "$bound" --facts -
done
```

| Query | Unknowns on eligible arrows | Joint result |
|---|---|---|
| A → C within two hops | approved | `contradictory` · neither value satisfies both arrows |
| A → D within two hops | approved, frozen | `undetermined` · approval and no freeze would suffice |
| A → C within three hops | approved, frozen | `undetermined` · A → B → D → C remains possible |
| A → C within three hops, approved and unfrozen | none | `reachable` · A → B → D → C |
| A → C within two hops, approved | none | `blocked` · B → C already fails |

When the initial best walk is pending, `consistency` checks the v14
requirements and exclusions across **all** candidate walks within the bound.
One bit represents a complete assignment. At each depth the search intersects
assignments along arrows and combines alternatives reaching the same node.
This preserves different feasible prefixes through a merge without listing
every walk. A cycle to the start still requires at least one hop.

- `satisfiable` keeps the route pending. The shortest compatible `witness`
  comes with a hypothetical `example_completion` for its unknown inputs.
  The caller's `facts` stay unchanged. Even if every completion permits
  some walk, a confirmed route still needs individually open arrows.
- `unsatisfiable` gives `route_state: contradictory`. No shared completion
  works, even after treating unbound and other unavailable arrows optimistically.
  If an unavailable arrow could change that conclusion, the result is
  `unavailable` and requires review.
- `assignment_count` counts the combinations of `unknowns` on pending arrows
  in non-blocked walks within the bound. `feasible_assignment_count` counts
  combinations allowing at least one fully evaluable walk. The optional
  `witness_assignment_count` uses that same input space for one witness.
  These counts carry no probability or frequency interpretation.
- If the original pending walk is inconsistent, `rejected_witness_edge_ids`
  records that walk, even when a compatible detour exists. Its
  `conflict_edge_ids` are a subset that fails together and works if any
  one member is removed. The corresponding `conflict_requirements` show
  individually forced input values. An empty entry is possible for a
  compound formula. Follow each edge's rule index for the original quotes.
  The subset explains a particular walk. The bounded search establishes
  whether another walk can work.
- More than 16 relevant unknowns leaves the result pending with
  `consistency.status: limit_exceeded` and `review_required: true`.
  Supplying known facts or a tighter hop bound can reduce the search.
  Already open, blocked, unavailable and out-of-range results skip this
  refinement.

#### State changes after a guard

In the [approval diagram](../examples/approval-transition.md), the applicant
must start unapproved and finish approved. Use these synthetic v14 rules
with the [binding procedure](#binding-other-documents).

```text
第１条 条件「（承認済み）が成立しない」を満たす場合に限り、受付を許可する。
第２条 本人確認済みの場合に限り、承認状態を承認済みに変更する処理を許可する。
第３条 承認済みの場合に限り、発行を許可する。
```

| Arrow | Check before crossing | Effect on success |
|---|---|---|
| A → B | Article 1, map 承認済み to `approved` | none |
| B → C | unconditional transfer | none |
| B → D | Article 2, map 本人確認済み to `verified` | set `approved` to true |
| D → C | unconditional | none |
| C → E | Article 3, reuse `approved` | none |

For B → D include the following binding in the JSON array, replacing
placeholders with the exact source identifiers.

```json
{"edge_id": "<B to D>",
 "rule": {"collection": "default", "name": "permissions.pdf", "snapshot_id": "<rule snapshot>",
          "kind": "claim", "id": "<article 2>"},
 "facts": {"<identity check fact>": "verified"},
 "effects": {"approved": true}}
```

```sh
echo '{"approved":false,"verified":true}' | sr-adapt knowledge ontology guarded-route \
  --database routes.sqlite --policy-id "$POLICY" --source-id A --target-id E --max-hops 4 --facts -
```

| Initial approved | Verified | Hops | Result |
|---|---|---|---|
| false | true | 4 | `reachable` via A → B → D → C → E. B → D changes false to true. |
| false | false | 4 | `blocked`. Verification fails and transfer leaves approval false. |
| false | unknown | 4 | `undetermined`. Verification would allow the longer walk. |
| unknown | true | 3 | `contradictory`. Transfer alone requires both initial values. |
| unknown | true | 4 | `undetermined`. An initially unapproved applicant could take B → D. |

Omit `effects` and bind again to compare the same diagram with fixed inputs.
The last case becomes `contradictory` even though the arrow still says 承認処理.
With a known false initial approval it is `blocked`.

- Effects are host declarations. An action label or a permission in a PDF
  cannot create a write. Either kind of binding accepts a nonempty map of
  existing host fact names to Boolean constants. All assignments take
  effect together after the check, only on that branch. A later write can
  revoke approval. Unwritten inputs retain their values across visits.
- Declarations with effects use `ontology_route_policy/2`. Changing an effect
  changes the policy ID. Declarations without effects retain their original
  `/1` IDs and evaluation format. No scenario state is written to SQLite.
- With effects, top-level `facts` and `edges` describe the **initial** state.
  Read `route.edges` and `trace` in order for actual guard values in the
  simulation. Each trace entry gives the authored `edge_id`, guard state,
  reason, `before`, `effects`, `after` and whether a write was `applied`.
  A witness is hypothetical throughout. It can show a projected change
  after a pending check, with `applied: false`. A blocked or unavailable
  guard freezes all subsequent updates on that diagnostic walk.
  Before declaring a contradiction, the search also checks whether
  allowing those unavailable steps and their declared effects could make
  a detour feasible. This check shares the expansion budget, can withhold
  a contradiction, and never writes to the diagnostic trace.
  A completion fills initial unknowns only.
- The search keeps separate visits to a node with different assignments.
  A return to the start still requires a real arrow. Beyond 1,024 search
  states or 4,096 expanded arrows it returns `undetermined`, no walk,
  `limit_exceeded` and `review_required`. The 16-unknown bound applies to
  initial values still needed by pending guards.
- Named scenarios expose `transition_mode` as `fixed_inputs` or
  `declared_effects`. In tool traces `edge_index` indexes `edges`, including
  repeated visits. A model can select a scenario and inspect its source
  claims. It cannot supply effects, change inputs, or execute any approval.

#### Approval actions from PDF text

Select `--proposal-version 15` for a quoted approval action alongside the
v14 guard. This opt-in protocol leaves earlier formats and defaults unchanged.
Try a selectable-text PDF called `actions.pdf` containing these synthetic
alternatives and the same [two arrows](../examples/approval-actions.md).

```text
第１条 本人確認済みの場合に限り、申請を承認できる。
第２条 本人確認済みの場合に限り、申請を承認する。
第３条 本人確認済みの場合に限り、申請を承認したものとみなす。
第４条 本人確認済みの場合に限り、申請の承認を取り消す。
第５条 承認済みの場合に限り、発行を許可する。
```

```sh
sr-adapt knowledge ontology ingest-graphs examples/approval-actions.md --database actions.sqlite
sr-adapt knowledge ontology ingest actions.pdf --database actions.sqlite \
  --proposal-version 15 --model gpt-6-luna --execute
```

The second command sends the selected PDF reading to the provider. Follow
[the binding procedure](#binding-other-documents) to find the exact references,
arrow IDs and local fact IDs. Bind **one** of articles 1–4 to A → B and
article 5 to B → C. Use a separate policy per alternative. For example,
substitute your IDs into this pair and use `bind-graph`:

```json
[
  {"edge_id": "<A to B>", "action_fact": "approved",
   "rule": {"collection": "default", "name": "actions.pdf", "snapshot_id": "<snapshot>",
            "kind": "claim", "id": "<article 1, 2, 3 or 4>"},
   "facts": {"<identity fact ID>": "verified"}},
  {"edge_id": "<B to C>",
   "rule": {"collection": "default", "name": "actions.pdf", "snapshot_id": "<snapshot>",
            "kind": "claim", "id": "<article 5>"},
   "facts": {"<approval fact ID>": "approved"}}
]
```

The host chooses which rule applies to each arrow and which fact represents
effective approval. Its name must be mapped exclusively to a supported
`承認済み` or `承認済` condition in the same policy. A cropped occurrence
inside `特別承認済み` cannot receive ordinary approval. The host supplies no
write value. The adapter derives it from the verified action on each read.

| Source wording | Action kind | Effect after a successful check |
|---|---|---|
| 承認できる | `permission` | Keep the prior value, including unknown |
| 承認する | `execution` | Set effective approval to true |
| 承認したものとみなす | `deemed` | Set effective approval to true by rule, preserving the distinction from execution |
| 承認を取り消す | `revocation` | Set effective approval to false |

Inspect `grounded_rule.proposed_action`, `grounded_rule.action.status`, and
the exact target `source_span`. A null proposal produces no action. Verification
is limited to direct Japanese forms in one PDF passage or supported OCR
reading, with simple participants, a clear ending and covered conditions.
It checks the entire numbered article in the source record, including
draft headings, nested exceptions and duplicate article numbers. Decimal,
full-width and common kanji numbers are compared by value. A topic ending
in は or が must identify a supported role or actor ID. Unrecognized
circumstances such as 緊急時は must stay under review.
Ambiguous forms, unsupported scopes, drafts, modal mismatches and missing
guard formulas can leave a proposal `withheld`. A verified step models
the rule when traversed. It cannot establish an actual event or obligation.

An `action_fact` binding requires verified wording. This selects
`ontology_route_policy/3` with `source_actions`. Keep manual `effects` in
a separate policy using earlier guards. For named scenarios the tool reports
`transition_mode: source_actions` and the per-visit `action_kind`. Check the
step and the full walk separately, for instance after binding article 4:

```sh
for end in B C; do
  echo '{"approved":true,"verified":true}' | sr-adapt knowledge ontology guarded-route \
    --database actions.sqlite --policy-id "$POLICY" --source-id A --target-id "$end" --facts -
done
```

The step to B succeeds and clears approval. Issuance is then blocked at C.
The longer diagnostic trace shows that change as hypothetical. A failed
guard never writes, and an unknown guard alone grants no passage.

#### Replaying an approval history

Use the [five-arrow diagram](../examples/approval-history.md) with a
selectable-text PDF containing these synthetic provisions. Import the
diagram and PDF as above, keeping proposal version 15.

```text
第１条 本人確認済みの場合に限り、申請を承認する。
第２条 本人確認済みの場合に限り、申請を承認したものとみなす。
第３条 取消指示済みの場合に限り、申請の承認を取り消す。
第４条 承認済みの場合に限り、通常発行を許可する。
第５条 明示承認済みの場合に限り、重要契約を許可する。
第６条 承認の効力は承認時点から30日後に失効する。
```

Inspect the proposed claims before binding. For each arrow, map the
local fact ID of the indicated article to the name in the last column.

| Arrow | Article | Mapped name |
|---|---|---|
| A → B | 1, execution | `verified` |
| D → B | 2, deemed | `verified` |
| R → B | 3, revocation | `cancel_requested` |
| B → C | 4, ordinary issuance | `approved` |
| B → K | 5, important contract | `explicit` |

On **all three** incoming action bindings, add the same fields below.
Use the full pinned claim reference for article 6. Leave both outgoing
bindings as permission guards.

```json
{
  "action_fact": "approved",
  "explicit_fact": "explicit",
  "validity_rule": {"collection": "default", "name": "validity.pdf",
                    "snapshot_id": "<snapshot>", "kind": "claim", "id": "<article 6>"}
}
```

This selects `ontology_route_policy/4` for **one** approval. The host
chooses the applicable articles. The adapter checks the distinct guard
phrases `承認済み` and `明示承認済み`, then derives the duration from a
standalone numbered provision of the form shown above (1–3650 days,
ASCII or fullwidth digits). The target must cover `失効する`.
Inspect `validity.source_span` for the whole article and
`rules[validity.rule_index]` for its reference. Drafts, quoted examples,
nested exceptions and business-day calculations are outside this format.
The check is local to the saved source record. It cannot decide which
provision governs across documents.

After `bind-graph`, use the returned policy ID and the diagram's actual
arrow IDs. For example, save these simulated events as `events.json`.

```json
[
  {"at":"2026-01-01T00:00:00Z", "edge_id":"<D to B>", "facts":{"verified":true}},
  {"at":"2026-01-11T00:00:00Z", "edge_id":"<R to B>", "facts":{"cancel_requested":true}},
  {"at":"2026-01-21T00:00:00Z", "edge_id":"<A to B>", "facts":{"verified":true}}
]
```

```sh
sr-adapt knowledge ontology record-history --database actions.sqlite \
  --policy-id "$POLICY" --events events.json
# Set HISTORY to the returned history_id.
for end in C K; do
  echo '{}' | sr-adapt knowledge ontology guarded-route --database actions.sqlite \
    --policy-id "$POLICY" --history-id "$HISTORY" --as-of 2026-01-01T00:00:00Z \
    --source-id B --target-id "$end" --facts -
done
```

| UTC query time | Ordinary issuance | Important contract | Explanation |
|---|---|---|---|
| Jan 1, 00:00 | Open | Blocked | Deemed approval only |
| Jan 11, 00:00 | Blocked | Blocked | Revocation takes effect |
| Jan 31, 00:00 | Open | Open | The new explicit approval has its own term |
| Feb 20, 00:00 | Blocked | Blocked | Exactly 30 days since reapproval |

`record_ontology_history` saves a complete host simulation of up to
256 events (1 MiB). An explicitly empty list means no approval. Each event
must pass its own guard. Its external facts apply to that event alone.
Use strictly increasing timestamps with seconds, up to six fractional
digits, and a known offset. Equivalent UTC instants produce the same
history ID. A changed history gets another ID. A hash identifies the
declaration and cannot prove that an event occurred.

`evaluate_ontology_route` requires both `history_id` and `as_of` for this
profile. Never supply either derived flag as an input, even as null. The
whole declaration is revalidated on read. Only events at or before the
query time appear in `approval_history.events`, each with its source
`rule_index` and before/after values. The latest execution or deeming
replaces any earlier grant. It lasts until revocation or the first
instant at grant time plus N × 24 hours. Permission cannot extend it.
Any additional simulated steps in the route occur at the query time
and leave the stored history unchanged.

Named scenarios accept the same two fields together. Only the host
selects the time and the history. In `transition_mode: approval_history`,
follow `validity.rule_inspect_index` and each event's `rule_inspect_index`
into `inspect[]` to check the articles. Use `edge_index` to locate the
corresponding arrow.

#### Scoped approvals and delegation

A recorded approval can belong to A, be signed by C through B, and cover
only application X for a loan. A contract may also depend on different
approvals of X. Reproduce ten cases from a checkout with the
`ontology` and `evaluation` extras installed.

```sh
python scripts/demo_approval_authority.py --out scoped
```

This creates synthetic PDFs, a SQLite database, binding files, histories
and named scenarios in a **new** directory. The script supplies v15
candidates locally. It makes no model calls. It compares a
[workflow](../examples/approval-dependencies.md), a
[delegation ledger](../examples/approval-authority.md) and a second
[ledger with a shared signer](../examples/approval-independence.md).

| Case | Why it changes the outcome |
|---|---|
| `other_object` / `either` | On Jan 4, risk approved Y only. Legal approved X. Requiring both for X blocks K. Either suffices for Q. |
| `all` | On Jan 5, risk also approves X and K opens. |
| `continuous` / `at_event` | On Jan 15, A withdraws B's delegation. C's existing approval lapses under continuous checks and survives under event-time checks. |
| `new_grant` | A later grant to B has a different ID. It cannot restore the old chain. |
| `same_actor` / `separate_actors` | C acted for both A and R. A new decision by A satisfies a separate-signer provision without changing either approval flag. |
| `named_proxy` / `wrong_signer` | Article 8 names C as acting for A. Substituting A with valid authority fails the wording of this specific action. |

**Pin the authority source.** Add `authority=` to `bind_ontology_graph`
or pass `--authority scoped/continuous.json` to `bind-graph`. The JSON
names the ledger's exact `graph` reference (collection, name, snapshot_id
and graph_id), the host-selected `issuer_id` and `dependency` of
`continuous` or `at_event`. This opts a timed policy into
`ontology_route_policy/5`. Earlier policies keep their original meaning.

Use one directed Mermaid arrow per line. Endpoints are literal IDs.
In the ledger below, `ax` is A's authority, `bx` delegates part of it
to B, and `cx` binds C to that exact parent.

```text
Board -->|付与 ax X loan 承認,みなし,取消,委任 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| A
A -->|委任 bx ax X loan 承認,委任 2026-01-02T00:00:00Z 2026-02-01T00:00:00Z| B
B -->|委任 cx bx X loan 承認 2026-01-03T00:00:00Z 2026-01-25T00:00:00Z| C
A -->|撤回 bx 2026-01-15T00:00:00Z| B
```

A grant covers exactly one object and operation. Start is inclusive,
end exclusive. Children require delegation rights and must stay within
every parent's rights, scope and dates. Only the original grantor can
withdraw the indicated grant from its recipient. A withdrawal takes
effect at its timestamp. A chain can have up to eight grants including
the root, with no repeated actors. A ledger supports up to 128 grants
and one withdrawal per grant. The host chooses which snapshot to trust.

**Bind the consumers.** Each downstream rule using either approval flag
needs one scope. For example, the following `authorization` on B → K
requires A's loan decision plus both listed approvals of the same object.
The PDF guard on the arrow specifies the primary level.

```json
{
  "authorization": {
    "principal_id": "A", "operation_id": "loan",
    "requires": {"all": [
      {"principal_id": "R", "operation_id": "risk", "level": "explicit"},
      {"principal_id": "L", "operation_id": "legal", "level": "effective"}
    ]}
  }
}
```

Omit `requires` for a single decision. Otherwise supply one `all` or
`any` list of 1–8 different additional scopes. `effective` accepts either
execution or deeming. `explicit` requires execution. With
`distinct_actors: true`, `all` checks every participating signer including
the primary signer. Under `any`, one qualifying signer different from
the primary suffices. The check uses actual actor IDs even if a proxy
represents more than one principal.

**Derive a requirement from text.** Instead of supplying `authorization`,
a consumer may supply a pinned v15 claim reference in `requirement_rule`.
For the shared signer cases the host binds article 7 of `joint.pdf` to the
permission in article 5 of `validity.pdf`. These use literal Japanese
operation IDs in the second ledger.

```text
第5条 明示承認済みの場合に限り、重要契約を許可する。
第7条 重要契約には、同一申請について、Aの明示承認（融資）に加え、Rの明示承認（リスク審査）とLの承認（法務審査）の両方を要する。実行者は全員異なるものとする。
```

This bounded form requires two co-approvals, `両方` or `いずれか`,
and optionally the exact final sentence shown. `承認` means effective
and `明示承認` means explicit. The full numbered article must match
even if the candidate selected only `要する`. The permission must name
the same action and primary level. Other wording, repeated scopes,
exceptions and manual overrides are rejected. Inspect
`source_requirements[edge_id].source_span` for the whole provision.
The host remains responsible for selecting the applicable rules.

**Record and replay.** Each `ontology_approval_history/2` event adds
`scope` and `signer` to the timed event. For example, C signs for A
through grant `cx`.

```json
{
  "at": "2026-01-03T00:00:00Z", "edge_id": "<E to B>", "facts": {"verified": true},
  "scope": {"principal_id": "A", "object_id": "X", "operation_id": "loan"},
  "signer": {"actor_id": "C", "grant_id": "cx"}
}
```

Records are strictly ordered within each scope. Independent scopes may
share a timestamp. Approval or permission needs `承認`, deeming needs
`みなし`, and cancelling needs `取消`. The whole chain must hold when
acting. A continuous dependency rechecks it at use time. Losing authority
cannot undo a cancellation. The latest decision replaces the previous
one within its scope. The query retains the decision, its term, and
both event-time and query-time checks. Each decision's `guard_at_event`
shows only the inputs to its own rule at that time. Names in `derived`
come from prior state. The remaining values are host-supplied assumptions,
even when the rule itself is quoted from a PDF.
If a verified action reads `Cは申請Xを承認する`, even a candidate quoting
only the verb must match C and X. The actor and application form supports
short alphanumeric IDs. A title such as `担当部長` is unresolved and
cannot be bound in this mode.

The separate `delegated.pdf` example selects only the verb in this provision.

```text
第8条 本人確認済みの場合に限り、担当者CはAに代わり、申請Xの融資を承認する。
```

This literal form pins all four IDs. The adapter reopens the full clause,
keeps the original offsets in `source_constraints`, checks the actor C,
the principal A, application X, operation 融資, and then the named path.
The same provision cannot act as an ordinary guard or be used by an
earlier policy profile. A rejection concerns this particular action.
It says nothing about other routes available to A.

```sh
# From the demo's continuous scenario, select the exact policy and history.
POLICY=$(python -c 'import json; print(json.load(open("scoped/scenarios.json"))["continuous"]["policy_id"])')
HISTORY=$(python -c 'import json; print(json.load(open("scoped/scenarios.json"))["continuous"]["history_id"])')
echo '{}' | sr-adapt knowledge ontology guarded-route --database scoped/routes.sqlite \
  --policy-id "$POLICY" --history-id "$HISTORY" --as-of 2026-01-15T00:00:00Z \
  --principal-id A --object-id X --operation-id loan --source-id B --target-id K --facts -
sr-adapt knowledge ontology inspect-history --database scoped/routes.sqlite \
  --policy-id "$POLICY" --history-id "$HISTORY" --as-of 2026-01-15T00:00:00Z --grant-id bx
```

The Python route API takes `approval_scope` and an optional `signer`
for hypothetical new actions at the query time. Omit the signer to
use only earlier decisions. The CLI takes `--actor-id` and `--grant-id`
together for such actions. Inspect `trace[].authority_check`,
`approval_history`, `related_approvals` and `authority_graph.grants`.
Each check contributes to the final `route_state`. A grant may be
locally active while the chain fails at an ancestor.

The host-only `inspect_ontology_history` API behind `inspect-history`
filters by principal, object, operation, actor and any grant on the
original path. It separates active decisions from superseded, revoked,
expired or lapsed ones and permission-only steps. It exposes only the
prefix through `as_of` after revalidating the whole declaration. These
are simulations. No ID authenticates a person or proves a real approval.

#### Approvals for grants

An approval may authorize the **act of granting authority**. This
[synthetic ledger](../examples/approval-grant-chain.md) has three such
levels. H approves giving G authority. G approves R's delegation to D.
D acts for R to approve A's delegation to B. B delegates to C and E.
Finally C signs A's loan decision on X. A separate grant from A to U
and the loan on Y provide controls.

Run the example with the same extras as the scoped demo. The new
directory includes the source documents, a portable SQLite file, twelve
named scenarios, and before, cancellation and reapproval inspections.
It reuses the synthetic v15 candidates and does not call a model.

```sh
python scripts/demo_grant_approvals.py --out grants
POLICY=$(python -c 'import json; print(json.load(open("grants/scenarios.json"))["cancel"]["policy_id"])')
HISTORY=$(python -c 'import json; print(json.load(open("grants/scenarios.json"))["cancel"]["history_id"])')
sr-adapt knowledge ontology inspect-history --database grants/routes.sqlite \
  --policy-id "$POLICY" --history-id "$HISTORY" --as-of 2026-01-10T00:00:00Z \
  --depends-on-grant-id rd --compare-revocation
```

**Pin the conditions.** Add `"grant_approvals": true` to the authority
configuration to select `ontology_route_policy/6`. A conditional grant or
delegation appends a requirement to the same source line. Earlier
policies reject these labels. Event shapes stay at
`ontology_approval_history/2`, bound to the exact policy ID.

```text
Board -->|付与 go grant-rd review 承認,みなし,取消 2026-01-03T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て H:review:明示| G
R -->|委任 rd rr grant-bx review 承認 2026-01-05T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て G:review:明示| D
A -->|委任 bx ax X loan 承認,委任 2026-01-07T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て R:review:明示| B
```

These excerpts need the remaining grants in the linked ledger. In this
profile the object prefix `grant-` is reserved. Each term identifies one
principal and operation on that exact grant. For example, the decision
about `rd` on Jan 4 uses the following event. The PDF supplies the
action, guard and term. The diagram supplies the grant requirement.
The host supplies the signer, time and external facts.

```json
{
  "at": "2026-01-04T00:00:00Z", "edge_id": "<E to B>", "facts": {"verified": true},
  "scope": {"principal_id": "G", "object_id": "grant-rd", "operation_id": "review"},
  "signer": {"actor_id": "G", "grant_id": "go"}
}
```

| Label field | Interpretation |
|---|---|
| `要承認` | Require the latest decision for each listed scope to qualify strictly before the grant starts. A cancellation at that instant already applies. A simultaneous approval is too late. |
| `成立時` / `継続` | Check the condition at issuance only, or also require continued support from the original qualifying decisions. |
| `全て` / `いずれか` | Require all listed terms, or accept any surviving term that already qualified at issuance. |
| `R:review:明示,J:review:有効` | Up to eight distinct principal and operation pairs. Explicit requires execution. Effective also accepts deemed approval. |

The grant requirement and the host's `authority.dependency` control
different links. The latter determines whether a signed decision needs
the signer's chain to remain usable after signing. For example,
`at_event` preserves D's earlier decision after D loses authority, while
D cannot issue a new decision through that grant. Grant dates, parent
withdrawals and each approval's own expiry still apply. A valid
cancellation stands even if its signer subsequently loses authority.

The adapter validates all possible approval dependencies in a directed
acyclic graph before replay, including unused alternatives and conditions
on subdelegations. Each reserved scope must match a listed term and vice
versa. Approval dependencies have a limit of eight levels in addition to
the existing limit of eight grants per delegation chain. IDs including
`grant-` must fit 64 characters. A missing or late decision leaves the
grant unusable. A recorded action that attempts to use it rejects the
entire history. Replaying a query checks the full history but shows only
the prefix through the requested time. Later approvals and replacement
grants cannot repair an old chain. In `reissued` a new chain becomes
usable on Jan 17, and C signs again on Jan 18.

**Follow the proof.** In `authority_graph.grants`, follow
`approval_check.terms[].decision.authority_at_event.chain` to the
approver's own grants. Each term records the status at issuance, current
status of that original decision and whether it still satisfies the
chosen mode. `changed_by` identifies its first cancellation or replacement,
including when a decision failed the original qualification. Its current
status can be active while `satisfied_at_issue` and `satisfied` stay false.
The check on one grant can pass while `chain_status` fails at a parent.
The local check is neither a route verdict nor evidence of a real event.

**Measure impact.** The host-only `inspect_ontology_history` accepts
`depends_on_grant_id` to follow delegation and qualifying approval links.
`dependency_paths` gives one shortest path per dependent grant. These
paths include surviving alternatives and delegates who never acted.
Use `grant_id` for the original signer-chain filter. When other filters
are supplied, results are restricted to matching event chains.

For a single approval cancellation affecting that grant at the exact
`as_of` instant, set `compare_revocation=True` with no other filters.
The adapter replays the verified prefix once more after omitting only
that event in memory. All other events and timestamps are unchanged.
Multiple matching cancellations, no matching cancellation or a now
invalid prefix prevent comparison. `revocation_impact.grants` shows
the actual and alternative chain statuses, including grants that would
have first become available at that instant. Each entry in
`revocation_impact.decisions` points to `hits[hit_index]`. A loss counts
only if the grant or decision would otherwise have been active. Comparisons
select decisions from the union of both sets of dependent grants. This
retains decisions that another signer kept active at the cancellation time.
The top-level `dependency_paths` still describes the observed view. A
simultaneous independent expiry therefore contributes zero. The counts
exclude the cancelled approval itself. They concern downstream grants
and signed decisions. Evaluate the specific business route separately.

| Jan 10 cancellation of G's approval for rd | Grants lost | Downstream decisions lost | X issuance |
|---|---:|---:|---|
| `cancel` under continuous checks | 4 | 2 | Blocked |
| `lock-bx` checks B's prerequisite only at issuance | 1 | 1 | Open |
| `event_only` checks each signer only when acting | 1 | 0 | Open |
| `either` has an alternative that qualified in time | 1 | 1 | Open |
| `late` has an alternative that arrived after issuance | 4 | 2 | Blocked |

Named scenarios return `transition_mode: grant_approvals` with inspection
actions for the recursive proof. The complete cancellation example needs
14 distinct claims. For `ontology ask`, the host can pass
`--max-inspections 14` (Python `max_inspections=14`). The default is 12.
The ceiling remains 24 total tool calls including discovery, and at most
12 target documents. The model can only select a named scenario. It
cannot supply a new grant, change the budget or run the impact query.

#### SQLite route proofs

`proof` is opt-in for scoped policies (v5 and v6). Omit it to keep the
original route result. A proof describes decisions in a host simulation.
A signed historical event, an effective approval now and permission for a
new act are separate questions. The proof is a reproducible derivation
from the pinned inputs. It does not authenticate those inputs.

**Run the eight-level example offline** with the `ontology` and `evaluation`
extras. The script generates a synthetic PDF, three grant diagrams, a workflow,
four simulated histories and a database. It uses fixed rule candidates and
a scripted question callback. No provider or external document is required.

```sh
python scripts/demo_route_proofs.py --out proof-demo
sr-adapt knowledge ontology show-answer proof-demo/offline --citation 1
sr-adapt knowledge ontology ask --database proof-demo/routes.sqlite \
  --graphs --scenarios proof-demo/eight.json --max-inspections 23 \
  --target 0-chain.md --target approval-dependencies.md --target validity.pdf \
  'In eight, whose approval was cancelled, for what? Trace all eight conditions and compare issuance without this cancellation.'
```

The last command previews the targets. Add `--execute` only to send a question
and retrieved evidence to the provider. The budget covers **24 tool calls**
per answer, including discovery, repeated opens and errors. At most eight
actions fit a turn. The scripted example needs one evaluation and 17 reads.
It opens all eight conditional clauses, two signer endpoints, three workflow
arrows and four articles. The other 62 references remain uninspected.
A model may choose differently.

```python
from pathlib import Path
import json
from sr_adapter.ontology_routes import evaluate_ontology_route

root = Path("proof-demo")
scenarios = json.loads((root / "scenarios.json").read_bytes())
case = scenarios["eight"]
proof = evaluate_ontology_route(root / "routes.sqlite", **case)
print(proof["impact"]["cancellation"])
print(proof["route_state"], proof["impact"]["without_revocation"]["route_state"])
print(proof["gates"]["g7r0"], proof["sources"]["grant:g7r0"])
```

Set `"proof": {}` in a named scenario or use `guarded-route --proof`
for the selected decision, route and relevant prerequisites. In v6 only,
`"proof": {"compare_revocation_of": "g7r0"}` or
`--compare-revocation-of g7r0` additionally authorizes disclosure of the
specified grant's downstream dependencies, including unused grants and
decisions outside the selected application. The model cannot introduce
a new grant ID or change the time. The host must choose an exact instant
with a unique, matching approval cancellation.

The reader verifies the policy, source snapshots and full history. It
evaluates the visible prefix and, for a comparison, independently replays
the same prefix with just that cancellation removed. Both walks use the
same external facts, scope, signer and hop bound. Each derives its own
approval facts, checks and trace. A recursive SQLite query follows parent
grants and signers of prerequisite decisions and changes. It deduplicates
shared dependencies on the same read transaction, without a schema change
or a stored alternative history.

| Scenario | Dependent grants | Newly lost grants | Newly lost decisions | Without cancellation | Observed |
|---|---:|---:|---:|---|---|
| `eight` | 64 | 64 | 8 | Reachable | Blocked |
| `alpha` | 32 | 32 | 4 | Reachable | Blocked |
| `beta` | 64 | 32 | 4 | Reachable | Reachable |
| `gamma` | 64 | 32 | 4 | Blocked | Blocked |

In `eight` the actor P8D7 acts for P8 to cancel the approval concerning
`grant-g7r0`. The grant `g7r0` authorizes P7 to review a *different*
object, `grant-g6r0`. The ledger has no direct withdrawal of `g7r0`.
In `beta` one condition is checked only at issuance. In `gamma` J's
earlier cancellation already blocked the lower half. The comparison
keeps that earlier cancellation. Both outcomes illustrate why counts
alone cannot determine the business result.

**Follow the proof.** In `ontology_route_proof/1`, `approval` identifies
the last decision for the selected scope. `trace` describes each visit.
Only `traversable` indicates a confirmed walk. Keep `review_required`,
`historical` and any consistency limits visible. Each grant has a parent
link and each condition in `gates` points to scoped `events`. `impact`
groups same-instant statuses and records one structural predecessor per
dependent. Both walks contribute the grants needed to verify their signers.
If a guard read a prior decision, follow `guard_decision` in the same scope.
A permission alone never replaces a state change. For a compound rule, the
arrow's `fact_aliases` maps each condition or exception ID to its input name.
A link may survive a cancellation. A decision may also remain
effective when a new act would fail. The model receives a compact version
with grant rows keyed by ID and a shared details table. `approval_links`
supplements ordinary parent links. The full, hashed proof remains in
`route-proofs.json` beside the answer.

**Open the original selectively.** The question loop offers
`inspect_route_evidence` only for proof-enabled scenarios. For example,
after evaluating `eight`, send the following action.

```json
{"name":"inspect_route_evidence","arguments":{"scenario":"eight","source":"grant:g7r0"}}
```

An address must have been returned in an earlier turn of the same session.
Grant and withdrawal codes identify separate ledger lines. Arrow and rule
codes identify the workflow and grounded articles. `next_inspections`
suggests unopened sources, sharing an exact reference across scenarios and
keeping different snapshots separate. Outside a question loop, call
`inspect_ontology` with the full `sources[code]` reference. Every selected
claim still passes ordinary source verification. A focused read returns the
bound line or the rule's text blocks including its conditions and exceptions.
It does not open the surrounding document. Use ordinary discovery and
inspection to investigate additional context or counterevidence.

Proof IDs and addresses confer no citation rights. Only inspected evidence
enters the citation catalog. In provider requests short labels are assigned
in first-open order and translated back to full references. Inline labels
must match a complete bracketed token such as `[cite_001]` and appear in
the citation list. Grant IDs like `grant:cite_001` remain unchanged. Unknown
labels remain unresolved. If a final response puts only its citation arrays
one level too high, the provider adapter records that normalization. It
rejects conflicting copies. Wire files preserve the original response.
`show-answer` verifies saved proof identities and the hash of the original
inspections (including the selected line or article) for both provider and
offline answers. It displays the cited passages offline. A linked citation still requires human review for semantic support.

#### Minimum changes to an approval route

Use a scoped, dated scenario with `proof={"restoration": {}}` to ask what
would have to change for the pinned source to reach the pinned target.
The host chooses the two endpoints, facts, scope, policy, history, time,
optional signer and hop bound. There is no need to name a suspect grant.
The caller receives the observed proof and a separate
`ontology_route_restoration/1` result, all covered by the same proof ID.
These are read-only simulations. They confer no authority.

Run the four synthetic cases with the `ontology` and `evaluation` extras.
The optional second ledger declares **additional** grants before the
search. It lives in a separate database.

```sh
python scripts/demo_route_restoration.py --out restoration-demo --with-reissue
```

```python
import json
from pathlib import Path
from sr_adapter.ontology_routes import evaluate_ontology_route

root = Path("restoration-demo")
case = json.loads((root / "restoration/scenarios.json").read_bytes())["gamma"]
proof = evaluate_ontology_route(root / "routes.sqlite", **case)
search = proof["restoration"]
past = search["historical"]
print(past["status"], past["minimum_changes"], past["plans"])
for candidate in past["plans"][0]:
    row = past["candidates"][candidate]
    print(proof["events"][candidate]["at"], row["cancellation"])
    print([step["conditional_grant"] for step in row["via"]])
print(search["forward"]["status"])
```

The CLI equivalent is `guarded-route --restoration` or
`guarded-route --restoration options.json`. The optional file contains
the inner options object, for example `{"max_checks": 32}`. Omit
`--compare-revocation-of` when searching. Named question scenarios use
the same `proof` field as Python. A model can only select a configured
name and collection. It cannot introduce a signer, proposal or cutoff.

**Historical search.** Each change omits one exact simulated approval
revocation from the visible prefix at the original cutoff. The search
starts with the selected scope and eligible coapproval scopes on possible
routes within the hop bound, including parallel consumers. It walks back
through signing grants, delegated parents and their conditional approvals.
All alternatives of an `any` gate are eligible. Each candidate provides one
structural path in `via` from the goal to the prerequisite. A path only
explains discovery. The search tests the effect on the entire route.
The SQLite proof retains the original events, parent chains, gates and
source addresses. Literal ledger withdrawals, expired terms, unselected
objects and missing facts are outside the edit set.

**Forward search.** Add `forward` to the options to test a second question.
Supply `as_of` for a later evaluation time and `events` with 1–32 complete
proposed execution or deeming events in the same format as a scoped
history. Each needs an exact scope, actor and grant, a bound action arrow
and external guard facts. A proposal must fall strictly after the observed
cutoff and at or before the new cutoff. The original declaration must end
by the observed cutoff. A proposal can use an independent signer or a new
instrument already declared in the pinned ledger. Approving a new
instrument must precede its start. A late intermediate proposal still
belongs to the dependency graph. Replay rejects combinations that rely on
it while continuing to check other signers. Later reapproval cannot revive
the original cancelled prerequisite. A withdrawal between the two cutoffs
is reported separately in `forward.withdrawals`. A conditional grant
starting after observation can depend on an earlier approval. For these
new gates, `forward.prefix_gates` shows the baseline at the horizon using
only decisions visible at observation. Proposed changes are evaluated
inside each trial. A route stops at its first arrival at the target.

Every plan keeps all recorded events. Each addition costs one. Proposals
for the same scope at the same instant are mutually exclusive. Independent
scopes can act simultaneously. The empty set is evaluated at the new time
too, so waiting can change the result. No plan can add a grant, assume
unspecified guard facts or change the selected policy. A proposed execution
is a scenario input, never evidence of an actual decision.

**Minimality.** The search tries compatible subsets in increasing event
count. For each trial it replays guards, signatures, prior decisions and
expiry across the whole timeline, then reruns the route with the same
initial facts. A rejected history is distinct from a valid history with
a blocked route. A successful trial links the exact approval decision,
route arrows and a digest of the simulated declaration. The digest can be
checked by recording that declaration in a disposable copy. No alternate
history is saved by the search.

| Status | Interpretation within the selected event set, horizon and hop bound |
|---|---|
| `minimum` | Every cheaper compatible set failed. `plans` contains all ties. `[[]]` means zero changes. |
| `no_solution` | All compatible sets were tested. None opened the route. |
| `limited` | The check budget ended before a cost level could be completed. |
| `undetermined` | A review hold, unknown input or evaluation limit prevents certification. |

Only `minimum` supplies a numeric `minimum_changes`. The default
`max_checks` is 256 per search, including the empty set. Hosts can set
1–1024. The existing 256-event history limit includes other scopes.
Exceeding it marks a trial undetermined and preserves all original events.
A question spends one tool operation per named evaluation. Each
original-source read costs another operation, even on a repeated reference.
The model sees counts and up to 16 trials and 16 tied plans per search.
The full proof preserves every evaluated trial and all certified ties.

| Fixture | Normal issue on Jan 20 | Fewest hypothetical omissions | Jan 21 with the original ledger | Additional approvals on a separate ledger |
|---|---|---|---|---:|
| `eight` | Blocked | 1, cancellation of P8's approval for `grant-g7r0` | None of 18 sets works | 9 |
| `alpha` | Blocked | 1, cancellation of P4's approval for `grant-g3r0` | None of 18 sets works | 9 |
| `beta` | Reachable | 0, issue-time gate | Already reachable | 0 |
| `gamma` | Blocked | 2, J on Jan 19 and P8 on Jan 20 | None of 36 sets works | 10 |

The omission counts refer to **cancellations of those approvals**. The
original-ledger proposals repeat the cancelled approval actions and offer
each of eight X signers at Jan 21 00:00 UTC. The separate ledger assumes
nine fresh grants for the principals, ten in `gamma` including J. Its
signed steps run until 17:00 UTC. The demo checks the selected events in
that second database with a plain route readback. The last column counts
approval events only under those extra assumptions. The original trial
database and its X and Y records stay unchanged.

#### Recovery planning with resource constraints

For an explicit four-objective comparison, add `planning` to `forward`
and include `work` on every proposed event. [Recovery planning](recovery-planning.md)
describes the exact limits and a runnable example. This mode also checks
the route at readiness. It reports the nondominated `frontier` alongside
all minimum-count `plans`. The ordinary count-only search above retains
its single forward cutoff. Both modes keep hypothetical work out of
signed declarations.

#### Asking about named scenarios

```sh
sr-adapt knowledge ontology ask --database routes.sqlite --graphs --scenarios demo/scenarios.json \
  --target guarded-approval.md --target permissions.pdf \
  'approved・unapproved・unknown・exception の経路を比較し、矢印と各条を引用してください。'
```

This previews the question. `--execute` sends the question, requested scenario
data and retrieved evidence to the provider and saves the session locally.
The host supplies 1–12 named scenarios (up to 64 KiB) via `--scenarios` or
`route_scenarios=` with `include_graphs=True` in Python. Each name maps to
`collection`, `policy_id`, `source_id`, `target_id`, `facts` and optional
`max_hops`. Timed profiles add `history_id` and `as_of`. Scoped profiles also
include `approval_scope` and an optional `signer`. The model can select only
a configured name and collection. Add the optional [proof](#sqlite-route-proofs)
field for scoped evidence discovery instead of the full inspection list. In `scoped_approval` mode, follow
`support_inspect_indices` to inspect the relevant decisions, ledger arrows
and rules. `authorization_origin` distinguishes a host declaration from
a source rule with its own `requirement_rule_inspect_index`. Review the
inspection budget when comparing several paths. An event guard that reads
history-derived facts also links the preceding decision in the same scope,
skipping permissions. This includes the prior actor's authority chain when
a different signer cancels the decision.

Preview and execution each verify the configured scenarios against their own
pinned SQLite view. An unknown policy, endpoint or input returns
`scenario_unavailable` before any model call. The host reuses the checked
results within one session. The model still spends one action per requested
scenario, and only requested results enter its context.
The tool returns the pinned `graph` and an edge-local `fact_aliases` mapping.
A historical diagram without arrow claims retains its written topology.
A selected arrow marked `no_citable_claim` requires review.
The tool's zero-based `edge_indices` select entries in `edges`. The
`arrow_inspect_index` and `rule_inspect_index` select actions in `inspect`
even when a local claim ID occurs in multiple documents. `fact_aliases`
connects local fact IDs to host inputs. `consistency.conflict_edge_indices`
and `consistency.rejected_witness_edge_indices` refer to the same ordered
`edges` array as the candidate walk. Only inspecting
a claim makes it available for citation. Review the recorded scenario
calls alongside the answer because citation linking verifies references
and does not grade the explanation.

## Local OCR and mixed PDFs

```bash
pip install 'sr-unstructured-adapter[ontology,ocr]'

# macOS: on-device Vision OCR via Swift command-line tools.
# Preparation performs local OCR and saves its request; no model is called.
sr-adapt knowledge ontology ingest scanned.pdf --database ontology.sqlite \
  --ocr auto --ocr-engine vision --pages 1 2

# Execute with Luna; text and selected page images are sent together.
sr-adapt knowledge ontology ingest scanned.pdf --database ontology.sqlite \
  --ocr auto --ocr-engine vision --pages 1 2 --execute

# Other platforms: install Tesseract and the required language data first.
sr-adapt knowledge ontology ingest scan.png --database ontology.sqlite \
  --ocr auto --ocr-engine tesseract --ocr-languages jpn eng --execute
```

`auto` uses embedded PDF text only when it has at least 16 non-whitespace-trimmed
characters, no replacement/NUL characters and no raster images (including Form
and inline images). Other selected pages go through OCR. This is a routing
heuristic, not a text-accuracy check. Use `always` for a suspect embedded text layer.
Both routes retain page images so the model can inspect layout and conditions.
Text in vector diagrams may still need visual interpretation. OCR word order is
not a table reconstruction; no rows, columns or cell relationships are invented
by the local reader.

Engine `auto` selects Apple Vision on macOS with Swift installed, otherwise the
[Tesseract CLI](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html).
Missing engines/languages fail explicitly, without falling back to a cloud call.
Vision defaults to `ja-JP en-US`, revision 3, accurate recognition and language
correction disabled. Tesseract uses installed `jpn`/`eng` languages by default,
page segmentation mode 3 and TSV word receipts. Selected language data hashes
also participate in reuse identity. It joins words within a line
with spaces; it does not normalize Japanese spelling or repair OCR errors.
Low confidence readings are retained; these scores are not calibrated probabilities.

PDF views use [PDFium](https://pypdfium2.readthedocs.io/en/stable/python_api.html)
at `--ocr-dpi 144` (72–300), capped to a 2,500-pixel longest edge. PDFium calls in
this module are serialized. Images are EXIF-transposed and scaled to that edge.
Line boxes use top-left **rendered pixel** coordinates; they are not PDF points
or exact boxes around selected role phrases. Each frame records dimensions/hash.
The original source, plan, rendered PNGs, per-page OCR text/word receipts and
engine/renderer versions are archived in SQLite. Replay verifies the saved
readings, hashes and source projection; it does not rerun OCR or independently
re-render the PDF to certify pixel equivalence.

Select up to 12 physical pages, in increasing 1-based order; omitting `--pages`
selects all pages only if they fit this bound. Unselected pages are explicitly
listed as outside coverage. Limits include 16 million pixels per input image,
8 MiB per rendered frame, 20 MiB across frames, 4 MiB per reading and 28 MiB per
source package, plus the existing context/archive bounds. Exceeding any bound
fails explicitly instead of truncating a successful result.

Raw ingestion defaults to source-agnostic semantic proposal protocol **v5**.
It constrains vocabulary/list sizes, distinguishes meanings with separate IRIs,
retains source-local draft/conflict scope and restricts non-null validity fields
to timezone-bearing timestamps. Native and OCR sources use medium reasoning.
`--proposal-version 3` or `4` selects an earlier generation contract; OCR requires
version 4 or later. Reuse an older active entry with its original protocol, or supply
`--expected-snapshot` when changing its generation profile.

Protocols **v4/v5** send each narrative source unit
once with its layout attached, avoiding repeated source IDs and location rows.
Full scalar rows remain unchanged in the database and binding receipts. Page
pixels stay in the request. V4 preserves bounded list sizes in the generation
schema and uses medium reasoning effort; older v1/v2/v3 request contracts remain
unchanged. All resulting semantics still use `relation_semantics/2`.

Reuse identity includes the source hash, page selection, DPI, engine signature,
renderer versions, model and proposal protocol. An unchanged active entry
returns `already_active` **before rendering, OCR or model calls**; this call's
counts are `ocr_pages_this_call: 0`, `rendered_pages_this_call: 0` and
`submitted_requests_this_call: 0`. Historical counts remain in the original
receipt. A changed identity requires the current `--expected-snapshot` before
reading pages. Hosts can supply `ocr_reader`, a callable taking PNG bytes with
a stable JSON `signature` containing `engine` and `version`; change that signature
when recognition behavior changes. See `ocr_readers.py` for the line contract.

Images use a new inventory-only visual source contract (v3). It records visible
items, annotations and regions, then passes those readings and the original pixels
directly to semantic proposal. There is no intermediate binary relation extractor
that would force a condition or an unknown operator into a two-endpoint edge.
Existing v1/v2 visual bundles and request contracts remain unchanged.

Raw ingestion retains semantic proposal protocol v3, which constrains each logical
operator separately (`implies`: exactly two ordered operands, `not`: one, `and/or`:
two or more). It uses the supported `anyOf` and array-bound subset of
[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).
This addresses malformed logical shapes at generation time; it does not establish
semantic correctness. Stored ontologies remain `relation_semantics/2`; existing
proposal v1/v2 schemas and requests retain their exact replay behavior.

In v5, a syntactically valid selector that cannot resolve within its known source
unit becomes an explicit `unknown` role value. The original selector and source
reference remain in `review.json.anchor_findings`, with review-required flags.
Claim evidence remains available. Unknown aliases, wrong source-table selectors,
malformed selectors and role constraints that exclude unknown still reject the
proposal. Earlier protocols retain their strict selector validation.

### Inspect an evidence path

Use proposal v7 to extract ordered paths from source material. A dry run
prepares the request locally. Add `--execute` to submit the document to the
configured model. The example below shows ingestion followed by read-only
inspection of the resulting snapshot.

```sh
sr-adapt knowledge ontology ingest operations.md --database ontology.sqlite --proposal-version 7 --execute
sr-adapt knowledge ontology list --database ontology.sqlite
sr-adapt knowledge ontology search --database ontology.sqlite --name operations.md --kind claim 'Queue'
sr-adapt knowledge ontology inspect --database ontology.sqlite --name operations.md --snapshot-id "$SNAPSHOT" --kind claim --id "$CLAIM_ID"
sr-adapt knowledge ontology inspect-path --database ontology.sqlite --name operations.md --snapshot-id "$SNAPSHOT" --path-id "$PATH_ID"
```

Use a snapshot and claim ID returned by search, then a path ID from the claim's
`value.paths`. Searching a path ID or description also finds its participating
claims. An endpoint term inspection lists paths that traverse that term.
`inspect-path` returns the steps in order with their argument roles, individual
IRIs, enclosing expressions and evidence. For a compound claim, inspect
`evidence_scope` and `evidence_node_ids` on each step to see which original
units apply there. The whole claim and its citations remain available. `value.source_representations` maps
recognized source records to their table or diagram structure. Additional
header, separator and node-label records live in `representation_source_records`
when they are outside the cited evidence. A question agent
can follow the same `inspect_ontology_path` tool and inspect each returned claim
reference to obtain its citation handle. All reads work from the SQLite file alone.

Use `--proposal-version 8` to attach quoted conditions, exceptions or draft
status to specific steps. On the same `inspect-path` command, read
`value.steps[i].qualifiers` for the exact wording, original node ID and offsets.
The search index includes the qualifier's kind and exact words on the claim
that owns the step. Open the path to confirm which step carries the qualifier.
The model's path navigation tool returns pointers; inspecting that claim makes
the quoted text available under `value.paths[].qualified_steps`.
[Qualified step example](relation-semantics.md#conditions-exceptions-and-status-on-a-path-step-version-5)

### Find the exception attached to a provision or table row

Use proposal v9 when the unit of interest is a single provision or a record in a table.
The model selects the target, participants, details and individual qualifications as quotations.
The adapter assigns the vocabulary and resolves each quotation in the named block or cell.

```sh
sr-adapt knowledge ontology ingest policy.pdf --database rules.sqlite --proposal-version 9 --execute
sr-adapt knowledge ontology search "権利処理済" --database rules.sqlite --kind claim
```

Pass a search hit's `reference` to `inspect_ontology`. The same calls work on a machine
that has only the SQLite database.

```python
from sr_adapter.local_ontology import inspect_ontology, search_ontology

for hit in search_ontology("rules.sqlite", kind="claim", query="権利処理済")["hits"]:
    rule = inspect_ontology("rules.sqlite", **hit["reference"])["value"]["grounded_rule"]
    print(rule["target"]["exact"])
    for q in rule["qualifiers"]:
        print(q["kind"], q.get("markers", q.get("cell")), q["exact"])
```

A PDF quotation includes the physical input page and any recognized written section/item markers.
An XLSX quotation includes the worksheet, physical row and A1 cell. `start` and `end` select the
phrase in the passage text (in a spreadsheet, the decoded cell reading). `source_span` selects the
same evidence in the original saved record. Both use half-open Unicode code-point intervals. A
condition and a holiday exception in the same cell can have separate spans and the same rule target.
The original document bytes remain exportable. See the [public document comparison](validation/public-grounded-rules-2026-12-04.md).

For an explicit list in a numbered Japanese PDF provision, use `--proposal-version 10`.
Inspect each matching claim for `grounded_rule.enumeration.parent_passage` and `item_passage`.
The target's `source_span` points into the introducing statement, and the item's
subject and conditions have their own `source_span` values in that same record.
[PDF list evaluation](validation/public-pdf-enumerations-2026-12-04.md)

For nested Japanese PDF lists, select `--proposal-version 11`. The claim's
`grounded_rule.enumeration.path` lists the original blocks from the root to
one terminal item. `grounded_rule.scope` contains the exact introducing
statements at each level. Search can find the claim by its inherited limit
or its leaf-specific exception. [Nested-list comparison](validation/nested-pdf-lists-2026-12-04.md)

With `--proposal-version 12`, numbered PDF claims can carry an evaluable
formula under `grounded_rule.condition_logic`. Opt in to `--proposal-version 13`
for source-verified parentheses and negation. A condition with ambiguous scope
returns `unavailable`. Inspect the claim for each fact's ID, label and original
quote. Submit a JSON object from those IDs to `true`,
`false` or `null`. An omitted ID is unknown. Use the same pinned claim and
snapshot that supplied the IDs.

```sh
sr-adapt knowledge ontology evaluate --database rules.sqlite --name synthetic.pdf \
  --snapshot-id '<snapshot from inspect>' --id '<claim from inspect>' --facts facts.json
```

`condition_result` gives the three-valued result of the requirements and
exclusions. `applicability` carries the assessment of this source claim and
preserves its standing. For example, a draft can have `condition_result: true`
and `applicability: hypothetical`. An exclusion makes this rule inapplicable.
The caller supplies the facts and interprets the assessment with the source.
[Same-PDF truth-table evaluation](validation/pdf-boolean-conditions-2026-12-04.md)

Select `--proposal-version 14` to evaluate a source-stated binary exclusive
choice. Either operand being unknown makes the XOR result unknown. If a
v14 guard is withheld, or if the model supplied no formula for the claim,
`grounded_rule.condition_review` provides `status`, `code`, `reason`, and
`evidence` with original `source_span` values. Evaluation returns the same
review alongside `unavailable` when the claim has no evaluable formula.

### Read several search hits together

When a search finds a policy and an exception in another document, copy the
`reference` from each hit. Pass those references in the order you want to cite
them. The batch reads all requested versions in one SQLite transaction. Each
inspection includes its own document name, snapshot ID and original evidence.
A missing reference fails the whole batch.

```python
import json
from pathlib import Path

from sr_adapter.local_ontology import inspect_ontology_batch, search_ontology

hits = search_ontology("ontology.sqlite", collection="default",
                       query="approval", kind="claim", limit=4)["hits"]
references = [hit["reference"] for hit in hits]
if references:
    inspections = inspect_ontology_batch("ontology.sqlite", references=references)
    Path("refs.json").write_text(json.dumps(references), encoding="utf-8")
```

The saved references can also supply evidence to a model.

```bash
sr-adapt knowledge ontology inspect-batch --database ontology.sqlite --references refs.json --packed
```

The CLI accepts a JSON array of 1–12 exact references. Use `--references -` to
read that array from standard input. Omit `--packed` to return the individual
receipts under `inspections`. With `--packed`, pass the `context` field to
`unpack_ontology_context` to restore the same ordered list. The reference input
limit is 128 KiB. The expanded batch limit is 32 MiB and the packed limit is 8 MiB.

For supplying several inspected claims to a model, `pack_ontology_context` and
`unpack_ontology_context` share identical fields only within the same collection,
document and snapshot. Source tables use named columns, constant fields and row
arrays. Roundtrip verification restores every input JSON value, including numeric
types and original source strings. The host supplies verified inspection results.
Bounds are 100 inspections, 32 MiB expanded and 8 MiB packed; excess data fails
explicitly. See the [cross-format observation](cross-format-ontology-2026-11-03.md).

Input is limited to 16 MiB, PDF to 100 pages, and source units to existing parser
bounds (500 units and 64 KiB of extracted UTF-8 text in total). Semantic context/request/response/archive
bounds remain those of [semantic proposals](semantic-proposals.md). Large files
fail explicitly; they are not silently split, summarized or truncated.

Ingestion temporarily uses the existing verified Parquet bundle protocol and
therefore requires the `ontology` extra (PyArrow). The temporary directory is
removed after completion or failure. **Retrieval needs neither PyArrow nor those
directories**: it reads and verifies the scalar SQL tables. The durable database
also archives portable bundle bytes for provenance, but retrieval does not open
their Parquet files. Database backups should use SQLite's normal backup facility
when writers are active; copy the closed file for offline transfer.

## Let a model reuse the DB

```python
from pathlib import Path
from sr_adapter.ontology_tools import OntologyTools

tools = OntologyTools(Path("ontology.sqlite"), collections=("project-a",))
definitions = tools.definitions()  # name, description, provider-neutral input_schema

# Pass definitions to your model's tool API, adapting only the outer envelope.
# Dispatch the selected tool with its JSON arguments:
result = tools.call("search_ontology", {
    "collection": "project-a", "query": "approval", "kind": "claim",
})
for hit in result.get("hits", []):
    action = hit["inspect"]
    evidence = tools.call(action["name"], action["arguments"])
    # Supply evidence to the model for a source-backed answer.
```

The tools include `list_ontologies`, `search_ontology`, `inspect_ontology`,
`inspect_ontology_path` and `compare_ontology_claims`. Trusted
host code chooses the database and collection allowlist. The model cannot submit
SQL, select paths, ingest content, change active versions or call a provider.
Search uses a literal, case-insensitive Unicode substring: it discovers vocabulary
and claims, with filters for claim status/modality, stable paging and pinned
references. With no `name` it checks the whole allowed collection and returns
an exact hit count with one page of matching records. Supply `name` to restrict
work to a known document.

New imports store a compact search index keyed by the immutable snapshot in the
same SQLite file when it fits the 8 MiB per-snapshot budget. Imports commit
oversized snapshots without indexing them. To populate the index for existing
databases, run this local command. It verifies active and historical snapshots
and indexes those within budget in one transaction. The build reads the stored
table definitions once and checks each dataset against them before indexing it.

```bash
sr-adapt knowledge ontology index --database ontology.sqlite
```

Search checks each available index checksum and looks for the literal query in
the stored bytes before decoding candidate rows. It applies the same Unicode
substring test as unindexed search. For missing, oversized, damaged or
incompatible index entries, search verifies and reads the ontology tables.
When a search uses the index for any document, its receipt reports
`index_checked_documents` and sets `readback_verified` to `false` because
index checksums cover the cached search rows. Inspection verifies the underlying
ontology for the selected reference. The index build receipt reports how many
snapshots were indexed or exceeded the budget. Search is read-only and the index
survives restarts.

For a search that verifies the stored ontology tables for every selected
snapshot, including a search with zero hits, pass `verification="canonical"`
to `search_ontology` in Python or include `"verification": "canonical"` in the
tool arguments. Pagination preserves the verification mode. Canonical search
reads the selected snapshots within one read transaction and checks their
source datasets and semantic projections. A successful receipt sets
`readback_verified` to `true`. The default `auto` uses the available search
index and falls back to the ontology tables for uncovered snapshots.

```bash
sr-adapt knowledge ontology search 'approval' --name policy.docx \
  --verification canonical --database ontology.sqlite
```

`ontology list --limit 25 --offset 50` opens a catalog page without loading the
other documents' ontology details. The CLI and local API default to 50 entries
per page. Model-facing tools advertise smaller pages and provide `next_list`
or `next_search` actions when more rows are available. Within `ontology ask`,
target selection and tool calls share a read-only connection on the question's
private copy of the database. Successive searches can also reuse compact records
for unindexed snapshots in memory. Collection-wide scans retain the
number of documents checked and the precise references of their hits. The
trusted search API continues to report the selected scopes.

Search summaries deliberately do not contain the whole logical scope. Inspect
the returned reference before answering: it returns the complete linked claim
component, including conditions, negation, time, attribution, dissent, original
source context and v2 role anchors. Inspecting a term returns its declaration,
related vocabulary/axioms and references to claims using it. These are declared
interpretations, with `semantic_validation: not_performed`; inferred subclass
closure, equivalence resolution or truth adjudication is not performed.

Inspection also returns `value.vocabulary_review`. Each archive records its
vocabulary policy and response model, then lists relevant terms with their
individual description strings, zero-based declaration positions and JSON
Pointers into the original proposal. `review_required: true` marks parallel
descriptions that need interpretation. Claim inspection includes declarations
used by its reachable expressions; unused vocabulary has its own term reference.
Search summaries set `declarations_included: false` so consumers can request the
full inspection before interpreting a combined description.

Multiple archived responses can produce the same semantic snapshot. Their
declarations remain scoped by `archive_id`. Inspection returns one archive per
page, with `has_more` and a complete `next_inspect` action for the model to call.
The CLI accepts `--vocabulary-offset` from that action. A null aggregate
`review_required` means the complete declaration history has yet to be established,
including explicit overlays that have no archived model declarations. Per-term
flags apply to the displayed archive. Follow all pages when assessing its history.
For v9, `declaration_origin` is `adapter_fixed_rule_vocabulary`. Inspection verifies the
compiled terms against that fixed vocabulary and marks the model declaration list as absent.

Readback verifies archive, manifest, configuration, response and proposal hashes,
re-parses the original model response and compares its compiled vocabulary with
the SQL terms. This uses SQLite and core Python dependencies. Source folders,
Arrow, OCR and PDF rendering are unnecessary for inspection. Reads are bounded
to 32 MiB of archive metadata per page, and the model tool response budget also
applies. Earlier strict proposal archives and explicit semantic overlays retain
their own provenance.

Inspection checks descriptor/schema hashes, source rows and the semantic projection
inside a read-only SQLite transaction. A changed active version cannot silently
redirect a saved reference. Tool responses are capped at 256 KiB by default
(host-configurable from 1 KiB to 1 MiB). An oversized scope returns
`response_too_large`, never a clipped claim. Hosts can use `inspect_ontology`
directly when they deliberately need a larger trace. Document/model text is data,
not agent instructions.

For a trusted local UI, `read_ontology_source(database, collection=..., name=...,
snapshot_id=..., package_id=...)` returns hash-checked original bytes and filename.
The bytes API is intentionally not among the model's tools.
For OCR sources, `read_ontology_frame(database, collection=..., name=...,
snapshot_id=..., package_id=..., page=...)` also recovers a hash-checked page PNG
and its saved reading from SQLite alone, with no OCR engine, PDF renderer or
PyArrow. Use the package ID from an inspected claim and the physical page number
in its source locations. Original files may be removed after successful ingestion.

## Swap the extraction model

```python
from sr_adapter.ontology_ingest import ingest_ontology_source

receipt = ingest_ontology_source(
    "policy.docx", "ontology.sqlite", model="my-local-model",
    complete=my_model_adapter, adapter_id="local-adapter-v1", execute=True,
)
```

The host callable receives the complete Responses-shaped request, including the
source context, JSON schema and image bytes when applicable. It returns a complete
normalized response envelope (`status`, actual `model`, and assistant
`output_text` containing the JSON proposal). The host owns model invocation,
credentials and schema support; this package does not install or start a local
model. Its stable `adapter_id` participates in reuse identity and must change when
adapter behavior changes. This interface has offline callable tests; a particular
local model's extraction quality is not thereby validated.

The default CLI transport is OpenAI Responses. Credentials come only from the
explicit Python `api_key` argument or the host's `OPENAI_API_KEY`; they are not
written to requests or the database. Source parsing itself is local. The archived
narrative source reader uses an explicitly named `local-source-reader` envelope
with zero assertions to reuse the existing source package contract; that is not
an additional model invocation or a preliminary relation extractor.

## Failed, interrupted and abstained runs

```bash
sr-adapt knowledge ontology status <run-id> --database ontology.sqlite
```

The same DB stores the raw source, submitted requests, received responses and
stage receipt. `failed` and `unknown` never activate a partial ontology. A model
abstention is retained as `abstained` with its coverage report; no empty successful
ontology is invented. A transport interruption remains `unknown` because a remote
execution may have occurred. Process termination may leave a `running` stage:
inspect the saved receipt before explicitly starting another run. There is no
automatic model retry or background resume.
Rendered OCR pages and received readings are saved incrementally before semantic
generation. A local OCR failure therefore retains the source, plan and completed
page records without activating a partial ontology or spending a model call.

Each receipt checkpoint commits independently. On POSIX, adjacent local
checkpoints can reuse a connection while the database file identity is unchanged
and SQLite uses the default DELETE journal. Ingestion releases its connection
before model and OCR calls. On Windows and with WAL or other journal modes, it
closes the ledger connection after each checkpoint, including the initial
reservation. If SQLite detects a file move during a rolled-back checkpoint,
ingestion can repeat that local write once.

Source/semantic SQL rows, archive, document activation and successful ingestion
receipt commit together. An entry changed during model execution makes activation
fail; its response remains available for diagnosis. Credentials, provider errors
and document text are not copied into public exception messages.

### Recover a rejected vocabulary

Ingestion compiles model vocabulary declarations locally before registering a
proposal. It groups terms by their exact IRI within that proposal. Repeated
declarations with the same kind and label produce one term. Its description
contains each distinct nonempty note verbatim, in Unicode order, separated by a
blank line. `status` and the proposal review list every original declaration,
including its position and description. Differing descriptions remain available
for review alongside the claims that use the term.

If the same IRI has different kinds or labels, the run returns `vocabulary_conflict`.
`status` shows both declarations and the conflicting fields. The existing entry
remains active. The same checks apply to classes, relations, roles and individuals
across text, image and OCR inputs. Claim IDs, evidence, argument selectors and
role constraints still pass through the semantic validator.

To reprocess an earlier run that received a complete semantic response but failed
validation, use its original run ID. Recovery verifies the archived source,
request and response hashes, rebuilds the **identical** semantic request locally,
and records a separate attempt linked to the original. It uses the `ontology`
extra to rebuild portable source tables. It makes zero model, OCR or rendering
calls. Text sources, saved visual inventories and saved OCR pages are supported.

```bash
sr-adapt knowledge ontology recover <original-run-id> --database ontology.sqlite
sr-adapt knowledge ontology status <recovery-run-id> --database ontology.sqlite
```

Recovery uses the original collection and document name. If a different version
is active, add `--expected-snapshot <current-version>` to replace it. Repeating a
completed recovery for the same active entry returns its existing run ID. The
failed receipt and original response remain available by the original run ID.
Archived source filenames follow the source reader's metadata contract, including
names containing line breaks or tabs when an explicit safe document name was used.

In the synthetic mixed-PDF case, Luna declared `urn:sr:proposed:condition` twice
with the label `条件`, once for a table and once for an exception. Replaying that
response produced 18 terms from 19 declarations. All 7 original claims, 10
expressions and 14 exact text anchors were verified. The two notes are retrievable
from SQLite. One fresh `gpt-6-luna` call with the byte-identical request also
registered 7 candidate claims, this time with 19 distinct terms. These counts
describe the two runs on this fixture.

Existing completed bundles can also be imported without a model call:

```bash
sr-adapt knowledge ontology import <semantic-or-proposal-bundle> --database ontology.sqlite
```

Semantic profiles `relation_semantics/1` through `/5` are supported. Handwritten semantic bundles and completed
model proposals preserve their own provenance. This layer generalizes local
storage and reuse; it does not certify extraction accuracy or collapse a tentative
reading into an operational fact.

## XML sources

```sh
sr-adapt knowledge ontology ingest jobs.xml --database jobs.sqlite --xml-select '/jobs[1]/job[2]'
sr-adapt knowledge ontology ingest act.xml --database law.sqlite --xml-select section-51-1-b
sr-adapt knowledge ontology ingest law.xml --database law.sqlite --xml-select article-102_4-1-7
```

Use a whole small XML document or repeat `--xml-select` up to 128 times.
Generic paths use expanded element names (e.g. `/root[1]/{urn:work}step[2]`)
and one-based same-name sibling indices. These are exact identifiers.
A selected subtree includes attributes and mixed content. Text following
its end tag belongs to the parent. Empty leaves remain locatable. Comments,
processing instructions and markup boundaries inside text are omitted.
The normalized text is XML-decoded, with source bytes retained in SQLite.
For e-Gov v2 and UK legislation use provision IDs, including a parent's lead
when selecting an item. Avoid conclusions about unselected sections.
Reading a subset limits text in the prompt. **The database stores the entire
input file**, even for a single selected field.

The reader rejects DTDs, external entities, malformed XML, missing selectors,
documents over 8 MiB, depth over 128 and more than 100,000 elements.
The extracted field and locator budget is 16 MiB, including every copy
of a repeated provision lead-in. Failed conversions retain only a parser
warning. XML paths and attribute names keep their exact Unicode spelling
even when block text is normalized.
The local ontology reader also caps the selected projection at 500 units
and 64 KiB of UTF-8 text. In Python, pass `xml_selectors=[...]` to
`read_source` or `ingest_ontology_source`. Standard file conversion uses
the same field reader and records each locator in the block attributes.
