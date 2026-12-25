# Search cards, assertion graphs and authored diagrams

共通データ層から、検索用カード、主張と根拠のグラフ、原文の図に書かれたノードと矢印を
生成します。検索結果から同じIDの関係をたどり、元の根拠へ戻れます。文書・画像それぞれの
解釈は共通側に残し、検索サービスやグラフDBへの接続処理は、この表現を受け取って保存します。

## One dataset, three representations

`project_relation_view(dataset, view="search" | "graph" | "diagram")` consumes the immutable
`RelationDataset` introduced in [the portable dataset contract](relation-datasets.md).
It accepts `narrative_relations/1` and `visual_relations/1`, validates their exact
schemas and joins, and returns another typed scalar dataset. It does not parse
original source files, call a model, compute embeddings, choose a search service,
or infer entity identity. Source authenticity/replay is checked by the bundle
loader; validating an in-memory dataset alone does not certify its origin.

| View | Profile | Tables / convenience file |
| --- | --- | --- |
| Search | `relation_search/1` | `cards`; UTF-8 `cards.jsonl` with the same rows |
| Assertion graph | `relation_graph/1` | `nodes`, `edges`, `properties` |
| Authored diagram | `authored_graph/1` | `diagrams`, `diagram_nodes`, `diagram_edges`, `diagram_issues` |

All three preserve `package_id`, `source_snapshot_id`, and `source_profile`. A search
card's `graph_node_id` identifies the corresponding assertion node in the graph
of the **same source snapshot**. Source table keys, not display labels, define
node identity. Equal labels across occurrences, documents, or assertions are
never automatically merged. IDs are deterministic within a snapshot; a changed
source selection or review changes its snapshot and the view IDs.

The [receiver contract](relation-receiver.md) accepts the search and assertion graph views as one
delivery, verifies their common source, and atomically activates a local collection.
Its search/trace APIs return the selected snapshot so evidence survives later updates.

## Search context

There is one card per extracted assertion. Titles retain the narrative status
or visual support/direction, so a negative or uncertain reading is not displayed
as an unqualified fact. Scalar metadata includes the assertion ID, predicate,
labels, source filename/hash, evidence count, literal-label matches, grounding,
review state and semantic-validation state. Profile-inapplicable values are null;
visual `support=uncertain` is not mapped to narrative `assertion_status=unknown`.

The content carries the exact candidate row, endpoint mentions and cited evidence
in source evidence order. Narrative cards include **all extracted source units**,
including uncited conditions, exceptions and scalar locator details. Visual cards
include the full saved model inventory, normalized regions, limitations and review
findings. They identify this as a model reading; image pixels remain in the saved
input bundle. Text inside sources and reviews is data, never instructions or
authority to act.

A package with zero assertions gets one `source_context` card, with no relation
ID or assertion status. This supports source discovery without fabricating an
edge or treating absence as a negative claim. Contexts never include another
package's text. Retrieval quality, ranking and model-answer quality are separate
evaluations, not established by exporting these cards.

## Graph semantics

The graph describes **source assertions**, including asserted, denied, unknown and
ambiguous claims. It never creates a direct business-predicate edge between two
entity mentions, even for a positive candidate. For example:

```mermaid
flowchart LR
    D[Source document] -->|contains| R[Assertion: A ownedBy B / denied]
    R -->|subject| A[Mention A]
    R -->|object| B[Mention B]
    R -->|cites| E[Original evidence text]
```

The arrows `subject` and `object` name assertion roles, not a real-world connection
or data-flow direction. Unknown/ambiguous narrative claims have no object node or
object-role edge. Visual `unspecified` and `bidirectional` directions stay on the
assertion; no reverse or transitive business edges are synthesized.

Every base table row has a node: source records, mentions, assertions, evidence,
evidence links, locator leaves, limitations and optional review findings. Node
properties retain **every original scalar field**. `properties` uses separate
`text_value`, `integer_value` and `boolean_value` columns plus `value_kind`; null,
false, zero and empty string remain distinct. Nodes include their source table and
hashed primary key. This is a lossless relational graph of the saved dataset, not
an ontology reasoner or a certified fact graph.

Edges use only structural roles: `contains`, `subject`, `object`, `cites`,
`assertion`, `evidence`, `observes`, `location`, and `reviews`. Citation edges carry
their order. Visual evidence connects to its original occurrence. Review findings
connect to the exact source, occurrence or assertion they reference; neither
negative findings nor unreviewed readings are discarded. All edges remain within
their source package.

## Authored flowcharts

`diagram` reads the saved evidence lines from Markdown or TXT sources. Each
closed, top-level Mermaid fence starting with `flowchart` or `graph` and a
supported direction (`TD`, `TB`, `BT`, `LR`, `RL`) creates one diagram. A
source with no recognized diagrams, including a visual dataset, yields four
typed empty tables. This view uses no model or renderer.

```mermaid
flowchart LR
  A[申請] --> B[審査]
  B -->|承認| C[許可]
  B -->|差戻し| A
  D[審査]
```

This example retains four nodes and three directed edges. `D` has the same
label as `B` and remains isolated. A walk from `A` to `C` uses two arrows.
No direct `A` to `C` edge is added. An edge label records text on an arrow.
Determining whether a condition holds requires separate evidence.

- `diagrams` identifies each chart by the header's evidence node ID
  (`graph_id`). Its `direction` describes layout. Written arrows determine
  travel direction.
- `diagram_nodes` keys each local `node_id` by package and diagram.
  `label_status` distinguishes `explicit`, `id` and `ambiguous`. The anchor
  identifies the label declaration when unambiguous, otherwise the first mention.
- `diagram_edges` stores one `edge_id` per written arrow, including parallel
  edges and each hop in a chain. Join `source_id` and `target_id` to the nodes
  using the same snapshot, package and diagram.
- `diagram_issues` records unsupported statements and label conflicts.
  An unsafe multiline construct or an expanded diagram exceeding its 1 MiB
  parsing budget leaves a header and an issue with the topology withheld.
  Check issues before interpreting missing nodes or routes.

Order by the zero-based `position` within a package for diagrams or within a
diagram for each other table. Node positions follow first mention. `line` is
the one-based physical line. To read the original text, write the base dataset
and diagram view into the same database, then join on `(package_id, unit_id)`
to the base snapshot's `evidence` table. `anchor_node_id` also points to
that evidence row in the assertion graph. The local ontology commands support
[diagram inspection and traversal](local-ontology.md#authored-diagrams-in-sqlite).

## Export and inspect locally

Start with a verified base dataset from `knowledge dataset`:

```sh
sr-adapt knowledge dataset-view ./dataset --view search --out ./search-view
sr-adapt knowledge dataset-view ./dataset --view graph --out ./graph-view
sr-adapt knowledge dataset-view ./dataset --view diagram --out ./diagram-view
sr-adapt knowledge dataset-sqlite ./dataset --database ./relations.db
sr-adapt knowledge dataset-sqlite ./diagram-view --database ./relations.db
sr-adapt knowledge dataset-sqlite ./search-view --database ./relations.db
sr-adapt knowledge dataset-sqlite ./graph-view --database ./relations.db
```

Each view contains its typed Parquet tables, `dataset.json`, a completion manifest
and the original base dataset under `input/`. Search additionally includes
`cards.jsonl`. `verify_relation_dataset()` regenerates the base dataset from the
enclosed original sources, then regenerates the view from that exact dataset.
Rehashing an edited status, edge, property or card does not bypass replay. An
unknown version or a view built from another view is rejected; derive each view
from the original dataset to retain shared identities.

The source and graph values are ordinary scalar Parquet/SQLite tables. A connector
can map graph nodes/edges/properties to its native representation without reading
DOCX, model response JSON or source-specific relation formats. To query a negative
search result's original evidence in the local database:

```python
import sqlite3
from sr_adapter.relation_dataset_store import write_dataset_sqlite

cards = write_dataset_sqlite("search-view", "relations.db")["tables"]["cards"]["name"]
graph = write_dataset_sqlite("graph-view", "relations.db")["tables"]
with sqlite3.connect("relations.db") as db:
    rows = db.execute(f'''SELECT c.title, p.text_value
        FROM "{cards}" c
        JOIN "{graph['edges']['name']}" e ON c.graph_node_id=e.source_id AND e.role='cites'
        JOIN "{graph['properties']['name']}" p ON e.target_id=p.node_id AND p.property_name='text'
        WHERE c.assertion_status='denied'
        ORDER BY c.card_id, e.position''').fetchall()
```

The table names above come from the sink's receipt, not from source text. SQLite
uses the same atomic commit, repeat-readback and no-overwrite behavior as base
datasets. No database server, credentials, endpoint or network call is required.

## Limits and versioning

Each view has a 64 MiB serialized-row budget; the complete saved bundle also has
the existing 64 MiB file budget. If full contexts exceed a limit, generation fails
before creating the output directory. Evidence is never silently truncated. A
destination with a smaller document/token limit must preflight that limit or use
a separately specified, source-preserving context strategy. Search cards include
full context by design; this version does not introduce chunking or embeddings.

The new projections leave existing source, Fabric, Foundry and base-dataset
formats intact. Foundry search cards continue to use their existing format; live
search services and graph databases are not configured by these commands. A
future projection change must get its own profile version while keeping the v1
renderer for saved view replay. Tests exercise both source profiles, SQL traversal
from search hits to evidence, all four narrative statuses, visual uncertainty and
reviews, scalar reconstruction, source separation and tamper rejection.
