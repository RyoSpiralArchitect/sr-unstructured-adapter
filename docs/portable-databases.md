# Portable evidence databases

Export a **complete, trusted SR SQLite file** into typed Parquet or Delta
tables. Read those tables directly in SQL, keep a standalone DuckDB copy,
or reopen the existing evidence tools against a verified private SQLite
copy. OneLake and ADLS Gen2 are optional storage destinations. Registration
in Fabric or Databricks is a separate Spark step.

Snapshots can contain original documents, images, selected passages,
prompts, replies, historical versions and local origin metadata.
Keep them in the same access boundary as the originals. A manifest is
an integrity check. Pin its ID separately and accept files only from a
trusted producer. `includes_raw_ledger` flags source-file ledgers, and
even a snapshot with this flag off can contain full text or sensitive data.

## Try locally

Install from this checkout with `pip install '.[delta,duckdb]'`.
Parquet alone needs the `lakehouse` extra. The following commands start
from the [requirements example](recovery-requirements.md). Run the first
shell block and save the sample JSON answer as `candidate.json` in the
same directory. No provider call is required.

```sh
REQUEST_ID=$(python -c 'import json; print(json.load(open("prepared/receipt.json"))["request_id"])')
sr-adapt knowledge ontology requirements spec.json --out result --answer candidate.json --request-id "$REQUEST_ID"
PIN=$(python -c 'import json; print(json.load(open("result/receipt.json"))["archive_id"])')
sr-adapt knowledge database export result/requirements.sqlite --format delta --out delta > transfer.json
ID=$(python -c 'import json; print(json.load(open("transfer.json"))["archive_id"])')
sr-adapt knowledge database verify delta --archive-id "$ID"
sr-adapt knowledge database duckdb delta --archive-id "$ID" --out local.duckdb
sr-adapt knowledge database verify-duckdb local.duckdb --archive-id "$ID"
sr-adapt knowledge ontology inspect-requirements --database local.duckdb --replica-id "$ID" --archive-id "$PIN" --term desk
sr-adapt knowledge database restore delta --archive-id "$ID" --out restored.sqlite
sr-adapt knowledge database restore-duckdb local.duckdb --archive-id "$ID" --out restored-again.sqlite
```

Use a fresh output path for every export or restoration. For Parquet use
`--format parquet`, a new directory and the ID from that export.

| Value | What it pins |
|---|---|
| `PIN` | The schedule, study or requirement archive inside the database |
| `ID` | The exact transfer manifest and its file hashes. DuckDB retains its source ID |
| `database_id` | All typed rows and schemas, independent of storage format and row order |
| Snapshot and document IDs | Original semantic versions, historical references and source bytes |

Use the transfer ID as `--replica-id` on supported readers. `--database` can
point to a local Parquet/Delta directory or DuckDB file. For example, a
replica of an ontology supports `list`, `search`, `inspect`, `evaluate`,
`inspect-path`, `inspect-batch`, `graphs`, route and history reads, `ask`
in copy mode and provider-neutral tool calls. A delivered card and graph
pair supports `knowledge dataset-query` and `knowledge dataset-trace` with
the same flag. For studies use `trace-recovery`, `lookup-role`,
`audit-work` or `review-requirements`.
The source must contain the corresponding table family. Model calls still
require their original explicit execution step.

These commands rebuild a temporary SQLite file and use the same evaluators.
Use `open_replica(path, expected_id=ID)` as a Python context manager to
amortize verification across multiple reads. For mutable workflows, restore
a local working database, update it through the usual APIs, then export a
new version. Remote concurrent ingestion, updates and server-side execution
of the Python graph solver are outside this contract.

## Native SQL

Each SR table has a typed family under `Tables/`. Unbounded per-snapshot
SQL table names become a family such as `srd_diagram_edges` with the extra
`sr_snapshot_id` column. Keep it in joins. Incompatible column shapes
get distinct version suffixes. Text, 64-bit integers, binaries, NULLs,
empty tables and repeated rows retain distinct representations. Text
columns storing canonical JSON remain text. DuckDB materializes the same
families plus `sr_portable_manifest`. The [study queries](../examples/public-recovery/requirements/queries.sql)
work unchanged on SQLite and DuckDB. For Spark, use the prefixed table names
returned by registration.

The `sr_database/1` reader accepts local SR schemas and immutable,
unpartitioned version-zero Delta logs from this exporter. It checks
inventory, typed row digests and the registered schema. Restore builds
DDL from the installed library and verifies the reconstructed database
before publishing a new file. Views, triggers, foreign schemas, general
Delta histories, the API job store and its owner locks are excluded.
The original table knowledge and [Databricks MERGE](table-knowledge-lakehouse.md)
commands remain available for their specific bundle profile.

## Plan a remote copy offline

For a schema-enabled Fabric Lakehouse, save a JSON target like the following
with the actual destination IDs and exact display name.

```json
{"service":"fabric","prefix":"sr-lab","lakehouse":{
  "workspace_id":"11111111-1111-1111-1111-111111111111",
  "lakehouse_id":"22222222-2222-2222-2222-222222222222",
  "lakehouse_name":"example","schema_name":"dbo"}}
```

Fabric stages this example at `Files/sr-adapter/sr-lab/<ID>`. A prefix
starting with the complete path component `sr-adapter` already includes
the staging root. Planning, writing and reading use the same path. An optional
`lakehouse.onelake_endpoint` selects a regional endpoint for storage and
the generated URI. Attach the intended default lakehouse before running
the generated Spark cell. Confirm its schema. The cell creates managed
Delta tables in that default destination.

For ADLS Gen2, use a storage account, filesystem and prefix.

```json
{"service":"adls","account":"example123","filesystem":"data","prefix":"sr-lab"}
```

This target reads back the staged tables without registration. For
Databricks use Delta and an existing catalog, schema, and authorized
external location covering the ADLS prefix.

```json
{"service":"databricks","account":"example123","filesystem":"data",
 "prefix":"sr-lab","namespace":"lab.demos"}
```

```sh
sr-adapt knowledge database plan delta --archive-id "$ID" --target target.json --notebook register.py
```

This offline command checks the snapshot and writes a standalone
Python cell containing the pinned manifest and location. The file has
no credentials or source rows. Executing it accesses remote storage.
Review the destination and permissions before any remote operation.
Use the `azure` extra and the host's Azure credential for remote transport.

```sh
sr-adapt knowledge database stage delta --archive-id "$ID" --target target.json \
  --receipt upload.json --execute
sr-adapt knowledge database fetch --archive-id "$ID" --target target.json \
  --out fetched --execute
```

Staging writes new data files, then Delta logs, then the final manifest.
A repeated path must have identical contents. The receipt distinguishes
completion from interrupted work. A committed file upload leaves
`catalog=not_registered`. Each staged file must fit the 64 MiB read bound.
Run the reviewed Spark code separately with access to the staged version.
The cell verifies each table, then registers under `sr_<first 16 ID characters>_`
when a namespace was supplied. It checks existing contents and never
overwrites a table. Registration is per table and can stop after a partial
set. Protect the staged location from later writers, especially for
external tables. Fetch recovers the original staged files, excluding any
subsequent catalog edits. This bounded profile reads a table at a time
and collects row digests on the driver.

See Microsoft's [OneLake addressing](https://learn.microsoft.com/en-us/fabric/onelake/onelake-access-api),
[Fabric Lakehouse and Delta](https://learn.microsoft.com/en-us/fabric/data-engineering/lakehouse-and-delta-tables)
and [Databricks external tables](https://learn.microsoft.com/en-us/azure/databricks/tables/external).
Check [Delta and Spark compatibility](https://docs.delta.io/releases/) for your runtime.
