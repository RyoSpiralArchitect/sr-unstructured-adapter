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
request. Under `trial/live/MODE` each completed request needs a canonical
`TAG.answer.json` and `TAG.receipt.json` with the request, response and usage
metadata checked by `score_requirements.py`.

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
