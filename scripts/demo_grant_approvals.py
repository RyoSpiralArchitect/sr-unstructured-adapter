"""Create a local SQLite example of approvals for grants and delegates.

The historical events and the v15 candidates are synthetic. Replicate the
workflow and authority diagrams beside the database for source inspection.
"""
import argparse
import json
from pathlib import Path
import shutil

from demo_approval_authority import EXAMPLES, _bindings, _graph, _rules, _write

from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_routes import (
    bind_ontology_graph, evaluate_ontology_route, inspect_ontology_history, record_ontology_history,
)

LEDGER = "approval-grant-chain.md"
WORKFLOW = "approval-dependencies.md"
BEFORE = "2026-01-09T23:59:59.999999Z"
CANCEL = "2026-01-10T00:00:00Z"
AGAIN = "2026-01-11T00:00:00Z"
LOAN = {"principal_id": "A", "object_id": "X", "operation_id": "loan"}

# A second chain has the same people but different instruments and dates.
REISSUE = """    Board -->|付与 seal2 grant-go2 review 承認,取消 2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| H
    Board -->|付与 go2 grant-rd2 review 承認,取消 2026-01-12T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て H:review:明示| G
    Board -->|付与 rr2 grant-bx2 review 承認,取消,委任 2026-01-10T00:00:00Z 2026-04-01T00:00:00Z| R
    R -->|委任 rd2 rr2 grant-bx2 review 承認 2026-01-14T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て G:review:明示| D
    A -->|委任 bx2 ax X loan 承認,委任 2026-01-16T00:00:00Z 2026-04-01T00:00:00Z 要承認 継続 全て R:review:明示| B
    B -->|委任 cx2 bx2 X loan 承認 2026-01-17T00:00:00Z 2026-04-01T00:00:00Z| C
"""


def ledger_text(variant):
    text = (EXAMPLES / LEDGER).read_text(encoding="utf-8")
    if variant == "chain":
        return text
    if variant == "reissued":
        return text.rstrip().removesuffix("```") + REISSUE + "```\n"
    if variant in ("lock-go", "lock-rd", "lock-bx"):
        principal = {"lock-go": "H", "lock-rd": "G", "lock-bx": "R"}[variant]
        return text.replace(f"継続 全て {principal}:", f"成立時 全て {principal}:")
    if variant not in ("both", "either", "late"):
        raise ValueError("Unknown example")
    operator = "全て" if variant == "both" else "いずれか"
    text = text.replace("全て R:review:明示", f"{operator} R:review:明示,J:review:有効")
    return text.rstrip().removesuffix("```") + (
        "    Board -->|付与 jr grant-bx review みなし 2026-01-01T00:00:00Z 2026-04-01T00:00:00Z| J[第二審査者]\n```\n")


def setup(out):
    out.mkdir(parents=True, exist_ok=False)
    db = out / "routes.sqlite"
    rules = _rules(db, out / "validity.pdf")
    shutil.copyfile(EXAMPLES / WORKFLOW, out / WORKFLOW)
    workflow = _graph(db, WORKFLOW)
    bindings = _bindings(workflow, rules)
    edges = {}
    for i, kind in enumerate(("execution", "deemed", "revocation"), 1):
        edges[kind], = [b["edge_id"] for b in bindings if b.get("rule") == rules[i]["rule"]]
    _write(out / "workflow.json", workflow["reference"])
    _write(out / "bindings.json", bindings)
    return db, {**workflow["reference"], "bindings": bindings}, edges


def ledger(db, variant):
    path = db.parent / (LEDGER if variant == "chain" else f"ledger-{variant}.md")
    path.write_text(ledger_text(variant), encoding="utf-8")
    saved = ingest_ontology_graphs(path, db)
    graph, = saved["graphs"]
    return inspect_ontology_graph(db, name=path.name, snapshot_id=saved["snapshot_id"],
                                  graph_id=graph["graph_id"])["reference"]


def history(edges, variant, cancel="rd"):
    def event(day, principal, obj, actor, grant, kind="execution"):
        operation = "review" if obj.startswith("grant-") else "loan"
        return dict(at=f"2026-01-{day:02d}T00:00:00Z", edge_id=edges[kind],
                    facts={"cancel_requested" if kind == "revocation" else "verified": True},
                    scope=dict(principal_id=principal, object_id=obj, operation_id=operation),
                    signer=dict(actor_id=actor, grant_id=grant))

    events = [event(2, "H", "grant-go", "H", "seal"), event(4, "G", "grant-rd", "G", "go"),
              event(6, "R", "grant-bx", "D", "rd")]
    if variant in ("both", "either", "late"):
        events.append(event(8 if variant == "late" else 6, "J", "grant-bx", "J", "jr", "deemed"))
    events.extend([event(9, "A", "X", "C", "cx"), event(9, "A", "Y", "A", "ay")])
    if cancel != "none":
        owner, grant = {"go": ("H", "seal"), "rd": ("G", "go"), "bx": ("R", "rr")}[cancel]
        events.extend([event(10, owner, "grant-" + cancel, owner, grant, "revocation"),
                       event(11, owner, "grant-" + cancel, owner, grant)])
    if variant == "reissued":
        events.extend([event(11, "H", "grant-go2", "H", "seal2"), event(13, "G", "grant-rd2", "G", "go2"),
                       event(15, "R", "grant-bx2", "D", "rd2"), event(18, "A", "X", "C", "cx2")])
    return events


def scenario(ids, at, route="existing_x"):
    spec = dict(collection="default", **ids, as_of=at, approval_scope=LOAN, facts={}, source_id="B", target_id="C")
    if route == "other_y":
        spec["approval_scope"] = dict(LOAN, object_id="Y")
    elif route != "existing_x":
        actor, grant = {"new_c": ("C", "cx"), "parallel_u": ("U", "ux"), "new_d": ("D", "rd")}[route]
        spec.update(source_id="E", facts={"verified": True}, signer=dict(actor_id=actor, grant_id=grant))
        if route == "new_d":
            spec.update(approval_scope=dict(principal_id="R", object_id="grant-bx", operation_id="review"),
                        target_id="B")
    return spec


def run(out):
    out = Path(out)
    db, spec, edges = setup(out)
    scenarios, results = {}, {}
    for variant in ("chain", "lock-bx", "either", "late", "reissued"):
        ref = ledger(db, variant)
        events = history(edges, variant)
        _write(out / f"{variant}-events.json", events)
        for mode in (("continuous", "at_event") if variant == "chain" else ("continuous",)):
            authority = dict(graph=ref, issuer_id="Board", dependency=mode, grant_approvals=True)
            _write(out / f"{variant}-{mode}.json", authority)
            key = bind_ontology_graph(db, **spec, authority=authority)["policy_id"]
            saved = record_ontology_history(db, policy_id=key, events=events)
            ids = {"policy_id": key, "history_id": saved["history_id"]}
            if mode == "at_event":
                scenarios["event_only"] = scenario(ids, CANCEL)
            elif variant == "reissued":
                scenarios[variant] = scenario(ids, "2026-01-18T00:00:00Z")
            elif variant != "chain":
                scenarios[variant] = scenario(ids, CANCEL)
            else:
                for label, at in (("before", BEFORE), ("cancel", CANCEL), ("reapproved", AGAIN)):
                    scenarios[label] = scenario(ids, at)
                    impacts = inspect_ontology_history(db, **ids, as_of=at, depends_on_grant_id="rd",
                                                       compare_revocation=label == "cancel")
                    _write(out / f"{label}-impact.json", impacts)
                for route in ("new_c", "parallel_u", "other_y", "new_d"):
                    scenarios[route] = scenario(ids, CANCEL, route)
    for name, case in scenarios.items():
        state = evaluate_ontology_route(db, **case)["route_state"]
        blocked = name in ("cancel", "reapproved", "new_c", "new_d", "late")
        if state != ("blocked" if blocked else "reachable"):
            raise ValueError(f"Unexpected route for {name}")
        results[name] = state
    _write(out / "scenarios.json", scenarios)
    _write(out / "states.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for the demo")
    print(json.dumps(run(parser.parse_args().out), indent=2))
