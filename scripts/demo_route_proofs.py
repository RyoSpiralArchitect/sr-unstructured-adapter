"""Build an eight-level proof and three matched-loss cases without a provider."""

import argparse
from pathlib import Path

from demo_grant_approvals import LOAN, WORKFLOW, _write, setup

from sr_adapter.ontology_answer import read_ontology_answer
from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_question import answer_ontology_question
from sr_adapter.ontology_routes import bind_ontology_graph, record_ontology_history


def _at(day):
    return f"2026-01-{day:02d}T00:00:00Z"


def _subject(layer):
    if layer == 0:
        return LOAN
    return {"principal_id": f"P{layer}", "object_id": f"grant-g{layer-1}r0", "operation_id": "review"}


def _ledger(variant):
    rows = ["# 合成資料　8段の承認と各段での再委任", "", "gに続く数字が段、rに続く数字が段内の順序です。",
            "", "```mermaid", "flowchart LR"]
    for layer in range(9):
        scope = _subject(layer)
        parent = "Board"
        for i in range(8):
            holder = f"P{layer}D{i}" if i else scope["principal_id"]
            key = f"g{layer}r{i}"
            label = f"委任 {key} g{layer}r{i-1}" if i else f"付与 {key}"
            label += (f' {scope["object_id"]} {scope["operation_id"]} 承認,取消,委任 '
                      f'{_at(17-2*layer)} 2026-04-01T00:00:00Z')
            if i == 0 and layer < 8:
                timing = "成立時" if layer == 3 and variant == "lock" else "継続"
                label += f" 要承認 {timing} 全て P{layer+1}:review:明示"
                if variant == "both" and layer == 3:
                    label += ",J:review:有効"
            rows.append(f"    {parent} -->|{label}| {holder}")
            parent = holder
    if variant == "both":
        rows.append(f"    Board -->|付与 jr grant-g3r0 review みなし,取消 {_at(1)} 2026-04-01T00:00:00Z| J")
    rows.append(f"    Board -->|付与 ay Y loan 承認 {_at(1)} 2026-04-01T00:00:00Z| A")
    return "\n".join([*rows, "```", ""])


def _history(edges, layer, previous_loss):
    def event(i, day, kind="execution", *, second=False):
        scope = _subject(i)
        actor, grant = f"P{i}D7", f"g{i}r7"
        if second:
            scope = {**scope, "principal_id": "J"}
            actor, grant = "J", "jr"
        return dict(at=_at(day), scope=scope, edge_id=edges[kind], signer=dict(actor_id=actor, grant_id=grant),
                    facts={"cancel_requested" if kind == "revocation" else "verified": True})

    events = [event(i, 18-2*i) for i in range(8, -1, -1)]
    events.append({**event(0, 18), "scope": {**LOAN, "object_id": "Y"}, "signer": {"actor_id": "A", "grant_id": "ay"}})
    if previous_loss:
        events += [event(4, 10, "deemed", second=True), event(4, 19, "revocation", second=True)]
    events.append(event(layer, 20, "revocation"))
    return sorted(events, key=lambda e: e["at"])


def _scripted(request):
    """Exercise the real question budget with a fixed selection, without scoring language."""
    if not request["history"]:
        return {"actions": [dict(name="evaluate_ontology_route", arguments=dict(collection="default", scenario="eight"))],
                "answer": None}
    if request["next_inspections"]:
        return {"actions": [dict(name="inspect_route_evidence", arguments=args) for args in request["next_inspections"]],
                "answer": None}
    return {"actions": [], "answer": {"text": "Offline citation readback only.",
                                     "citations": list(request["response_contract"]["citation_catalog"])}}


def run(out):
    db, workflow, edges = setup(out)
    policies = {}
    scenarios = {}
    for name, variant, tier in (("eight", "chain", 8), ("alpha", "chain", 4), ("beta", "lock", 8), ("gamma", "both", 8)):
        if variant not in policies:
            path = out / f"0-{variant}.md"
            path.write_text(_ledger(variant), encoding="utf-8", newline="\n")
            saved = ingest_ontology_graphs(path, db)
            graph, = saved["graphs"]
            ref = inspect_ontology_graph(db, name=path.name, snapshot_id=saved["snapshot_id"],
                                         graph_id=graph["graph_id"])["reference"]
            authority = dict(graph=ref, issuer_id="Board", dependency="continuous", grant_approvals=True)
            policies[variant] = bind_ontology_graph(db, **workflow, authority=authority)["policy_id"]
        key = policies[variant]
        events = _history(edges, tier, variant == "both")
        _write(out / f"{name}-events.json", events)
        history = record_ontology_history(db, policy_id=key, events=events)
        scenarios[name] = dict(collection="default", policy_id=key, history_id=history["history_id"], as_of=_at(20),
                               approval_scope=LOAN, source_id="B", target_id="C", facts={},
                               proof={"compare_revocation_of": f"g{tier-1}r0"})
    _write(out / "scenarios.json", scenarios)
    _write(out / "eight.json", {"eight": scenarios["eight"]})
    receipt = answer_ontology_question(db, collections=("default",), question="Check the selected grant conditions.",
                                        target_names=["0-chain.md", WORKFLOW, "validity.pdf"], destination=out / "offline",
                                        include_graphs=True, route_scenarios={"eight": scenarios["eight"]},
                                        complete=_scripted, max_rounds=6, max_inspections=23, max_tool_calls=24)
    if receipt["status"] != "complete":
        raise ValueError("Offline proof did not finish")
    answer = read_ontology_answer(out / "offline")
    return {"tool_calls": receipt["tool_calls"], "citations": len(answer["citations"]), "provider_calls": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    print(run(parser.parse_args().out))
