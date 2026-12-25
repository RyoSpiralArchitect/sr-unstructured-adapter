"""Search minimum changes on the eight-level synthetic fixture, without a provider.

The optional second ledger already declares future conditional grants for
the principals. Count approval events separately from those assumptions.
"""
import argparse
import json
from pathlib import Path
import shutil

from demo_grant_approvals import LOAN, _write
from demo_route_proofs import run as make_fixture

from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_routes import (
    bind_ontology_graph, evaluate_ontology_route, inspect_ontology_policy, record_ontology_history,
)


def _read(path):
    return json.loads(path.read_bytes())


def _at(hour):
    return f"2026-01-21T{hour:02d}:00:00Z"


def proposals(events, policy):
    """One alternative for each X signer, plus repeats of the cancelled approvals."""
    x = next(event for event in events if event["scope"] == LOAN)
    # Keep every declared signing alternative, including those that might
    # fail the authority check. Leave that check to replay.
    choices = [dict(x, at=_at(0), signer={"actor_id": grant["actor_id"], "grant_id": key})
               for key, grant in sorted(policy["authority_graph"]["grants"].items())
               if "approve" in grant["rights"] and all(grant[k] == value for k, value in x["scope"].items())]
    for cancel in events:
        if "cancel_requested" in cancel["facts"]:
            original = next(event for event in events if event["scope"] == cancel["scope"])
            choices.append(dict(original, at=_at(0)))
    return {"restoration": {"forward": {"as_of": _at(0), "events": choices}}}


def _issue(actor, grant, obj, hour, rights, condition=""):
    return (f"    Board -->|付与 {grant} {obj} {rights} {_at(hour)} "
            f"2026-04-01T00:00:00Z{condition}| {actor}")


def _renewal(path, source, policy, name):
    """Add fresh ID-bound instruments. The old review rights never cover a new object."""
    actions = {a["action_kind"]: k for k, a in policy["source_actions"].items()}
    added, proposed = [], []

    def sign(actor, grant, scope, hour, action):
        proposed.append(dict(at=_at(hour), scope=scope, signer=dict(actor_id=actor, grant_id=grant),
                             edge_id=actions[action], facts={"verified": True}))

    for i in range(8, -1, -1):
        hour = 2 * (8 - i)
        grant = f"next{i}"
        actor = f"P{i}" if i else "A"
        scope = dict(principal_id=actor, object_id=f"grant-next{i-1}", operation_id="review") if i else LOAN
        condition = ""
        if i < 8:
            timing = "成立時" if i == 3 and name == "beta" else "継続"
            condition = f" 要承認 {timing} 全て P{i+1}:review:明示"
            if i == 3 and name == "gamma":
                condition += ",J:review:有効"
                added.append(_issue("J", "nextJ", "grant-next3 review", 0, "みなし"))
                sign("J", "nextJ", dict(principal_id="J", object_id="grant-next3", operation_id="review"), 9, "deemed")
        target = f'{scope["object_id"]} {scope["operation_id"]}'
        added.append(_issue(actor, grant, target, hour, "承認", condition))
        sign(actor, grant, scope, hour + 1, "execution")
    text = source.read_text(encoding="utf-8").rstrip().removesuffix("```")
    path.write_text(text + "\n".join(added) + "\n```\n", encoding="utf-8", newline="\n")
    return len(added), sorted(proposed, key=lambda p: p["at"])


def _reissued(db, case, events, name, directory):
    policy = inspect_ontology_policy(db, policy_id=case["policy_id"])
    source = directory.parent / policy["authority"]["graph"]["name"]
    path = directory / f"new-{name}.md"
    count, proposals = _renewal(path, source, policy, name)
    saved = ingest_ontology_graphs(path, db)
    graph, = saved["graphs"]
    ref = inspect_ontology_graph(db, name=path.name, snapshot_id=saved["snapshot_id"],
                                 graph_id=graph["graph_id"])["reference"]
    authority = dict(policy["authority"], graph=ref)
    fresh = bind_ontology_graph(db, **policy["graph"], bindings=policy["bindings"], authority=authority)
    key = fresh["policy_id"]
    history = record_ontology_history(db, policy_id=key, events=events)
    spec = {"max_checks": 1024, "forward": {"as_of": _at(17), "events": proposals}}
    trial = dict(case, history_id=history["history_id"], policy_id=key, proof={"restoration": spec})
    result = evaluate_ontology_route(db, **trial)
    forward = result["restoration"]["forward"]
    if forward["status"] != "minimum" or forward["minimum_changes"] != (0 if name == "beta" else len(proposals)):
        raise ValueError(f"Unexpected reissued outcome for {name}")
    # Independent confirmation using a normal stored history in the second
    # database. The search itself only reads, including on this new ledger.
    chosen, = forward["plans"]
    # Each proposal in this fixture has its own grant. Do not rely on
    # proposal order for simultaneous, independent signers.
    by_grant = {p["signer"]["grant_id"]: p for p in proposals}
    selected = [by_grant[forward["candidates"][i]["signer"]["grant_id"]] for i in chosen]
    confirmed = record_ontology_history(db, policy_id=key, events=events + selected)
    winning, = [row for row in forward["trials"] if row["changes"] == chosen]
    check = evaluate_ontology_route(db, **dict(trial, proof=None, history_id=confirmed["history_id"], as_of=_at(17)))
    if confirmed["history_id"] != winning["declaration_sha256"] or check["route_state"] != "reachable":
        raise ValueError("Stored control and simulated plan differ")
    _write(directory / f"{name}-scenario.json", trial)
    _write(directory / f"{name}-proof.json", result)
    _write(directory / f"{name}-selected.json", selected)
    return {"assumed_new_grants": count, "minimum_approvals": len(selected), "trials": len(forward["trials"]),
            "observed": result["route_state"], "confirmed": check["route_state"], "history_id": confirmed["history_id"]}


def evaluate_cases(out, with_reissue=False):
    db = out / "routes.sqlite"
    base = _read(out / "scenarios.json")
    directory = out / "restoration"
    directory.mkdir()
    reissued = out / "reissued"
    if with_reissue:
        reissued.mkdir()
        shutil.copyfile(db, reissued / "routes.sqlite")
    scenarios, summary = {}, {}
    for name, row in base.items():
        events = _read(out / f"{name}-events.json")
        policy = inspect_ontology_policy(db, policy_id=row["policy_id"])
        case = dict(row, proof=proposals(events, policy))
        scenarios[name] = case
        proof = evaluate_ontology_route(db, **case)
        _write(directory / f"{name}-proof.json", proof)
        history, forward = (proof["restoration"][k] for k in ("historical", "forward"))
        observed = {"observed": proof["route_state"], "minimum_omissions": history["minimum_changes"],
                    "forward": forward["status"], "minimum_approvals": forward["minimum_changes"],
                    "history_checks": len(history["trials"]), "forward_checks": len(forward["trials"])}
        if with_reissue:
            observed["separate_ledger"] = _reissued(reissued / "routes.sqlite", case, events, name, reissued)
        summary[name] = observed
    _write(directory / "scenarios.json", scenarios)
    _write(directory / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for synthetic data and proofs")
    parser.add_argument("--with-reissue", action="store_true", help="Test a second ledger with new conditional grants")
    args = parser.parse_args()
    make_fixture(args.out)
    print(json.dumps(evaluate_cases(args.out, args.with_reissue), indent=2))
