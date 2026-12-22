"""Create a fresh offline approval demo. The v15 candidates are fixtures, never model output."""
import argparse
import json
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from sr_adapter.local_ontology import inspect_ontology, search_ontology
from sr_adapter.ontology_graphs import ingest_ontology_graphs, inspect_ontology_graph
from sr_adapter.ontology_ingest import ingest_ontology_source
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route, record_ontology_history

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RULES = (
    ("本人確認済み", "申請を承認する", "execution", "required", "verified"),
    ("本人確認済み", "申請を承認したものとみなす", "deemed", "descriptive", "verified"),
    ("取消指示済み", "申請の承認を取り消す", "revocation", "required", "cancel_requested"),
    ("承認済み", "通常発行を許可する", None, "permitted", "approved"),
    ("明示承認済み", "重要契約を許可する", None, "permitted", "explicit"),
    (None, "承認の効力は承認時点から30日後に失効する", None, "descriptive", None),
)
LOAN = {"principal_id": "A", "operation_id": "loan"}
JOINT = ("重要契約には、同一申請について、Aの明示承認（融資）に加え、Rの明示承認（リスク審査）と"
         "Lの承認（法務審査）の両方を要する。実行者は全員異なるものとする。")
DELEGATED = "第8条 本人確認済みの場合に限り、担当者CはAに代わり、申請Xの融資を承認する。"


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _rules(db, path, *, supplement=None):
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3"))
    canvas = Canvas(str(path), invariant=1, pagesize=(842, 800))
    text = canvas.beginText(40, 750)
    text.setFont("HeiseiMin-W3", 9 if supplement else 12, leading=25)
    proposals = []
    articles = [supplement[1]] if supplement else RULES
    for i, (fact, target, kind, modality, _) in enumerate(articles, 1):
        condition = fact + "の場合に限り" if fact else ""
        text.textLine(supplement[0] if supplement else f"第{i}条 " + (condition + "、" if condition else "") + target + "。")
        anchor = {"passage": f"b{i}", "occurrence": 0}
        proposal = dict(summary=target, modality=modality, status="asserted", attributed_to=None, action=kind,
                        target=dict(anchor, exact=target), subjects=[], details=[], qualifiers=[], logic=None)
        if fact:
            proposal["qualifiers"] = [dict(anchor, kind="condition", exact=condition)]
            atom = dict(id="f1", label=fact, exact=fact, occurrence=0)
            proposal["logic"] = [dict(qualifier_index=0, facts=[atom], formulas=[], root="f1")]
        proposals.append(proposal)
    canvas.drawText(text)
    canvas.save()

    def fixture(wire):
        unit, = json.loads(wire["input"][1]["content"][0]["text"])["records"]
        payload = {"units": [dict(source_id=unit["source_id"], rules=proposals, unresolved="")], "notes": []}
        return {"status": "completed", "model": "offline-reference", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps(payload)}]}
        ]}

    receipt = ingest_ontology_source(path, db, proposal_version=15, model="offline-reference", execute=True,
                                     adapter_id="approval-authority-fixture", complete=fixture)
    if receipt["status"] != "complete" or receipt["claim_count"] != len(articles):
        raise ValueError("The local fixture rules did not round-trip")
    entries = {}
    for hit in search_ontology(db, name=path.name, kind="claim")["hits"]:
        ref = hit["reference"]
        rule = inspect_ontology(db, **ref)["value"]["grounded_rule"]
        i = int(rule["target"]["passage"][1:])
        facts = {n["id"]: articles[i-1][-1] for n in rule.get("condition_logic", {}).get("nodes", ())
                 if n["operator"] == "fact"}
        entries[i] = dict(rule=ref, facts=facts)
    return entries


def _graph(db, name):
    saved = ingest_ontology_graphs(EXAMPLES / name, db)
    graph, = saved["graphs"]
    return inspect_ontology_graph(db, collection="default", name=name, snapshot_id=saved["snapshot_id"],
                                  graph_id=graph["graph_id"])


def _bindings(workflow, rules):
    bindings = []
    checks = [dict(principal_id="R", operation_id="risk", level="explicit"),
              dict(principal_id="L", operation_id="legal", level="effective")]
    mapping = {("E", "B"): 1, ("D", "B"): 2, ("W", "B"): 3, ("B", "C"): 4,
               ("B", "K"): 5, ("B", "Q"): 5, ("B", "G"): 4}
    for edge in workflow["edges"]:
        target = edge["target_id"]
        rule = mapping[edge["source_id"], target]
        item = dict(edge_id=edge["id"], **rules[rule])
        if rule <= 3:
            item.update(action_fact="approved", explicit_fact="explicit", validity_rule=rules[6]["rule"])
        else:
            item["authorization"] = {**LOAN, "operation_id": "guarantee" if target == "G" else "loan"}
            if rule == 5:
                item["authorization"].update(requires={"all" if target == "K" else "any": checks})
        bindings.append(item)
    return bindings


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    db = out / "routes.sqlite"
    rules = _rules(db, out / "validity.pdf")
    workflow = _graph(db, "approval-dependencies.md")
    _write(out / "workflow.json", workflow["reference"])
    bindings = _bindings(workflow, rules)
    execution, = [b["edge_id"] for b in bindings if b["rule"] == rules[1]["rule"]]

    def approve(principal, operation, actor, grant, day, obj="X"):
        return dict(at=f"2026-01-{day:02d}T00:00:00Z", edge_id=execution, facts={"verified": True},
                    scope=dict(principal_id=principal, object_id=obj, operation_id=operation),
                    signer=dict(actor_id=actor, grant_id=grant))

    loan = approve("A", "loan", "C", "cx", 3)
    legal = approve("L", "legal", "L", "lx", 4)
    cases = {}
    answers = {}

    def scenario(label, policy, events, day, target, expected, *, signer=None):
        history = record_ontology_history(db, policy_id=policy["policy_id"], events=events)
        scope = events[0]["scope"] if events else dict(principal_id="A", operation_id="融資", object_id="X")
        spec = dict(collection="default", policy_id=policy["policy_id"], history_id=history["history_id"],
                    as_of=f"2026-01-{day:02d}T00:00:00Z", approval_scope=scope, facts={},
                    source_id="B", target_id=target)
        if signer is not None:
            spec.update(signer=signer, source_id="E", facts={"verified": True})
        result = evaluate_ontology_route(db, **spec)
        if result["route_state"] != expected:
            raise ValueError(f"Unexpected route for {label}")
        cases[label] = spec
        answers[label] = result["route_state"]

    authority = _graph(db, "approval-authority.md")
    events = [loan, approve("R", "risk", "R", "ry", 3, "Y"), legal, approve("R", "risk", "R", "rx", 5)]
    _write(out / "events.json", events)
    _write(out / "bindings.json", bindings)
    for mode in ("continuous", "at_event"):
        config = dict(graph=authority["reference"], issuer_id="Board", dependency=mode)
        _write(out / f"{mode}.json", config)
        policy = bind_ontology_graph(db, **workflow["reference"], bindings=bindings, authority=config)
        if mode == "continuous":
            scenario("other_object", policy, events, 4, "K", "blocked")
            scenario("either", policy, events, 4, "Q", "reachable")
            scenario("all", policy, events, 5, "K", "reachable")
            scenario("new_grant", policy, events, 18, "C", "blocked")
        scenario(mode, policy, events, 15, "K", "blocked" if mode == "continuous" else "reachable")

    dual = _graph(db, "approval-independence.md")
    config = dict(graph=dual["reference"], issuer_id="Board", dependency="continuous")
    joint = _rules(db, out / "joint.pdf",
                   supplement=("第7条 " + JOINT, (None, "要する", None, "required", None)))[1]["rule"]
    events = [approve("A", "融資", "C", "cx", 3), approve("L", "法務審査", "L", "lx", 4),
              approve("R", "リスク審査", "C", "cr", 5), approve("A", "融資", "A", "ax", 6)]
    for item in bindings:
        spec = item.get("authorization", {})
        if "requires" in spec:
            del item["authorization"]
            item["requirement_rule"] = joint
        elif spec:
            spec["operation_id"] = "融資" if spec["operation_id"] == "loan" else "保証"
    _write(out / "joint-bindings.json", bindings)
    _write(out / "joint-events.json", events)
    _write(out / "joint-authority.json", config)
    policy = bind_ontology_graph(db, **workflow["reference"], bindings=bindings, authority=config)
    scenario("same_actor", policy, events, 5, "K", "blocked")
    scenario("separate_actors", policy, events, 6, "K", "reachable")
    # Only the verb is proposed. Re-read the original clause to constrain
    # actor, principal, application and operation before simulating a write.
    signature = ("本人確認済み", "承認する", "execution", "required", "verified")
    signed = _rules(db, out / "delegated.pdf", supplement=(DELEGATED, signature))[1]
    next(item for item in bindings if item["edge_id"] == execution).update(signed)
    _write(out / "delegated-bindings.json", bindings)
    policy = bind_ontology_graph(db, **workflow["reference"], bindings=bindings, authority=config)
    scenario("named_proxy", policy, [], 5, "C", "reachable", signer={"actor_id": "C", "grant_id": "cx"})
    scenario("wrong_signer", policy, [], 5, "C", "blocked", signer={"actor_id": "A", "grant_id": "ax"})
    _write(out / "scenarios.json", cases)
    _write(out / "states.json", answers)
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for the demo")
    print(json.dumps(run(parser.parse_args().out), indent=2))
