"""Bind the two exact example permissions to the example chart in an existing SQLite database."""
import argparse
import json
from pathlib import Path

from sr_adapter.local_ontology import inspect_ontology, read_ontology_source, search_ontology
from sr_adapter.ontology_graphs import inspect_ontology_graph, list_ontology_graphs
from sr_adapter.ontology_routes import bind_ontology_graph, evaluate_ontology_route

CHART = Path(__file__).resolve().parents[1] / "examples" / "guarded-approval.md"
ARROWS = [(5, "A", "B", None), (6, "B", "C", "通常許可"), (7, "B", "D", None), (8, "D", "C", "特例許可")]
ARTICLES = [
    "第１条 承認済みの場合に限り、通常経路で撮影を許可する。ただし凍結中は対象外。",
    "第２条 特別承認済みの場合に限り、特例経路で撮影を許可する。",
]
# Each target is tied to a specific passage and the positive or exclusion guard on it.
RULES = {
    "通常経路で撮影を許可する": ("b1", 6, {"requires": ("承認済み", "approved"), "excludes": ("凍結中", "frozen")}),
    "特例経路で撮影を許可する": ("b2", 8, {"requires": ("特別承認済み", "special")}),
}
CASES = {
    "approved": (True, False, False),
    "unapproved": (False, False, False),
    "unknown": (None, False, False),
    "exception": (True, True, True),
}


def example_rules(database):
    hits = search_ontology(database, name="permissions.pdf", kind="claim", verification="canonical")
    if hits["total"] != 2:
        raise ValueError("Expected exactly two permission claims")
    by_line = {}
    for hit in hits["hits"]:
        ref = hit["reference"]
        value = inspect_ontology(database, **ref)["value"]
        page, = value["source_context"]["evidence"]
        rule = value.get("grounded_rule", {})
        target = rule.get("target", {})
        if (page["source_name"] != "permissions.pdf" or page["source_kind"] != "pdf"
                or page["text"].splitlines() != ARTICLES or rule.get("scope") or rule.get("subjects")
                or hit["status"] != "asserted" or hit["modality"] != "permitted"
                or target.get("exact") not in RULES or "condition_logic" not in rule or "condition_review" in rule):
            raise ValueError("Expected the two exact example articles with evaluable permission guards")
        passage, line, guards = RULES[target["exact"]]
        logic = rule["condition_logic"]
        nodes = {node["id"]: node for node in logic["nodes"]}
        if (line in by_line or target["passage"] != passage or set(logic) != {"nodes", *guards}
                or len(nodes) != 2 * len(guards) or len(rule["qualifiers"]) != len(guards)):
            raise ValueError("Unexpected permission scope")
        facts = {}
        for role, (quote, alias) in guards.items():
            guard = nodes[logic[role]]
            if guard["operator"] != "guard" or len(guard["operands"]) != 1:
                raise ValueError("Expected a single fact per guard")
            fact = nodes[guard["operands"][0]]
            kind = "condition" if role == "requires" else "exception"
            expected = quote + "の場合に限り" if role == "requires" else "ただし凍結中は対象外"
            qualifier, = [q for q in rule["qualifiers"] if q["kind"] == kind and q["passage"] == passage]
            span = qualifier["source_span"]
            if (qualifier["exact"].removesuffix("。") != expected or fact["operator"] != "fact"
                    or fact["quote"]["exact"] != quote or fact["quote"]["node_id"] != span["node_id"]
                    or not span["start"] <= fact["quote"]["start"] < fact["quote"]["end"] <= span["end"]):
                raise ValueError("Unexpected fact or guard polarity")
            facts[fact["id"]] = alias
        by_line[line] = {"rule": ref, "facts": facts}
    return by_line


def run(database, out):
    catalog = list_ontology_graphs(database, name=CHART.name)
    summary, = catalog["graphs"]
    graph = inspect_ontology_graph(database, **catalog["reference"], graph_id=summary["graph_id"])
    original = read_ontology_source(database, **catalog["reference"], package_id=summary["package_id"])
    arrows = [(e["anchor"]["line"], e["source_id"], e["target_id"], e["label"]) for e in graph["edges"]]
    if (graph["issues"] or arrows != ARROWS or original["source_name"] != CHART.name
            or original["data"].decode().splitlines() != CHART.read_text("utf-8").splitlines()):
        raise ValueError("Expected the exact guarded-approval.md example")
    rules = example_rules(database)
    bindings = [{"edge_id": edge["id"], **rules.get(edge["anchor"]["line"], {"unconditional": True})}
                for edge in graph["edges"]]
    out.mkdir(parents=True, exist_ok=False)
    policy = bind_ontology_graph(database, **graph["reference"], bindings=bindings)
    route = {"collection": "default", "policy_id": policy["policy_id"], "source_id": "A", "target_id": "C"}
    scenarios, paths = {}, {}
    for name, values in CASES.items():
        facts = dict(zip(("approved", "frozen", "special"), values, strict=True))
        scenarios[name] = {**route, "facts": facts}
        result = evaluate_ontology_route(database, **scenarios[name])
        nodes = [n["id"] for n in result["route"]["nodes"]] if result["route"] else None
        paths[name] = {"state": result["route_state"], "path": nodes}
    for filename, data in (("bindings.json", bindings), ("scenarios.json", scenarios)):
        (out / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {"policy_id": policy["policy_id"], "paths": paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Already ingested example database")
    parser.add_argument("--out", type=Path, required=True, help="New directory for bindings and scenarios")
    args = parser.parse_args()
    print(json.dumps(run(args.database, args.out), indent=2))
