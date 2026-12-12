"""Optional discovery of host-configured policy walks for the question loop."""

from copy import deepcopy

from .local_ontology import _name, _snapshot
from .ontology_routes import evaluate_ontology_route
from .tables import canonical_json

ROUTE_TOOL = "evaluate_ontology_route"
ROUTE_GUIDANCE = (
    " For conditional routes call evaluate_ontology_route for each requested host scenario, batching "
    "independent calls. find_ontology_route is structural only. Report scenario facts as caller inputs. "
    "Only route is traversable, never witness. Inspect distinct arrow and rule claims once and cite both. "
    "One host input retains the same value throughout a walk. A contradictory route has no joint "
    "completion within the bound. A rejected witness can coexist with a different satisfiable witness. "
    "Example completions are hypothetical, never observed facts. A limit or review hold proves no contradiction. "
    "Keep historical versions separate. Never infer actual authorization."
)


def validate_route_scenarios(scenarios, *, collections, include_graphs):
    """Validate once at the host boundary. No model action can supply facts or change endpoints."""
    if scenarios is None:
        return None
    if not include_graphs or type(scenarios) is not dict or not 1 <= len(scenarios) <= 12:
        raise ValueError("Enable graph navigation and supply 1..12 named scenarios")
    required = {"collection", "policy_id", "source_id", "target_id", "facts"}
    for name, spec in scenarios.items():
        _name(name)
        if (type(spec) is not dict or set(spec) not in (required, required | {"max_hops"})
                or spec["collection"] not in collections):
            raise ValueError("Specify a route in an allowed collection")
        _snapshot(spec["policy_id"])
        _name(spec["source_id"])
        _name(spec["target_id"])
        hops = spec.get("max_hops", 8)
        if type(hops) is not int or not 1 <= hops <= 32:
            raise ValueError("Use an integer max_hops in 1..32")
        if type(spec["facts"]) is not dict:
            raise ValueError("Supply a scenario fact mapping")
        for key, value in spec["facts"].items():
            _name(key)
            if type(value) is not bool and value is not None:
                raise ValueError("Use true, false or null for scenario facts")
    if len(canonical_json(scenarios)) > 65536:
        raise ValueError("Scenarios exceed 64 KiB")
    return deepcopy(scenarios)


def route_definition(collection, scenarios):
    return (ROUTE_TOOL, "Check a named host scenario against its pinned diagram and rules. Inspect before citing.",
            {"collection": collection, "scenario": {"type": "string", "enum": sorted(scenarios)}},
            ["collection", "scenario"])


def route_navigation(database, scenario, spec, *, connect):
    """Keep the selected parallel arrows identifiable and leave quotations behind inspection."""
    result = evaluate_ontology_route(database, **spec, _connect=connect)
    scope = {key: result["graph"][key] for key in ("collection", "name", "snapshot_id")}
    # Each index points into inspect[], including for repeated local IDs across rulebooks.
    references = [rule["reference"] for rule in result["rules"]]
    aliases = {b["edge_id"]: b["facts"] for b in result["bindings"] if "facts" in b}
    edges = []
    positions = {}
    for edge in result["edges"]:
        row = {key: edge[key] for key in ("source_id", "target_id", "label", "state", "reason")}
        positions[edge["id"]] = len(edges)
        row["line"] = edge["anchor"]["line"]
        if "claim_id" in edge:
            row["arrow_inspect_index"] = len(references)
            references.append({**scope, "kind": "claim", "id": edge["claim_id"]})
        if "rule_index" in edge:
            row["rule_inspect_index"] = edge["rule_index"]
            row["warnings"] = result["rules"][edge["rule_index"]]["warnings"]
            row["evaluation"] = edge["evaluation"]
            row["fact_aliases"] = aliases[edge["id"]]
        edges.append(row)
    historical = (scope["snapshot_id"] != result["active_snapshot_id"] or any(
        rule["reference"]["snapshot_id"] != rule["active_snapshot_id"] for rule in result["rules"]
    ))
    paths = {}
    for key in ("route", "witness"):
        walk = result[key]
        paths[key] = None if walk is None else {
            "nodes": [node["id"] for node in walk["nodes"]],
            "edge_indices": [positions[edge["id"]] for edge in walk["edges"]],
        }
    if "consistency" in result:
        check = result["consistency"].copy()
        for field in ("conflict", "rejected_witness"):
            key = field + "_edge_ids"
            if key in check:
                check[field + "_edge_indices"] = [positions[identity] for identity in check.pop(key)]
        paths["consistency"] = check
    return {
        **{key: result[key] for key in ("status", "collection", "policy_id", "source_id", "target_id",
                                         "max_hops", "facts", "route_state", "review_required")},
        **paths, "scenario": scenario, "historical": historical, "edges": edges,
        "issue_lines": [issue["anchor"]["line"] for issue in result["issues"]],
        "route_guidance": result["guidance"], "evidence_included": False, "references": references,
        "inspect": [{"name": "inspect_ontology", "arguments": ref} for ref in references],
    }
