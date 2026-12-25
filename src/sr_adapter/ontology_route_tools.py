"""Optional discovery of host-configured policy walks for the question loop."""

from copy import deepcopy

from .approval_history import instant
from .local_ontology import _name, _snapshot
from .ontology_routes import evaluate_ontology_route
from .tables import canonical_json

ROUTE_TOOL = "evaluate_ontology_route"
ROUTE_GUIDANCE = (
    " For named route scenarios, start directly with evaluate_ontology_route once per requested scenario "
    "in batches. Each result already contains the pinned graph, rules' references and all inspection actions. "
    "Next batch the distinct relevant result.inspect[] actions across scenarios, including every requested "
    "arrow and rule. Copy them exactly. Do not repeat completed calls. Cite their inspected handles. "
    "Only route is traversable, never witness. Facts are initial host inputs. Read trace in visit order. "
    "Explain transition_mode for each policy: fixed_inputs means NO arrow changes any value, even on "
    "branches outside the witness. Under declared_effects only the listed host effects change values after "
    "a guard passes. Compare policies on the same labels. Explain conflicting requirements using the "
    "specific true/false values in conflict_requirements. A contradictory route has no joint "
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
        if (type(spec) is not dict or set(spec) - {"max_hops"} not in (required, required | {"history_id", "as_of"})
                or spec["collection"] not in collections):
            raise ValueError("Specify a route in an allowed collection")
        _snapshot(spec["policy_id"])
        if "history_id" in spec:
            _snapshot(spec["history_id"])
            instant(spec["as_of"])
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
    effects = {b["edge_id"]: b["effects"] for b in result["bindings"] if "effects" in b}
    edges = []
    positions = {}
    for edge in result["edges"]:
        row = {key: edge[key] for key in ("source_id", "target_id", "label", "state", "reason")}
        positions[edge["id"]] = len(edges)
        row["line"] = edge["anchor"]["line"]
        if "claim_id" in edge:
            row["arrow_inspect_index"] = len(references)
            references.append({**scope, "kind": "claim", "id": edge["claim_id"]})
        else:
            row["arrow_evidence"] = "no_citable_claim"
        if "rule_index" in edge:
            row["rule_inspect_index"] = edge["rule_index"]
            row["warnings"] = result["rules"][edge["rule_index"]]["warnings"]
            row["evaluation"] = edge["evaluation"]
            row["fact_aliases"] = aliases[edge["id"]]
        if edge["id"] in effects:
            row["effects"] = effects[edge["id"]]
        if edge["id"] in result.get("source_actions", {}):
            row.update(result["source_actions"][edge["id"]])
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
    if "trace" in result:
        paths["edge_state_scope"] = result["edge_state_scope"]
        paths["trace"] = [{**{k: v for k, v in step.items() if k != "edge_id"},
                           "edge_index": positions[step["edge_id"]]} for step in result["trace"]]
    if "consistency" in result:
        check = result["consistency"].copy()
        for field in ("conflict", "rejected_witness"):
            key = field + "_edge_ids"
            if key in check:
                check[field + "_edge_indices"] = [positions[identity] for identity in check.pop(key)]
        paths["consistency"] = check
    mode = "declared_effects" if effects else "fixed_inputs"
    if "source_actions" in result:
        mode = "source_actions"
    if "approval_history" in result:
        mode = "approval_history"
        audit = result["approval_history"]
        validity = result["validity"]
        paths["validity"] = {"days": validity["days"], "rule_inspect_index": validity["rule_index"],
                             "action_fact": validity["action_fact"], "explicit_fact": validity["explicit_fact"]}
        paths["approval_history"] = {**audit, "events": [
            {"at": e["at"], "action_kind": e["action_kind"], "expires_at": e["expires_at"],
             "edge_index": positions[e["edge_id"]], "rule_inspect_index": e["rule_index"]}
            for e in audit["events"]
        ]}
    return {
        **{key: result[key] for key in ("status", "collection", "policy_id", "source_id", "target_id",
                                         "max_hops", "facts", "route_state", "review_required")},
        **paths, "scenario": scenario, "historical": historical, "edges": edges,
        "transition_mode": mode,
        "graph": result["graph"],
        "issue_lines": [issue["anchor"]["line"] for issue in result["issues"]],
        "route_guidance": result["guidance"], "evidence_included": False, "references": references,
        "inspect": [{"name": "inspect_ontology", "arguments": ref} for ref in references],
    }
