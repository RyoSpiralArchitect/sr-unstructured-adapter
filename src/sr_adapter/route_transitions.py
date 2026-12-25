"""Walk the product of an authored diagram and path-local Boolean assignments.

Only explicit writes split states. Unwritten unknowns remain symbolic, sharing
one initial completion across the entire walk via the joint feasibility check.
"""
from collections import defaultdict, deque

from .condition_logic import evaluate_logic
from .diagram_traversal import _nodes, _walk_result, diagram_route, guarded_diagram_route
from .route_consistency import _distances, refine_route

MAX_STATES = 1024
MAX_ARCS = 4096


def edge_state(link, evaluation, action_kind=None):
    rule = link["grounded_rule"]
    applies = evaluation["applicability"]
    if (link.get("warnings") or "condition_review" in rule
            or any(q["kind"] == "status" for q in rule.get("qualifiers", ()))):
        return "unavailable", "review_required"
    if action_kind:
        # This is an explicit simulation of an operative clause. Preserve the
        # original claim modality, including descriptive deemed approvals.
        if not evaluation["evaluation_performed"] and "condition_logic" not in rule:
            return "open", "unqualified_action"
        if applies == "unavailable":
            return "unavailable", "rule_unavailable"
        if evaluation["condition_result"] is True:
            return "open", "permission_applies" if action_kind == "permission" else "action_applies"
        if evaluation["condition_result"] is False:
            return "blocked", "excluded" if evaluation["excludes"] else "requirement_not_met"
        return "undetermined", "missing_facts"
    if evaluation["modality"] == "prohibited" and applies == "applies":
        return "blocked", "prohibition_applies"
    if evaluation["modality"] != "permitted":
        return "unavailable", "no_permission"
    if applies == "applies":
        return "open", "permission_applies"
    if applies == "does_not_apply":
        return "blocked", "excluded" if evaluation["excludes"] else "requirement_not_met"
    if applies == "undetermined":
        return "undetermined", "missing_facts"
    return "unavailable", "rule_unavailable"


def _visit(edge, binding, rules, initial, overrides):
    """Re-evaluate only the condition. Never lift a source or claim review hold."""
    # An approval can have the same value but a different signer after a write.
    # All other scope and authority failures persist throughout the walk.
    check = edge.get("authority_check")
    if "_post_checks" in binding and binding["_approved"] in overrides:
        check = binding["_post_checks"][overrides[binding["_approved"]]]
        edge = {**edge, "authority_check": check}
    prior = edge.get("evaluation", {})
    if not prior.get("evaluation_performed"):
        return edge
    link = rules[edge["rule_index"]]
    values = {k: overrides.get(name, initial.get(name)) for k, name in binding["facts"].items()}
    if values == prior["facts"] and check is None:
        return edge
    evaluation = prior
    if values != prior["facts"]:
        evaluation = {**prior, **evaluate_logic(link["grounded_rule"]["condition_logic"], values)}
        if prior.get("applicability") in (None, "applies", "does_not_apply", "undetermined"):
            evaluation["applicability"] = {True: "applies", False: "does_not_apply",
                                           None: "undetermined"}[evaluation["condition_result"]]
    if check is not None and not check["allowed"]:
        state, reason = "blocked", check["reason"]
    else:
        state, reason = edge_state(link, evaluation, edge.get("action_kind"))
    return {**edge, "evaluation": evaluation, "state": state, "reason": reason}

def _advance(overrides, stopped, state, effects):
    # A failed or opaque guard freezes this diagnostic branch. Even a later
    # unconditional setter cannot make an untraversed prefix effective.
    if stopped or state in ("blocked", "unavailable"):
        return overrides, True
    return overrides | effects, False


def _expand(graph, scope, bindings, rules, initial, *, optimistic, remaining_states, remaining_arcs):
    """Intern equal (vertex, overrides) pairs in BFS order, keeping distinct incoming constraints."""
    outgoing, reverse = defaultdict(list), defaultdict(list)
    for edge in graph["edges"]:
        outgoing[edge["source_id"]].append(edge)
        reverse[edge["target_id"]].append(edge["source_id"])
    target = scope["target_id"]
    remaining = _distances(reverse, target)
    if remaining_states < 1:
        return None
    states = {(scope["source_id"], (), False): "start"}
    queue = deque([(scope["source_id"], {}, False, "start", 0)])
    arcs, originals, pending = [], {}, []
    examined = 0
    while queue:
        node, overrides, stopped, start, depth = queue.popleft()
        for edge in outgoing[node]:
            end = edge["target_id"]
            if depth + 1 + remaining.get(end, scope["max_hops"]) > scope["max_hops"]:
                continue
            # Charge blocked visits too: a large fan-out must not bypass the bound.
            examined += 1
            if examined > remaining_arcs:
                return None
            binding = bindings.get(edge["id"], {})
            visit = _visit(edge, binding, rules, initial, overrides)
            if visit["state"] == "blocked":
                continue
            # The terminal has no outgoing edges, even if target == source.
            dest = "end"
            if end != target:
                # The second pass tests only whether an opaque detour can
                # defeat a contradiction. Its arc stays unavailable, so this
                # hypothetical write can never turn into a confirmed route.
                state = "open" if optimistic and visit["state"] == "unavailable" else visit["state"]
                updated, frozen = _advance(overrides, stopped, state, binding.get("effects", {}))
                key = (end, tuple(sorted(updated.items())), frozen)
                if key not in states:
                    if len(states) >= remaining_states:
                        return None
                    states[key] = str(len(states))
                    queue.append((end, updated, frozen, states[key], depth + 1))
                dest = states[key]
            identity = str(len(arcs))
            arc = {"id": identity, "source_id": start, "target_id": dest, "state": visit["state"]}
            if visit["state"] == "undetermined":
                arc.update(rule_index=edge["rule_index"], overrides=overrides)
                pending.append({"edge_id": identity, "facts": binding["facts"]})
            arcs.append(arc)
            originals[identity] = edge
    nodes = [{"id": i} for i in (*states.values(), "end")]
    return {"nodes": nodes, "edges": arcs}, originals, pending, len(states), examined


def _describe(graph, scope, edges, status, bindings, rules, initial):
    """Replay the selected original arrows. A diagnostic trace never commits an effect."""
    visits, trace, overrides = [], [], {}
    confirmed = status == "reachable"
    stopped = False
    for edge in edges:
        binding = bindings.get(edge["id"], {})
        effects = binding.get("effects", {})
        visit = _visit(edge, binding, rules, initial, overrides)
        before = initial | overrides
        overrides, stopped = _advance(overrides, stopped, visit["state"], effects)
        trace.append({"edge_id": edge["id"], "state": visit["state"], "reason": visit["reason"],
                      "before": before, "after": initial | overrides, "effects": effects,
                      "hypothetical": not confirmed, "applied": confirmed and bool(effects)})
        if "authority_check" in visit:
            trace[-1]["authority_check"] = visit["authority_check"]
        if "action_kind" in visit:
            trace[-1]["action_kind"] = visit["action_kind"]
            trace[-1]["action_fact"] = visit["action_fact"]
            if "explicit_fact" in visit:
                trace[-1]["explicit_fact"] = visit["explicit_fact"]
        visits.append(visit)
    walk = _walk_result(_nodes(graph), visits, **scope)
    return {**scope, "route_state": status, "route": walk if confirmed else None,
            "witness": None if confirmed else walk, "trace": trace}


def transition_route(graph, *, source_id, target_id, max_hops, policy, facts, post_checks=None):
    """Find an open route, or diagnose the best alternative under explicit post-guard writes."""
    scope = {"source_id": source_id, "target_id": target_id, "max_hops": max_hops}
    empty = {**scope, "route": None, "witness": None, "trace": [], "edge_state_scope": "initial"}
    structural = diagram_route(graph, **scope)
    if not structural["edges"]:
        return {**empty, "route_state": "not_found_within_limit"}
    bindings = {b["edge_id"]: b for b in policy["bindings"]}
    for key, action in policy.get("source_actions", {}).items():
        bindings[key] = {**bindings[key], **action}
    initial = {name: facts.get(name) for name in policy["fact_names"]}
    for key, checks in (post_checks or {}).items():
        bindings[key] = {**bindings[key], "_post_checks": checks, "_approved": policy["validity"]["action_fact"]}
    remaining_states, remaining_arcs = MAX_STATES, MAX_ARCS
    for optimistic in (False, True):
        expanded = _expand(graph, scope, bindings, policy["rules"], initial, optimistic=optimistic,
                           remaining_states=remaining_states, remaining_arcs=remaining_arcs)
        if expanded is None:
            return {**empty, "route_state": "undetermined", "consistency": {
                "status": "limit_exceeded", "reason": "state_expansion",
                "max_states": MAX_STATES, "max_arcs": MAX_ARCS}}
        product, originals, pending, states, examined = expanded
        walk = guarded_diagram_route(product, source_id="start", target_id="end", max_hops=max_hops)
        walk = refine_route(product, walk, policy={"bindings": pending, "rules": policy["rules"]}, facts=initial)
        if walk["route_state"] != "contradictory" or not any(e["state"] == "unavailable" for e in product["edges"]):
            break
        remaining_states -= states
        remaining_arcs -= examined
    selected = walk["route"] or walk["witness"]
    if selected is None:
        # The structural walk exists but every candidate hits a known block.
        edges, status = structural["edges"], "blocked"
    else:
        edges = [originals[arc["id"]] for arc in selected["edges"]]
        status = walk["route_state"]
    result = _describe(graph, scope, edges, status, bindings, policy["rules"], initial)
    if "consistency" in walk:
        info = walk["consistency"].copy()
        for field in ("conflict_edge_ids", "rejected_witness_edge_ids"):
            if field in info:
                info[field] = [originals[i]["id"] for i in info[field]]
        result["consistency"] = info
    return {**result, "edge_state_scope": "initial"}
