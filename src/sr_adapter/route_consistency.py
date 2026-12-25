"""Exact, bounded joint feasibility of pending routes over shared v14 inputs.

One bit represents one completion of the host's unknowns. Intersect bits
along a walk and union them across alternatives, preserving correlations at
merges without enumerating paths. No hypothesis can turn a pending edge open.
"""
from collections import defaultdict, deque
from functools import reduce
from operator import and_, or_

from .diagram_traversal import _nodes, _walk_result

# At most 65,536 completions (8 KiB of bits per mask), independent of path count.
MAX_UNKNOWNS = 16


def _distances(adjacent, start):
    result = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for other in adjacent[node]:
            if other not in result:
                result[other] = result[node] + 1
                queue.append(other)
    return result


def _candidates(graph, source_id, target_id, max_hops):
    # Disconnected branches and detours beyond the bound should cost no variables.
    forward, reverse = defaultdict(list), defaultdict(list)
    # A walk stops on its first arrival. When source == target, its first
    # departure is still necessary to find a nonempty cycle.
    edges = [e for e in graph["edges"] if e["state"] != "blocked"
             and (source_id == target_id or e["source_id"] != target_id)]
    for edge in edges:
        a, b = edge["source_id"], edge["target_id"]
        forward[a].append(b)
        reverse[b].append(a)
    left, right = _distances(forward, source_id), _distances(reverse, target_id)
    return [e for e in edges
            if left.get(e["source_id"], max_hops) + 1 + right.get(e["target_id"], max_hops) <= max_hops]


def _column(index, count):
    """In column i, runs of 2**i zeroes alternate with equally many ones."""
    width = 1 << index
    mask = ((1 << width) - 1) << width
    period = 2 * width
    while period < count:
        mask |= mask << period
        period *= 2
    return mask


def _condition_mask(logic, values, universe):
    """Two-valued counterpart of evaluate_logic over complete assignments."""
    nodes = {node["id"]: node for node in logic["nodes"]}

    def truth(key):
        node = nodes[key]
        op = node["operator"]
        if op == "fact":
            return values[key]
        args = [truth(child) for child in node["operands"]]
        if op == "guard":
            return args[0]
        if op == "not":
            return universe ^ args[0]
        if op == "xor":
            return args[0] ^ args[1]
        if op in ("and", "or"):
            return reduce(and_ if op == "and" else or_, args)
        raise ValueError("Unsupported v14 guard operator")

    required = truth(logic["requires"]) if "requires" in logic else universe
    excluded = truth(logic["excludes"]) if "excludes" in logic else 0
    return required & ~excluded


def _witness(graph, edges, masks, scope, layers, possible):
    # Choose the earliest viable prefix before choosing a completion. Picking
    # the lowest bit first could silently reorder otherwise equal-length walks.
    node = scope["source_id"]
    path = []
    for suffix in reversed(layers):
        for edge in edges:
            if edge["source_id"] != node:
                continue
            common = possible & masks[edge["id"]] & suffix.get(edge["target_id"], 0)
            if common:
                path.append(edge)
                node, possible = edge["target_id"], common
                break
        else:
            raise ValueError("Joint route reconstruction has no matching prefix")
    return _walk_result(_nodes(graph), path, **scope)


def _search(graph, edges, masks, universe, scope):
    """Union the feasible assignments at each positive depth within the bound."""
    prior = {scope["target_id"]: universe}
    layers = []
    feasible = 0
    selected = None
    for _ in range(scope["max_hops"]):
        # prior[node] covers the assignments that reach the target in
        # exactly the previous number of steps, including a zero-hop suffix.
        current = {}
        for edge in edges:
            bits = masks[edge["id"]] & prior.get(edge["target_id"], 0)
            if bits:
                node = edge["source_id"]
                current[node] = current.get(node, 0) | bits
        if not current:
            break
        feasible |= current.get(scope["source_id"], 0)
        if selected is None:
            layers.append(prior)
            if feasible:
                selected = _witness(graph, edges, masks, scope, layers, feasible)
                layers.clear()
        if feasible == universe:
            break
        # For source == target, a suffix beginning at the target already
        # returned once. Do not extend that cycle past its first arrival.
        current.pop(scope["target_id"], None)
        prior = current
    return feasible, selected


def _conflict(path, masks, columns, universe):
    """Deletion-minimal conflicting arrows on this walk, not a global minimum cut."""
    core = [e["id"] for e in path["edges"] if e["state"] == "undetermined"]
    for key in core.copy():
        if not reduce(and_, (masks[k] for k in core if k != key), universe):
            core.remove(key)
    # Show each participating edge's individually forced values where any
    # exist. A conflict such as X, Y, NOT (X AND Y) need not be pairwise.
    requirements = []
    for key in core:
        bits = masks[key]
        requirements.append({name: bool(bits & col) for name, col in columns.items()
                             if bits and (bits & col) in (0, bits)})
    return {"conflict_edge_ids": core, "conflict_requirements": requirements}


def refine_route(graph, walk, *, policy, facts):
    """Check all pending alternatives in the hop bound before claiming a contradiction."""
    if walk["route_state"] != "undetermined":
        return walk
    scope = {key: walk[key] for key in ("source_id", "target_id", "max_hops")}
    edges = _candidates(graph, **scope)
    aliases = {b["edge_id"]: b["facts"] for b in policy["bindings"] if "facts" in b}
    pending = [e for e in edges if e["state"] == "undetermined"]

    # A write shadows the initial column only on subsequent visits along that branch.
    def inputs_at(edge):
        return set(aliases[edge["id"]].values()) - edge.get("overrides", {}).keys()

    names = sorted({name for e in pending for name in inputs_at(e) if facts.get(name) is None})
    if len(names) > MAX_UNKNOWNS:
        return {**walk, "consistency": {"status": "limit_exceeded", "unknown_count": len(names),
                                        "max_unknowns": MAX_UNKNOWNS}}

    count = 1 << len(names)
    universe = (1 << count) - 1
    columns = {name: _column(i, count) for i, name in enumerate(names)}
    inputs = {**columns, **{name: universe if value else 0 for name, value in facts.items() if value is not None}}
    masks = dict.fromkeys((e["id"] for e in edges), universe)
    for edge in pending:
        logic = policy["rules"][edge["rule_index"]]["grounded_rule"]["condition_logic"]
        overrides = edge.get("overrides", {})
        values = {key: inputs[name] if name not in overrides else (universe if overrides[name] else 0)
                  for key, name in aliases[edge["id"]].items()}
        masks[edge["id"]] = _condition_mask(logic, values, universe)

    eligible = [e for e in edges if e["state"] != "unavailable"]
    possible, witness = _search(graph, eligible, masks, universe, scope)
    info = {"unknowns": names, "assignment_count": count, "feasible_assignment_count": possible.bit_count()}
    first = walk["witness"]
    if not reduce(and_, (masks[e["id"]] for e in first["edges"]), universe):
        info.update(_conflict(first, masks, columns, universe))
        info["rejected_witness_edge_ids"] = [e["id"] for e in first["edges"]]
    if witness:
        allowed = reduce(and_, (masks[e["id"]] for e in witness["edges"]), universe)
        sample = allowed & -allowed
        used = {name for e in witness["edges"] if e["state"] == "undetermined"
                for name in inputs_at(e)}
        info.update(status="satisfiable", witness_assignment_count=allowed.bit_count(),
                    example_completion={name: bool(sample & col) for name, col in columns.items() if name in used})
        return {**walk, "witness": witness, "consistency": info}

    # An opaque arrow can never grant passage. If treating all such arrows
    # optimistically permits a walk, its unknown policy still needs review.
    if len(eligible) < len(edges):
        _, opaque = _search(graph, edges, masks, universe, scope)
        if opaque:
            return {**walk, "route_state": "unavailable", "witness": opaque,
                    "consistency": {**info, "status": "unavailable"}}
    return {**walk, "route_state": "contradictory", "consistency": {**info, "status": "unsatisfiable"}}
