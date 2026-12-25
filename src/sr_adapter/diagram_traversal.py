"""Directed walks over one verified diagram, preserving the authored records."""

from collections import defaultdict, deque


def _nodes(graph, *requested):
    nodes = {node["id"]: node for node in graph["nodes"]}
    if any(not isinstance(key, str) or key not in nodes for key in requested):
        raise ValueError("Select an existing node ID from this diagram")
    return nodes


def diagram_neighbors(graph, *, node_id, direction="outgoing"):
    """Return incident edges in source order, with the selected node first."""
    if direction not in ("outgoing", "incoming", "both"):
        raise ValueError("Use outgoing, incoming or both for neighbor direction")
    nodes = _nodes(graph, node_id)
    selected = {node_id: nodes[node_id]}
    edges = []
    for edge in graph["edges"]:
        start, end = edge["source_id"], edge["target_id"]
        if start == node_id and direction in ("outgoing", "both"):
            selected[end] = nodes[end]
        elif end == node_id and direction in ("incoming", "both"):
            selected[start] = nodes[start]
        else:
            continue
        edges.append(edge)
    return {"node_id": node_id, "direction": direction,
            "nodes": list(selected.values()), "edges": edges}


def _shortest_walk(edges, source_id, target_id, max_hops):
    outgoing = defaultdict(list)
    for edge in edges:
        outgoing[edge["source_id"]].append(edge)

    # Discover each vertex once. Keeping just its incoming edge also preserves
    # source-order tie breaking for parallel arrows and equal-length paths.
    incoming = {source_id: None}
    queue = deque([(source_id, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth == max_hops:
            break  # The queue is ordered by nondecreasing depth.
        for edge in outgoing[current]:
            end = edge["target_id"]
            # Test before skipping visited vertices: returning to the starting
            # vertex must witness a real cycle, never a zero-hop match.
            if end == target_id:
                walk = [edge]
                while current != source_id:
                    walk.append(incoming[current])
                    current = incoming[current]["source_id"]
                walk.reverse()
                return walk
            if end not in incoming:
                incoming[end] = edge
                queue.append((end, depth + 1))
    return []


def diagram_route(graph, *, source_id, target_id, max_hops=8):
    """Find one shortest nonempty directed route within the requested hop bound."""
    if type(max_hops) is not int or not 1 <= max_hops <= 32:
        raise ValueError("Use an integer max_hops in 1..32")
    nodes = _nodes(graph, source_id, target_id)
    edges = _shortest_walk(graph["edges"], source_id, target_id, max_hops)
    return _walk_result(nodes, edges, source_id=source_id, target_id=target_id, max_hops=max_hops)


def _walk_result(nodes, edges, *, source_id, target_id, max_hops):
    """Describe a selected sequence without losing its parallel-arrow identities."""
    visits = []
    kind = "not_found_within_limit"
    if edges:
        visits = [nodes[source_id]] + [nodes[edge["target_id"]] for edge in edges]
        kind = "direct" if len(edges) == 1 else "composed"
    return {"source_id": source_id, "target_id": target_id, "max_hops": max_hops,
            "route_kind": kind, "hop_count": len(edges) or None, "nodes": visits, "edges": edges}


def guarded_diagram_route(graph, *, source_id, target_id, max_hops=8):
    """Prefer an open walk over any shorter walk that needs a guard decision.

    Each pass admits one more edge state. The first successful pass minimizes
    the worst state on a complete walk, then its length, then source order.
    Only an entirely open walk can populate the traversable route.
    """
    states = ("open", "undetermined", "unavailable", "blocked")
    if any(edge.get("state") not in states for edge in graph["edges"]):
        raise ValueError("Every diagram edge requires a valid guard state")

    scope = {"source_id": source_id, "target_id": target_id, "max_hops": max_hops}
    for index, state in enumerate(states):
        allowed = states[:index + 1]
        edges = [edge for edge in graph["edges"] if edge["state"] in allowed]
        walk = diagram_route({**graph, "edges": edges}, **scope)
        if walk["edges"]:
            if state == "open":
                return {**scope, "route_state": "reachable", "route": walk, "witness": None}
            return {**scope, "route_state": state, "route": None, "witness": walk}
    return {**scope, "route_state": "not_found_within_limit", "route": None, "witness": None}
