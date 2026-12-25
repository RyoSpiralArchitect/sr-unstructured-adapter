"""Compare joint route evaluation with explicit walks and concrete Boolean assignments."""

from itertools import product
from random import Random

import pytest

from sr_adapter.diagram_traversal import guarded_diagram_route
from sr_adapter.route_consistency import refine_route
from test_diagram_traversal import _graph


# V14 requires, excludes and an independent two-valued predicate on the host inputs.
# Every formula below is unknown before filling in x, y and z, even when k is known.
GUARDS = {
    "x": ("x", None, lambda x, y, z, k: x),
    "y": ("y", None, lambda x, y, z, k: y),
    "!x": (("not", "x"), None, lambda x, y, z, k: not x),
    "!y": (None, "y", lambda x, y, z, k: not y),
    "!xy": (("not", ("and", "x", "y")), None, lambda x, y, z, k: not (x and y)),
    "x-y": ("x", "y", lambda x, y, z, k: x and not y),
    "x^k": (("xor", "x", "k"), None, lambda x, y, z, k: x != k),
    "xy-z": (("or", "x", "y"), "z", lambda x, y, z, k: (x or y) and not z),
    "xyz": (("and", "x", "y", "z"), None, lambda x, y, z, k: x and y and z),
    "x-yz": ("x", ("xor", "y", "z"), lambda x, y, z, k: x and y == z),
}


def _rule(key):
    nodes, aliases, logic = [], {}, {}

    def compile_node(expr):
        # Local IDs intentionally collide across different rules, regardless of alias.
        identity = f"n{len(nodes)}"
        if isinstance(expr, str):
            aliases[identity] = expr
            nodes.append({"id": identity, "operator": "fact"})
        else:
            node = {"id": identity, "operator": expr[0]}
            nodes.append(node)
            node["operands"] = [compile_node(arg) for arg in expr[1:]]
        return identity

    for field, expr in zip(("requires", "excludes"), GUARDS[key][:2], strict=True):
        if expr is not None:
            logic[field] = compile_node(("guard", expr))
    return {"grounded_rule": {"condition_logic": {**logic, "nodes": nodes}}}, aliases


def _fixture(arrows):
    graph = _graph(*[(a, b) for a, b, _ in arrows])
    rules, bindings, indices = [], [], {}
    for edge, (_, _, key) in zip(graph["edges"], arrows, strict=True):
        if key in GUARDS:
            rule, names = _rule(key)
            if key not in indices:
                indices[key] = len(rules)
                rules.append(rule)
            edge.update(state="undetermined", rule_index=indices[key])
            bindings.append({"edge_id": edge["id"], "facts": names})
        else:
            edge.update(state=key)
    return graph, {"rules": rules, "bindings": bindings[::-1]}


def _walks(arrows, start, end, remaining, prefix=()):
    for i, (source, target, _) in enumerate(arrows):
        if source == start:
            if target == end:
                yield prefix + (i,)
            elif remaining > 1:
                yield from _walks(arrows, target, end, remaining - 1, prefix + (i,))


def _check(arrows, target="D", hops=4, k=True):
    graph, policy = _fixture(arrows)
    initial = guarded_diagram_route(graph, source_id="A", target_id=target, max_hops=hops)
    state = initial["route_state"]
    facts = {"x": None, "y": None, "z": None, "k": k}
    result = refine_route(graph, initial, policy=policy, facts=facts)
    if state != "undetermined":
        assert result["route_state"] == state
        return state
    assert result["route"] is None
    cases = [dict(zip("xyz", values, strict=True), k=k) for values in product((False, True), repeat=3)]

    def possible(path):
        predicates = [GUARDS[key][2] for i in path if (key := arrows[i][2]) in GUARDS]
        return [case for case in cases if all(predicate(**case) for predicate in predicates)]

    choices = []
    for path in _walks(arrows, "A", target, hops):
        keys = {arrows[i][2] for i in path}
        if "blocked" not in keys and possible(path):
            choices.append(("unavailable" in keys, len(path), path))
    ids = [e["id"] for e in graph["edges"]]
    selected = tuple(ids.index(e["id"]) for e in result["witness"]["edges"])
    if choices:
        opaque, _, winner = min(choices)
        assert selected == winner
        assert result["route_state"] == ("unavailable" if opaque else "undetermined")
        if not opaque:
            info = result["consistency"]
            assert info["status"] == "satisfiable"
            example = info["example_completion"]
            assert set(example) <= {"x", "y", "z"}
            assert all(type(v) is bool for v in example.values())
            # A partial example must suffice under any omitted, irrelevant values.
            assert all(case in possible(winner) for case in cases if example.items() <= case.items())
    else:
        assert result["route_state"] == "contradictory"
        info = result["consistency"]
        assert info["status"] == "unsatisfiable"
        core = [ids.index(identity) for identity in info["conflict_edge_ids"]]
        assert core == [i for i in selected if i in core]
        assert not possible(core)
        assert all(possible(core[:i] + core[i + 1:]) for i in range(len(core)))
    return result["route_state"]


@pytest.mark.parametrize("arrows,target,limit,expected", [
    # No pair conflicts here, but a nonempty return to A requires all three.
    ([("A", "B", "x"), ("B", "C", "y"), ("C", "A", "!xy")], "A", 3, "contradictory"),
    # Equal endpoints must retain the second prefix for the continuation.
    ([("A", "B", "x"), ("A", "B", "!x"), ("B", "D", "!x")], "D", 2, "undetermined"),
    # Every assignment permits some route, but neither arrow is confirmed.
    ([("A", "D", "x"), ("A", "D", "!x")], "D", 1, "undetermined"),
    ([("A", "B", "x-y"), ("B", "D", "y"), ("A", "D", "unavailable")], "D", 2, "unavailable"),
    ([("A", "B", "xyz"), ("B", "D", "xy-z"), ("A", "D", "blocked")], "D", 2, "contradictory"),
    # An opaque edge cannot undo a contradiction elsewhere on the same walk.
    ([("A", "B", "x"), ("B", "C", "!x"), ("C", "D", "open"), ("C", "D", "unavailable")],
     "D", 3, "contradictory"),
])
def test_joint_walk_boundaries(arrows, target, limit, expected):
    assert _check(arrows, target, limit) == expected


def test_known_fact_changes_joint_xor_without_deciding_either_edge():
    arrows = [("A", "B", "x"), ("B", "D", "x^k")]
    assert _check(arrows, k=True) == "contradictory"
    assert _check(arrows, k=False) == "undetermined"


def test_small_multigraphs_against_exhaustive_walk_and_assignment_oracle():
    rng = Random(16947)
    seen = set()
    for _ in range(350):
        end = rng.choice("ADD")
        a, b = rng.choice([("x", "!x"), ("!y", "y"), ("x-yz", "xyz"), ("xy-z", "x^k")])
        arrows = [("A", "B", a), ("B", end, b)]
        for _ in range(rng.randrange(2, 8)):
            key = rng.choice([*GUARDS, "open", "blocked", "unavailable"])
            arrows.append((rng.choice("ABCD"), rng.choice("ABCD"), key))
        rng.shuffle(arrows)
        seen.add(_check(arrows, end, rng.randint(2, 4), rng.choice([False, True])))
    assert {"reachable", "contradictory", "undetermined", "unavailable"} <= seen


def test_parallel_chain_does_not_enumerate_a_billion_structural_walks():
    # Both parallel choices are consistent with some value of y. Every complete
    # 32-hop walk still requires x at its first edge and NOT x at its last.
    arrows = [("0", "1", "x")]
    for i in range(1, 31):
        arrows.extend([(str(i), str(i + 1), "y"), (str(i), str(i + 1), "!y")])
    arrows.append(("31", "32", "!x"))
    graph, policy = _fixture(arrows)
    walk = guarded_diagram_route(graph, source_id="0", target_id="32", max_hops=32)
    result = refine_route(graph, walk, policy=policy, facts={"x": None, "y": None})
    assert result["route_state"] == "contradictory"
    assert result["consistency"]["conflict_edge_ids"] == [graph["edges"][i]["id"] for i in (0, -1)]


@pytest.mark.parametrize("count,status", [(16, "satisfiable"), (17, "limit_exceeded")])
def test_unknown_limit_is_explicit_and_never_a_proof_of_conflict(count, status):
    graph, policy = _fixture([(str(i), str(i + 1), "x") for i in range(count)])
    facts = {f"alias{i}": None for i in range(count)}
    for binding, name in zip(policy["bindings"], facts, strict=True):
        binding["facts"] = dict.fromkeys(binding["facts"], name)
    walk = guarded_diagram_route(graph, source_id="0", target_id=str(count), max_hops=count)
    result = refine_route(graph, walk, policy=policy, facts=facts)
    assert result["route_state"] == "undetermined" and result["route"] is None
    info = result["consistency"]
    assert info["status"] == status and not info.get("conflict_edge_ids")
    if status == "limit_exceeded":
        assert not info.get("example_completion")
    else:
        assert info["example_completion"] == dict.fromkeys(facts, True)


def test_unreachable_blocked_and_over_bound_arrows_cannot_exhaust_unknown_limit():
    arrows = [("A", "B", "x"), ("B", "D", "!x"), ("C", "D", "open")]
    for i in range(20):
        arrows.extend([(f"U{i}", "D", "y"), ("A", f"V{i}", "y"),
                       (f"V{i}", "D", "blocked"), (f"V{i}", "C", "open")])
    graph, policy = _fixture(arrows)
    facts = {"x": None}
    for binding in policy["bindings"]:
        if "y" in binding["facts"].values():
            name = binding["edge_id"]
            binding["facts"] = dict.fromkeys(binding["facts"], name)
            facts[name] = None
    walk = guarded_diagram_route(graph, source_id="A", target_id="D", max_hops=2)
    result = refine_route(graph, walk, policy=policy, facts=facts)
    assert result["route_state"] == "contradictory"
    assert result["consistency"]["status"] == "unsatisfiable"



def test_post_arrival_loops_do_not_consume_unknowns():
    graph, policy = _fixture([("A", "B", "x"), ("B", "D", "!x")] + [("D", "D", "y")] * 16)
    for binding in policy["bindings"]:
        if "y" in binding["facts"].values():
            binding["facts"] = dict.fromkeys(binding["facts"], binding["edge_id"])
    walk = guarded_diagram_route(graph, source_id="A", target_id="D", max_hops=3)
    result = refine_route(graph, walk, policy=policy, facts={})
    assert result["route_state"] == "contradictory"
    assert result["consistency"]["unknowns"] == ["x"]
    assert _check([("A", "B", "x"), ("B", "A", "!x")], target="A", hops=3) == "contradictory"
