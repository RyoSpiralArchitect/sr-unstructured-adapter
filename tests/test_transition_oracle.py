"""Check bounded, path-local state changes against explicit walks and truth assignments."""

from copy import deepcopy
from itertools import product
from random import Random

import pytest

from sr_adapter.condition_logic import evaluate_logic
from sr_adapter.route_transitions import transition_route
from test_route_consistency_oracle import GUARDS, _fixture


def _initial_values(facts):
    names = [key for key, value in facts.items() if value is None]
    return [{**facts, **dict(zip(names, values, strict=True))}
            for values in product((False, True), repeat=len(names))]


def _enabled(key, row):
    return key == "open" or GUARDS[key][2](**row)


def _prepare(arrows, facts):
    # The archived graph's edge states describe the initial inputs only.
    graph, policy = _fixture([(a, b, guard) for a, b, guard, _ in arrows])
    bindings = {binding["edge_id"]: binding for binding in policy["bindings"]}
    names = sorted({name for b in bindings.values() for name in b["facts"].values()})
    for edge, (_, _, guard, effects) in zip(graph["edges"], arrows, strict=True):
        if guard == "open":
            edge["reason"] = "declared_unconditional"
            binding = {"edge_id": edge["id"], "unconditional": True}
            policy["bindings"].append(binding)
        else:
            binding = bindings[edge["id"]]
            # Only the input fixture uses the host evaluator. _rank uses
            # independent Python predicates directly on concrete values.
            logic = policy["rules"][edge["rule_index"]]["grounded_rule"]["condition_logic"]
            evaluation = evaluate_logic(logic, {k: facts[v] for k, v in binding["facts"].items()})
            state, reason, applies = {
                True: ("open", "permission_applies", "applies"),
                False: ("blocked", "excluded" if evaluation["excludes"] else "requirement_not_met", "does_not_apply"),
                None: ("undetermined", "missing_facts", "undetermined"),
            }[evaluation["condition_result"]]
            edge.update(state=state, reason=reason, evaluation={
                "modality": "permitted", "claim_status": "asserted", "evaluation_performed": True,
                "applicability": applies, **evaluation,
            })
        if effects:
            assert effects.keys() <= set(names)
            binding["effects"] = dict(effects)
    policy.update(profile="ontology_route_policy/2", fact_names=names)
    return graph, policy


def _walks(arrows, start, end, remaining, prefix=()):
    for index, (source, target, _, _) in enumerate(arrows):
        if source != start:
            continue
        path = (*prefix, index)
        if target == end:
            yield path
        elif remaining > 1:
            yield from _walks(arrows, target, end, remaining - 1, path)


def _rank(arrows, path, initial):
    """Compute each guard's truth set separately and intersect by initial assignment.

    The fixture predicates are read-once Boolean formulas, so a guard true
    under every completion is independently open. Retain even assignments
    eliminated earlier when checking if a later guard is independently false.
    """
    states = [values.copy() for values in initial]
    surviving = set(range(len(states)))
    for index in path:
        _, _, guard, effects = arrows[index]
        enabled = {i for i, state in enumerate(states) if _enabled(guard, state)}
        if not enabled:
            return 3
        surviving &= enabled
        for state in states:
            state.update(effects)
    if not surviving:
        return 2
    return 0 if len(surviving) == len(states) else 1


def _check(arrows, *, x=None, y=None, z=None, k=True, target="D", hops=4):
    facts = dict(x=x, y=y, z=z, k=k)
    initial = _initial_values(facts)
    choices = [(_rank(arrows, path, initial), len(path), path)
               for path in _walks(arrows, "A", target, hops)]
    rank, _, selected = min(choices, default=(4, 0, ()))
    expected = ("reachable", "undetermined", "contradictory", "blocked", "not_found_within_limit")[rank]

    graph, policy = _prepare(arrows, facts)
    facts = {name: facts[name] for name in policy["fact_names"]}
    original = deepcopy((graph, policy, facts))
    result = transition_route(graph, source_id="A", target_id=target, max_hops=hops, policy=policy, facts=facts)
    assert (graph, policy, facts) == original
    assert result["route_state"] == expected, (arrows, facts, target, hops)
    assert (result["route"] is not None) == (expected == "reachable")
    assert (result["witness"] is not None) == (expected in ("undetermined", "contradictory", "blocked"))
    if selected:
        walk = result["route"] or result["witness"]
        assert [e["id"] for e in walk["edges"]] == [graph["edges"][i]["id"] for i in selected]
    if expected == "undetermined":
        example = result["consistency"]["example_completion"]
        assert example.keys() <= {key for key, value in facts.items() if value is None}
        assert all(type(value) is bool for value in example.values())
        # A partial completion must work for every omitted initial value.
        matching = [row for row in initial if example.items() <= row.items()]
        assert matching and _rank(arrows, selected, matching) == 0
    if expected == "reachable":
        state = facts.copy()
        for i, edge, step in zip(selected, walk["edges"], result["trace"], strict=True):
            effects = arrows[i][3]
            assert edge["state"] == "open"
            assert step["edge_id"] == edge["id"]
            assert step["before"] == state
            assert step["effects"] == effects
            if effects:
                assert step["applied"] is True
            state.update(effects)
            assert step["after"] == state
    return expected


@pytest.mark.parametrize("arrows,x,y,target,hops,expected", [
    # A guard must pass before it can write to its own input.
    ([("A", "B", "!x", {"x": True}), ("B", "D", "x", {})], False, None, "D", 2, "reachable"),
    ([("A", "B", "x", {"x": True}), ("B", "D", "x", {})], False, None, "D", 2, "blocked"),
    ([("A", "B", "!x", {"x": True}), ("B", "D", "x", {})], None, None, "D", 2, "undetermined"),
    # Only an actual write to the shared input can break this contradiction.
    ([("A", "B", "!x", {"y": True}), ("B", "C", "y", {}), ("C", "D", "x", {})],
     None, False, "D", 3, "contradictory"),
    # A second write supersedes the first. Multiple writes take effect together.
    ([("A", "B", "!x", {"x": True}), ("B", "C", "x", {"x": False}), ("C", "D", "x", {})],
     False, None, "D", 3, "blocked"),
    ([("A", "B", "x-y", {"x": False, "y": True}), ("B", "C", "!x", {}), ("C", "D", "y", {})],
     True, False, "D", 3, "reachable"),
    # Merging two different post-states at B must keep both alternatives.
    ([("A", "B", "open", {"x": False}), ("A", "B", "open", {"x": True}), ("B", "D", "x", {})],
     False, None, "D", 2, "reachable"),
    ([("A", "B", "y", {"x": True}), ("A", "B", "open", {}), ("B", "D", "x", {})],
     False, False, "D", 2, "blocked"),
    # The shorter route has an unconfirmed write; the longer one proves it.
    ([("A", "B", "y", {"x": True}), ("A", "C", "open", {}), ("C", "B", "open", {"x": True}),
      ("B", "D", "x", {})], False, None, "D", 3, "reachable"),
    # A repeated vertex and even a repeated arrow can be necessary.
    ([("A", "B", "open", {}), ("B", "C", "!x", {"x": True}), ("C", "A", "open", {}), ("B", "D", "x", {})],
     False, None, "D", 5, "reachable"),
    # Only the longer detour makes the pending first and last guards compatible.
    ([("A", "B", "!x", {}), ("B", "D", "x", {}), ("B", "C", "y", {"x": True}), ("C", "B", "open", {})],
     None, True, "D", 3, "contradictory"),
    ([("A", "B", "!x", {}), ("B", "D", "x", {}), ("B", "C", "y", {"x": True}), ("C", "B", "open", {})],
     None, True, "D", 4, "undetermined"),
    ([("A", "B", "!x", {"x": True}), ("B", "A", "x", {})], False, None, "A", 2, "reachable"),
    ([("A", "B", "!x", {"x": True}), ("B", "A", "x", {})], False, None, "A", 1, "not_found_within_limit"),
])
def test_ordered_updates_preserve_walk_identity(arrows, x, y, target, hops, expected):
    assert _check(arrows, x=x, y=y, target=target, hops=hops) == expected


def test_stateful_multigraphs_against_enumerated_walks_and_initial_completions():
    rng = Random(84839)
    seen = set()
    for _ in range(400):
        end = rng.choice("ADD")
        arrows = [("A", "B", "!x", {"y": rng.choice([True, False])}),
                  ("B", end, rng.choice(["x-y", "xy-z", "x-yz", "xyz", "y", "!y", "!xy"]), {})]
        for _ in range(rng.randrange(1, 7)):
            updates = {name: rng.choice([True, False]) for name in "xy" if rng.random() < 0.4}
            arrows.append((rng.choice("ABCD"), rng.choice("ABCD"), rng.choice([*GUARDS, "open"]), updates))
        rng.shuffle(arrows)
        inputs = {name: rng.choice([True, False, None]) for name in "xyz"}
        seen.add(_check(arrows, target=end, hops=rng.randint(1, 4), k=rng.choice([True, False]), **inputs))
    assert seen == {"reachable", "undetermined", "contradictory", "blocked", "not_found_within_limit"}
