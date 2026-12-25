"""Bounded, unit-cost search over distinct recorded or proposed approval events."""

from itertools import combinations, product
from math import prod


def minimum_changes(groups, evaluate, limit):
    """Try every compatible set at each cardinality, including the empty set.

    Members of a group compete for the same (scope, instant). Two cannot
    coexist in a history. No monotonicity is assumed: even removing an event
    can invalidate the guard or authority of an event later in the prefix.
    """
    trials = []
    unknown = False
    result = {
        "max_checks": limit, "compatible_sets": prod(1 + len(group) for group in groups),
        "trials": trials, "minimum_changes": None, "plans": [],
    }
    for size in range(len(groups) + 1):
        winners = []
        for picked in combinations(groups, size):
            for keys in product(*picked):
                if len(trials) == limit:
                    # Do not claim all ties or a minimum from a partial layer.
                    return {**result, "status": "limited"}
                trial = evaluate(keys)
                trials.append({"changes": list(keys), **trial})
                unknown |= trial["outcome"] == "undetermined"
                if trial["outcome"] == "reachable":
                    winners.append(list(keys))
        if unknown:
            # A review hold or incomplete search is not a negative example.
            return {**result, "status": "undetermined"}
        if winners:
            return {**result, "status": "minimum", "minimum_changes": size, "plans": winners}
    return {**result, "status": "no_solution"}
