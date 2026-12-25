"""Route eligibility and evidence are properties of complete directed walks."""

from copy import deepcopy
from itertools import product

import pytest

from sr_adapter.diagram_traversal import guarded_diagram_route
from test_diagram_traversal import _graph


def _guarded(*arrows):
    graph = _graph(*[(a, b) for a, b, _ in arrows])
    for edge, (_, _, state) in zip(graph["edges"], arrows):
        edge["state"] = state
    return graph


@pytest.mark.parametrize("shortcut", ["blocked", "undetermined", "unavailable"])
def test_open_detour_beats_shortcut_only_if_within_hop_bound(shortcut):
    graph = _guarded(("A", "C", shortcut), ("A", "B", "open"), ("B", "C", "open"))
    graph["issues"] = [{"code": "unsupported_statement"}]
    before = deepcopy(graph)
    result = guarded_diagram_route(graph, source_id="A", target_id="C")
    assert result["route_state"] == "reachable" and result["witness"] is None
    assert result["route"]["edges"] == graph["edges"][1:]
    assert result["route"]["route_kind"] == "composed"
    limited = guarded_diagram_route(graph, source_id="A", target_id="C", max_hops=1)
    assert limited["route_state"] == shortcut and limited["route"] is None
    assert limited["witness"]["route_kind"] == "direct"
    assert limited["witness"]["edges"] == graph["edges"][:1]
    assert graph == before


def test_parallel_edges_cycles_and_exact_node_identity():
    graph = _guarded(("A", "A", "blocked"), ("A", "B", "undetermined"),
                     ("A", "B", "open"), ("A", "B", "open"), ("B", "A", "open"))
    cycle = guarded_diagram_route(graph, source_id="A", target_id="A")
    assert cycle["route"]["edges"] == [graph["edges"][2], graph["edges"][4]]
    assert [n["id"] for n in cycle["route"]["nodes"]] == ["A", "B", "A"]
    # All nodes share a display label, including the disconnected vertex.
    assert guarded_diagram_route(graph, source_id="A", target_id="isolated") == {
        "source_id": "A", "target_id": "isolated", "max_hops": 8,
        "route_state": "not_found_within_limit", "route": None, "witness": None,
    }


def test_uncertain_prefix_does_not_mask_downstream_block():
    graph = _guarded(("A", "B", "undetermined"), ("B", "C", "blocked"))
    result = guarded_diagram_route(graph, source_id="A", target_id="C")
    assert result["route_state"] == "blocked" and result["route"] is None
    assert result["witness"]["edges"] == graph["edges"]
    assert result["witness"]["hop_count"] == 2


@pytest.mark.parametrize("invalid", [None, True, [], "OPEN", "reachable"])
def test_validate_all_edges_even_when_the_first_route_is_open(invalid):
    graph = _guarded(("A", "B", "open"), ("B", "A", invalid))
    with pytest.raises(ValueError, match="guard state"):
        guarded_diagram_route(graph, source_id="A", target_id="B")
    del graph["edges"][1]["state"]
    with pytest.raises(ValueError, match="guard state"):
        guarded_diagram_route(graph, source_id="A", target_id="B")


def test_guarded_route_keeps_endpoint_and_hop_validation():
    graph = _guarded(("A", "B", "blocked"))
    with pytest.raises(ValueError, match="node ID"):
        guarded_diagram_route(graph, source_id="A", target_id="確認")
    for limit in (0, True, 33):
        with pytest.raises(ValueError, match="max_hops"):
            guarded_diagram_route(graph, source_id="A", target_id="B", max_hops=limit)


def test_all_guard_combinations_match_explicit_route_ranking():
    # Compare independent scores for three competing walks, including a tie.
    pairs = [("A", "D"), ("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
    paths = [(0,), (1, 3), (2, 4)]
    states = ("open", "undetermined", "unavailable", "blocked")
    for ranks in product(range(4), repeat=len(pairs)):
        graph = _guarded(*[(a, b, states[rank]) for (a, b), rank in zip(pairs, ranks)])
        rank, _, path = min((max(ranks[i] for i in p), len(p), p) for p in paths)
        result = guarded_diagram_route(graph, source_id="A", target_id="D")
        assert result["route_state"] == (states[rank] if rank else "reachable")
        assert result["route" if rank else "witness"] is None
        walk = result["witness" if rank else "route"]
        assert walk["edges"] == [graph["edges"][i] for i in path]
