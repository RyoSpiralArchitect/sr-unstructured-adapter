"""Traversal preserves original arrows and scopes walks to exact local IDs."""

from copy import deepcopy
from itertools import product

import pytest

from sr_adapter.diagram_traversal import diagram_neighbors, diagram_route


def _graph(*pairs):
    ids = dict.fromkeys(["isolated", *(key for pair in pairs for key in pair)])
    nodes = [{"id": key, "label": "確認", "label_status": "explicit",
              "anchor": {"node_id": f"n_{key}", "line": i, "text": f"{key}[確認]"}}
             for i, key in enumerate(ids, 1)]
    edges = [{"id": f"e_{i}", "source_id": start, "target_id": end, "label": str(i),
              "anchor": {"node_id": f"line_{i}", "line": i, "text": f"{start} -->|{i}| {end}"}}
             for i, (start, end) in enumerate(pairs, len(nodes) + 1)]
    return {"nodes": nodes, "edges": edges}


@pytest.mark.parametrize("direction, indexes, ids", [
    ("outgoing", [1, 2, 3], ["A", "B"]),
    ("incoming", [0, 2], ["A", "C"]),
    ("both", [0, 1, 2, 3], ["A", "C", "B"]),
])
def test_neighbors_keep_parallel_arrows_and_one_copy_of_self_loop(direction, indexes, ids):
    graph = _graph(("C", "A"), ("A", "B"), ("A", "A"), ("A", "B"), ("C", "B"))
    result = diagram_neighbors(graph, node_id="A", direction=direction)
    assert result["edges"] == [graph["edges"][i] for i in indexes]
    assert [n["id"] for n in result["nodes"]] == ids
    lone = diagram_neighbors(graph, node_id="isolated", direction=direction)
    assert lone["nodes"] == [graph["nodes"][0]] and lone["edges"] == []


def test_shortest_walk_retains_evidence_and_source_order_ties():
    graph = _graph(("A", "B"), ("A", "B"), ("A", "C"), ("C", "D"), ("B", "D"))
    before = deepcopy(graph)
    result = diagram_route(graph, source_id="A", target_id="D")
    assert result["route_kind"] == "composed" and result["hop_count"] == 2
    assert result["edges"] == [graph["edges"][0], graph["edges"][4]]
    assert [n["id"] for n in result["nodes"]] == ["A", "B", "D"]
    assert graph == before
    reverse = diagram_route(graph, source_id="D", target_id="A")
    assert reverse["route_kind"] == "not_found_within_limit"
    assert reverse["hop_count"] is None and reverse["nodes"] == reverse["edges"] == []
    direct = _graph(("A", "B"), ("B", "D"), ("A", "D"))
    result = diagram_route(direct, source_id="A", target_id="D")
    assert result["route_kind"] == "direct" and result["edges"] == [direct["edges"][-1]]


def test_explicit_positive_cycles_and_maximum_boundary():
    graph = _graph(*[(str(i), str((i + 1) % 32)) for i in range(32)], ("X", "X"))
    for limit in (1, 31):
        result = diagram_route(graph, source_id="0", target_id="0", max_hops=limit)
        assert result["route_kind"] == "not_found_within_limit"
    cycle = diagram_route(graph, source_id="0", target_id="0", max_hops=32)
    assert cycle["edges"] == graph["edges"][:32]
    assert cycle["nodes"][0] == cycle["nodes"][-1]
    loop = diagram_route(graph, source_id="X", target_id="X", max_hops=1)
    assert loop["route_kind"] == "direct" and loop["hop_count"] == 1
    assert loop["nodes"] == [graph["nodes"][-1]] * 2
    assert diagram_route(graph, source_id="isolated", target_id="isolated")["edges"] == []


def test_many_parallel_cycles_terminate_without_enumerating_walks():
    graph = _graph(*([("A", "B"), ("B", "A")] * 32))
    assert diagram_route(graph, source_id="A", target_id="isolated", max_hops=32)["edges"] == []


@pytest.mark.parametrize("limit", [True, False, 0, 33, -1, 1.0, "3", None])
def test_invalid_depth(limit):
    with pytest.raises(ValueError, match="max_hops"):
        diagram_route(_graph(("A", "B")), source_id="A", target_id="B", max_hops=limit)


@pytest.mark.parametrize("key", ["確認", "a", None, []])
def test_labels_and_invalid_keys_cannot_select_a_vertex(key):
    graph = _graph(("A", "B"))
    with pytest.raises(ValueError):
        diagram_neighbors(graph, node_id=key)
    with pytest.raises(ValueError):
        diagram_neighbors(graph, node_id="A", direction=key)
    with pytest.raises(ValueError):
        diagram_route(graph, source_id=key, target_id="A")
    with pytest.raises(ValueError):
        diagram_route(graph, source_id="A", target_id=key)


def test_all_three_vertex_graphs_match_exhaustive_walks():
    # An independent oracle can enumerate even repeated visits at this scale.
    pairs = list(product("ABC", repeat=2))
    for mask in range(1 << len(pairs)):
        graph = _graph(*(pair for i, pair in enumerate(pairs) if mask & (1 << i)))
        graph["nodes"] = [{"id": key} for key in "ABC"]
        for source in "ABC":
            walks = [(source, [])]
            first = {}
            for depth in range(1, 5):
                walks = [(edge["target_id"], path + [edge]) for key, path in walks
                         for edge in graph["edges"] if edge["source_id"] == key]
                for key, path in walks:
                    first.setdefault(key, path)
                for target in "ABC":
                    result = diagram_route(graph, source_id=source, target_id=target, max_hops=depth)
                    assert result["edges"] == first.get(target, []), (mask, source, target, depth)
