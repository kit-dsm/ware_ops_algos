"""The warehouse model page shows what its example really does."""

import re
from pathlib import Path

import explicit_layout
import pick_two_orders
import pytest
import warehouse_drawings
from drawings import PICK, steps
from example_warehouse import example

from ware_ops_algos.algorithms import (
    LargestGapRouting, MidpointRouting, NearestNeighbourhoodRouting, PickPosition, ReturnRouting,
    SShapeRouting,
)
from ware_ops_algos.domain_models import Location

PAGE = Path(__file__).parents[1] / "docs/source/warehouse_model.rst"


@pytest.fixture(scope="module")
def two_orders():
    return pick_two_orders.main()


def test_the_page_shows_the_output_of_the_example(capsys):
    pick_two_orders.main()
    blocks = re.findall(r"\.\. code-block:: text\n\n((?:   .+\n)+)", PAGE.read_text(encoding="utf-8"))
    shown = [line.strip() for block in blocks for line in block.splitlines()]
    assert shown == capsys.readouterr().out.splitlines()


def test_the_page_shows_the_whole_example():
    code = (Path(pick_two_orders.__file__)).read_text(encoding="utf-8")
    marks = re.findall(r"# \[(\w+)]", code)
    page = PAGE.read_text(encoding="utf-8")
    assert re.findall(r":start-after: # \[(\w+)]", page) == marks[:-1]
    assert re.findall(r":end-before: # \[(\w+)]", page) == marks[1:]


def test_the_example_uses_the_warehouse_of_the_routing_page(two_orders):
    warehouse, distances = example(), two_orders["network"].distance_matrix
    nodes = list(distances.index)
    assert set(nodes) == set(warehouse.arguments["node_list"])
    assert all(distances.at[a, b] == warehouse.distance(a, b) for a in nodes for b in nodes)


def test_the_drawn_tour_is_as_long_as_the_distance_and_passes_every_pick(two_orders):
    route = two_orders["route"]
    line = steps(route.route)
    assert len(line) - 1 == route.distance
    assert {pick.pick_node for pick in route.batch.pick_positions} <= set(line)


def test_goods_have_the_same_color_in_all_drawings(two_orders):
    # shirts and mugs: the cells in the warehouse, then one square for each piece
    pieces = {"layout": (0, 0), "storage": (2 + 5, 1 + 9), "orders": (2 + 5 + 5, 1 + 3 + 3),
              "tour": (2 + 5, 1 + 3), "chain": (0, 0),
              "nodes": (0, 0), "explicit": (0, 0)}
    for name, drawing in warehouse_drawings.DRAWINGS.items():
        content = drawing(two_orders)
        assert (content.count(PICK), content.count(warehouse_drawings.COLORS["mug"])) == pieces[name]


@pytest.mark.parametrize("router", [
    SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting])
def test_the_heuristics_accept_the_layout_from_nodes_and_arcs(router):
    network = explicit_layout.explicit_layout().layout_network
    nodes = network.node_list
    picks = [PickPosition(1, 1, Location(node), 1) for node in [(1, 2), (2, 1), (3, 2)]]
    route = router(
        start_node=network.start_node, end_node=network.end_node,
        closest_node_to_start=network.closest_node_to_start,
        min_aisle_position=network.min_aisle_position, max_aisle_position=network.max_aisle_position,
        distance_matrix=network.distance_matrix, predecessor_matrix=network.predecessor_matrix,
        node_to_idx={node: i for i, node in enumerate(nodes)}, idx_to_node=dict(enumerate(nodes)),
        picker=[], gen_tour=True, gen_item_sequence=True,
    ).solve(picks).route
    assert (route.route[0], route.route[-1]) == (network.start_node, network.end_node)
    assert {pick.pick_node for pick in picks} <= set(route.route)
    distances = network.distance_matrix  # the route can omit nodes on a cross aisle
    assert sum(distances.at[a, b] for a, b in zip(route.route, route.route[1:])) == route.distance
