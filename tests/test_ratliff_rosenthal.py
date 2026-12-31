import pytest

from ware_ops_algos.algorithms import BatchObject, RatliffRosenthalRouting, GreedyItemAssignment
from ware_ops_algos.domain_models import (
    LayoutData, LayoutNetwork, LayoutParameters, LayoutType, Location, Stock, StorageLocations, StorageType,
    OrderPosition, Order, OrdersDomain, OrderType,
    generate_parallel_aisles,
)

# Synthetic instance from the original paper
STOCK = [
    Stock(Location((1, 3)), article_id=1, amount=1),
    Stock(Location((1, 8)), article_id=2, amount=1),
    Stock(Location((1, 11)), article_id=3, amount=1),
    Stock(Location((2, 5)), article_id=4, amount=1),
    Stock(Location((2, 11)), article_id=5, amount=1),
    Stock(Location((3, 3)), article_id=6, amount=1),
    Stock(Location((3, 9)), article_id=7, amount=1),
    Stock(Location((3, 12)), article_id=8, amount=1),
    Stock(Location((5, 7)), article_id=9, amount=1),
    Stock(Location((6, 2)), article_id=10, amount=1),
    Stock(Location((6, 9)), article_id=11, amount=1),
    Stock(Location((6, 10)), article_id=12, amount=1),
]

ORDER_POSITIONS = [
    OrderPosition(order_number=1, article_id=i, amount=1)
    for i in range(1, 13)
]

RR_KWARGS = dict(
    start_node=(0, 0),
    end_node=(4, 0),
    closest_node_to_start=(0, 0),
    min_aisle_position=1,
    max_aisle_position=6,
    n_aisles=6,
    n_pick_locations=15,
    dist_aisle=2,
    dist_pick_locations=1,
    dist_aisle_location=1,
    dist_start=1,
    dist_end=1,
)


@pytest.fixture
def batch():
    storage = StorageLocations(StorageType.DEDICATED, STOCK)
    order = Order(order_id=1, order_positions=ORDER_POSITIONS)
    orders = OrdersDomain(OrderType.STANDARD, orders=[order])
    ia_sol = GreedyItemAssignment(storage).solve(orders.orders)
    return BatchObject(0, ia_sol.resolved_orders)


def test_rr_returns_solution(batch):
    router = RatliffRosenthalRouting(**RR_KWARGS)
    sol = router.solve(batch)
    assert sol is not None
    assert sol.route.distance > 0


def test_rr_reconstructed_tour_has_the_same_distance_and_all_picks(batch):
    """The DP objective must be executable as a route through every picked node."""
    parameters = LayoutParameters(
        n_aisles=6, n_pick_locations=15, dist_aisle=2, dist_pick_locations=1,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=1)
    graph = generate_parallel_aisles(parameters)
    graph.add_edge((0, -1), (1, 0), weight=1)
    graph.add_edge((0, -2), (1, 0), weight=1)
    network = LayoutNetwork(graph, (0, -1), (0, -2))
    layout, matrix = LayoutData(LayoutType.CONVENTIONAL, network, parameters), network.distance_matrix
    router = RatliffRosenthalRouting(**layout.router_arguments(aisles=True), gen_tour=True, gen_item_sequence=True)
    route = router.solve(batch).route
    positions = [node.position for node in route.nodes]

    assert positions[0] == (0, -1)
    assert positions[-1] == (0, -2)
    assert sorted(route.pick_nodes) == sorted(position.pick_node for position in batch.pick_positions)
    assert all(a == b or graph.has_edge(a, b) for a, b in zip(positions, positions[1:]))
    assert sum(matrix.at[a, b] for a, b in zip(positions, positions[1:])) == pytest.approx(
        route.distance)
