import pandas as pd
import pytest
from test_router_distances import START, Warehouse

from ware_ops_algos.algorithms import (
    GreedyItemAssignment, MinMaxItemAssignment, MinMinItemAssignment, NearestNeighborItemAssignment,
    NearestNeighbourhoodRouting, SinglePositionItemAssignment,
)
from ware_ops_algos.domain_models import Location, Order, OrderPosition, StorageLocations, StorageType

ASSIGNMENTS = pytest.mark.parametrize("assignment", [
    GreedyItemAssignment, NearestNeighborItemAssignment, MinMinItemAssignment, MinMaxItemAssignment,
    SinglePositionItemAssignment])
NODES = [(0, 0), (1, 1), (1, 2)]


def _assign(assignment, *amounts):
    """An article with 4 pieces at each of two locations."""
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=x, y=y, article_id=7, amount=4) for x, y in NODES[1:]])
    storage.build_article_location_mapping()
    distances = pd.DataFrame([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in NODES] for a in NODES])
    distances.index = distances.columns = pd.Index(NODES, tupleize_cols=False)
    options = {
        GreedyItemAssignment: {},
        SinglePositionItemAssignment: dict(
            distance_matrix=distances, routing_class=NearestNeighbourhoodRouting,
            routing_class_kwargs=dict(
                start_node=(0, 0), end_node=(0, 0), closest_node_to_start=(0, 0),
                min_aisle_position=0, max_aisle_position=3, distance_matrix=distances,
                predecessor_matrix=None, picker=[])),
    }.get(assignment, dict(distance_matrix=distances, start_node=(0, 0)))
    order = Order(order_id=1, order_positions=[
        OrderPosition(order_number=1, article_id=7, amount=amount) for amount in amounts])
    return assignment(storage, **options).solve([order]).resolved_orders[0].pick_positions


@ASSIGNMENTS
def test_missing_stock_is_an_error(assignment):
    assert sum(pick.in_store for pick in _assign(assignment, 8)) == 8
    with pytest.raises(RuntimeError, match="Order 1 needs 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 9)


def test_single_position_picks_from_two_identical_storage_records():
    """The left and the right shelf of an aisle hold one piece each."""
    warehouse = Warehouse(2, 3)
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=2, y=2, article_id=1, amount=1) for _ in range(2)])
    storage.build_article_location_mapping()
    order = Order(order_id=1, order_positions=[OrderPosition(1, 1, 2)])
    picks = SinglePositionItemAssignment(
        storage, warehouse.arguments["distance_matrix"], routing_class=NearestNeighbourhoodRouting,
        routing_class_kwargs=warehouse.arguments).solve([order]).resolved_orders[0].pick_positions
    assert [(pick.pick_node, pick.in_store) for pick in picks] == [((2, 2), 1), ((2, 2), 1)]


@ASSIGNMENTS
@pytest.mark.parametrize("amounts", [(3, 2), (2, 3), (4, 4)])
def test_an_article_listed_twice_is_added_up(assignment, amounts):
    picks = _assign(assignment, *amounts)
    assert sum(pick.in_store for pick in picks) == sum(amounts)
    for node in NODES[1:]:
        assert sum(pick.in_store for pick in picks if pick.pick_node == node) <= 4
    with pytest.raises(RuntimeError, match="Order 1 needs 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 4, 5)


@pytest.mark.parametrize("articles", [(1, 2), (2, 1)])
def test_nearest_neighbor_goes_to_the_nearest_article_of_the_order(articles):
    """From the start it is 6 to (1, 5), 7 to (4, 3) and 8 to (1, 7)."""
    warehouse = Warehouse(4, 8)
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=4, y=3, article_id=1, amount=1), Location(x=1, y=7, article_id=1, amount=1),
        Location(x=1, y=5, article_id=2, amount=1)])
    storage.build_article_location_mapping()
    order = Order(order_id=1, order_positions=[OrderPosition(1, article, 1) for article in articles])
    picks = NearestNeighborItemAssignment(
        storage, warehouse.arguments["distance_matrix"], START).solve([order]).resolved_orders[0].pick_positions
    tour = [START, *(pick.pick_node for pick in picks), START]
    assert tour == [START, (1, 5), (1, 7), START]
    assert sum(map(warehouse.distance, tour, tour[1:])) == 16
