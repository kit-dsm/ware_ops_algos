import pandas as pd
import pytest

from ware_ops_algos.algorithms import (
    GreedyItemAssignment, MinMaxItemAssignment, MinMinItemAssignment, NearestNeighborItemAssignment,
)
from ware_ops_algos.domain_models import Location, Order, OrderPosition, StorageLocations, StorageType

NODES = [(0, 0), (1, 1), (1, 2)]


def _assign(assignment, amount):
    """An article with 4 pieces at each of two locations."""
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=x, y=y, article_id=7, amount=4) for x, y in NODES[1:]])
    storage.build_article_location_mapping()
    distances = pd.DataFrame([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in NODES] for a in NODES])
    distances.index = distances.columns = pd.Index(NODES, tupleize_cols=False)
    options = {} if assignment is GreedyItemAssignment else {"distance_matrix": distances, "start_node": (0, 0)}
    order = Order(order_id=1, order_positions=[OrderPosition(order_number=1, article_id=7, amount=amount)])
    return assignment(storage, **options).solve([order]).resolved_orders[0].pick_positions


@pytest.mark.parametrize("assignment", [
    GreedyItemAssignment, NearestNeighborItemAssignment, MinMinItemAssignment, MinMaxItemAssignment])
def test_missing_stock_is_an_error(assignment):
    assert sum(pick.in_store for pick in _assign(assignment, 8)) == 8
    with pytest.raises(RuntimeError, match="Order 1 needs 9 of article 7, but only 8 are in stock"):
        _assign(assignment, 9)
