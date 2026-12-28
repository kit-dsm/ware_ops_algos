import pytest

from ware_ops_algos.algorithms import GreedyItemAssignment, PickPosition, WarehouseOrder
from ware_ops_algos.algorithms.batching.batching_utils import CapacityChecker
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, DimensionType, Location, Order, OrderPosition, PickCart,
    StorageLocations, StorageType,
)

ARTICLES = Articles(ArticleType.STANDARD, [Article(1, weight=7), Article(2, weight=1), Article(3, weight=4)])


def _checker(box_can_mix_orders=True):
    """Two boxes of 5 kg."""
    return CapacityChecker(PickCart(
        n_dimension=1, dimensions=[DimensionType.WEIGHT], capacities=[5], n_boxes=2,
        box_can_mix_orders=box_can_mix_orders), ARTICLES)


def test_an_article_from_two_locations_is_weighed_once():
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=1, y=y, article_id=2, amount=4) for y in (1, 2)])
    storage.build_article_location_mapping()
    order = Order(order_id=1, order_positions=[OrderPosition(order_number=1, article_id=2, amount=8)])
    resolved = GreedyItemAssignment(storage).solve([order]).resolved_orders
    assert [pick.in_store for pick in resolved[0].pick_positions] == [4, 4]
    assert _checker().orders_fit(resolved)


@pytest.mark.parametrize("box_can_mix_orders", [True, False])
@pytest.mark.parametrize(("article_id", "amount", "fits"), [(1, 1, False), (3, 2, True)])
def test_a_piece_has_to_fit_into_one_box(box_can_mix_orders, article_id, amount, fits):
    pick = PickPosition(order_number=1, article_id=article_id, amount=amount, pick_node=(1, 1), in_store=amount)
    assert _checker(box_can_mix_orders).orders_fit([WarehouseOrder(1, pick_positions=(pick,))]) == fits
