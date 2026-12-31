import pytest
from example_warehouse import Warehouse

from ware_ops_algos.algorithms import CombinedBatchingRouting, GreedyItemAssignment, PickPosition, WarehouseOrder
from ware_ops_algos.algorithms.batching.batching_utils import CapacityChecker
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, DimensionType, Location, Order, OrderPosition, PickCart,
    Stock, StorageLocations, StorageType,
)

ARTICLES = Articles(ArticleType.STANDARD, [Article(1, weight=7), Article(2, weight=1), Article(3, weight=4)])


def _checker(box_can_mix_orders=True):
    """Two boxes of 5 kg."""
    return CapacityChecker(PickCart(
        dimensions_type=[DimensionType.WEIGHT], capacities=[5], n_boxes=2,
        box_can_mix_orders=box_can_mix_orders), ARTICLES)


def test_an_article_from_two_locations_is_weighed_once():
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location((1, y)), article_id=2, amount=4) for y in (1, 2)])
    order = Order(order_id=1, order_positions=[OrderPosition(order_id=1, article_id=2, amount=8)])
    resolved = GreedyItemAssignment(storage).solve([order]).warehouse_orders
    assert [pick.amount for pick in resolved[0].pick_positions] == [4, 4]
    assert _checker().orders_fit(resolved)


@pytest.mark.parametrize("box_can_mix_orders", [True, False])
@pytest.mark.parametrize(("article_id", "amount", "fits"), [(1, 1, False), (3, 2, True)])
def test_a_piece_has_to_fit_into_one_box(box_can_mix_orders, article_id, amount, fits):
    pick = PickPosition(order_id=1, article_id=article_id, location=Location((1, 1)), amount=amount)
    assert _checker(box_can_mix_orders).orders_fit([WarehouseOrder(1, pick_positions=(pick,))]) == fits


@pytest.mark.parametrize(("cart", "message"), [
    (PickCart([DimensionType.WEIGHT], [5]), r"measured in items only, not in \['weight'\]"),
    (PickCart([DimensionType.ITEMS, DimensionType.WEIGHT], [5, 9]), r"items only, not in \['items', 'weight'\]"),
    (PickCart([DimensionType.ITEMS], [5], n_boxes=2, box_can_mix_orders=False), "has 2 boxes for one order each"),
])
def test_the_combined_method_names_a_cart_that_it_cannot_use(cart, message):
    with pytest.raises(ValueError, match=message):
        CombinedBatchingRouting(Warehouse(2, 3).layout, cart)


def test_the_combined_method_uses_all_boxes_that_orders_can_share():
    orders = [WarehouseOrder(i, pick_positions=(PickPosition(i, i, Location((1, 2)), 3),)) for i in range(2)]
    for n_boxes, tours in ((1, 2), (2, 1)):
        cart = PickCart([DimensionType.ITEMS], [3], n_boxes=n_boxes)
        assert len(CombinedBatchingRouting(Warehouse(2, 3).layout, cart).solve(orders).routes) == tours
