import pandas as pd
import pytest

from ware_ops_algos.algorithms import (
    ClarkAndWrightBatching, ClosestToDepotSeed, DueDateBatching, FifoBatching, LocalSearchBatching,
    MinDistanceSimilarity, NearestNeighbourhoodRouting, OrderNrFifoBatching, PickPosition,
    RandomBatching, SeedBatching, SwapNeighborhood, WarehouseOrder,
)
from ware_ops_algos.domain_models import Article, Articles, ArticleType, DimensionType, Location, PickCart

NODES = [(0, 0), (1, 1), (1, 2), (1, 3)]
DISTANCES = pd.DataFrame([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in NODES] for a in NODES])
DISTANCES.index = DISTANCES.columns = pd.Index(NODES, tupleize_cols=False)
ROUTING = dict(routing_class=NearestNeighbourhoodRouting, routing_class_kwargs=dict(
    start_node=(0, 0), end_node=(0, 0), closest_node_to_start=(0, 0), min_aisle_position=0,
    max_aisle_position=4, distance_matrix=DISTANCES, predecessor_matrix=None, picker=[],
    gen_tour=False, gen_item_sequence=False))
OPTIONS = {
    ClarkAndWrightBatching: ROUTING,
    SeedBatching: dict(seed_criterion=ClosestToDepotSeed(DISTANCES, (0, 0)),
                       similarity_measure=MinDistanceSimilarity(DISTANCES)),
    LocalSearchBatching: dict(**ROUTING, start_batching_class=FifoBatching, time_limit=1,
                              neighborhood_classes=[SwapNeighborhood]),
}


@pytest.mark.parametrize("batching", [
    OrderNrFifoBatching, FifoBatching, DueDateBatching, RandomBatching, ClarkAndWrightBatching,
    SeedBatching, LocalSearchBatching])
def test_an_order_larger_than_the_cart_is_an_error(batching):
    cart = PickCart(1, [5], [DimensionType.ITEMS], n_boxes=1, box_can_mix_orders=True)
    articles = Articles(ArticleType.STANDARD, [Article(1)])

    def solve(*amounts):
        orders = [WarehouseOrder(i, due_date=i, order_date=i, pick_positions=(
            PickPosition(i, 1, Location(NODES[i]), amount),)) for i, amount in enumerate(amounts, 1)]
        return batching(cart, articles, **OPTIONS.get(batching, {})).solve(orders).batches

    assert sorted(o.order_id for batch in solve(3, 5, 2) for o in batch.orders) == [1, 2, 3]
    with pytest.raises(RuntimeError, match="Order 2 does not fit on the cart"):
        solve(3, 6, 2)
