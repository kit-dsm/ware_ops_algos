import random

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchingSolution, BatchObject, WarehouseOrder,
)
from ware_ops_algos.algorithms.batching.batching import Batching
from ware_ops_algos.algorithms.batching.component_registry import ACCEPTANCE_CRITERIA
from ware_ops_algos.algorithms.batching.iterated_local_search_batching import IteratedLocalSearchBatching
from ware_ops_algos.algorithms.batching.local_search_batching import LocalSearchBatching
from ware_ops_algos.algorithms.batching.moves import ShiftNeighborhood, SwapNeighborhood
from ware_ops_algos.domain_models import PickCart
from ware_ops_algos.domain_models.resources.models import DimensionType


class TwoOrderCapacity:
    def orders_fit(self, orders):
        return len(orders) <= 2


ORDERS = [WarehouseOrder(order_id=index) for index in range(1, 7)]
TARGET = frozenset({frozenset({1, 2}), frozenset({3, 4}), frozenset({5, 6})})
START = frozenset({frozenset({1, 3}), frozenset({2, 5}), frozenset({4, 6})})


def _partition(batches):
    return frozenset(frozenset(order.order_id for order in batch.orders) for batch in batches)


def _swap_neighbours(partition):
    pairs = [sorted(pair) for pair in partition]
    for a in range(3):
        for b in range(a + 1, 3):
            for x in pairs[a]:
                for y in pairs[b]:
                    yield frozenset(
                        frozenset(o if o not in (x, y) else (y if o == x else x) for o in pair)
                        for pair in pairs)


def deceptive_cost(batches):
    """START is a local optimum for swaps; TARGET is the global one."""
    partition = _partition(batches)
    if partition == TARGET:
        return 0.0
    if partition == START:
        return 5.0
    return 10.0 if partition in set(_swap_neighbours(START)) else 7.0


class FixedStart(Batching):
    algo_name = "FixedStart"

    def _run(self, input_data):
        pairs = [sorted(pair) for pair in START]
        by_id = {order.order_id: order for order in input_data}
        return BatchingSolution(batches=[BatchObject(index, [by_id[i] for i in pair])
                                         for index, pair in enumerate(pairs)])


class NoRouting:
    algo_name = "NoRouting"

    def __init__(self, **kwargs):
        pass


def _search(cls=LocalSearchBatching, **kwargs):
    search = cls(
        pick_cart=PickCart(n_dimension=1, capacities=[1], dimensions=[DimensionType.ITEMS],
                           n_boxes=2, box_can_mix_orders=True),
        articles=None, routing_class=NoRouting, routing_class_kwargs={},
        start_batching_class=FixedStart, neighborhood_classes=[SwapNeighborhood],
        solution_cost_function=deceptive_cost, time_limit=0.5, **kwargs)
    for neighborhood in search.neighborhoods:
        neighborhood.capacity_checker = TwoOrderCapacity()
    return search


def test_descent_stays_in_local_optimum():
    assert _partition(_search().solve(list(ORDERS)).batches) == START


def test_iterated_local_search_escapes_local_optimum():
    search = _search(IteratedLocalSearchBatching, perturbation_strength=2, seed=1)
    assert _partition(search.solve(list(ORDERS)).batches) == TARGET
    assert "ILS2_Better" in search.algo_name


def test_random_moves_keep_orders_and_capacity():
    rng = random.Random(0)
    for neighborhood_class in (ShiftNeighborhood, SwapNeighborhood):
        move = neighborhood_class(TwoOrderCapacity(), lambda orders: 0)
        batches = [BatchObject(0, list(ORDERS[:2])), BatchObject(1, [ORDERS[2]]),
                   BatchObject(2, list(ORDERS[3:5])), BatchObject(3, [ORDERS[5]])]
        for _ in range(20):
            move.random_move(batches, rng)
            assert sorted(o.order_id for b in batches for o in b.orders) == list(range(1, 7))
            assert all(0 < len(b.orders) <= 2 for b in batches)


def test_acceptance_criteria():
    better, walk, threshold = (ACCEPTANCE_CRITERIA[name]() for name in
                               ("BETTER", "RANDOM_WALK", "THRESHOLD"))
    assert better(9, 10, 8) and not better(10, 10, 8)
    assert walk(12, 10, 8)
    assert threshold(100.5, 90, 100) and not threshold(102, 90, 100)
