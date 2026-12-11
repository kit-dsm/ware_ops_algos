from ware_ops_algos.algorithms.algorithm_interfaces import BatchObject, WarehouseOrder
from ware_ops_algos.algorithms.batching.moves import ShiftNeighborhood, SwapNeighborhood


class TwoOrderCapacity:
    def orders_fit(self, orders):
        return len(orders) <= 2


def _batches():
    orders = [WarehouseOrder(order_id=index) for index in range(1, 5)]
    return [BatchObject(0, orders[:2]), BatchObject(1, orders[2:])]


def test_swap_can_use_whole_solution_cost():
    batches = _batches()
    def objective(candidate):
        return 0 if {order.order_id for order in candidate[0].orders} == {1, 3} else 10
    move = SwapNeighborhood(TwoOrderCapacity(), lambda orders: 0,
                            solution_cost_function=objective)
    improved, changed = move.improve(batches, lambda: False)
    assert changed
    assert len(improved) == 2
    assert objective(improved) == 0

