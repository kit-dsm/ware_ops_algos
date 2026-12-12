"""Wait-k releases the first batch at k orders and the full batches behind it."""

from ware_ops_algos.algorithms import (
    BatchObject, Job, OrderCountWaiting, PickPosition, Route, ScheduledJob,
    WaitingInput, WarehouseOrder,
)
from ware_ops_algos.domain_models import PickCart, Resource


def _job(order_ids, start):
    orders = [WarehouseOrder(order_id=o, order_date=0,
                             pick_positions=(PickPosition(o, 1, 1, (1, 1), 1),))
              for o in order_ids]
    batch = BatchObject(order_ids[0], orders)
    route = Route(distance=4, batch=batch)
    return ScheduledJob(Job(order_ids[0], 5, 0, 100, 1, route=route, batch=batch),
                        picker_id=0, start_time=start, end_time=start + 5)


def _input(jobs, closed=False, mix=False):
    picker = Resource(id=0, speed=1, time_per_pick=1, tour_setup_time=0,
                      pick_cart=PickCart(n_boxes=4, box_can_mix_orders=mix))
    return WaitingInput(candidates=tuple(jobs), current_time=0, input_closed=closed,
                        picker=picker, layout=None, information=None)


def test_a_partial_batch_behind_full_ones_stays_open():
    jobs = (_job([1, 2, 3, 4], 0), _job([5, 6, 7, 8], 5), _job([9], 10))
    for k in (1, 2, 4):
        result = OrderCountWaiting(k).solve(_input(jobs))
        assert result.action == "release"
        assert result.jobs == jobs[:2]


def test_the_first_batch_starts_at_k_orders_and_waits_below():
    assert OrderCountWaiting(2).solve(_input([_job([1, 2], 0)])).action == "release"
    result = OrderCountWaiting(3).solve(_input([_job([1, 2], 0)]))
    assert result.action == "wait" and len(result.jobs) == 1


def test_a_closed_input_releases_every_batch():
    jobs = (_job([1, 2, 3, 4], 0), _job([5], 5))
    assert OrderCountWaiting(4).solve(_input(jobs, closed=True)).jobs == jobs


def test_a_mixing_cart_releases_only_the_first_batch():
    jobs = (_job([1, 2, 3, 4], 0), _job([5, 6, 7, 8], 5))
    assert OrderCountWaiting(1).solve(_input(jobs, mix=True)).jobs == jobs[:1]
