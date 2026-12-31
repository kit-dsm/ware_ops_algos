import pytest

from ware_ops_algos.algorithms import (
    BatchObject, EDDScheduling, FIFOScheduling, LPTScheduling, PickPosition, Route, SPTScheduling, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import DimensionType, Location, PickCart, Resource, Resources, ResourceType

FAST = Resource(resource_id=0, speed=1.0, time_per_pick=1.0, tour_setup_time=0.0)
SLOW = Resource(resource_id=1, speed=0.5, time_per_pick=10.0, tour_setup_time=0.0)


def _route(order_id, item_sequence, distance=10):
    pick = PickPosition(order_number=order_id, article_id=1, location=Location((1, 1)), amount=1)
    order = WarehouseOrder(order_id, due_date=100, order_date=0, pick_positions=(pick,))
    return Route(distance=distance, item_sequence=item_sequence, batch=BatchObject(order_id, [order]))


def test_a_tour_takes_the_time_of_the_picker_who_does_it():
    pickers = Resources(ResourceType.HUMAN, [FAST, SLOW])
    jobs = build_jobs([_route(1, [(1, 1)]), _route(2, [(1, 1)])], release_time=0)
    schedule = EDDScheduling(pickers).solve(jobs).jobs
    assert {entry.resource_id: entry.end_time for entry in schedule} == {0: 10 + 1, 1: 20 + 10}


def test_picks_take_time_without_an_item_sequence():
    pickers = Resources(ResourceType.HUMAN, [FAST])
    job, = build_jobs([_route(1, [])], release_time=0)
    assert job.n_picks == 1
    assert FAST.tour_time(job.route) == 10 + 1


@pytest.mark.parametrize(("rule", "first", "second"), [(SPTScheduling, 1, 2), (LPTScheduling, 2, 1)])
def test_priorities_use_the_times_of_the_picker_who_is_free(rule, first, second):
    # Tour 1 is long with one pick, tour 2 is short with four picks. A slow walker needs more time for
    # tour 1, a slow picker needs more time for tour 2.
    routes = [_route(1, [(1, 1)], distance=40), _route(2, [(1, 1)] * 4, distance=10)]
    slow_picker = Resource(0, speed=10, time_per_pick=10, tour_setup_time=0)
    slow_walker = Resource(1, speed=1, time_per_pick=1, tour_setup_time=0)

    def order(*pickers):
        return [entry.job.route.batch.batch_id for entry in
                rule(Resources(ResourceType.HUMAN, list(pickers))).solve(build_jobs(routes)).jobs]

    assert order(slow_picker) == [first, second]
    assert order(slow_walker) == [second, first]


def test_the_second_picker_uses_their_own_times():
    # Picker 0 takes tour 1. Of the other two, tour 2 is shorter for picker 0 and tour 3 for picker 1.
    routes = [_route(1, [(1, 1)], distance=10), _route(2, [(1, 1)], distance=100),
              _route(3, [(1, 1)] * 4, distance=10)]
    pickers = Resources(ResourceType.HUMAN, [
        Resource(0, speed=10, time_per_pick=10, tour_setup_time=0),
        Resource(1, speed=1, time_per_pick=1, tour_setup_time=0)])
    first, second, third = SPTScheduling(pickers).solve(build_jobs(routes)).jobs
    assert [(entry.job.job_id, entry.resource_id, entry.processing_time) for entry in (first, second, third)] \
        == [(0, 0, 11), (2, 1, 14), (1, 0, 20)]
    assert (third.start_time, third.end_time) == (11, 31)


@pytest.mark.parametrize("name", ["speed", "time_per_pick", "tour_setup_time"])
def test_a_missing_value_is_an_error_that_names_it(name):
    values = dict(speed=1, time_per_pick=1, tour_setup_time=0)
    del values[name]
    scheduler = FIFOScheduling(Resources(ResourceType.HUMAN, [FAST, Resource(3, **values)]))
    with pytest.raises(RuntimeError, match=f"Resource 3 needs .*'{name}'"):
        scheduler.solve(build_jobs([_route(1, [(1, 1)])]))


def test_all_pickers_have_the_same_cart():
    small, large = (PickCart([DimensionType.ITEMS], [capacity]) for capacity in (5, 6))
    same = PickCart([DimensionType.ITEMS], [5])
    pickers = [Resource(0, pick_cart=small), Resource(1, pick_cart=same)]
    assert Resources(ResourceType.HUMAN, pickers).pick_cart == small
    with pytest.raises(ValueError, match="the pickers have different carts"):
        Resources(ResourceType.HUMAN, [Resource(0, pick_cart=small), Resource(1, pick_cart=large)]).pick_cart


def test_every_dimension_of_a_cart_has_a_capacity():
    dimensions = [DimensionType.ITEMS, DimensionType.WEIGHT]
    assert PickCart(dimensions, [5, 10]).n_dimension == 2
    for capacities in ([5], [5, 10, 15]):
        with pytest.raises(ValueError, match=f"the cart has 2 dimensions, but {len(capacities)} capacities"):
            PickCart(dimensions, capacities)


def test_two_resources_with_the_same_identifier_are_an_error():
    with pytest.raises(ValueError, match="two resources have the resource_id 1"):
        Resources(ResourceType.HUMAN, [Resource(1), Resource(2), Resource(1)])
