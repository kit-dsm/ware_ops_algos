from ware_ops_algos.algorithms import BatchObject, EDDScheduling, PickPosition, Route, WarehouseOrder
from ware_ops_algos.algorithms.scheduling.scheduling import build_jobs
from ware_ops_algos.domain_models import Location, Resource, Resources, ResourceType

FAST = Resource(id=0, speed=1.0, time_per_pick=1.0, tour_setup_time=0.0)
SLOW = Resource(id=1, speed=0.5, time_per_pick=10.0, tour_setup_time=0.0)


def _route(order_id, item_sequence):
    pick = PickPosition(order_number=order_id, article_id=1, location=Location((1, 1)), amount=1)
    order = WarehouseOrder(order_id, due_date=100, order_date=0, pick_positions=(pick,))
    return Route(distance=10, item_sequence=item_sequence, batch=BatchObject(order_id, [order]))


def test_a_tour_takes_the_time_of_the_picker_who_does_it():
    pickers = Resources(ResourceType.HUMAN, [FAST, SLOW])
    jobs = build_jobs([_route(1, [(1, 1)]), _route(2, [(1, 1)])], pickers, release_time=0)
    schedule = EDDScheduling(pickers).solve(jobs).jobs
    assert {entry.picker_id: entry.end_time for entry in schedule} == {0: 10 + 1, 1: 20 + 10}


def test_picks_take_time_without_an_item_sequence():
    pickers = Resources(ResourceType.HUMAN, [FAST])
    job, = build_jobs([_route(1, [])], pickers, release_time=0)
    assert job.n_picks == 1
    assert job.processing_time == 10 + 1
