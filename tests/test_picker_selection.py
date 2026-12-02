from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, Job, PickPosition, Route, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.scheduling import EDDScheduling
from ware_ops_algos.domain_models import Resource, Resources, ResourceType


def _job():
    order = WarehouseOrder(order_id=1, due_date=1000.0, order_date=0.0,
                           pick_positions=[PickPosition(
                               order_number=1, article_id=1, amount=1,
                               pick_node=(1, 0), in_store=1)])
    route = Route(distance=20.0, batch=BatchObject(0, [order]),
                  item_sequence=[(1, 0)])
    return Job(0, 0.0, 0.0, 1000.0, 1, route)


def test_picker_selection_changes_dispatch_without_changing_job_priority():
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, speed=0.4, time_per_pick=12,
                 tour_setup_time=120),
        Resource(id=2, speed=1.2, time_per_pick=5,
                 tour_setup_time=120),
    ])
    available = {1: 0.0, 2: 45.0}
    job = _job()
    choices = {
        rule: EDDScheduling(resources, available_from=available,
                            picker_selection=rule).solve([job]).jobs[0]
        for rule in ("earliest_free", "earliest_completion", "global_objective")
    }
    assert choices["earliest_free"].picker_id == 1
    assert choices["earliest_completion"].picker_id == 1
    assert choices["global_objective"].picker_id == 2
    assert choices["global_objective"].end_time > choices["earliest_completion"].end_time


def test_earliest_completion_uses_resource_specific_processing_time():
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, speed=0.4, time_per_pick=12,
                 tour_setup_time=120),
        Resource(id=2, speed=1.2, time_per_pick=5,
                 tour_setup_time=120),
    ])
    scheduled = EDDScheduling(resources, picker_selection="earliest_completion").solve(
        [_job()]).jobs[0]
    assert scheduled.picker_id == 2
