from types import SimpleNamespace

from ware_ops_algos.algorithms.scheduling.scheduling import _processing_time


def test_processing_time_counts_units_across_pick_positions():
    route = SimpleNamespace(
        distance=20, item_sequence=[(1, 0), (2, 0)],
        batch=SimpleNamespace(pick_positions=[
            SimpleNamespace(in_store=3), SimpleNamespace(in_store=2),
        ]),
    )
    picker = SimpleNamespace(id=1, speed=2, time_per_pick=5)
    assert _processing_time(route, picker) == 35
