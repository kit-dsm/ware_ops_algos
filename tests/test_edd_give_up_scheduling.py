"""EDD that gives up on jobs it cannot finish on time (Moore and Hodgson)."""

from ware_ops_algos.algorithms.algorithm_interfaces import Job
from ware_ops_algos.algorithms.scheduling.scheduling import (
    EDDGiveUpScheduling, EDDScheduling,
)
from ware_ops_algos.domain_models import Resource, Resources, ResourceType


def _picker(picker_id=0):
    return Resource(id=picker_id, speed=1.0, time_per_pick=0.0, tour_setup_time=0.0)


def _jobs(times_and_due):
    return [Job(job_id=i, processing_time=p, release_time=0.0, due_date=d, n_picks=1,
                timed_with=(1.0, 0.0, None))
            for i, (p, d) in enumerate(times_and_due)]


def _late(solution):
    return sum(job.end_time > job.job.due_date for job in solution.jobs)


def test_equals_edd_when_nothing_is_late():
    jobs = _jobs([(10, 50), (10, 20), (10, 40)])
    resources = Resources(ResourceType.HUMAN, [_picker()])
    edd = EDDScheduling(resources).solve(jobs)
    give_up = EDDGiveUpScheduling(resources).solve(jobs)
    assert [j.job.job_id for j in give_up.jobs] == [j.job.job_id for j in edd.jobs]


def test_one_long_job_given_up_saves_two():
    # EDD: 0 (ends 30, due 25: late), 1 (40, due 35: late), 2 (50, due 45: late).
    # Giving up job 0 keeps 1 and 2 on time.
    jobs = _jobs([(30, 25), (10, 35), (10, 45)])
    resources = Resources(ResourceType.HUMAN, [_picker()])
    assert _late(EDDScheduling(resources).solve(jobs)) == 3
    solution = EDDGiveUpScheduling(resources).solve(jobs)
    assert [j.job.job_id for j in solution.jobs] == [1, 2, 0]
    assert _late(solution) == 1


def test_parallel_pickers_and_availability():
    jobs = _jobs([(30, 25), (10, 15), (10, 25), (10, 35)])
    resources = Resources(ResourceType.HUMAN, [_picker(0), _picker(1)])
    available = {0: 0.0, 1: 5.0}
    edd = EDDScheduling(resources, available_from=available).solve(jobs)
    give_up = EDDGiveUpScheduling(resources, available_from=available).solve(jobs)
    assert _late(give_up) <= _late(edd)
    assert sorted(j.job.job_id for j in give_up.jobs) == [0, 1, 2, 3]
