from ware_ops_algos.algorithms.algorithm_interfaces import Job, ScheduledJob
from ware_ops_algos.algorithms.scheduling.constrained import ConstrainedEnumerativeScheduling
from ware_ops_algos.domain_models import Resource, Resources, ResourceType
from ware_ops_algos.domain_models.operational import DecisionKey, freeze_schedule


def _case():
    jobs = [Job(i, processing_time=duration, release_time=release,
                due_date=due, n_picks=1)
            for i, duration, release, due in [
                (1, 8, 0, 15), (2, 5, 0, 10), (3, 6, 0, 30),
                (4, 7, 0, 25), (5, 4, 10, 18), (6, 4, 6, 14),
            ]]
    old = [ScheduledJob(jobs[i - 1], picker, start,
                        start + jobs[i - 1].processing_time)
           for i, picker, start in [(1, 1, 0), (2, 2, 0), (3, 1, 8),
                                    (4, 2, 5), (5, 1, 14)]]
    resources = Resources(tpe=ResourceType.HUMAN,
                          resources=[Resource(id=1), Resource(id=2)])
    return jobs, old, resources


def _assert_no_overlaps(solution):
    for picker_id in (1, 2):
        jobs = sorted((job for job in solution.jobs if job.picker_id == picker_id),
                      key=lambda job: job.start_time)
        assert all(left.end_time <= right.start_time
                   for left, right in zip(jobs, jobs[1:]))


def test_frozen_schedule_is_feasible_and_preserves_old_assignments():
    jobs, old, resources = _case()
    commitments = freeze_schedule(old, now=5, lock_start_within=7,
                                  forbid_new_start_within=7,
                                  lock_picker_within=9)
    solution = ConstrainedEnumerativeScheduling(resources, old, commitments).solve(jobs)
    assert len(solution.jobs) == 6
    assert solution.provenance["feasible_candidates"] > 1
    _assert_no_overlaps(solution)
    by_id = {entry.job.job_id: entry for entry in solution.jobs}
    for entry in old:
        key = DecisionKey("job_start", entry.job.job_id)
        if key in commitments.fixed:
            assert by_id[entry.job.job_id].start_time == entry.start_time
            assert by_id[entry.job.job_id].picker_id == entry.picker_id
    assert by_id[6].start_time >= 12


def test_freeze_changes_objective():
    jobs, old, resources = _case()
    unrestricted = ConstrainedEnumerativeScheduling(resources).solve(jobs)
    frozen = ConstrainedEnumerativeScheduling(
        resources, old,
        freeze_schedule(old, now=5, lock_start_within=7,
                        forbid_new_start_within=7, lock_picker_within=9),
    ).solve(jobs)
    assert unrestricted.provenance["total_tardiness"] == 0
    assert frozen.provenance["total_tardiness"] == 2
