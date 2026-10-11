"""Frozen jobs are preserved outside the unchanged SPT solver input."""

from dataclasses import replace

import pytest

from ware_ops_algos.algorithms.algorithm_cards import load_packaged_algo_cards
from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, Job, Route, ScheduledJob, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.constrained import (
    ConstrainedEnumerativeScheduling,
)
from ware_ops_algos.algorithms.scheduling.scheduling import SPTScheduling, build_jobs
from ware_ops_algos.bindings.scheduling import NativeScheduleBinding, ResidualSPTBinding
from ware_ops_algos.domain_algo_mapper.domain_algo_mapper import DomainAlgorithmMapper
from ware_ops_algos.domain_models.datacards import DataCard
from ware_ops_algos.domain_models.resources.models import (
    Resource,
    Resources,
    ResourceType,
)
from ware_ops_algos.operational.model import (
    Commitments,
    DecisionKey,
    ExecutionState,
    OperationalPlan,
    OperationalState,
    WorkState,
    freeze_schedule,
)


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
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, tour_setup_time=0), Resource(id=2, tour_setup_time=0),
    ])
    decisions = {}
    for scheduled in old:
        decisions[DecisionKey("job_start", scheduled.job.job_id)] = scheduled.start_time
        decisions[DecisionKey("job_picker", scheduled.job.job_id)] = scheduled.picker_id
    state = OperationalState(
        time=5, version=1, plan_version=2, work=WorkState({}),
        execution=ExecutionState(resource_busy_until={1: 14, 2: 12}),
        plan=OperationalPlan(decisions=decisions,
                             scheduled_jobs={entry.job.job_id: entry for entry in old}),
    )
    empty = {"type": "any", "features": {}}
    card = DataCard("schedule", "scheduling", "TotalTardiness", empty, empty,
                    {"type": "any", "features": {"order_date": True}},
                    {"type": "human", "features": {"speed": True,
                                                      "time_per_pick": True}},
                    empty, empty)
    commitments = freeze_schedule(old, now=5, lock_start_within=7,
                                  forbid_new_start_within=7,
                                  lock_picker_within=7)
    return jobs, old, resources, state, card, commitments


def test_residual_spt_preserves_jobs_and_uses_actual_algorithm():
    jobs, old, resources, state, card, commitments = _case()
    binding = ResidualSPTBinding(card)
    prepared = binding.prepare(state, jobs, commitments)
    assert {job.job_id for job in prepared.method_input} == {5, 6}
    assert {entry.job.job_id for entry in prepared.preserved} == {1, 2, 3, 4}
    assert prepared.safe_start == 14
    assert not prepared.required_capabilities
    assert prepared.data_card.operational["features"]["has_frozen_schedule"] is False

    cards = {card.algo_name: card for card in load_packaged_algo_cards()}
    applicable = DomainAlgorithmMapper({}).filter(
        [cards["SPTScheduler"]], prepared.data_card,
        required_capabilities=prepared.required_capabilities,
    )
    assert [card.algo_name for card in applicable] == ["SPTScheduler"]

    solution = SPTScheduling(resources).solve(list(prepared.method_input))
    adopted = binding.complete(state, prepared, solution)
    assert len(adopted.plan.scheduled_jobs) == 6
    for frozen in prepared.preserved:
        assert adopted.plan.scheduled_jobs[frozen.job.job_id] is frozen
    assert all(entry.start_time >= 14 for entry in solution.jobs)
    assert sum(entry.tardiness for entry in adopted.plan.scheduled_jobs.values()) == 4

    native = ConstrainedEnumerativeScheduling(resources, old, commitments).solve(jobs)
    assert native.provenance["total_tardiness"] == 2
    native_binding = NativeScheduleBinding(card)
    native_prepared = native_binding.prepare(state, jobs, commitments)
    native_cards = DomainAlgorithmMapper({}).filter(
        [cards["SPTScheduler"], cards["ConstrainedEnumerativeScheduling"]],
        native_prepared.data_card,
        required_capabilities=native_prepared.required_capabilities,
    )
    assert [candidate.algo_name for candidate in native_cards] == [
        "ConstrainedEnumerativeScheduling"]
    native_adopted = native_binding.complete(state, native_prepared, native)
    assert len(native_adopted.plan.scheduled_jobs) == 6
    assert sum(entry.tardiness for entry in native_adopted.plan.scheduled_jobs.values()) == 2


def test_external_picker_busy_time_restricts_residual_input():
    jobs, _, _, state, card, commitments = _case()
    state = replace(state, execution=replace(
        state.execution, resource_busy_until={1: 20, 2: 12}))
    prepared = ResidualSPTBinding(card).prepare(state, jobs, commitments)
    assert prepared.safe_start == 20
    assert all(job.release_time >= 20 for job in prepared.method_input)


def test_picker_only_freeze_is_rejected_as_unsound():
    jobs, _, _, state, card, _ = _case()
    commitments = Commitments(fixed={DecisionKey("job_picker", 5): 1})
    with pytest.raises(ValueError, match="Picker-only"):
        ResidualSPTBinding(card).prepare(state, jobs, commitments)


def test_solution_must_cover_exact_residual_job_set():
    jobs, _, resources, state, card, commitments = _case()
    binding = ResidualSPTBinding(card)
    prepared = binding.prepare(state, jobs, commitments)
    incomplete = SPTScheduling(resources).solve(list(prepared.method_input[:1]))
    with pytest.raises(ValueError, match="each revisable job once"):
        binding.propose(prepared, incomplete)


def test_build_jobs_keeps_batch_identity_when_routes_are_reordered():
    resources = Resources(ResourceType.HUMAN, [
        Resource(id=1, speed=1, time_per_pick=1, tour_setup_time=0),
    ])
    routes = [Route(distance=distance, batch=BatchObject(batch_id, [
        WarehouseOrder(order_id=batch_id, due_date=30, order_date=0),
    ]), item_sequence=[(1, 1)])
              for batch_id, distance in [(42, 5), (17, 7)]]
    first = build_jobs(routes, resources)
    reordered = build_jobs(list(reversed(routes)), resources)
    assert {job.job_id: job.route for job in first} == {
        job.job_id: job.route for job in reordered}
    assert [job.job_id for job in first] == [42, 17]
    with pytest.raises(ValueError, match="unique batch IDs"):
        build_jobs([routes[0], routes[0]], resources)
    with pytest.raises(ValueError, match="stable ID"):
        build_jobs([Route(distance=1, item_sequence=[])], resources)
