"""Existing OrderNrFifoBatching solves only uncommitted order work."""

import pytest

from ware_ops_algos.algorithms.algorithm_interfaces import BatchObject, WarehouseOrder
from ware_ops_algos.algorithms.batching.batching import OrderNrFifoBatching
from ware_ops_algos.bindings.batching import ResidualBatchingBinding
from ware_ops_algos.domain_models.articles.models import Articles, ArticleType
from ware_ops_algos.domain_models.datacards import DataCard
from ware_ops_algos.domain_models.resources.models import DimensionType, PickCart
from ware_ops_algos.operational.model import (
    Assignment,
    Commitments,
    DecisionKey,
    ExecutionState,
    OperationalPlan,
    OperationalState,
    WorkObligation,
    WorkState,
)


def _case(picked=0):
    orders = [WarehouseOrder(i) for i in (1, 2, 3)]
    cart = PickCart(n_dimension=1, capacities=[1], dimensions=[DimensionType.ORDERS],
                    n_boxes=2, box_can_mix_orders=False)
    articles = Articles(ArticleType.STANDARD, [])
    batches = {0: BatchObject(0, [orders[0]]), 1: BatchObject(1, [orders[1]])}
    work = {str(i): WorkObligation(str(i), i, 1, 2, picked if i == 1 else 0)
            for i in (1, 2, 3)}
    state = OperationalState(
        time=5, version=1, plan_version=2, work=WorkState(work),
        execution=ExecutionState(batch_order_capacity=2),
        plan=OperationalPlan(
            decisions={DecisionKey("order_batch", 1): 0,
                       DecisionKey("order_batch", 2): 1,
                       DecisionKey("order_batch", 3): Assignment.UNASSIGNED},
            batches=batches,
        ),
    )
    empty = {"type": "any", "features": {}}
    card = DataCard("batch", "batching", "Distance", empty, empty,
                    {"type": "any", "features": {"order_id": True}},
                    {"type": "human", "features": {"capacities": True,
                                                      "dimensions_type": True}},
                    empty, empty)
    return orders, cart, articles, state, card


def test_frozen_batch_is_excluded_and_full_plan_is_recombined():
    orders, cart, articles, state, card = _case(picked=1)
    commitments = Commitments(fixed={DecisionKey("order_batch", 1): 0})
    binding = ResidualBatchingBinding(card, cart, articles)
    prepared = binding.prepare(state, orders, frozenset({0}), commitments)
    assert [order.order_id for order in prepared.method_input] == [2, 3]
    assert [batch.batch_id for batch in prepared.preserved] == [0]
    solution = OrderNrFifoBatching(cart, articles).solve(list(prepared.method_input))
    adopted = binding.complete(state, prepared, solution)
    assert adopted.plan.batches[0] is state.plan.batches[0]
    assert {order.order_id for batch in adopted.plan.batches.values()
            for order in batch.orders} == {1, 2, 3}
    assert adopted.plan.decisions[DecisionKey("order_batch", 1)] == 0
    assert adopted.plan.decisions[DecisionKey("order_batch", 2)] == 2
    assert adopted.work.obligations["1"].picked_quantity == 1


def test_unfrozen_picked_work_and_missing_residual_order_are_rejected():
    orders, cart, articles, state, card = _case(picked=1)
    binding = ResidualBatchingBinding(card, cart, articles)
    with pytest.raises(ValueError, match="Physically picked"):
        binding.prepare(state, orders, frozenset(), Commitments())
    with pytest.raises(ValueError, match="absent from residual"):
        binding.prepare(state, [orders[0], orders[2]], frozenset({0}),
                        Commitments())


def test_oversized_order_cannot_be_silently_dropped():
    orders, cart, articles, state, card = _case()
    cart.n_boxes = 0
    binding = ResidualBatchingBinding(card, cart, articles)
    prepared = binding.prepare(state, orders, frozenset(), Commitments())
    solution = OrderNrFifoBatching(cart, articles).solve(list(prepared.method_input))
    with pytest.raises(ValueError, match="cover each revisable"):
        binding.propose(state, prepared, solution)
