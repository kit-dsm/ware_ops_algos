"""Residual batching of unstarted, revisable orders."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchingSolution,
    BatchObject,
    WarehouseOrder,
)
from ware_ops_algos.algorithms.batching.batching_utils import CapacityChecker
from ware_ops_algos.domain_models.articles.models import Articles
from ware_ops_algos.domain_models.datacards import DataCard, datacard_for_decision
from ware_ops_algos.domain_models.resources.models import PickCart
from ware_ops_algos.operational.model import (
    Commitments,
    DecisionKey,
    OperationalState,
    PlanRevision,
    adopt_revision,
)


@dataclass(frozen=True)
class PreparedBatching:
    method_input: tuple[WarehouseOrder, ...]
    preserved: tuple[BatchObject, ...]
    replaced_batch_ids: frozenset[int]
    data_card: DataCard
    required_capabilities: dict[str, object]
    base_plan_version: int
    commitments: Commitments


class ResidualBatchingBinding:
    """Preserve frozen batches and run an ordinary batcher on other orders.

    Active tours are outside this reduction: they require a tour-aware binding.
    Cart feasibility is checked through the existing ``CapacityChecker`` both
    before and after the ordinary algorithm runs.
    """

    problem_class = "batching"

    def __init__(self, base_card: DataCard, cart: PickCart, articles: Articles):
        self.base_card = base_card
        self.capacity = CapacityChecker(cart, articles)

    def prepare(self, state: OperationalState, orders: list[WarehouseOrder],
                frozen_batch_ids: frozenset[int],
                commitments: Commitments) -> PreparedBatching:
        if state.execution.active_origins or state.execution.occupied_bins:
            raise ValueError("Active carts require a tour-aware batching binding")
        if len({order.order_id for order in orders}) != len(orders):
            raise ValueError("Available orders must have unique IDs")
        known = {work.order_id for work in state.work.obligations.values()}
        if any(order.order_id not in known for order in orders):
            raise ValueError("Available order has no stable work obligation")
        previous = state.plan.batches
        if not frozen_batch_ids <= previous.keys():
            raise ValueError("Cannot freeze an unknown batch")
        preserved = tuple(previous[batch_id] for batch_id in sorted(frozen_batch_ids))
        preserved_order_ids = {order.order_id for batch in preserved for order in batch.orders}
        picked = {work.order_id for work in state.work.obligations.values()
                  if work.picked_quantity}
        if not picked <= preserved_order_ids:
            raise ValueError("Physically picked orders must remain in frozen batches")
        available_ids = {order.order_id for order in orders}
        revisable_old = {order.order_id for batch_id, batch in previous.items()
                         if batch_id not in frozen_batch_ids for order in batch.orders}
        if not revisable_old <= available_ids:
            raise ValueError("An old revisable order is absent from residual input")
        if any(not self.capacity.orders_fit(batch.orders) for batch in preserved):
            raise ValueError("A preserved batch exceeds the cart capacity")

        residual = tuple(order for order in orders
                         if order.order_id not in preserved_order_ids)
        card = datacard_for_decision(self.base_card, state, commitments)
        features = dict(card.operational["features"])
        features["has_frozen_batches"] = False
        card = replace(card, problem_class=self.problem_class,
                       operational={"type": "residual", "features": features})
        return PreparedBatching(residual, preserved,
                                frozenset(previous.keys() - frozen_batch_ids),
                                card, {}, state.plan_version, commitments)

    def propose(self, state: OperationalState, prepared: PreparedBatching,
                solution: BatchingSolution) -> PlanRevision:
        expected = {order.order_id for order in prepared.method_input}
        actual = [order.order_id for batch in solution.batches for order in batch.orders]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError("Residual batches must cover each revisable order once")
        if any(not self.capacity.orders_fit(batch.orders) for batch in solution.batches):
            raise ValueError("Residual batch exceeds cart capacity")
        next_id = max(state.plan.batches.keys(), default=-1) + 1
        replacements = {batch_id: None for batch_id in prepared.replaced_batch_ids}
        updates = {}
        for offset, batch in enumerate(solution.batches):
            batch_id = next_id + offset
            replacements[batch_id] = replace(batch, batch_id=batch_id)
            for order in batch.orders:
                updates[DecisionKey("order_batch", order.order_id)] = batch_id
        return PlanRevision(prepared.base_plan_version, updates,
                            batches=replacements)

    def complete(self, state: OperationalState, prepared: PreparedBatching,
                 solution: BatchingSolution) -> OperationalState:
        return adopt_revision(state, self.propose(state, prepared, solution),
                              prepared.commitments)
