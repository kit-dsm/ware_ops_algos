"""Small standalone composition of the existing typed algorithm interfaces."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from ware_ops_algos.algorithms.algorithm_interfaces import (
    Algorithm, BatchingSolution, BatchObject, CombinedRoutingSolution,
    ItemAssignmentSolution, RoutingSolution,
)


class AssignmentBatchRoutePipeline(Algorithm[list, CombinedRoutingSolution]):
    """Compose already configured algorithms; CoSy remains the pipeline searcher.

    The routing factory creates a fresh solver for each batch, as routing
    algorithms commonly hold a mutable route while solving.
    """

    algo_name = "AssignmentBatchRoutePipeline"

    def __init__(self, item_assignment: Algorithm, batching: Algorithm,
                 routing_factory: Callable[[BatchObject], Algorithm]):
        super().__init__()
        self.item_assignment = item_assignment
        self.batching = batching
        self.routing_factory = routing_factory

    def _run(self, orders: list) -> CombinedRoutingSolution:
        assignment = self.item_assignment.solve(orders)
        if not isinstance(assignment, ItemAssignmentSolution):
            raise TypeError("Item assignment must return ItemAssignmentSolution")
        batched = self.batching.solve(assignment.resolved_orders)
        if not isinstance(batched, BatchingSolution):
            raise TypeError("Batching must return BatchingSolution")

        expected = Counter(order.order_id for order in assignment.resolved_orders)
        actual = Counter(order.order_id for batch in batched.batches for order in batch.orders)
        if expected != actual:
            raise ValueError("Batching lost or duplicated an order")
        if len({batch.batch_id for batch in batched.batches}) != len(batched.batches):
            raise ValueError("Batch IDs must be unique")

        routes = []
        components = [assignment.algo_name, batched.algo_name]
        for batch in batched.batches:
            routed = self.routing_factory(batch).solve(batch.pick_positions)
            if not isinstance(routed, RoutingSolution):
                raise TypeError("Routing must return RoutingSolution")
            if routed.route.batch is not None and routed.route.batch is not batch:
                raise ValueError("Routing returned a route for another batch")
            routed.route.batch = batch
            routes.append(routed.route)
            components.append(routed.algo_name)

        return CombinedRoutingSolution(
            algo_name=self.algo_name,
            routes=routes,
            provenance={"components": components,
                        "batch_ids": [batch.batch_id for batch in batched.batches]},
        )
