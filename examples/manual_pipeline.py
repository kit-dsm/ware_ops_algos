"""Independent use of the same item-assignment, batching and routing interfaces."""

from model_domain import build_domain

from ware_ops_algos.algorithms import GreedyItemAssignment, OrderNrFifoBatching
from ware_ops_algos.algorithms.manual_pipeline import AssignmentBatchRoutePipeline
from ware_ops_algos.algorithms.routing.routing import SShapeRouting


def main() -> None:
    domain = build_domain()
    layout = domain.layout.layout_network
    picker = domain.resources.resources[0]

    def routing(_batch):
        return SShapeRouting(
            start_node=layout.start_node,
            end_node=layout.end_node,
            closest_node_to_start=layout.closest_node_to_start,
            min_aisle_position=layout.min_aisle_position,
            max_aisle_position=layout.max_aisle_position,
            distance_matrix=layout.distance_matrix,
            predecessor_matrix=layout.predecessor_matrix,
            picker=picker,
        )

    pipeline = AssignmentBatchRoutePipeline(
        GreedyItemAssignment(domain.storage),
        OrderNrFifoBatching(picker.pick_cart, domain.articles),
        routing,
    )
    result = pipeline.solve(domain.orders.orders)
    print(result.provenance)
    print(f"{len(result.routes)} routes, total distance {sum(route.distance for route in result.routes):.2f}")


if __name__ == "__main__":
    main()
