"""Two orders from the warehouse to the finished tour; see docs/source/warehouse_model.rst."""

from dataclasses import replace

import networkx as nx
from scipy.sparse.csgraph import floyd_warshall

from ware_ops_algos.algorithms import (
    EDDScheduling, FifoBatching, GreedyItemAssignment, SShapeRouting, build_jobs, check_solution,
)
from ware_ops_algos.domain_models import (
    Article, Articles, ArticleType, BaseWarehouseDomain, DimensionType, LayoutData, LayoutNetwork,
    LayoutParameters, LayoutType, Location, Order, OrderPosition, OrdersDomain, OrderType, PickCart,
    Resource, Resources, ResourceType, StorageLocations, StorageType,
)
from ware_ops_algos.domain_models.layout.graph_generators import (
    ShelfStorageGraphGenerator, distance_matrix_generator,
)


def main() -> dict:
    # [parameters]
    start = (1, -1)
    parameters = LayoutParameters(
        n_aisles=4, n_pick_locations=4, n_blocks=1,
        dist_aisle=1, dist_pick_locations=1,
        dist_bottom_to_pick_location=1, dist_top_to_pick_location=1,
        start_location=start, start_connection_point=(1, 0), dist_start=1,
        end_location=start, end_connection_point=(1, 0), dist_end=1,
    )
    # [network]
    generator = ShelfStorageGraphGenerator(
        **vars(parameters), dist_aisle_location=parameters.dist_bottom_to_pick_location)
    generator.populate_graph()
    graph = generator.G
    nodes = list(graph.nodes)
    _, predecessors = floyd_warshall(nx.to_scipy_sparse_array(graph), directed=False,
                                     return_predecessors=True)
    network = LayoutNetwork(
        graph=graph, node_list=nodes,
        distance_matrix=distance_matrix_generator(graph), predecessor_matrix=predecessors,
        start_node=start, end_node=start, closest_node_to_start=(1, 0),
        min_aisle_position=0, max_aisle_position=5,
    )
    layout = LayoutData(LayoutType.CONVENTIONAL, graph_data=parameters, layout_network=network)

    print(f"{network.distance_matrix.at[(2, 2), (3, 1)]:g} m")
    # [storage]
    shirt, mug = 1, 2
    storage = StorageLocations(StorageType.SCATTERED, locations=[
        Location(x=2, y=2, article_id=shirt, amount=3),
        Location(x=3, y=4, article_id=shirt, amount=2),
        Location(x=3, y=1, article_id=mug, amount=9),
    ])
    storage.build_article_location_mapping()

    for location in storage.get_locations_by_article_id(shirt):
        print(f"{location.amount} shirts at {(location.x, location.y)}")
    # [orders]
    orders = [
        Order(7, order_date=0, due_date=90, order_positions=[
            OrderPosition(7, shirt, amount=5, article_name="shirt"),
            OrderPosition(7, mug, amount=1, article_name="mug"),
        ]),
        Order(8, order_date=0, due_date=60, order_positions=[
            OrderPosition(8, mug, amount=2, article_name="mug"),
        ]),
    ]
    # [assignment]
    warehouse_orders = GreedyItemAssignment(storage).solve(orders).resolved_orders

    for order in warehouse_orders:
        for pick in order.pick_positions:
            print(f"order {order.order_id}: {pick.in_store} of {pick.amount} {pick.article_name} "
                  f"at {pick.pick_node}")
    # [picker]
    cart = PickCart(n_dimension=1, dimensions=[DimensionType.ITEMS], capacities=[6],
                    n_boxes=2, box_can_mix_orders=False)
    picker = Resource(id=0, speed=1, time_per_pick=5, tour_setup_time=10, pick_cart=cart)
    resources = Resources(ResourceType.HUMAN, [picker])
    # [batching]
    articles = Articles(ArticleType.STANDARD, [Article(shirt), Article(mug)])
    batches = FifoBatching(cart, articles).solve(warehouse_orders).batches

    for batch in batches:
        print(f"batch {batch.batch_id}: orders {[order.order_id for order in batch.orders]}")
    # [routing]
    router = SShapeRouting(
        start_node=network.start_node, end_node=network.end_node,
        closest_node_to_start=network.closest_node_to_start,
        min_aisle_position=network.min_aisle_position, max_aisle_position=network.max_aisle_position,
        distance_matrix=network.distance_matrix, predecessor_matrix=network.predecessor_matrix,
        node_to_idx={node: i for i, node in enumerate(nodes)}, idx_to_node=dict(enumerate(nodes)),
        picker=resources.resources, gen_tour=True, gen_item_sequence=True,
    )
    batch = batches[0]
    route = router.solve(batch.pick_positions).route
    route.batch = batch

    print(f"{route.distance:g} m, picks at {route.item_sequence}")
    # [scheduling]
    jobs = build_jobs([route], resources)
    schedule = EDDScheduling(resources).solve(jobs).jobs

    for entry in schedule:
        print(f"picker {entry.picker_id}: {entry.start_time:g} s to {entry.end_time:g} s, "
              f"on time: {entry.is_on_time}")
    # [check]
    domain = BaseWarehouseDomain(
        problem_class="OBSRP", objective="Distance", layout=layout, articles=articles,
        orders=OrdersDomain(OrderType.GENERAL_DEMAND, orders), resources=resources, storage=storage)
    check_solution(domain, [route], schedule)
    # [error]
    without_order_8 = replace(batch, orders=[order for order in batch.orders if order.order_id != 8])
    try:
        check_solution(domain, [replace(route, batch=without_order_8)])
    except ValueError as error:
        print(error)
    # [end]
    return dict(network=network, storage=storage, orders=orders, warehouse_orders=warehouse_orders,
                picker=picker, route=route, schedule=schedule)


if __name__ == "__main__":
    main()
