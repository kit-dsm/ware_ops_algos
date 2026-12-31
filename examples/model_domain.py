from ware_ops_algos.domain_models import (
    Article,
    Articles,
    ArticleType,
    BaseWarehouseDomain,
    DimensionType,
    LayoutData,
    LayoutNetwork,
    LayoutParameters,
    LayoutType,
    Location,
    Order,
    OrderPosition,
    OrdersDomain,
    OrderType,
    PickCart,
    Resource,
    Resources,
    ResourceType,
    Stock,
    StorageLocations,
    StorageType,
    WarehouseInfo,
    WarehouseInfoType,
)


def build_domain() -> BaseWarehouseDomain:
    layout_parameters = LayoutParameters(
        n_aisles=2,
        n_pick_locations=4,
        n_blocks=1,
        dist_top_to_pick_location=1,
        dist_bottom_to_pick_location=1,
        dist_pick_locations=1,
        dist_aisle=2,
        min_aisle_position=0,
        max_aisle_position=5,
    )
    layout_network = LayoutNetwork.from_parameters(
        layout_parameters,
        start_node=(0, 0),
        end_node=(0, 5),
        closest_node_to_start=(1, 0),
        closest_node_to_end=(1, 5),
        dist_start=1,
        dist_end=1,
    )
    layout = LayoutData(
        tpe=LayoutType.CONVENTIONAL,
        layout_network=layout_network,
        graph_data=layout_parameters,
    )

    articles = Articles(
        tpe=ArticleType.STANDARD,
        articles=[
            Article(article_id=1, article_name="A", weight=1, volume=1),
            Article(article_id=2, article_name="B", weight=2, volume=1),
            Article(article_id=3, article_name="C", weight=3, volume=2),
            Article(article_id=4, article_name="D", weight=1, volume=1.5),
        ],
    )

    storage = StorageLocations(
        tpe=StorageType.DEDICATED,
        stock=[
            Stock(Location((1, 1)), article_id=1, amount=100),
            Stock(Location((1, 3)), article_id=2, amount=100),
            Stock(Location((2, 2)), article_id=3, amount=100),
            Stock(Location((2, 4)), article_id=4, amount=100),
        ],
    )

    demands = [
        (1, 1, 2),
        (2, 2, 3),
        (3, 3, 2),
        (4, 4, 4),
    ]
    orders = OrdersDomain(
        tpe=OrderType.GENERAL_DEMAND,
        orders=[
            Order(
                order_id=order_id,
                order_date=float(order_id),
                due_date=100.0,
                order_positions=[
                    OrderPosition(
                        order_number=order_id,
                        article_id=article_id,
                        amount=amount,
                    )
                ],
            )
            for order_id, article_id, amount in demands
        ],
    )

    pick_cart = PickCart(
        capacities=[6, 10, 10],
        dimensions=[
            DimensionType.ITEMS,
            DimensionType.WEIGHT,
            DimensionType.VOLUME,
        ],
        n_boxes=1,
        box_can_mix_orders=True,
    )
    resources = Resources(
        tpe=ResourceType.HUMAN,
        resources=[
            Resource(
                resource_id=1,
                speed=1.0,
                time_per_pick=1.0,
                pick_cart=pick_cart,
            )
        ],
    )

    return BaseWarehouseDomain(
        problem_class="OBRP",
        objective="Distance",
        layout=layout,
        articles=articles,
        orders=orders,
        resources=resources,
        storage=storage,
        warehouse_info=WarehouseInfo(tpe=WarehouseInfoType.OFFLINE),
    )


def main() -> None:
    domain = build_domain()
    cart = domain.resources.pick_cart

    print(f"Layout: {domain.layout.graph_data.n_aisles} aisles")
    print(f"Articles: {len(domain.articles.articles)}")
    print(f"Orders: {len(domain.orders.orders)}")
    print(
        "Cart capacities:",
        dict(zip((dimension.value for dimension in cart.dimensions), cart.capacities)),
    )


if __name__ == "__main__":
    main()
