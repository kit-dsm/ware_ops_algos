"""A router that is used again gives the same result as a new one."""

import pytest
from test_router_distances import Warehouse

from ware_ops_algos.algorithms import (
    ExactCombinedBatchingRouting, ExactTSPRoutingDistance, LargestGapRouting, MidpointRouting,
    NearestNeighbourhoodRouting, PickListRouting, PickPosition, RatliffRosenthalRouting,
    RatliffRosenthalScatteredRouting, ReturnRouting, SShapeRouting, UShapeRouting, WarehouseOrder,
)
from ware_ops_algos.domain_models import (
    DimensionType, Location, OrderPosition, PickCart, Stock, StorageLocations, StorageType,
)

TOURS = [[(1, 1), (2, 3), (3, 2)], [(1, 4), (3, 4)], [(2, 1), (3, 3), (2, 4)]]


def _solve_three_tours(router, warehouse, **arguments):
    tours = [[PickPosition(1, i, Location(node), 1) for i, node in enumerate(nodes)] for nodes in TOURS]

    def solve(solver, picks):
        route = solver.solve(picks).route
        return route.distance, route.route, route.item_sequence

    arguments = {**warehouse.arguments, "gen_tour": True, "gen_item_sequence": True, **arguments}
    reused = router(**arguments)
    results = [solve(reused, picks) for picks in tours]
    assert results == [solve(router(**arguments), picks) for picks in tours]


@pytest.mark.parametrize("router", [
    SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting,
    UShapeRouting, PickListRouting, ExactTSPRoutingDistance,
])
def test_router_solves_several_tours(router):
    _solve_three_tours(router, Warehouse(4, 4))  # U-shape needs an even number of aisles


def test_ratliff_rosenthal_solves_several_tours():
    warehouse = Warehouse(3, 4)
    _solve_three_tours(RatliffRosenthalRouting, warehouse, **warehouse.aisles)


def test_scattered_routing_solves_several_tours_and_prints_nothing(capsys):
    warehouse = Warehouse(3, 4)
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location((1, 2)), 0, 1), Stock(Location((3, 4)), 0, 1), Stock(Location((2, 1)), 1, 1)])
    arguments = {**warehouse.arguments, **warehouse.aisles, "gen_tour": True}
    reused = RatliffRosenthalScatteredRouting(storage, **arguments)
    for article in (0, 1):
        demand = [OrderPosition(1, article, 1)]
        new = RatliffRosenthalScatteredRouting(storage, **arguments)
        assert reused.solve(demand).route == new.solve(demand).route
    assert "DP PATH" not in capsys.readouterr().out


def test_combined_method_builds_a_new_model():
    arguments = Warehouse(3, 4).arguments
    for name in ("closest_node_to_start", "min_aisle_position", "max_aisle_position"):
        del arguments[name]
    arguments["pick_cart"] = PickCart([DimensionType.ITEMS], [3])
    reused = ExactCombinedBatchingRouting(**arguments)
    distances, sizes = [], []
    for nodes in TOURS[:2] * 2:
        orders = [WarehouseOrder(i, pick_positions=(PickPosition(i, i, Location(node), 1),))
                  for i, node in enumerate(nodes)]
        distances.append(sum(route.distance for route in reused.solve(orders).routes))
        sizes.append(reused.mdl.NumVars)
    assert distances[:2] == distances[2:]
    assert sizes[:2] == sizes[2:]
