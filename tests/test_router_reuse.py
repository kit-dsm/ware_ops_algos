"""A router that is used again gives the same result as a new one."""

import pytest
from example_warehouse import Warehouse, batch_at

from ware_ops_algos.algorithms import (
    ExactCombinedBatchingRouting, ExactTSPRoutingDistance, LargestGapRouting, MidpointRouting,
    NearestNeighbourhoodRouting, PickListRouting, PickPosition, RatliffRosenthalRouting,
    RatliffRosenthalScatteredRouting, ReturnRouting, SShapeRouting, UShapeRouting, WarehouseOrder,
)
from ware_ops_algos.domain_models import (
    DimensionType, Location, OrderPosition, PickCart, Stock, StorageLocations, StorageType,
)

TOURS = [[(1, 1), (2, 3), (3, 2)], [(1, 4), (3, 4)], [(2, 1), (3, 3), (2, 4)]]


def _solve_three_tours(router, warehouse):
    tours = [batch_at(nodes) for nodes in TOURS]

    def solve(solver, batch):
        route = solver.solve(batch).route
        return route.distance, route.nodes

    arguments = {"layout": warehouse.layout, "gen_tour": True, "gen_item_sequence": True}
    reused = router(**arguments)
    results = [solve(reused, batch) for batch in tours]
    assert results == [solve(router(**arguments), batch) for batch in tours]


@pytest.mark.parametrize("router", [
    SShapeRouting, ReturnRouting, MidpointRouting, LargestGapRouting, NearestNeighbourhoodRouting,
    UShapeRouting, PickListRouting, ExactTSPRoutingDistance,
])
def test_router_solves_several_tours(router):
    _solve_three_tours(router, Warehouse(4, 4))  # U-shape needs an even number of aisles


def test_ratliff_rosenthal_solves_several_tours():
    _solve_three_tours(RatliffRosenthalRouting, Warehouse(3, 4))


def test_scattered_routing_solves_several_tours_and_prints_nothing(capsys):
    warehouse = Warehouse(3, 4)
    storage = StorageLocations(StorageType.SCATTERED, [
        Stock(Location((1, 2)), 0, 1), Stock(Location((3, 4)), 0, 1), Stock(Location((2, 1)), 1, 1)])
    reused = RatliffRosenthalScatteredRouting(warehouse.layout, storage)
    for article in (0, 1):
        demand = [OrderPosition(1, article, 1)]
        new = RatliffRosenthalScatteredRouting(warehouse.layout, storage)
        assert reused.solve(demand).route == new.solve(demand).route
    assert "DP PATH" not in capsys.readouterr().out


def test_combined_method_builds_a_new_model():
    reused = ExactCombinedBatchingRouting(Warehouse(3, 4).layout, PickCart([DimensionType.ITEMS], [3]))
    distances, sizes = [], []
    for nodes in TOURS[:2] * 2:
        orders = [WarehouseOrder(i, pick_positions=(PickPosition(i, i, Location(node), 1),))
                  for i, node in enumerate(nodes)]
        distances.append(sum(route.distance for route in reused.solve(orders).routes))
        sizes.append(reused.mdl.NumVars)
    assert distances[:2] == distances[2:]
    assert sizes[:2] == sizes[2:]
