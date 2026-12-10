from abc import abstractmethod
from copy import deepcopy
from typing import Type, Callable

import numpy as np
import pandas as pd

from ware_ops_algos.algorithms import Algorithm, ItemAssignmentSolution, PickPosition, WarehouseOrder, Routing
from ware_ops_algos.domain_models import Order, StorageLocations, Location
# from ware_ops_algos.utils.visualization import plot_route, plot_route_with_directions


class ItemAssignment(Algorithm[list[Order], ItemAssignmentSolution]):
    """Choose storage locations for every order line.

    If the storage declares ``finite_stock``, location amounts are inventory
    shared by all orders of one run: units an earlier order takes are no
    longer available to later orders, and unmet demand is an error. Each run
    starts again from the stored amounts, which are never modified. Otherwise
    every order sees the full amounts.
    """

    def __init__(self, storage_locations: StorageLocations, **kwargs):
        super().__init__(**kwargs)
        self.storage_locations = storage_locations
        self._stock: dict[tuple, float] = {}

    def _run(self, input_data: list[Order]) -> ItemAssignmentSolution:
        pass

    @staticmethod
    def _stock_key(loc: Location) -> tuple:
        return loc.x, loc.y, loc.article_id

    def _reset_stock(self) -> None:
        self._stock = {}
        for loc in self.storage_locations.locations:
            key = self._stock_key(loc)
            self._stock[key] = self._stock.get(key, 0) + loc.amount

    @property
    def _finite_stock(self) -> bool:
        return getattr(self.storage_locations, "finite_stock", False)

    def _available(self, loc: Location) -> float:
        if not self._finite_stock:
            return loc.amount
        return self._stock[self._stock_key(loc)]

    def _take(self, article_id: int, pick_node: tuple, quantity: float) -> None:
        if self._finite_stock:
            self._stock[(*pick_node, article_id)] -= quantity

    def _check_fulfilled(self, article_id: int, demand: float, fulfilled: float) -> None:
        if self._finite_stock and fulfilled < demand:
            raise ValueError(f"Insufficient stock for article {article_id}: "
                             f"{demand - fulfilled} of {demand} units unfulfilled")


class GreedyItemAssignment(ItemAssignment):
    """Greedy item assignment heuristic. Assigns items from locations with the highest inventory level first
    until demand is satisfied."""

    algo_name = "GIA"
    def __init__(self, storage_locations: StorageLocations, **kwargs):
        super().__init__(storage_locations, **kwargs)
        self._location_lookup: dict[int, list[Location]] = dict(
            storage_locations.article_location_mapping)

    def _run(self, input_data: list[Order]) -> ItemAssignmentSolution:
        orders = input_data
        self._reset_stock()

        warehouse_orders = []
        for order in orders:
            resolved = []
            for pos in order.order_positions:
                sorted_locs = sorted(self._location_lookup[pos.article_id],
                                     key=lambda loc: -self._available(loc))
                remaining = pos.amount

                for loc in sorted_locs:
                    if remaining <= 0:
                        break

                    pick_qty = min(remaining, self._available(loc))
                    if pick_qty <= 0:
                        continue
                    resolved.append(PickPosition(
                        order_number=pos.order_number,
                        article_id=pos.article_id,
                        amount=pos.amount,
                        pick_node=(loc.x, loc.y),
                        in_store=pick_qty,
                        article_name=pos.article_name,
                    ))
                    self._take(pos.article_id, (loc.x, loc.y), pick_qty)
                    remaining -= pick_qty
                self._check_fulfilled(pos.article_id, pos.amount, pos.amount - remaining)

            warehouse_orders.append(WarehouseOrder(
                order_id=order.order_id,
                parent_order_id=order.parent_order_id,
                due_date=order.due_date,
                order_date=order.order_date,
                pick_positions=resolved,
            ))

        return ItemAssignmentSolution(resolved_orders=warehouse_orders)


class NearestNeighborItemAssignment(ItemAssignment):
    """
    Simple nearest neighborhood based item assignment heuristic. Selects closest to the current location until demand
    is satisfied.

    Based on:
        Weidinger, F., Boysen, N., & Schneider, M. (2019). Picker routing
        in the mixed-shelves warehouses of e-commerce retailers. European
        Journal of Operational Research, 274(2), 501-515.
        https://doi.org/10.1016/j.ejor.2018.10.021
    """
    algo_name = "NNIA"

    def __init__(
            self,
            storage_locations: StorageLocations,
            distance_matrix: pd.DataFrame,
            start_node: tuple[int, int] = (0, 0),
            **kwargs
    ):
        super().__init__(storage_locations=storage_locations, **kwargs)
        self.distance_matrix = distance_matrix
        self.start_node = start_node

        # Build article-location mappings
        self.article_location_mapping, self.location_article_mapping = self._build_mappings()

    def _build_mappings(self):
        """Build article-location and location-article mappings."""
        article_location_mapping = {}
        location_article_mapping = {}

        for loc in self.storage_locations.locations:
            if loc.article_id not in article_location_mapping:
                article_location_mapping[loc.article_id] = []
            article_location_mapping[loc.article_id].append(loc)

        for loc in self.storage_locations.locations:
            if (loc.x, loc.y) not in location_article_mapping:
                location_article_mapping[(loc.x, loc.y)] = loc.article_id

        return article_location_mapping, location_article_mapping

    def _run(self, input_data: list[Order]) -> ItemAssignmentSolution:
        orders = deepcopy(input_data)
        self._reset_stock()
        warehouse_orders = []
        for order in orders:
            resolved = self._select_for_order(order)
            warehouse_orders.append(WarehouseOrder(order_id=order.order_id,
                                                   parent_order_id=order.parent_order_id,
                                                   due_date=order.due_date,
                                                   order_date=order.order_date,
                                                   pick_positions=resolved,
                                                   ))

        return ItemAssignmentSolution(resolved_orders=warehouse_orders)

    def _select_for_order(self, order: Order) -> list[PickPosition]:
        """Select pick locations for a single order using nearest neighbor."""
        resolved = []
        current_loc = self.start_node

        for pos in order.order_positions:
            sku = pos.article_id
            demand = pos.amount
            fulfilled = 0

            candidates = [loc for loc in self.storage_locations.get_locations_by_article_id(sku)
                          if self._available(loc) > 0]

            while fulfilled < demand and candidates:
                # Select location with min distance to current_loc
                nearest = min(
                    candidates,
                    key=lambda loc: self.distance_matrix.at[current_loc, (loc.x, loc.y)]
                )

                pick_qty = min(demand - fulfilled, self._available(nearest))
                self._take(sku, (nearest.x, nearest.y), pick_qty)

                resolved.append(PickPosition(
                        order_number=pos.order_number,
                        article_id=pos.article_id,
                        amount=pos.amount,
                        pick_node=(nearest.x, nearest.y),
                        in_store=pick_qty,
                        article_name=pos.article_name,
                    ))

                fulfilled += pick_qty
                current_loc = (nearest.x, nearest.y)

                # Remove this location from candidates
                candidates.remove(nearest)

            self._check_fulfilled(sku, demand, fulfilled)

        return resolved


class PriorityItemAssignment(ItemAssignment):
    """Base class for Weidinger item assignment algorithms.

    Based on:
        Weidinger, F. (2018). Picker routing in rectangular mixed shelves
        warehouses. Computers & Operations Research, 95, 139-150.
        https://doi.org/10.1016/j.cor.2018.03.012
    """

    def __init__(self, storage_locations: StorageLocations, distance_matrix: pd.DataFrame, **kwargs):
        super().__init__(storage_locations, **kwargs)
        self.storage_locations = storage_locations
        self.distance_matrix = distance_matrix
        self.q_max = max((loc.amount for loc in storage_locations.locations), default=1)

    def _run(self, input_data: list[Order]) -> ItemAssignmentSolution:
        orders = deepcopy(input_data)
        self._reset_stock()
        warehouse_orders = []

        for order in orders:
            pick_positions = self._select_for_order(order)
            for position in pick_positions:
                self._take(position.article_id, position.pick_node, position.in_store)
            for position in order.order_positions:
                self._check_fulfilled(position.article_id, position.amount, sum(
                    p.in_store for p in pick_positions if p.article_id == position.article_id))
            warehouse_orders.append(WarehouseOrder(
                order_id=order.order_id,
                parent_order_id=order.parent_order_id,
                due_date=order.due_date,
                order_date=order.order_date,
                pick_positions=pick_positions,
            ))

        return ItemAssignmentSolution(resolved_orders=warehouse_orders)

    @abstractmethod
    def _select_for_order(self, order: Order) -> list[PickPosition]:
        pass

    def _select_for_sku(
        self,
        sku_locations: list[Location],
        demand: int,
        priority_fn,
        preselected: list[Location] = None,
        initial_qty: int = 0
    ) -> list[Location]:
        preselected = preselected or []

        if initial_qty >= demand:
            return preselected

        candidates = [loc for loc in sku_locations
                      if loc not in preselected and self._available(loc) > 0]
        prioritized = sorted(candidates, key=priority_fn)

        selected = list(preselected)
        total_qty = initial_qty

        for loc in prioritized:
            if total_qty >= demand:
                break
            selected.append(loc)
            total_qty += self._available(loc)

        # deselection phase: remove redundant (we may have added to many storage locations -> "overshooting"
        sorted_desc = sorted(selected, key=priority_fn, reverse=True)
        total_qty = sum(self._available(loc) for loc in sorted_desc)

        final = []
        for loc in sorted_desc:
            if total_qty - self._available(loc) >= demand:
                total_qty -= self._available(loc)
            else:
                final.append(loc)

        return final

    def _assign_quantities(self, selected: list[Location], demand: int) -> list[tuple[Location, int]]:
        result = []
        remaining = demand
        for loc in selected:
            pick_qty = min(remaining, self._available(loc))
            result.append((loc, pick_qty))
            remaining -= pick_qty
            if remaining <= 0:
                break
        return result



    def _to_pick_positions(self, selection: dict, order: Order) -> list[PickPosition]:
        pos_by_sku = {pos.article_id: pos for pos in order.order_positions}
        pick_positions = []

        for sku, locs_and_qtys in selection.items():
            order_pos = pos_by_sku.get(sku)
            if not order_pos:
                continue
            for loc, pick_qty in locs_and_qtys:
                pick_positions.append(PickPosition(
                    order_number=order_pos.order_number,
                    article_id=sku,
                    amount=order_pos.amount,
                    pick_node=(loc.x, loc.y),
                    in_store=pick_qty,
                    article_name=order_pos.article_name,
                ))

        return pick_positions


class SinglePositionItemAssignment(PriorityItemAssignment):
    algo_name = "SPIA"

    def __init__(self,
                 storage_locations: StorageLocations,
                 distance_matrix: pd.DataFrame,
                 routing_class: Type[Routing],
                 routing_class_kwargs: dict, **kwargs):

        super().__init__(storage_locations, distance_matrix, **kwargs)
        self.routing_class = routing_class
        self.routing_class_kwargs = routing_class_kwargs
        self.start_node = routing_class_kwargs["start_node"]

    def _select_for_order(self, order: Order) -> list[PickPosition]:
        demand_per_sku = {pos.article_id: pos.amount for pos in order.order_positions}
        if not demand_per_sku:
            return []

        # Find sku with least nr of storage locations (most constrained -> we have to visit anyway)
        rarest_sku = min(
            demand_per_sku.keys(),
            key=lambda sku: len(self.storage_locations.get_locations_by_article_id(sku) or [])
        )
        rarest_locations = [loc for loc in self.storage_locations.get_locations_by_article_id(rarest_sku)
                            if self._available(loc) > 0]

        best_selection = None
        best_tour_length = float('inf')

        for anchor in rarest_locations:
            selection = self._select_with_anchor(anchor, demand_per_sku)
            pick_positions = self._to_pick_positions(selection, order)
            tour_length = self._calc_tour_length(pick_positions)

            if tour_length < best_tour_length:
                best_tour_length = tour_length
                best_selection = selection

        return self._to_pick_positions(best_selection or {}, order)

    def _select_with_anchor(self, anchor: Location, demand_per_sku: dict) -> dict:
        selection = {}

        for sku, demand in demand_per_sku.items():
            sku_locations = self.storage_locations.get_locations_by_article_id(sku)

            preselected = [anchor] if anchor.article_id == sku else []
            initial_qty = self._available(anchor) if anchor.article_id == sku else 0

            priority_fn = lambda loc, a=anchor: self._priority_single(loc, a)

            selected = self._select_for_sku(
                sku_locations, demand, priority_fn, preselected, initial_qty
            )
            selection[sku] = self._assign_quantities(selected, demand)

        return selection

    def _priority_single(self, loc: Location, anchor: Location) -> float:
        dist = self.distance_matrix.at[(loc.x, loc.y), (anchor.x, anchor.y)]
        tiebreaker = (self.q_max - self._available(loc)) / self.q_max
        return dist + tiebreaker

    def _calc_tour_length(self, pick_positions: list[PickPosition]) -> float:
        if not pick_positions:
            return float('inf')
        router = self.routing_class(**self.routing_class_kwargs)
        return router.solve(pick_positions).route.distance


class MinMaxItemAssignment(PriorityItemAssignment):
    """
    Algorithm 1: MinMax

    Process SKUs by fewest locations first.
    Priority = MAX distance to any already-selected position.
    """
    algo_name = "MinMaxIA"

    def __init__(self,
                 storage_locations: StorageLocations,
                 distance_matrix: pd.DataFrame,
                 start_node: tuple[float, float],
                 **kwargs):

        super().__init__(storage_locations, distance_matrix, **kwargs)
        self.start_node = start_node

    def _select_for_order(self, order: Order) -> list[PickPosition]:
        demand_per_sku = {pos.article_id: pos.amount for pos in order.order_positions}
        if not demand_per_sku:
            return []

        selected_positions: set[tuple[int, int]] = {self.start_node}

        skus_sorted = sorted(
            demand_per_sku.keys(),
            key=lambda sku: len(self.storage_locations.get_locations_by_article_id(sku) or [])
        )

        selection = {}

        for sku in skus_sorted:
            demand = demand_per_sku[sku]
            sku_locations = self.storage_locations.get_locations_by_article_id(sku)

            # Priority: MAX distance to Ñ (capture current state)
            current_selected = set(selected_positions)
            priority_fn = lambda loc, sel=current_selected: self._priority_minmax(loc, sel)

            selected = self._select_for_sku(sku_locations, demand, priority_fn)
            selection[sku] = self._assign_quantities(selected, demand)

            # Update Ñ
            for loc in selected:
                selected_positions.add((loc.x, loc.y))

        return self._to_pick_positions(selection, order)

    def _priority_minmax(self, loc: Location, selected_positions: set) -> float:
        loc_pos = (loc.x, loc.y)
        max_dist = max(self.distance_matrix.at[loc_pos, pos] for pos in selected_positions)
        tiebreaker = (self.q_max - self._available(loc)) / self.q_max
        return max_dist + tiebreaker


class MinMinItemAssignment(PriorityItemAssignment):
    """
    Algorithm 1: MinMin

    Process SKUs by fewest locations first.
    Priority = MIN distance to any already-selected position.
    """

    algo_name = "MinMinIA"
    def __init__(self,
                 storage_locations: StorageLocations,
                 distance_matrix: pd.DataFrame,
                 start_node: tuple[float, float],
                 **kwargs):

        super().__init__(storage_locations, distance_matrix, **kwargs)
        self.start_node = start_node

    def _select_for_order(self, order: Order) -> list[PickPosition]:
        demand_per_sku = {pos.article_id: pos.amount for pos in order.order_positions}
        if not demand_per_sku:
            return []

        selected_positions: set[tuple[int, int]] = {self.start_node}

        skus_sorted = sorted(
            demand_per_sku.keys(),
            key=lambda sku: len(self.storage_locations.get_locations_by_article_id(sku) or [])
        )

        selection = {}

        for sku in skus_sorted:
            demand = demand_per_sku[sku]
            sku_locations = self.storage_locations.get_locations_by_article_id(sku)

            current_selected = set(selected_positions)
            priority_fn = lambda loc, sel=current_selected: self._priority_minmin(loc, sel)

            selected = self._select_for_sku(sku_locations, demand, priority_fn)
            selection[sku] = self._assign_quantities(selected, demand)

            for loc in selected:
                selected_positions.add((loc.x, loc.y))

        return self._to_pick_positions(selection, order)

    def _priority_minmin(self, loc: Location, selected_positions: set) -> float:
        """P(i) = min{dist(i, j) for j in Ñ} + tiebreaker"""
        loc_pos = (loc.x, loc.y)
        min_dist = min(self.distance_matrix.at[loc_pos, pos] for pos in selected_positions)
        tiebreaker = (self.q_max - self._available(loc)) / self.q_max
        return min_dist + tiebreaker
