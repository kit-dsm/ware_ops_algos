from typing import Optional
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from gurobipy import GRB
from matplotlib import pyplot as plt
import gurobipy as gp

from ware_ops_algos.algorithms.algorithm_interfaces import Algorithm, RoutingSolution, Route, PickPosition, RouteNode, NodeType, \
    CombinedRoutingSolution, BatchObject, WarehouseOrder
from ware_ops_algos.domain_models import Resource, OrderPosition, Article, StorageLocations
from ware_ops_algos.algorithms.routing.dynamic_programming_helpers import (
    equivalence_classes,
    cross_aisle_mapping,
    table_I,
    table_II,
    aisle_mapping,
    )




class Routing(Algorithm[list[PickPosition] | list[OrderPosition], RoutingSolution], ABC):
    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 picker: list[Resource],
                 gen_tour: bool = False,
                 gen_item_sequence: bool = False,
                 node_list: list[tuple[float, float]] = None,
                 node_to_idx: dict = None,
                 idx_to_node: dict = None,
                 distance_matrix: pd.DataFrame | None = None,
                 predecessor_matrix: np.array = None,
                 **kwargs):
        super().__init__(**kwargs)

        self.start_node = start_node
        self.end_node = end_node
        self.closest_node_to_start = closest_node_to_start
        self.min_aisle_position = min_aisle_position
        self.max_aisle_position = max_aisle_position

        self.pick_list: Optional[list[PickPosition]] = None
        self.distance_matrix = distance_matrix
        if self.distance_matrix is not None:
            self._dist_array = distance_matrix.values
            self._node_to_idx = {node: idx for idx, node in enumerate(distance_matrix.index)}
        self.predecessor_matrix = predecessor_matrix
        self.node_list: list[tuple[float, float]] = node_list
        self.node_to_idx = node_to_idx
        self.idx_to_node = idx_to_node
        self.gen_item_sequence = gen_item_sequence
        self.gen_tour = gen_tour
        # self.algo_name = None
        self.item_sequence = []
        self.route = []
        self.annotated_route: list[RouteNode] = []
        self.distance = 0

        self.current_order: Optional[list[PickPosition]] = None
        self.picker = picker

        self.execution_time = None

    @abstractmethod
    def _run(self, input_data: list[PickPosition]) -> RoutingSolution | CombinedRoutingSolution:
        """Concrete routing algorithms implement this and return a Route result."""
        ...

    def _get_distance(self, source, target) -> float:
        """Fast distance lookup."""
        return self._dist_array[self._node_to_idx[source], self._node_to_idx[target]]

    def reset_parameters(self):
        self.distance = 0
        self.route = []
        self.item_sequence = []
        self.annotated_route = []

    def _get_aisle_entry_points(self) -> dict:
        """Find the entry point (min y) for each aisle."""
        aisles = defaultdict(list)
        for x, y in self.node_list:
            aisles[x].append(y)
        return {aisle: (aisle, min(ys)) for aisle, ys in aisles.items()}

    def _get_route_for_tour(self, source, target, with_last_element: bool = False):
        source_idx = self.node_to_idx[source]
        target_idx = self.node_to_idx[target]

        path_indices = []
        current_idx = target_idx

        while current_idx != source_idx:
            # path_indices.insert(0, current_idx)
            path_indices.append(current_idx)
            current_idx = self.predecessor_matrix[source_idx, current_idx]

            if current_idx == -9999:
                raise ValueError(f"No path from {source} to {target}")

        # path_indices.insert(0, source_idx)
        path_indices.append(source_idx)
        path_indices.reverse()

        # Convert back to node names
        path = [self.idx_to_node[idx] for idx in path_indices]
        self.route.extend(path if with_last_element else path[:-1])

        path_nodes = [RouteNode(self.idx_to_node[idx], NodeType.ROUTE)
                      for idx in path_indices]
        self.annotated_route.extend(path_nodes if with_last_element else path_nodes[:-1])


class HeuristicRouting(Routing, ABC):
    """Base class of the routing heuristics. They all share these assumptions.

    - The warehouse is one block of parallel aisles. The front cross aisle is at
      `min_aisle_position`, the rear one at `max_aisle_position`.
    - The picker reaches both sides of an aisle and can turn around everywhere.
    - The way starts at `start_node` and goes to `closest_node_to_start`, which is at the front.
      S-shape and Return also work if it is at the rear. Midpoint, Largest Gap and U-shape do not,
      and they do not check it.
    - After the last pick, the picker walks the shortest way to `end_node`. With `fixed_depot=False`
      the tour ends at the front of the aisle instead.
    - All distances come from `distance_matrix`.
    - The pick list has at least one pick. The capacity of the cart does not matter here.

    A router adds up the distances of all its pick lists. Call `reset_parameters()` before the next
    one. U-shape does this itself.
    """

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):

        super().__init__(start_node=start_node, end_node=end_node, closest_node_to_start=closest_node_to_start,
                         min_aisle_position=min_aisle_position, max_aisle_position=max_aisle_position,
                         picker=picker, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix, **kwargs)
        self.fixed_depot = fixed_depot

    def _determine_walking_direction(self, current_source: tuple) -> bool:
        if current_source[1] == self.min_aisle_position:
            return True
        elif current_source[1] == self.max_aisle_position:
            return False
        else:
            raise ValueError(f"Start node is not connected to the beginning or end of the aisle. "
                             f"Min aisle: {self.min_aisle_position}, Max aisle: {self.max_aisle_position},"
                             f"Current source: {current_source}")

    def _walk_to_target(self, source: tuple, target: tuple, target_is_pick_node: bool = False, target_is_end_node: bool = False) -> tuple:
        if self.gen_tour:
            self._get_route_for_tour(source, target, target_is_end_node)
            # if target_is_pick_node:
            #     self.annotated_route.append(RouteNode(target, NodeType.PICK))
        # self.distance += self.distance_matrix.at[source, target]
        self.distance += self._get_distance(source, target)
        if target_is_pick_node:
            remaining = []
            for pos in self.current_order:
                if pos.pick_node == target:
                    if self.gen_item_sequence:
                        self.item_sequence.append(target)
                        self.annotated_route.append(RouteNode(target, NodeType.PICK))
                else:
                    remaining.append(pos)
            self.current_order = remaining

        return target

    def _walk_to_target_and_pick(self, source: tuple, target_y: list, walking_upwards: bool = None) -> tuple:
        for next_position in target_y:
            source = self._walk_to_target(source, (source[0], next_position), target_is_pick_node=True)

        if self.current_order:
            if walking_upwards is not None:
                last_position = self.max_aisle_position if walking_upwards else self.min_aisle_position
                source = self._walk_to_target(source, (source[0], last_position))
        return source

    def _process_aisle(self, current_source: tuple, aisle_to_visit: int, walking_up: bool = None) -> tuple:
        if current_source[0] == aisle_to_visit:
            target_y_values = self._get_sorted_y_values_for_current_aisle(current_source, walking_up)
            current_source = self._walk_to_target_and_pick(current_source, target_y_values, walking_up)
        else:
            # Stay on the same cross-aisle (same y), just change x
            target = (aisle_to_visit, current_source[1])

            # Bypass predecessor matrix - direct edge only
            if self.gen_tour:
                self.route.append(current_source)
                self.annotated_route.append(RouteNode(current_source, NodeType.ROUTE))
            # self.distance += self.distance_matrix.at[current_source, target]
            self.distance += self._get_distance(current_source, target)
            current_source = target

        return current_source

    def _get_min_aisle(self) -> int:
        return min(pos.pick_node[0] for pos in self.current_order)

    def _get_max_aisle(self) -> int:
        return max(pos.pick_node[0] for pos in self.current_order)

    def _get_aisle_list(self, reverse: bool = False) -> list:
        aisle_list = list(set(pos.pick_node[0] for pos in self.current_order))
        return sorted(aisle_list, reverse=reverse)

    def _get_sorted_y_values_for_current_aisle(self, current_source: tuple, walking_up: bool) -> list:
        aisle_y_values = [pos.pick_node[1] for pos in self.current_order if pos.pick_node[0] == current_source[0]]
        return sorted(aisle_y_values) if walking_up else sorted(aisle_y_values, reverse=True)

    def _go_to_end_node(self, current_source: tuple):
        if self.fixed_depot:
            end_node = self.end_node
        else:
            entry_points = self._get_aisle_entry_points()
            current_aisle_x = current_source[0]
            current_aisle_y = entry_points[current_aisle_x][1]
            end_node = (current_aisle_x, current_aisle_y)
            node_idx = self.node_to_idx[end_node]
        self._walk_to_target(current_source, end_node, target_is_end_node=True)


class SShapeRouting(HeuristicRouting):
    """**Rule.** The picker visits the aisles with picks from left to right and walks through each one,
    alternately from the front and from the rear.

    **Special cases.**

    - Last aisle: the picker takes the shortest way to the end after the last pick. If the number of
      aisles with picks is odd, this means turning around.
    - One aisle with picks: enter it, pick and turn around.
    - Start point not at the first aisle: first go to the first aisle with picks.

    **Source.** Lüke, Heßler and Irnich (2024), The single picker routing problem with scattered
    storage, OR Spectrum 46, p. 919-921. They name Hall (1993) as the origin. That paper was not
    available for this comparison.
    """
    algo_name = "SShapeRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):
        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, fixed_depot, **kwargs)

    def _process_aisle(self, current_source: tuple, aisle_to_visit: int, walking_up: bool = None) -> tuple:
        if current_source[0] == aisle_to_visit:
            target_y_values = self._get_sorted_y_values_for_current_aisle(current_source, walking_up)
            current_source = self._walk_to_target_and_pick(current_source, target_y_values, walking_up)
        else:
            # Stay on the same cross-aisle (same y), just change x
            target = (aisle_to_visit, current_source[1])

            # Bypass predecessor matrix - direct edge only
            if self.gen_tour:
                self.route.append(current_source)
            # self.distance += self.distance_matrix.at[current_source, target]
            self.distance += self._get_distance(current_source, target)
            current_source = target

        return current_source

    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)
        current_source = self._walk_to_target(self.start_node, self.closest_node_to_start)
        walking_up = not self._determine_walking_direction(current_source)

        while self.current_order:
            aisle_min = self._get_min_aisle()

            if current_source[0] == aisle_min:
                walking_up = not walking_up

            current_source = self._process_aisle(current_source, aisle_min, walking_up)

        self._go_to_end_node(current_source)
        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)


class ReturnRouting(HeuristicRouting):
    """**Rule.** The picker visits the aisles with picks from left to right, enters each one at the
    front, walks to the last pick and returns to the front.

    **Special cases.**

    - Start point at the rear: every aisle is entered and left at the rear.
    - Start point not at the first aisle: first go to the first aisle with picks.

    **Source.** Lüke, Heßler and Irnich (2024), The single picker routing problem with scattered
    storage, OR Spectrum 46, p. 921. They name Petersen (1997) as the origin. That paper was not
    available for this comparison.
    """
    algo_name = "ReturnRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):
        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, fixed_depot, **kwargs)

    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        current_source = self._walk_to_target(self.start_node, self.closest_node_to_start)
        front = current_source[1]

        # Every aisle is entered and left at the front.
        for aisle in self._get_aisle_list():
            current_source = self._walk_to_target(current_source, (aisle, front))
            for y in self._get_sorted_y_values_for_current_aisle(current_source, front == self.min_aisle_position):
                current_source = self._walk_to_target(current_source, (aisle, y), target_is_pick_node=True)
            current_source = self._walk_to_target(current_source, (aisle, front))

        self._go_to_end_node(current_source)

        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route
                      # pick_positions=self.pick_list,
                      # order_numbers=list({pp.order_number for pp in self.pick_list})
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)


class MidpointRouting(HeuristicRouting):
    """**Rule.** The middle divides the aisles into a front and a rear half. The picker collects the
    front half from the front, from left to right. Then the picker walks through the last aisle with
    picks to the rear, collects the rear half from the rear, and returns through the first aisle with
    picks.

    **Special cases.**

    - Nothing in the rear half: enter every aisle from the front and turn around.
    - One aisle with picks: enter it, pick and turn around.
    - Pick exactly in the middle: it belongs to the front half.
    - Start point not at the first aisle: the front half is still collected from left to right, so
      parts of the front are walked more often.

    **Source.** Lüke, Heßler and Irnich (2024), The single picker routing problem with scattered
    storage, OR Spectrum 46, p. 923-924. The source differs on an empty rear half: the rules on p.
    923 always walk through the first and the last aisle, the example on p. 933 turns around as
    here. A pick in the middle may be taken from both sides there. They name Hall (1993) as the
    origin. That paper was not available for this comparison.
    """
    algo_name = "MidpointRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):
        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, fixed_depot, **kwargs)

    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        """
        Implements Midpoint Routing: handles lower aisles first, navigates back to upper aisles
        while ensuring that orders in different halves of the warehouse are handled appropriately.
        """
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        current_source = self._walk_to_target(self.start_node, self.closest_node_to_start)
        mid_point = (self.min_aisle_position + self.max_aisle_position) / 2

        orders_lower_half, orders_upper_half = self.split_orders_by_pickzone(self.current_order, mid_point)

        if not orders_upper_half:
            # Nothing is picked in the upper half: enter every aisle at the front and turn around.
            while self.current_order:
                current_source = self._process_aisle(current_source, self._get_min_aisle(), walking_up=False)

        elif orders_lower_half:
            min_aisle_upper_part = min(pos.pick_node[0] for pos in orders_upper_half)
            max_aisle_lower_part = max(pos.pick_node[0] for pos in orders_lower_half)
            min_aisle_lower_part = min(pos.pick_node[0] for pos in orders_lower_half)

            # Verschiebe nur, wenn min Aisles gleich sind

            if min_aisle_lower_part <= min_aisle_upper_part:
                to_move = [pos for pos in orders_lower_half if pos.pick_node[0] == min_aisle_lower_part]

                # Verschieben
                for order in to_move:
                    orders_lower_half.remove(order)
                    orders_upper_half.append(order)

            # Process orders in the lower half of the warehouse
            self.current_order = orders_lower_half
            current_source = self._process_lower_half(current_source, max_aisle_lower_part)


            # Process orders in the upper half of the warehouse
            self.current_order = orders_upper_half
            current_source = self._process_upper_half(current_source, max_aisle_lower_part)

        else:
            # If there are no orders in the lower half, process only the upper half
            current_source = self._process_upper_half(current_source, -99)

        # Walk to the end node after completing all orders
        self._go_to_end_node(current_source)
        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    @staticmethod
    def split_orders_by_pickzone(resolved_positions, mid_point: float) -> tuple[list[PickPosition], list[PickPosition]]:

        lower_half = []
        upper_half = []

        for pos in resolved_positions:
            x, y = pos.pick_node
            if y <= mid_point:
                lower_half.append(pos)
            else:
                upper_half.append(pos)

        return lower_half, upper_half

    def _process_lower_half(self, current_source, max_aisle_lower_part):
        """
        Process all orders in the lower half of the warehouse (y <= mid_point).

        :param current_source: the current source node

        Returns the current source node after completing all lower orders.
        """

        while self.current_order:
            # Find the minimum aisle in the current order
            aisle_to_visit = self._get_min_aisle()

            if current_source[0] == max_aisle_lower_part:
                current_source = self._process_aisle(current_source, aisle_to_visit, walking_up=True)
            else:
                # Process the aisle by walking and picking items and return back to the source
                current_source = self._process_aisle(current_source, aisle_to_visit, walking_up=False)

        return current_source

    def _process_upper_half(self, current_source, max_aisle_lower_part):
        """
        Process all orders in the upper half of the warehouse (y > mid_point).

        :param current_source: the current source node
        :param max_aisle_lower_part: the maximum aisle in the lower half of the warehouse

        Returns the current source node after completing all upper orders.
        """
        if max_aisle_lower_part != -99:
            current_source = self._process_transition_lower_to_upper_half(current_source, max_aisle_lower_part)

        while self.current_order:
            # Find the maximum aisle in the current order
            aisle_to_visit = self._get_max_aisle()
            min_aisle = self._get_min_aisle()

            if aisle_to_visit == min_aisle:
                # If the aisle to visit is the minimum aisle, process it directly
                current_source = self._process_aisle(current_source, aisle_to_visit, walking_up=False)
            else:
                # Process the current aisle by walking and picking items
                current_source = self._process_aisle(current_source, aisle_to_visit, walking_up=True)

        return current_source

    def _process_transition_lower_to_upper_half(self, current_source: tuple[int, int], max_aisle_lower_part: int) -> tuple[int, int]:
        """
        Process the transition from the lower to the upper half of the warehouse.

        :param current_source: the current source node
        :param max_aisle_lower_part: the maximum aisle in the lower half of the warehouse

        Returns the current source node after transitioning to the upper half.
        """
        if self.current_order:
            max_aisle_upper_part = self._get_max_aisle()

            if max_aisle_upper_part == -99:
                # If there are no orders in the upper half, walk to the end node
                current_source = self._walk_to_target(current_source, self.end_node, target_is_end_node=True)

            elif max_aisle_upper_part < max_aisle_lower_part:
                # Walk to the self.max_aisle_position of the current aisle
                current_source = self._walk_to_target(current_source, (current_source[0], self.max_aisle_position))
            elif max_aisle_upper_part == max_aisle_lower_part:
                # Process the current aisle by walking and picking items
                current_source = self._process_aisle(current_source, max_aisle_upper_part, walking_up=True)
            else:
                # Walk to the (max_aisle_upper_part, 1) position
                current_source= self._walk_to_target(current_source, (current_source[0], self.min_aisle_position))
                current_source = self._walk_to_target(current_source, (max_aisle_upper_part, self.min_aisle_position))
                positions_to_visit = self._get_sorted_y_values_for_current_aisle(current_source, walking_up=True)
                current_source = self._walk_to_target_and_pick(current_source, positions_to_visit, walking_upwards=None)
                if not self.current_order:
                    current_source = self._walk_to_target(current_source, self.end_node)
                else:
                    current_source = self._walk_to_target(current_source, (current_source[0],self.max_aisle_position))
        return current_source


class LargestGapRouting(HeuristicRouting):
    """**Rule.** The picker walks through the last aisle with picks to the rear and returns through the
    first one. In every other aisle the picker leaves out the largest gap. This is the longest part
    without a pick: between two picks, before the first pick or behind the last pick. Picks before the
    gap are collected from the front, picks behind it from the rear.

    **Special cases.**

    - Nothing in the rear half: enter every aisle from the front and turn around.
    - One aisle with picks: enter it, pick and turn around.
    - Equal gaps: the one closest to the front counts, but the part before the first pick only if it
      is larger than all others.
    - Pick exactly in the middle: it belongs to the front half.
    - Start point not at the first aisle: the picker passes the front of all aisles from left to right,
      even if nothing is picked there. The first aisle with picks is left out. The tour can be longer
      than the rule needs.

    **Source.** Lüke, Heßler and Irnich (2024), The single picker routing problem with scattered
    storage, OR Spectrum 46, p. 922. The source differs on an empty rear half: there the picker
    always walks through the first and the last aisle. They name Hall (1993) as the origin. That
    paper was not available for this comparison.
    """
    algo_name = "LargestGapRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):

        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, fixed_depot, **kwargs)

    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        """
        Executes the Largest Gap Routing algorithm. This strategy identifies the largest gap between
        pick locations in an aisle and processes items accordingly to minimize walking distance.
        """
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        # Initialize routing by moving into the storage area
        # current_source = self._walk_from_start_to_graph()
        current_source = self._walk_to_target(self.start_node, self.closest_node_to_start)

        aisle_max = self._get_max_aisle()
        aisle_list = self._get_aisle_list()
        aisle_min = self._get_min_aisle()
        max_postion_of_orders_to_list = max(pos.pick_node[1] for pos in self.current_order)

        if max_postion_of_orders_to_list <= (self.min_aisle_position + self.max_aisle_position) / 2:
            aisle_list = aisle_list
        elif len(aisle_list) >= 2:
            # if there are at least two aisles, we do not need to walk to the first aisle
            aisle_list = aisle_list[1:]
        else:
            # if there is only one aisle, we can start directly with the first aisle
            aisle_list = aisle_list[:1]

        for next_aisle in aisle_list:
            if current_source[0] is not next_aisle:
                current_source = self._walk_to_target(current_source, (next_aisle, current_source[1]))

            target_y_values = self._get_sorted_y_values_for_current_aisle(current_source, True)

            if aisle_max == next_aisle:
                current_source = self._walk_to_target_and_pick(current_source, target_y_values, True)
            else:
                pos_largest_gap = self._get_largest_gap_pos_inside_aisle(next_aisle, target_y_values)
                current_source = self._walk_to_target_and_pick(current_source, target_y_values[:pos_largest_gap],False)

        while self.current_order:
            next_aisle = self._get_max_aisle()
            if next_aisle == self._get_min_aisle():
                target = (next_aisle, current_source[1])
                current_source = self._walk_to_target(current_source, target)
                target_y_values = self._get_sorted_y_values_for_current_aisle(current_source, False)
                current_source = self._walk_to_target_and_pick(current_source, target_y_values, False)

            current_source = self._process_aisle(current_source, next_aisle, True)

        # walk to the end node
        self._go_to_end_node(current_source)
        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    def _get_largest_gap_pos_inside_aisle(self, aisle: int, y_values: list) -> int:
        """
        Determines the largest gap between pick locations in a given aisle.

        :param y_values: the Y-values of the pick locations in the aisle

        Returns the position of the largest gap and its size.
        """
        stops = [self.min_aisle_position, *y_values, self.max_aisle_position]
        gaps = [self._get_distance((aisle, a), (aisle, b)) for a, b in zip(stops, stops[1:])]

        # The gap at the front only if it is larger than every other one.
        behind = max(gaps[1:])
        return 0 if gaps[0] > behind else gaps.index(behind, 1)


class NearestNeighbourhoodRouting(HeuristicRouting):
    """**Rule.** The picker always goes to the nearest location that is still to be visited.

    **Special cases.**

    - Equal distances: the pick that comes first in the pick list.
    - The first location is the nearest one to `closest_node_to_start`.
    - The rule uses only the distances. So it works in every layout and with every start point.

    **Source.** Missing.
    """
    algo_name = "NearestNeighbourhoodRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 fixed_depot=True,
                 **kwargs):
        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, fixed_depot, **kwargs)

    def _walk_to_target(self, source, target, target_is_pick_node=False, target_is_end_node=False):
        if target_is_pick_node and hasattr(self, '_current_pick_nodes'):
            idx = self._current_pick_nodes.index(target)
            self._current_pick_nodes.pop(idx)
        return super()._walk_to_target(source, target, target_is_pick_node, target_is_end_node)


    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        current_source = self._walk_to_target(self.start_node, self.closest_node_to_start)
        self._current_pick_nodes = [pos.pick_node for pos in self.current_order]

        while self.current_order:
            nearest_pick_node = self._get_next_nearest_node_by_dijkstra(current_source)
            current_source = self._walk_to_target(current_source, nearest_pick_node, target_is_pick_node=True)

        # walk to the end node
        self._go_to_end_node(current_source)
        route = Route(
                      route=self.route,
                      distance=self.distance,
                      annotated_route=self.annotated_route,
                      item_sequence=self.item_sequence
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    # def _get_next_nearest_node_by_dijkstra(self, current_source: tuple) -> tuple:
    #     """
    #     Determines the next nearest pick node using Dijkstra's algorithm.
    #
    #     :param current_source: the current source node
    #
    #     Returns the next nearest pick node.
    #     """
    #     return min(
    #         [pos.pick_node for pos in self.current_order],
    #         key=lambda item: self.distance_matrix.at[current_source, item]
    #     )

    # def _get_next_nearest_node_by_dijkstra(self, current_source: tuple) -> tuple:
    #     source_idx = self._node_to_idx[current_source]
    #
    #     pick_nodes = [pos.pick_node for pos in self.current_order]
    #     pick_indices = [self._node_to_idx[node] for node in pick_nodes]
    #
    #     # Single NumPy operation instead of repeated lookups
    #     distances = self._dist_array[source_idx, pick_indices]
    #
    #     return pick_nodes[distances.argmin()]

    def _get_next_nearest_node_by_dijkstra(self, current_source: tuple) -> tuple:
        source_idx = self._node_to_idx[current_source]
        # Build indices inline - cheap list comprehension, no persistent array
        pick_indices = [self._node_to_idx[n] for n in self._current_pick_nodes]
        distances = self._dist_array[source_idx, pick_indices]
        return self._current_pick_nodes[distances.argmin()]


class UShapeRouting(HeuristicRouting):
    """**Rule.** For aisles with one lane on each side, connected at the front and at the rear. The picker
    visits the aisles with picks from left to right, enters each one at the front of the right lane,
    picks to the rear, changes to the left lane and picks back to the front.

    **Special cases.**

    - Picks on one side only, or only near the front: the picker still walks the whole U.
    - Every two neighboring lanes are one aisle. An odd number of lanes raises an error.
    - No picks: the picker only walks from the start to the end.

    **Source.** Missing.
    """

    algo_name = "UShapeRouting"

    def __init__(
        self,
        start_node: tuple[int, int],
        end_node: tuple[int, int],
        closest_node_to_start: tuple[int, int],
        min_aisle_position: int,
        max_aisle_position: int,
        distance_matrix,
        predecessor_matrix,
        picker,
        fixed_depot=True,
        **kwargs,
    ):
        super().__init__(
            start_node=start_node,
            end_node=end_node,
            closest_node_to_start=closest_node_to_start,
            min_aisle_position=min_aisle_position,
            max_aisle_position=max_aisle_position,
            distance_matrix=distance_matrix,
            predecessor_matrix=predecessor_matrix,
            picker=picker,
            fixed_depot=fixed_depot,
            **kwargs,
        )

    def _rail_x_values(self) -> list[float]:
        nodes = list(self.distance_matrix.index)

        rail_x_values = []

        for node in nodes:
            if not isinstance(node, tuple) or len(node) != 2:
                continue

            x, y = node

            if y != self.min_aisle_position:
                continue

            if (x, self.max_aisle_position) in self._node_to_idx:
                rail_x_values.append(x)

        return sorted(set(rail_x_values))

    def _physical_aisle_pairs(self) -> list[tuple[float, float]]:
        rails = self._rail_x_values()

        if len(rails) % 2 != 0:
            raise ValueError(f"Expected an even number of rails, got {len(rails)}: {rails}")

        return [
            (rails[i], rails[i + 1])  # left_x, right_x
            for i in range(0, len(rails), 2)
        ]

    def _pick_y_values(self, rail_x: float, reverse: bool) -> list[float]:
        y_values = [
            pos.pick_node[1]
            for pos in self.current_order
            if pos.pick_node[0] == rail_x
        ]

        return sorted(set(y_values), reverse=reverse)

    def _pick_along_rail(
        self,
        current_source: tuple[float, float],
        rail_x: float,
        y_values: list[float],
    ) -> tuple[float, float]:
        for y in y_values:
            current_source = self._walk_to_target(
                current_source,
                (rail_x, y),
                target_is_pick_node=True,
            )

        return current_source

    def _run(self, pick_list: list[PickPosition]) -> RoutingSolution:
        self.reset_parameters()

        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        current_source = self._walk_to_target(
            self.start_node,
            self.closest_node_to_start,
        )

        if not self.current_order:
            self._go_to_end_node(current_source)

            return RoutingSolution(
                algo_name=self.algo_name,
                route=Route(
                    route=self.route,
                    item_sequence=self.item_sequence,
                    distance=self.distance,
                    annotated_route=self.annotated_route,
                ),
            )

        rails_with_picks = {
            pos.pick_node[0]
            for pos in self.current_order
        }

        for left_x, right_x in self._physical_aisle_pairs():
            if left_x not in rails_with_picks and right_x not in rails_with_picks:
                continue

            right_bottom = (right_x, self.min_aisle_position)
            right_top = (right_x, self.max_aisle_position)
            left_top = (left_x, self.max_aisle_position)
            left_bottom = (left_x, self.min_aisle_position)

            # Enter aisle on the right side.
            current_source = self._walk_to_target(current_source, right_bottom)

            # Right side: bottom -> top.
            current_source = self._pick_along_rail(
                current_source,
                right_x,
                self._pick_y_values(right_x, reverse=False),
            )

            # U-turn at the top.
            current_source = self._walk_to_target(current_source, right_top)
            current_source = self._walk_to_target(current_source, left_top)

            # Left side: top -> bottom.
            current_source = self._pick_along_rail(
                current_source,
                left_x,
                self._pick_y_values(left_x, reverse=True),
            )

            # Exit at bottom left.
            current_source = self._walk_to_target(current_source, left_bottom)

        self._go_to_end_node(current_source)

        return RoutingSolution(
            algo_name=self.algo_name,
            route=Route(
                route=self.route,
                item_sequence=self.item_sequence,
                distance=self.distance,
                annotated_route=self.annotated_route,
            ),
        )


class PickListRouting(HeuristicRouting):
    algo_name = "PickListRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 distance_matrix,
                 predecessor_matrix,
                 picker,
                 **kwargs):

        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         distance_matrix, predecessor_matrix, picker, **kwargs)

    def _run(self, input_data: list[PickPosition]) -> RoutingSolution:
        self.reset_parameters()
        self.current_order = list(input_data)  # needed for _walk_to_target bookkeeping

        entry_points = self._get_aisle_entry_points()

        if self.fixed_depot == True:
            start_node = self.start_node
        else:
            picker_location = self.picker[0].current_location
            if isinstance(picker_location, RouteNode):
                start_node = picker_location.position
            else:
                start_node = picker_location
        # Start from start_node, go to first aisle entry
        first_aisle = input_data[0].pick_node[0]
        aisle_entry = entry_points[first_aisle]

        current_source = self._walk_to_target(start_node, aisle_entry)

        # Walk through picks in list order
        for pp in input_data:
            current_source = self._walk_to_target(current_source, pp.pick_node, target_is_pick_node=True)

        # Return to end node
        self._go_to_end_node(current_source)
        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)


class ExactRouting(Routing, ABC):
    """Base class of the exact methods that use Gurobi.
    """

    def __init__(self,
                 start_node: tuple[int, int], end_node: tuple[int, int], distance_matrix: pd.DataFrame,
                 predecessor_matrix: dict, picker: list[Resource], big_m, set_time_limit, **kwargs):
        super().__init__(start_node, end_node, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix, picker=picker,**kwargs)

        self.big_m = big_m
        self.time_limit = set_time_limit
        ##############################
        self.length = None
        self.pick_nodes = None
        self.mdl = None
        self.amount_at_pick_nodes = None


class ExactTSPRouting(ExactRouting):
    """Base class of the methods that find the best sequence of the picks with Gurobi (traveling salesman
    problem). They use only the distances, so they work in every layout.

    **Limits.**

    - Gurobi is needed. The license that comes with `gurobipy` allows only small pick lists.
    - Gurobi stops after `set_time_limit` seconds. The result is then the best tour so far. It can be
      longer than necessary, and the result does not say so.
    - If Gurobi finds no tour, the distance is 0 and no error is raised.
    - `big_m` has to be larger than the number of picks.

    **Source.** Missing.
    """

    def __init__(self,
                 start_node: tuple[int, int], end_node: tuple[int, int], distance_matrix: pd.DataFrame,
                 predecessor_matrix: dict, picker: list[Resource], big_m, set_time_limit, **kwargs):
        super().__init__(start_node, end_node, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix, picker=picker, big_m=big_m, set_time_limit=set_time_limit, **kwargs)

        self.T = None
        self.C_max = None

        self.x = None
        self.x_start = None
        self.x_end = None

    def _set_exact_routing_parameters(self):
        ...

    def _set_decision_variables(self):
        ...

    def _set_objective(self):
        ...

    def _set_constraints(self):
        ...

    def _run(self, pick_list: list[PickPosition]):
        """Solves the exact routing problem using the Gurobi optimization solver."""
        # Set the parameters for the exact routing algorithm
        self.pick_list = list(pick_list)
        self.current_order = list(pick_list)

        self._set_exact_routing_parameters()

        self.mdl = gp.Model(f"{self.algo_name}")
        self.mdl.setParam('OutputFlag', 1)
        if self.time_limit > 0:
            self.mdl.setParam('TimeLimit', self.time_limit)

        self._set_decision_variables()

        self._set_objective()

        self._set_constraints()
        self.mdl.optimize()
        if self.mdl.status == GRB.OPTIMAL or (self.time_limit and self.mdl.SolCount > 0):
            print(f"Model solved with status {self.mdl.status}")
            # self.mdl.write('model.lp')
            # for v in self.mdl.getVars():
                # if v.x > 0.5:
                #     print(f"{v.varName}: {v.x}")

            self.distance = self.mdl.objVal

            self.construct_route_and_item_sequence()
        elif self.mdl.status == GRB.INFEASIBLE:
            print(f"Model could not be solved. Status: {self.mdl.status}")
            self.mdl.computeIIS()
            # self.mdl.write("model.ilp")
            # self.mdl.write("model.lp")
            for c in self.mdl.getConstrs():
                if c.IISConstr:
                    print(f"Infeasible Constraint: {c.ConstrName}")
        else:
            print(f"Model could not be solved. Status: {self.mdl.status}")
        route = Route(route=self.route,
                      annotated_route=self.annotated_route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    def _add_constraint_each_node_is_visited_exactly_once(self):
        for i in range(self.length):
            self.mdl.addConstr(gp.quicksum(self.x[i, j] for j in range(self.length) if i != j) + self.x_end[i] == 1,
                               name=f"constr1_{i}")
            self.mdl.addConstr(gp.quicksum(self.x[j, i] for j in range(self.length) if j != i) + self.x_start[i] == 1,
                               name=f"constr2_{i}")

    def _add_constraint_start_and_end_node_are_visited_once(self):
        self.mdl.addConstr(gp.quicksum(self.x_start[j] for j in range(self.length)) == 1, name="constr3")
        self.mdl.addConstr(gp.quicksum(self.x_end[j] for j in range(self.length)) == 1, name="constr4")

    def _add_subtour_eliminiation_without_time(self):
        for i in range(self.length):
            for j in range(self.length):
                if i != j:
                    self.mdl.addConstr(self.T[i] + 1 <= self.T[j] + self.big_m * (1 - self.x[i, j]), name=f"constr5_{i}_{j}")

    def _add_subtour_eliminiation_with_time(self, travel_time_matrix: pd.DataFrame):
        for i in range(self.length):
            for j in range(self.length):
                if i != j:
                    self.mdl.addConstr(self.T[i] + travel_time_matrix[self.pick_nodes[i]][self.pick_nodes[j]]
                                       <= self.T[j] + self.big_m * (1 - self.x[i, j]), name=f"constr5_{i}_{j}")

    def construct_route_and_item_sequence(self):
        """Generates the route for the exact routing algorithm from solution variables."""

        if self.gen_item_sequence or self.gen_tour:
            current_node = None

            for i in range(self.length):
                if self.x_start[i].x > 0.5:
                    if self.gen_tour:
                        self._get_route_for_tour(self.start_node, self.pick_nodes[i])
                    if self.gen_item_sequence:
                        # self.annotated_route.pop()
                        self.annotated_route.append(RouteNode(self.pick_nodes[i], NodeType.PICK))
                        self.item_sequence.append(self.pick_nodes[i])
                    current_node = i
                    break

            visited = set()
            while True:
                found = False
                for j in range(self.length):
                    if j in visited:
                        continue
                    if self.x[current_node, j].x > 0.5:
                        if self.gen_tour:
                            self._get_route_for_tour(self.pick_nodes[current_node], self.pick_nodes[j])
                        if self.gen_item_sequence:
                            # self.annotated_route.pop()
                            self.item_sequence.append(self.pick_nodes[j])
                            self.annotated_route.append(RouteNode(self.pick_nodes[j], NodeType.PICK))
                        visited.add(current_node)
                        current_node = j
                        found = True
                        break
                if not found:
                    break

            # Endknoten
            for i in range(self.length):
                if self.x_end[i].x > 0.5:
                    if self.gen_tour:
                        self._get_route_for_tour(self.pick_nodes[current_node], self.end_node, with_last_element=True)
                    break

            pick_positions = {n.position for n in self.annotated_route if n.node_type == NodeType.PICK}
            self.annotated_route = [n for n in self.annotated_route if
                                    n.node_type == NodeType.PICK or n.position not in pick_positions]

class ExactTSPRoutingDistance(ExactTSPRouting):
    """Minimizes the distance. Needs Gurobi, with the limits of `ExactTSPRouting`. The time limit is 300
    seconds if none is given.

    **Source.** Missing.
    """
    algo_name = "ExactTSPRoutingDistance"

    def __init__(self,
                 start_node: tuple[int, int], end_node: tuple[int, int], distance_matrix: pd.DataFrame,
                 predecessor_matrix: np.array, picker: list[Resource], gen_tour, gen_item_sequence, big_m=1000,
                 set_time_limit=300, **kwargs):
        super().__init__(start_node, end_node, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix,
                         picker=picker, gen_tour=gen_tour, gen_item_sequence=gen_item_sequence, big_m=big_m, set_time_limit=set_time_limit, **kwargs)

    def _set_exact_routing_parameters(self):
        """Sets the parameters for the exact routing algorithm."""
        self.length = len(self.current_order)
        self.pick_nodes = [pos.pick_node for pos in self.pick_list]
        # self.pick_nodes = self.current_order['pick_node'].tolist()


    def _set_decision_variables(self):
        """Set the decision variables for the exact routing model."""
        self.x = self.mdl.addVars(self.length, self.length, vtype=GRB.BINARY, name="x")
        self.x_start = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="x0j")
        self.x_end = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="xj0")
        self.T = self.mdl.addVars(self.length, vtype=GRB.CONTINUOUS, name="T")

    def _set_objective(self):
        """Set the objective function for the exact routing model."""
        dist_x_i_x_j = gp.quicksum(self.distance_matrix.at[self.pick_nodes[i], self.pick_nodes[j]] * self.x[i, j]
                                   for i in range(self.length) for j in range(self.length) if i != j)
        dist_start_i = gp.quicksum(self.distance_matrix.at[self.start_node, self.pick_nodes[j]] * self.x_start[j]
                                  for j in range(self.length))
        dist_end_j = gp.quicksum(self.distance_matrix.at[self.pick_nodes[j], self.end_node] * self.x_end[j]
                                for j in range(self.length))
        self.mdl.setObjective(dist_x_i_x_j + dist_start_i + dist_end_j, GRB.MINIMIZE)

    def _set_constraints(self):
        """Set the constraints"""

        self._add_constraint_each_node_is_visited_exactly_once()
        self._add_constraint_start_and_end_node_are_visited_once()
        self._add_subtour_eliminiation_without_time()


class ExactTSPRoutingDistanceWithWeightPrecedence(ExactTSPRouting):
    """Minimizes the distance, but heavier articles have to be picked before lighter ones. Articles with
    the same weight can be picked in any sequence. Needs Gurobi, with the limits of `ExactTSPRouting`.
    The time limit is 300 seconds if none is given.

    **Source.** Missing.
    """
    algo_name = "ExactTSPRoutingDistanceWithWeightPrecedence"

    def __init__(self,
                 start_node: tuple[int, int], end_node: tuple[int, int], distance_matrix: pd.DataFrame,
                 predecessor_matrix: np.array, picker: list[Resource], gen_tour, gen_item_sequence,
                 articles: list[Article],
                 big_m=1000,
                 set_time_limit=300, **kwargs):
        super().__init__(start_node, end_node, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix,
                         picker=picker, gen_tour=gen_tour, gen_item_sequence=gen_item_sequence, big_m=big_m,
                         set_time_limit=set_time_limit, **kwargs)
        self.articles = articles
        self.weights = []

    def _set_exact_routing_parameters(self):
        """Sets the parameters for the exact routing algorithm."""
        self.length = len(self.current_order)
        self.pick_nodes = [pos.pick_node for pos in self.pick_list]

        article_weight_map = {article.article_id: article.weight for article in self.articles}

        self.weights = [article_weight_map[pos.article_id] for pos in self.pick_list]

    def _set_decision_variables(self):
        """Set the decision variables for the exact routing model."""
        self.x = self.mdl.addVars(self.length, self.length, vtype=GRB.BINARY, name="x")
        self.x_start = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="x0j")
        self.x_end = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="xj0")
        self.T = self.mdl.addVars(self.length, vtype=GRB.CONTINUOUS, lb=0, ub=self.length - 1, name="T")

    def _set_objective(self):
        """Set the objective function for the exact routing model."""
        dist_x_i_x_j = gp.quicksum(self.distance_matrix.at[self.pick_nodes[i], self.pick_nodes[j]] * self.x[i, j]
                                   for i in range(self.length) for j in range(self.length) if i != j)
        dist_start_i = gp.quicksum(self.distance_matrix.at[self.start_node, self.pick_nodes[j]] * self.x_start[j]
                                   for j in range(self.length))
        dist_end_j = gp.quicksum(self.distance_matrix.at[self.pick_nodes[j], self.end_node] * self.x_end[j]
                                 for j in range(self.length))
        self.mdl.setObjective(dist_x_i_x_j + dist_start_i + dist_end_j, GRB.MINIMIZE)

    def _set_constraints(self):
        self._add_constraint_each_node_is_visited_exactly_once()
        self._add_constraint_start_and_end_node_are_visited_once()
        self._add_subtour_eliminiation_without_time()
        self._add_weight_precedence_constraints()

    def _add_weight_precedence_constraints(self):
        """
        Add constraints ensuring that heavier items are picked before lighter items.
        For all pairs (i, j) where weight[i] > weight[j], ensure T[i] < T[j].
        """
        epsilon = 0.01  # Small value to ensure strict inequality

        for i in range(self.length):
            for j in range(self.length):
                if i != j and self.weights[i] > self.weights[j]:
                    # If item i is heavier than item j, then i must be visited before j
                    # T[i] + epsilon <= T[j]
                    self.mdl.addConstr(
                        self.T[i] + epsilon <= self.T[j],
                        name=f"weight_precedence_{i}_{j}"
                    )


class ExactTSPRoutingTime(ExactTSPRouting):
    """Minimizes the time for walking and picking, with the speed and the time per pick of the first
    picker. Needs Gurobi, with the limits of `ExactTSPRouting`.

    **Limits.**

    - `distance` of the result is this time and not a distance.
    - If two picks have the same location, the tour can leave them out.
    - `big_m` has to be larger than the longest walking time.

    **Source.** Missing.
    """
    algo_name = "ExactTSPRouting"

    def __init__(self,
                 start_node: tuple[int, int], end_node: tuple[int, int], distance_matrix: pd.DataFrame,
                 predecessor_matrix: dict, picker: list[Resource], gen_tour, gen_item_sequence, big_m, set_time_limit,
                 **kwargs):
        super().__init__(start_node, end_node, distance_matrix=distance_matrix, predecessor_matrix=predecessor_matrix,
                         picker=picker, gen_tour=gen_tour, gen_item_sequence=gen_item_sequence, big_m=big_m,
                         set_time_limit=set_time_limit, **kwargs)


        self.travel_time_matrix = self.distance_matrix / self.picker[0].speed

    def _set_exact_routing_parameters(self):
        """Sets the parameters for the exact routing algorithm."""
        self.length = len(self.current_order)
        self.pick_nodes = [pos.pick_node for pos in self.pick_list]
        self.amount_at_pick_nodes = [pos.amount for pos in self.pick_list]

    def _set_decision_variables(self):
        """Set the decision variables for the exact routing model."""
        self.x = self.mdl.addVars(self.length, self.length, vtype=GRB.BINARY, name="x")
        self.x_start = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="x0j")
        self.x_end = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="xj0")
        self.T = self.mdl.addVars(self.length, vtype=GRB.CONTINUOUS, name="T")

    def _set_objective(self):
        time_x_i_x_j = gp.quicksum((self.travel_time_matrix[self.pick_nodes[i]][self.pick_nodes[j]] + self.amount_at_pick_nodes[j] * self.picker[0].time_per_pick)  * self.x[i, j]
                                   for i in range(self.length) for j in range(self.length) if i != j)
        time_start_i = gp.quicksum((self.travel_time_matrix[self.start_node][self.pick_nodes[j]]  + self.amount_at_pick_nodes[j] * self.picker[0].time_per_pick) * self.x_start[j]
                                   for j in range(self.length))
        time_end_j = gp.quicksum(self.travel_time_matrix[self.pick_nodes[j]][self.end_node] * self.x_end[j]
                                 for j in range(self.length))
        self.mdl.setObjective(time_x_i_x_j + time_start_i + time_end_j, GRB.MINIMIZE)

    def _set_constraints(self):

        self._add_constraint_each_node_is_visited_exactly_once()
        self._add_constraint_start_and_end_node_are_visited_once()
        self._add_subtour_eliminiation_with_time(self.travel_time_matrix)


class ExactTSPRoutingMaxCompletionTime(ExactTSPRouting):
    """Meant to minimize the time at which the last pick is done. It cannot be used: it does not fit to
    its base class and raises an error.

    **Source.** Missing.
    """
    algo_name = 'ExactTSPRoutingMaxCompletionTime'

    def __init__(self, batched_list, distance_matrix, tour_matrix, picker, big_m, objective, **kwargs):
        super().__init__(batched_list, distance_matrix, tour_matrix, picker, big_m, objective, **kwargs)

    def _set_exact_routing_parameters(self):
        """Sets the parameters for the exact routing algorithm."""
        self.length = len(self.current_order)
        self.pick_nodes = self.current_order['pick_node'].tolist()
        self.amount_at_pick_nodes = self.current_order['amount'].tolist()

    def _set_decision_variables(self):
        """Set the decision variables for the exact routing model."""
        self.x = self.mdl.addVars(self.length, self.length, vtype=GRB.BINARY, name="x")
        self.x_start = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="x0j")
        self.x_end = self.mdl.addVars(self.length, vtype=GRB.BINARY, name="xj0")
        self.T = self.mdl.addVars(self.length, vtype=GRB.CONTINUOUS, name="T")
        self.C_max = self.mdl.addVar(vtype=GRB.CONTINUOUS, name="C_max")

    def _set_objective(self):
        """Set the objective function for the exact routing model."""
        self.mdl.setObjective(self.C_max, GRB.MINIMIZE)

    def _set_constraints(self):

        self._add_constraint_each_node_is_visited_exactly_once()
        self._add_constraint_start_and_end_node_are_visited_once()
        self._add_subtour_eliminiation_with_time()

        # Constraint for maximum completion time C_max >= T[i] + amount_at_pick_nodes[i] * time_to_pick for all i
        for i in range(self.length):
            self.mdl.addConstr(self.C_max >= self.T[i] + self.amount_at_pick_nodes[i] * self.picker[0]['time_to_pick'],
                               name=f"constr_C_max_{i}")


class RatliffRosenthalRouting(Routing):
    """Finds a shortest tour. Gurobi is not needed.

    **Rule.** The method goes through the aisles from left to right. After each aisle it keeps only the
    shortest one of all partial tours that can be continued in the same way.

    **Limits.**

    - The warehouse is one block with cross aisles only at the front and at the rear.
    - Aisles have the numbers 1 to `n_aisles`, locations 1 to `n_pick_locations`. All neighboring
      aisles have the same distance, and so have all neighboring locations.
    - The distance is calculated from these numbers and not from `distance_matrix`.
    - Start and end are at the front of the same aisle. The way between them and the aisle counts as
      two times `dist_end`; `dist_start` is not used.
    - With `gen_tour`, the predecessor matrix and the node indices are needed.

    **Source.** Ratliff and Rosenthal (1983), Order-picking in a rectangular warehouse: a solvable
    case of the traveling salesman problem, Operations Research 31(3), p. 507-521.
    """
    algo_name = "RatliffRosenthalRouting"

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 closest_node_to_start: tuple[int, int],
                 min_aisle_position: int,
                 max_aisle_position: int,
                 picker: list[Resource],
                 n_aisles: int,
                 n_pick_locations: int,
                 dist_aisle: float,
                 dist_pick_locations: float,
                 dist_aisle_location: float,
                 dist_start: float,
                 dist_end: float,
                 gen_tour: bool = False,
                 gen_item_sequence: bool = False,
                 **kwargs):
        super().__init__(start_node, end_node, closest_node_to_start, min_aisle_position, max_aisle_position,
                         picker, gen_tour, gen_item_sequence, **kwargs)

        # self.algo_name = "RatliffRosenthal"
        self.state_graph = nx.DiGraph()
        self.n_aisles = n_aisles
        self.n_pick_locations = n_pick_locations
        self.dist_aisle = dist_aisle
        self.dist_pick_locations = dist_pick_locations
        self.dist_aisle_location = dist_aisle_location
        self.dist_start = dist_start
        self.dist_end = dist_end
        self.depot = closest_node_to_start

    def _run(self, input_data: list[PickPosition]):
        """ Entry point for solving the routing problem. """
        self.pick_list = input_data
        self.current_order = list(input_data)
        self.reset_parameters()
        self.state_graph = nx.DiGraph()
        self.build_state_space()
        start_node = (1, ("0", "0", "0C"), "-")
        end_node = (self.n_aisles + 1, ("0", "0", "1C"), "-")
        self.path = nx.shortest_path(self.state_graph, start_node, end_node, weight='weight', method="bellman-ford")
        self.distance = nx.path_weight(self.state_graph, self.path, weight='weight')
        self.T = self._construct_picker_tour()
        if self.gen_tour:
            self._reconstruct_route()

        route = Route(route=self.route,
                      item_sequence=self.item_sequence,
                      distance=self.distance,
                      annotated_route=self.annotated_route if self.gen_tour else None,
                      )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    def _reconstruct_route(self) -> None:
        """Expand an Euler tour of the DP edges into executable network nodes."""
        self._get_route_for_tour(self.start_node, self.depot)
        for source, target in nx.eulerian_circuit(self.T, source=self.depot):
            self._get_route_for_tour(source, target)
        self._get_route_for_tour(self.depot, self.end_node, with_last_element=True)

        remaining = defaultdict(list)
        for position in self.pick_list:
            remaining[position.pick_node].append(position)
        annotated = []
        for node in self.annotated_route:
            annotated.append(node)
            for _ in remaining.pop(node.position, []):
                annotated.append(RouteNode(node.position, NodeType.PICK))
                if self.gen_item_sequence:
                    self.item_sequence.append(node.position)
        if remaining:
            raise ValueError(f"RR route did not visit pick nodes: {list(remaining)}")
        self.annotated_route = annotated

    def build_state_space(self):
        start_node = (1, ("0", "0", "0C"), "-")
        end_node = (self.n_aisles + 1, ("0", "0", "1C"), "-")
        self.state_graph.add_node(start_node, type="start_node", pos=(0, 6))
        self.state_graph.add_node(end_node, type="end_node", pos=(self.n_aisles + 1, 7))

        for j in range(1, self.n_aisles + 2):
            for i, eq_class in enumerate(equivalence_classes):
                for stage in ["-", "+"]:
                    if (j == 1 and stage == "-") or (j == self.n_aisles + 1 and stage == "+"):
                        continue
                    x = 2 * (j - 1) + (1.5 if stage == "+" else 0.5)
                    self.state_graph.add_node((j, eq_class, stage), pos=(x, i))

        self._add_first_aisle_transitions()
        self._add_cross_aisle_transitions(1)
        for j in range(2, self.n_aisles + 1):
            self._add_aisle_transitions(j)
            self._add_cross_aisle_transitions(j)

    def _get_aisle_orders(self, j: int) -> list[PickPosition]:
        return [pos for pos in self.pick_list if pos.pick_node[0] == j]

    @staticmethod
    def largest_gap(order_list: list[PickPosition]):
        y_coords = sorted(pos.pick_node[1] for pos in order_list)
        if len(y_coords) < 2:
            return 0, (None, None)
        gaps = [(y_coords[i+1] - y_coords[i], (y_coords[i], y_coords[i+1])) for i in range(len(y_coords) - 1)]
        return max(gaps, key=lambda x: x[0], default=(0, (None, None)))

    def one_pass(self):
        return self.dist_pick_locations * (self.n_pick_locations - 1) + 2 * self.dist_aisle_location

    def two_pass(self):
        return 2 * self.one_pass()

    def top(self, pick_node_y: int):
        distance = (self.n_pick_locations - pick_node_y) * self.dist_pick_locations
        return 2 * distance + 2 * self.dist_aisle_location

    def bottom(self, pick_node_y: int):
        distance = (pick_node_y - 1) * self.dist_pick_locations
        return 2 * distance + 2 * self.dist_aisle_location

    def gap(self, gap_size: int):
        return 2 * self.one_pass() - 2 * gap_size

    def void(self):
        return 0

    def cross_aisle_cost(self, cross_aisle_action: tuple[int, int]):
        return self.dist_aisle * sum(cross_aisle_action)

    def cost_fn_wrapper(self, order_subset: list[PickPosition], transition: str, node=None):
        if not order_subset:
            assert transition == "void", f"Invalid transition '{transition}' on empty order subset"
        cost = self.void()
        if transition == "one_pass":
            cost = self.one_pass()
        elif transition == "two_pass":
            cost = self.two_pass()
        elif transition == "top":
            pick_y = node if node else min(pos.pick_node[1] for pos in order_subset)
            cost = self.top(pick_y)
            node = pick_y
        elif transition == "bottom":
            pick_y = node if node else max(pos.pick_node[1] for pos in order_subset)
            cost = self.bottom(pick_y)
            node = pick_y
        elif transition == "gap":
            if node:
                lg = max(node) - min(node)
            else:
                lg, node = self.largest_gap(order_subset)
            cost = self.gap(lg * self.dist_pick_locations)
        return cost, node

    def _add_first_aisle_transitions(self):
        aisle_orders = self._get_aisle_orders(1)
        initial_state = ("0", "0", "0C")
        if not aisle_orders:
            allowed_actions = [6]  # void only
        else:
            allowed_actions = [a for a in aisle_mapping.keys() if a != 6]
        for action in allowed_actions:
            if action == 6 and aisle_orders:
                continue
            cost, node = self.cost_fn_wrapper(aisle_orders, aisle_mapping[action])
            cost += 2 * self.dist_end if self.depot[0] == 1 else 0
            from_state = (1, initial_state, "-")
            to_state = (1, table_I[initial_state][action], "+")
            self.state_graph.add_edge(from_state, to_state, weight=cost, action=action, action_node=node)

    def _add_aisle_transitions(self, j: int):
        depot_aisle = self.depot[0]
        is_depot_aisle = (j == depot_aisle)
        aisle_orders = self._get_aisle_orders(j)
        for prev_eq_class in equivalence_classes:
            already_visited = {c: np.inf for c in equivalence_classes}
            if not aisle_orders:
                allowed_actions = [6]  # void only
            else:
                allowed_actions = [a for a in aisle_mapping.keys() if a != 6]

            for action in allowed_actions:
                if action in table_I[prev_eq_class]:
                    if action == 6:
                        if len(aisle_orders) > 0:
                            # skip void action if aisle has picks
                            continue
                    current_eq_class = table_I[prev_eq_class][action]
                    cost, node = self.cost_fn_wrapper(aisle_orders, aisle_mapping[action])
                    if is_depot_aisle:
                        cost += 2 * self.dist_end
                    if current_eq_class:
                        if cost < already_visited[current_eq_class]:
                            # Edges to the same state overwrite each other, only keep best
                            from_state = (j, prev_eq_class, "-")
                            to_state = (j, current_eq_class, "+")
                            self.state_graph.add_edge(from_state, to_state, weight=cost, action=action,
                                                      action_node=node)
                            already_visited[current_eq_class] = cost

    def _add_cross_aisle_transitions(self, j: int):
        for prev_eq_class in equivalence_classes:
            for cross_id, current_eq_class in table_II[prev_eq_class].items():
                if current_eq_class and self._is_valid_cross_aisle_transition(j, prev_eq_class, cross_aisle_mapping[cross_id]):
                    cost = self.cross_aisle_cost(cross_aisle_mapping[cross_id])
                    from_state = (j, prev_eq_class, "+")
                    to_state = (j+1, current_eq_class, "-")
                    self.state_graph.add_edge(from_state, to_state, weight=cost, action=cross_aisle_mapping[cross_id])

    def _is_valid_cross_aisle_transition(self, j, prev_eq_class, cross_aisle_action):
        is_depot_aisle = (j == self.depot[0])
        action = f"{cross_aisle_action[0]}{cross_aisle_action[1]}"

        if prev_eq_class == ("U", "U", "1C"):
            return action == "11"
        if prev_eq_class == ("E", "0", "1C"):
            return action in ["22", "20", "00"] if not is_depot_aisle else action == "22"
        if prev_eq_class == ("0", "E", "1C"):
            return action in ["02", "22", "00"]
        if prev_eq_class == ("E", "E", "1C"):
            return action in ["20", "02", "22", "00"]
        if prev_eq_class == ("E", "E", "2C"):
            return action == "22"
        if prev_eq_class == ("0", "0", "0C"):
            return action == "02" if is_depot_aisle else action == "00"
        if prev_eq_class == ("0", "0", "1C"):
            return action == "00" and not is_depot_aisle
        return False

    def _construct_picker_tour(self) -> nx.MultiGraph:
        assert hasattr(self, "path") and self.path, "No DP path found."
        T = nx.MultiGraph()

        for i in range(len(self.path) - 1):
            from_state = self.path[i]
            to_state = self.path[i + 1]
            edge_data = self.state_graph.get_edge_data(from_state, to_state)

            current_aisle = from_state[0]
            action = edge_data.get("action")
            node_info = edge_data.get("action_node")

            # Handle cross-aisle transitions
            if isinstance(action, tuple):  # e.g., (1, 0) for front & back cross-aisle moves
                a_edge, b_edge = action
                for _ in range(a_edge):
                    T.add_edge((current_aisle, self.n_pick_locations + 1),
                               (current_aisle + 1, self.n_pick_locations + 1))
                for _ in range(b_edge):
                    T.add_edge((current_aisle, 0), (current_aisle + 1, 0))
                continue  # done with this transition

            # Aisle transition — determine pick structure
            transition_type = aisle_mapping.get(action)
            aisle_orders = self._get_aisle_orders(current_aisle)
            pick_positions = sorted([pos.pick_node[1] for pos in aisle_orders])

            if transition_type == "one_pass":
                T.add_edge((current_aisle, 0), (current_aisle, self.n_pick_locations + 1))

            elif transition_type == "two_pass":
                T.add_edge((current_aisle, 0), (current_aisle, self.n_pick_locations + 1))
                T.add_edge((current_aisle, 0), (current_aisle, self.n_pick_locations + 1))

            elif transition_type == "top" and isinstance(node_info, int):
                T.add_edge((current_aisle, self.n_pick_locations + 1), (current_aisle, node_info))
                T.add_edge((current_aisle, node_info), (current_aisle, self.n_pick_locations + 1))

            elif transition_type == "bottom" and isinstance(node_info, int):
                T.add_edge((current_aisle, 0), (current_aisle, node_info))
                T.add_edge((current_aisle, node_info), (current_aisle, 0))

            elif transition_type == "gap" and isinstance(node_info, tuple):
                y_min, y_max = node_info
                if y_min is not None and y_max is not None:
                    T.add_edge((current_aisle, 0), (current_aisle, y_min))
                    T.add_edge((current_aisle, y_min), (current_aisle, 0))
                    T.add_edge((current_aisle, self.n_pick_locations + 1), (current_aisle, y_max))
                    T.add_edge((current_aisle, y_max), (current_aisle, self.n_pick_locations + 1))

            elif transition_type == "void":
                continue  # skip void

            else:
                print(f"Unhandled action: {action} ({transition_type}), node_info: {node_info}")

        return T

    def get_item_sequence_from_path(self) -> list[PickPosition]:
        """
        Extracts the ordered pick sequence from the dynamic programming path (self.path).
        Returns:
            list[PickPosition]: ordered item sequence along the optimal tour.
        """
        assert hasattr(self, "path") and self.path, "No DP path found."
        picked_items = []

        for i in range(len(self.path) - 1):
            from_state = self.path[i]
            to_state = self.path[i + 1]
            edge_data = self.state_graph.get_edge_data(from_state, to_state)

            action = edge_data.get("action")
            action_node = edge_data.get("action_node")

            # Skip cross-aisle transitions
            if isinstance(action, tuple):
                continue

            transition_type = aisle_mapping.get(action)
            aisle = from_state[0]
            aisle_orders = self._get_aisle_orders(aisle)
            if not aisle_orders:
                continue

            if transition_type == "one_pass" or transition_type == "two_pass":
                # Sort by y-coordinate, front-to-back
                sorted_orders = sorted(aisle_orders, key=lambda o: o.pick_node[1])
                picked_items.extend(sorted_orders)

            elif transition_type == "top" and isinstance(action_node, int):
                # Top-down: high y → low y
                picked_items.extend(sorted(
                    [o for o in aisle_orders if o.pick_node[1] >= action_node],
                    key=lambda o: o.pick_node[1], reverse=True))

            elif transition_type == "bottom" and isinstance(action_node, int):
                # Bottom-up: low y → high y
                if aisle == 3:
                    print()
                picked_items.extend(sorted(
                    [o for o in aisle_orders if o.pick_node[1] <= action_node],
                    key=lambda o: o.pick_node[1]))

            elif transition_type == "gap" and isinstance(action_node, tuple):
                y_min, y_max = action_node
                if y_min is not None and y_max is not None:
                    # Front-to-gap, then back-to-gap (typical assumption)
                    front_picks = [o for o in aisle_orders if o.pick_node[1] <= y_min]
                    back_picks = [o for o in aisle_orders if o.pick_node[1] >= y_max]
                    picked_items.extend(sorted(front_picks, key=lambda o: o.pick_node[1]))
                    picked_items.extend(sorted(back_picks, key=lambda o: o.pick_node[1], reverse=True))

            # Void means no picks
            elif transition_type == "void":
                continue

            else:
                print(f"Unhandled transition {transition_type} for aisle {aisle}, skipping.")

        return picked_items

    def plot_picker_tour(self, T: nx.MultiGraph):
        """
        Visualizes the picker tour graph T as a 2D warehouse layout.
        Nodes are (aisle, pick_y) positions.
        """
        pos = {}
        labels = {}
        # Place nodes in grid layout: aisle = x, pick_y = y
        for node in T.nodes:
            aisle, y = node
            x_pos = aisle
            y_pos = y
            pos[node] = (x_pos, y_pos)
            labels[node] = f"{aisle},{y}"
        plt.figure(figsize=(10, 6))
        nx.draw(T, pos, with_labels=True, labels=labels,
                node_size=500, node_color="skyblue", edge_color="gray", font_size=8)
        plt.title("Picker Tour")
        plt.xlabel("Aisle")
        plt.ylabel("Pick Position")
        plt.xlim(0, self.n_aisles + 2)
        plt.ylim(-1, self.n_pick_locations + 2)
        plt.grid(True)
        plt.show()


class RatliffRosenthalScatteredRouting(RatliffRosenthalRouting):
    """Chooses the storage locations and finds the tour together, so that the distance is as short as
    possible. For scattered storage, where an article is at several locations. Gurobi is needed.

    **Rule.** As Ratliff/Rosenthal, but with several possible ways through each aisle that pick
    different amounts. Gurobi selects the ways so that the demand is met.

    **Limits.**

    - The limits of `RatliffRosenthalRouting` apply.
    - There is no time limit. If Gurobi finds no optimal solution, an error is raised.
    - The result has the distance and the chosen locations, but no tour yet.
    - The orders of the result have no dates, because the order positions have none.

    **Source.** Heßler and Irnich (2024), Exact solution of the single-picker routing problem with
    scattered storage, INFORMS Journal on Computing 36(6), p. 1417-1435,
    https://doi.org/10.1287/ijoc.2023.0075. Not compared with the code yet.
    """

    algo_name = "RatliffRosenthalScattered"

    def __init__(self, storage_locations: StorageLocations, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.storage_locations = storage_locations
        if not hasattr(storage_locations, "article_location_mapping") or \
                storage_locations.article_location_mapping is None:
            storage_locations.build_article_location_mapping()

        self.state_graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.demand: dict[int, int] = {}
        self.aisle_content: dict[int, list[dict]] = defaultdict(list)
        self.total_warehouse_supply: dict[int, int] = defaultdict(int)
        self.aisle_total_supply: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def _run(self, input_data: list[OrderPosition]):
        """Solve the SPRP-SS.

        Parameters
        ----------
        input_data : list[OrderPosition]
            Unresolved order positions with ``article_id`` and ``amount``.

        The route gets a batch with the chosen locations. Its orders have no dates, because the
        order positions have none.
        """
        self.state_graph = nx.MultiDiGraph()

        # 1. Aggregate demand per article
        self.demand = defaultdict(int)
        for position in input_data:
            self.demand[position.article_id] += position.amount

        # 2. Build aisle content from storage locations
        self._build_aisle_content()

        # 3. Build extended state space (overridden aisle transitions)
        self.build_state_space()

        # 4. Solve IP (Eq 1a-1d)
        route_edges = self._solve_ip()
        print("DP PATH:")
        for u, v, k, data in route_edges:
            action = data.get("action")
            print(f"  {u} -> {v}  action={action}  node={data.get('action_node')}  "
                  f"cost={data['weight']}  supply={data.get('supply', {})}")
        print(f"Total: {sum(d['weight'] for _, _, _, d in route_edges)}")
        # 5. Reconstruct tour
        self.distance = sum(d["weight"] for _, _, _, d in route_edges)
        self.T = self._construct_scattered_tour(route_edges)

        route = Route(
            route=[],
            item_sequence=[],
            distance=self.distance,
            batch=BatchObject(batch_id=0, orders=self._pick_orders(input_data, route_edges)),
        )
        return RoutingSolution(algo_name=self.algo_name, route=route)

    def _pick_orders(self, positions: list[OrderPosition], route_edges: list[tuple]) -> list[WarehouseOrder]:
        """Take the articles from the locations that the tour passes, largest stock first."""
        stock = defaultdict(list)
        for _, _, _, edge in route_edges:
            for item in self.aisle_content.get(edge.get("aisle"), []):
                if any(low <= item["y"] <= high for low, high in edge["coverage"]):
                    stock[item["article_id"]].append([item["amount"], (edge["aisle"], item["y"])])
        for locations in stock.values():
            locations.sort(key=lambda location: -location[0])

        demand = defaultdict(int)
        names = {}
        for position in positions:
            demand[position.order_number, position.article_id] += position.amount
            names[position.article_id] = position.article_name

        picks = defaultdict(list)
        for (order_number, article_id), amount in demand.items():
            remaining = amount
            for location in stock[article_id]:
                quantity = min(remaining, location[0])
                if quantity > 0:
                    location[0] -= quantity
                    remaining -= quantity
                    picks[order_number].append(PickPosition(
                        order_number=order_number,
                        article_id=article_id,
                        amount=amount,
                        pick_node=location[1],
                        in_store=quantity,
                        article_name=names[article_id],
                    ))
        return [WarehouseOrder(order_id=order_number, pick_positions=order_picks)
                for order_number, order_picks in picks.items()]

    def _build_aisle_content(self):
        self.aisle_content = defaultdict(list)
        self.total_warehouse_supply = defaultdict(int)
        self.aisle_total_supply = defaultdict(lambda: defaultdict(int))

        for article_id in self.demand:
            for loc in self.storage_locations.get_locations_by_article_id(article_id):
                j, y = int(loc.x), int(loc.y)
                self.aisle_content[j].append({
                    "y": y,
                    "article_id": loc.article_id,
                    "amount": loc.amount,
                })
                self.total_warehouse_supply[article_id] += loc.amount
                self.aisle_total_supply[j][article_id] += loc.amount

    def _get_relevant_y(self, aisle_index: int) -> list[int]:
        return sorted({item["y"] for item in self.aisle_content.get(aisle_index, [])})

    def _add_first_aisle_transitions(self):
        """Aisle transitions for the first aisle (SS-extended)."""
        self._add_aisle_transitions_for(j=1, prev_states=[("0", "0", "0C")])

    def _add_aisle_transitions(self, j: int):
        """Aisle transitions for subsequent aisles (SS-extended)."""
        self._add_aisle_transitions_for(j=j, prev_states=equivalence_classes)

    def _add_aisle_transitions_for(self, j: int, prev_states: list):
        is_depot_aisle = (j == self.depot[0])
        depot_cost = 2 * self.dist_end if is_depot_aisle else 0
        relevant_y = self._get_relevant_y(j)

        for prev_eq in prev_states:
            candidates = []

            # --- Void ---
            next_eq = self._next_state(prev_eq, 6)
            if next_eq:
                candidates.append(self._make_candidate(
                    j, prev_eq, next_eq, "void", None,
                    self.void() + depot_cost, [],
                ))

            # --- One pass ---
            next_eq = self._next_state(prev_eq, 1)
            if next_eq:
                candidates.append(self._make_candidate(
                    j, prev_eq, next_eq, "one_pass", None,
                    self.one_pass() + depot_cost,
                    [(0, self.n_pick_locations)],
                ))

            # --- Two pass ---
            next_eq = self._next_state(prev_eq, 5)
            if next_eq:
                candidates.append(self._make_candidate(
                    j, prev_eq, next_eq, "two_pass", None,
                    self.two_pass() + depot_cost,
                    [(0, self.n_pick_locations)],
                ))

            # --- Top(p): increasing order, break on infeasibility (Eq 1) ---
            next_eq = self._next_state(prev_eq, 2)
            if next_eq and relevant_y:
                for p in relevant_y:
                    cand = self._make_candidate(
                        j, prev_eq, next_eq, "top", p,
                        self.top(p) + depot_cost,
                        [(p, self.n_pick_locations)],
                    )
                    if not self._is_edge_feasible(cand["supply"], j):
                        break
                    candidates.append(cand)

            # --- Bottom(p): decreasing order, break on infeasibility (Eq 1) ---
            next_eq = self._next_state(prev_eq, 3)
            if next_eq and relevant_y:
                for p in reversed(relevant_y):
                    cand = self._make_candidate(
                        j, prev_eq, next_eq, "bottom", p,
                        self.bottom(p) + depot_cost,
                        [(0, p)],
                    )
                    if not self._is_edge_feasible(cand["supply"], j):
                        break
                    candidates.append(cand)

            # --- Gap(h, i): structured enumeration with monotone pruning (Eq 1) ---
            next_eq = self._next_state(prev_eq, 4)
            if next_eq and len(relevant_y) >= 2:
                n = len(relevant_y)
                for h_idx in range(n - 1):
                    h = relevant_y[h_idx]
                    feasible_row = False
                    for i_idx in range(h_idx + 1, n):
                        i = relevant_y[i_idx]
                        gap_distance = (i - h) * self.dist_pick_locations
                        cand = self._make_candidate(
                            j, prev_eq, next_eq, "gap", (h, i),
                            self.gap(gap_distance) + depot_cost,
                            [(0, h), (i, self.n_pick_locations)],
                        )
                        if not self._is_edge_feasible(cand["supply"], j):
                            break
                        feasible_row = True
                        candidates.append(cand)
                    if not feasible_row:
                        break

            # Dominance pruning (Section 2.3): skip if too many candidates
            feasible = [c for c in candidates
                        if self._is_edge_feasible(c["supply"], j)]

            if len(feasible) > 5000:
                for cand in feasible:
                    self._emit_edge(cand)
            else:
                for cand in self._prune_dominated(feasible, j):
                    self._emit_edge(cand)

    @staticmethod
    def _next_state(prev_eq, action_id) -> Optional[tuple]:
        """Look up the next equivalence class from table_I, or None."""
        return table_I.get(prev_eq, {}).get(action_id)

    def _make_candidate(self, j, prev_eq, next_eq, action_type,
                        action_node, cost, coverage):
        """Build a candidate edge dict with supply calculation."""
        return {
            "from": (j, prev_eq, "-"),
            "to": (j, next_eq, "+"),
            "weight": cost,
            "action_type": action_type,
            "action_node": action_node,
            "aisle": j,
            "supply": self._calculate_supply(j, coverage),
            "coverage": coverage,
        }

    def _emit_edge(self, cand):
        """Add a candidate edge to the MultiDiGraph."""
        f, t = cand["from"], cand["to"]
        if f in self.state_graph and t in self.state_graph:
            self.state_graph.add_edge(
                f, t,
                weight=cand["weight"],
                action=cand["action_type"],
                action_node=cand["action_node"],
                aisle=cand["aisle"],
                supply=cand["supply"],
                coverage=cand["coverage"],
            )

    def _add_cross_aisle_transitions(self, j: int):
        """Cross-aisle transitions from stage j+ to (j+1)-.

        Uses the same depot connectivity constraints as the base class.
        These are structural requirements of the Ratliff-Rosenthal DP
        and apply identically to SPRP-SS (Section 2 of Lueke et al.).
        """
        for prev_eq in equivalence_classes:
            for cross_id, next_eq in table_II.get(prev_eq, {}).items():
                if not next_eq:
                    continue
                cross_action = cross_aisle_mapping[cross_id]
                if not self._is_valid_cross_aisle_transition(j, prev_eq, cross_action):
                    continue
                cost = self.cross_aisle_cost(cross_action)
                f = (j, prev_eq, "+")
                t = (j + 1, next_eq, "-")
                if f in self.state_graph and t in self.state_graph:
                    self.state_graph.add_edge(f, t, weight=cost, action=cross_action)

    def _calculate_supply(self, aisle_index: int,
                          coverage: list[tuple[int, int]]) -> dict[int, int]:
        """Calculate b_se: units of each article collected by this action.

        Parameters
        ----------
        aisle_index : int
        coverage : list of (y_min, y_max) inclusive ranges visited
        """
        supply: dict[int, int] = defaultdict(int)
        for item in self.aisle_content.get(aisle_index, []):
            for y_min, y_max in coverage:
                if y_min <= item["y"] <= y_max:
                    supply[item["article_id"]] += item["amount"]
                    break  # don't double-count across overlapping ranges
        return dict(supply)

    # Feasibility pruning (Eq 1)
    def _is_edge_feasible(self, edge_supply: dict, aisle_index: int) -> bool:
        """Check necessary feasibility condition (Eq 1 of Lueke et al.).

        If we take this edge in aisle j, can all article demands still be
        met using this edge's supply plus everything in other aisles?
        """
        for article_id, required in self.demand.items():
            supply_other = (
                    self.total_warehouse_supply[article_id]
                    - self.aisle_total_supply[aisle_index][article_id]
            )
            supply_this = edge_supply.get(article_id, 0)
            if supply_other + supply_this < required:
                return False
        return True

    # Dominance pruning (Section 3)
    def _prune_dominated(self, candidates: list[dict], aisle_index: int) -> list[dict]:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for c in candidates:
            key = (c["from"], c["to"])
            groups[key].append(c)

        result = []
        for key, group in groups.items():
            group.sort(key=lambda c: c["weight"])
            survived: list[dict] = []
            for cand in group:
                dominated = False
                for surv in survived:
                    if surv["weight"] <= cand["weight"]:
                        if all(surv["supply"].get(a, 0) >= cand["supply"].get(a, 0)
                               for a in self.demand):
                            dominated = True
                            break
                if not dominated:
                    survived.append(cand)
            result.extend(survived)
        return result

    # IP formulation (Eq 1a-1d)
    def _solve_ip(self) -> list[tuple]:
        """Solve the SPRP-SS integer programme with Gurobi.

        Returns ordered list of (u, v, key, data) edge tuples.
        """
        start_node = (1, ("0", "0", "0C"), "-")
        end_node = (self.n_aisles + 1, ("0", "0", "1C"), "-")

        mdl = gp.Model("SPRP_SS")
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("Threads", 1)

        # Binary variable per edge
        edge_list = list(self.state_graph.edges(keys=True, data=True))
        x = {}
        for u, v, k, data in edge_list:
            x[(u, v, k)] = mdl.addVar(vtype=gp.GRB.BINARY, obj=data["weight"])
        mdl.update()

        # (1b) Flow conservation
        for node in self.state_graph.nodes():
            out_expr = gp.quicksum(
                x[(u, v, k)]
                for u, v, k in self.state_graph.out_edges(node, keys=True)
            )
            in_expr = gp.quicksum(
                x[(u, v, k)]
                for u, v, k in self.state_graph.in_edges(node, keys=True)
            )
            if node == start_node:
                rhs = 1
            elif node == end_node:
                rhs = -1
            else:
                rhs = 0
            mdl.addConstr(out_expr - in_expr == rhs)

        # (1c) Covering constraints
        for article_id, qty_needed in self.demand.items():
            terms = []
            for u, v, k, data in edge_list:
                b = data.get("supply", {}).get(article_id, 0)
                if b > 0:
                    terms.append(b * x[(u, v, k)])
            if not terms:
                raise ValueError(
                    f"Article {article_id} (demand={qty_needed}): "
                    f"no supply edge exists. Instance infeasible."
                )
            mdl.addConstr(gp.quicksum(terms) >= qty_needed)

        mdl.optimize()
        if mdl.status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"SPRP-SS IP status {mdl.status}")

        # Extract and order selected edges
        selected = [
            (u, v, k, data)
            for u, v, k, data in edge_list
            if x[(u, v, k)].X > 0.5
        ]
        return self._order_path(selected, start_node, end_node)

    @staticmethod
    def _order_path(edges, start_node, end_node):
        """Order selected edges into a sequential path from start to end."""
        succ = {u: (u, v, k, d) for u, v, k, d in edges}
        path, current = [], start_node
        while current != end_node:
            if current not in succ:
                raise RuntimeError(f"Path broken at {current}")
            edge = succ[current]
            path.append(edge)
            current = edge[1]
        return path

    def _construct_scattered_tour(self, route_edges) -> nx.MultiGraph:
        """Reconstruct the picker tour graph T from selected edges."""
        T = nx.MultiGraph()

        for u, v, k, data in route_edges:
            action = data.get("action")
            aisle = data.get("aisle", u[0])

            # Cross-aisle
            if isinstance(action, tuple):
                a_edge, b_edge = action
                for _ in range(a_edge):
                    T.add_edge((aisle, self.n_pick_locations + 1),
                               (aisle + 1, self.n_pick_locations + 1))
                for _ in range(b_edge):
                    T.add_edge((aisle, 0), (aisle + 1, 0))
                continue

            coverage = data.get("coverage", [])

            if action == "void":
                continue

            elif action in ("one_pass", "two_pass"):
                passes = 1 if action == "one_pass" else 2
                for _ in range(passes):
                    T.add_edge((aisle, 0), (aisle, self.n_pick_locations + 1))

            elif action in ("top", "bottom"):
                if coverage:
                    y_start, y_end = coverage[0]
                    anchor = self.n_pick_locations + 1 if action == "top" else 0
                    turn = y_start if action == "top" else y_end
                    T.add_edge((aisle, anchor), (aisle, turn))
                    T.add_edge((aisle, turn), (aisle, anchor))

            elif action == "gap":
                if len(coverage) == 2:
                    seg_bot, seg_top = coverage
                    T.add_edge((aisle, 0), (aisle, seg_bot[1]))
                    T.add_edge((aisle, seg_bot[1]), (aisle, 0))
                    T.add_edge((aisle, self.n_pick_locations + 1), (aisle, seg_top[0]))
                    T.add_edge((aisle, seg_top[0]), (aisle, self.n_pick_locations + 1))

        return T