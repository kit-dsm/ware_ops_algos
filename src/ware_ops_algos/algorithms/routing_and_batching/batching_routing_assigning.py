import time

import pandas as pd
import numpy as np
from abc import ABC
from gurobipy import *
import gurobipy as gp

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, NodeType, Route, RouteNode, RoutingSolution, WarehouseOrder,
)
# from ware_ops_algos.algorithms.batching.batching_utils import build_pick_lists
from ware_ops_algos.domain_models import PickCart

from ware_ops_algos.algorithms.routing.routing import Routing, check_solved


class RoutingBatchingAssigning(Routing, ABC):
    """Base class for routing algorithms.
    :param network_graph: the network graph
    :param order_list: list of orders or just one order, each order is a dictionary with at least keys 'batch_number' or 'order_number'
    :param distance_matrix: the distance matrix
    :param pick_cart: cart that all pickers have
    :param kwargs: additional keyword arguments"""

    def __init__(self,
                 start_node: tuple[int, int],
                 end_node: tuple[int, int],
                 distance_matrix: pd.DataFrame,
                 predecessor_matrix: np.array,
                 pick_cart: PickCart,
                 gen_tour: bool = False,
                 gen_item_sequence: bool = False,
                 time_limit: int | None =None,
                 **kwargs):

        super().__init__(
            start_node=start_node,
            end_node=end_node,
            closest_node_to_start=(0,0),
            min_aisle_position=0,
            max_aisle_position=0,
            distance_matrix=distance_matrix,
            predecessor_matrix=predecessor_matrix,
            gen_tour=gen_tour,
            gen_item_sequence=gen_item_sequence,
            **kwargs
        )

        self.pick_cart = pick_cart
        self.distance_per_batch = None # Placeholder for distances
        self.solution = None

        self.current_order = None
        self.pick_list = None
        self.routing_algo = None



        self.list_item_pick_locations = None
        self.list_item_numbers = None
        self.list_item_amounts = None
        self.list_order_numbers = None

        self.x_start = None  # Start decision variables
        self.x_end = None  # End decision variables
        self.x = None  # Routing decision variables
        self.w = None  # Assignment decision variables
        self.T = None  # Time decision variables
        self.y = None  # Order assignment decision variables
        self.z = None  # Item assignment decision variables
        self.C_bp = None  # Completion time per batch
        self.C_max = None  # Maximum completion time
        self.C_max_p = None  # Maximum completion time per picker

        self.range_item_number = None  # Range of item numbers
        self.set_order_numbers = None  # Set of order numbers
        self.set_batch_numbers = None  # Set of batch numbers



        self.gen_tour = gen_tour  # Generate tour
        self.gen_item_sequence = gen_item_sequence  # Generate item sequence
        self.time_limit = time_limit


    def _construct_nodes(self, b):
        """Generates the nodes of the tour from solution variables."""
        self.nodes = []

        if not (self.gen_tour or self.gen_item_sequence):
            return

        current_index = None

        # Startknoten finden
        for i in self.range_item_number:
            if self.x_start[i, b].x > 0.5:
                if self.gen_tour:
                    self._get_route_for_tour(self.start_node, self.list_item_pick_locations[i])
                if self.gen_item_sequence:
                    self.nodes.append(RouteNode(self.list_item_pick_locations[i], NodeType.PICK))
                current_index = i
                break  # Nur ein Startpunkt

        if current_index is None:
            print("⚠️ Kein Startpunkt gefunden – möglicherweise ungültige Lösung.")
            return

        # Iterativ durch die Pickknoten
        visited = {current_index}
        while True:
            found = False
            for j in self.range_item_number:
                if j in visited:
                    continue
                if self.x[current_index, j, b].x > 0.5:
                    if self.gen_tour:
                        self._get_route_for_tour(self.list_item_pick_locations[current_index],
                                                 self.list_item_pick_locations[j])
                    if self.gen_item_sequence:
                        self.nodes.append(RouteNode(self.list_item_pick_locations[j], NodeType.PICK))
                    visited.add(j)
                    current_index = j
                    found = True
                    break
            if not found:
                break

        # Endknoten anhängen
        for i in self.range_item_number:
            if self.x_end[i, b].x > 0.5:
                if self.gen_tour:
                    self._get_route_for_tour(self.list_item_pick_locations[current_index], self.end_node,
                                             with_last_element=True)
                break


class ExactCombinedBatchingRouting(RoutingBatchingAssigning):
    """
    Exact MIP for the joint Order-Batching and Picker-Routing Problem (OBRP)
    with homogeneous pickers.
    """

    algo_name = "ExactCombinedBatchingRouting"

    def __init__(
        self,
        start_node: tuple[int, int],
        end_node: tuple[int, int],
        distance_matrix: pd.DataFrame,
        predecessor_matrix: np.ndarray,
        pick_cart: PickCart,
        gen_tour: bool = False,
        gen_item_sequence: bool = False,
        time_limit: int | None = None,
        **kwargs,
    ):
        super().__init__(
            start_node=start_node,
            end_node=end_node,
            distance_matrix=distance_matrix,
            predecessor_matrix=predecessor_matrix,
            pick_cart=pick_cart,
            gen_tour=gen_tour,
            gen_item_sequence=gen_item_sequence,
            time_limit=time_limit,
            **kwargs,
        )

        # New variables (set in _set_decision_variables)
        self.a = None   # batch-active indicator
        self.t = None   # MTZ position variables

        self.orders: list[WarehouseOrder] | None = None

    def solve(self, orders: list[WarehouseOrder]) -> RoutingSolution:
        """Assign the orders to batches and determine the tours of all batches together."""
        solution = self._solve_tour(orders)
        solution.execution_times = []
        return solution

    def solve_batches(self, batches: list[BatchObject]) -> RoutingSolution:
        """Not available, because the method creates the batches."""
        raise TypeError(f"{type(self).__name__} creates the batches itself, use solve(orders)")

    def _callback(self, model, where):
        if where == GRB.Callback.MIPSOL:
            objective = model.cbGet(GRB.Callback.MIPSOL_OBJ)
            self._record_objective(objective)

    def _run(self, orders: list[WarehouseOrder] = None) -> RoutingSolution:
        pick_list = []
        self.orders = orders
        for order in orders:
            for pos in order.pick_positions:
                pick_list.append(pos)
        self.pick_list = pick_list
        start_time = time.time()
        self.mdl = gp.Model(self.algo_name)

        self._set_routing_parameters()
        self._set_decision_variables()
        self._set_objective()
        self._set_constraints()

        if self.time_limit is not None:
            self.mdl.Params.TimeLimit = self.time_limit
        self.mdl.Params.OutputFlag = 1
        self.mdl.optimize(self._callback)

        execution_time = time.time() - start_time

        return self._extract_solution(execution_time)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def _set_routing_parameters(self):
        self.list_item_pick_locations = [item.pick_node for item in self.pick_list]
        self.list_item_numbers = [item.article_id for item in self.pick_list]
        self.list_item_amounts = [item.amount for item in self.pick_list]
        self.list_order_numbers = [item.order_number for item in self.pick_list]

        self.set_order_numbers = sorted(set(self.list_order_numbers))
        self.set_batch_numbers = range(len(self.set_order_numbers))

        self.len_item_numbers = len(self.list_item_numbers)
        self.range_item_number = range(self.len_item_numbers)

        self.Q = self.pick_cart.capacities[0] * self.pick_cart.n_boxes

        # Total size per order: s_o
        df = pd.DataFrame(
            [
                {"order_number": item.order_number, "amount": item.amount}
                for item in self.pick_list
            ]
        )
        self.s_o = df.groupby("order_number")["amount"].sum().to_dict()

        # Items belonging to each order
        self.items_of_order: dict[int, list[int]] = {}
        for i in self.range_item_number:
            o = self.list_order_numbers[i]
            self.items_of_order.setdefault(o, []).append(i)

    def _set_decision_variables(self):
        n = self.len_item_numbers
        B = self.set_batch_numbers
        I = self.range_item_number

        # Routing arcs per batch
        self.x = self.mdl.addVars(I, I, B, vtype=GRB.BINARY, name="x")
        self.x_start = self.mdl.addVars(I, B, vtype=GRB.BINARY, name="x_start")
        self.x_end = self.mdl.addVars(I, B, vtype=GRB.BINARY, name="x_end")

        # Order → batch assignment
        self.y = self.mdl.addVars(
            self.set_order_numbers, B, vtype=GRB.BINARY, name="y",
        )

        # Item → batch assignment (linked to y)
        self.z = self.mdl.addVars(I, B, vtype=GRB.BINARY, name="z")

        # Batch active indicator
        self.a = self.mdl.addVars(B, vtype=GRB.BINARY, name="a")

        # MTZ position variables for subtour elimination
        self.t = self.mdl.addVars(
            I, B, vtype=GRB.CONTINUOUS, lb=0, ub=n - 1, name="t",
        )

    # Objective: minimise total travel distance
    def _set_objective(self):
        dist = self.distance_matrix
        locs = self.list_item_pick_locations
        s = self.start_node
        e = self.end_node
        I = self.range_item_number
        B = self.set_batch_numbers

        obj = (
            gp.quicksum(
                dist[s][locs[j]] * self.x_start[j, b]
                for j in I for b in B
            )
            + gp.quicksum(
                dist[locs[j]][e] * self.x_end[j, b]
                for j in I for b in B
            )
            + gp.quicksum(
                dist[locs[i]][locs[j]] * self.x[i, j, b]
                for i in I for j in I for b in B if i != j
            )
        )
        self.mdl.setObjective(obj, GRB.MINIMIZE)

    def _set_constraints(self):
        I = self.range_item_number
        B = self.set_batch_numbers
        O = self.set_order_numbers
        n = self.len_item_numbers

        # (1) Each order assigned to exactly one batch
        for o in O:
            self.mdl.addConstr(
                gp.quicksum(self.y[o, b] for b in B) == 1,
                name=f"order_to_batch_{o}",
            )

        #  (2) Batch active iff it has orders
        #  a[b] >= y[o,b]        ∀ o,b   (any order → active)
        #  a[b] <= sum_o y[o,b]           (no orders → inactive)
        for b in B:
            for o in O:
                self.mdl.addConstr(
                    self.a[b] >= self.y[o, b],
                    name=f"active_lb_{b}_{o}",
                )
            self.mdl.addConstr(
                self.a[b] <= gp.quicksum(self.y[o, b] for o in O),
                name=f"active_ub_{b}",
            )

        # (3) Link item-batch z to order-batch y
        for o in O:
            for i in self.items_of_order[o]:
                for b in B:
                    self.mdl.addConstr(
                        self.z[i, b] == self.y[o, b],
                        name=f"item_batch_link_{i}_{b}_{o}",
                    )

        # (4) Capacity per batch is measured in total item units (sum of amount per order)
        #  sum_o s_o * y[o,b] <= Q
        for b in B:
            self.mdl.addConstr(
                gp.quicksum(self.s_o[o] * self.y[o, b] for o in O) <= self.Q,
                name=f"capacity_{b}",
            )

        # (5) Each item visited exactly once
        # Redundant given (1)+(3), but tightens LP relaxation.
        for i in I:
            self.mdl.addConstr(
                gp.quicksum(self.z[i, b] for b in B) == 1,
                name=f"item_once_{i}",
            )

        # (6) Flow conservation: degree = z[i,b]
        for i in I:
            for b in B:
                self.mdl.addConstr(
                    gp.quicksum(self.x[i, j, b] for j in I if j != i)
                    + self.x_end[i, b]
                    == self.z[i, b],
                    name=f"flow_out_{i}_{b}",
                )
                self.mdl.addConstr(
                    gp.quicksum(self.x[j, i, b] for j in I if j != i)
                    + self.x_start[i, b]
                    == self.z[i, b],
                    name=f"flow_in_{i}_{b}",
                )

        # (7) Depot degree: one departure / return per active batch
        for b in B:
            self.mdl.addConstr(
                gp.quicksum(self.x_start[j, b] for j in I) == self.a[b],
                name=f"depot_out_{b}",
            )
            self.mdl.addConstr(
                gp.quicksum(self.x_end[j, b] for j in I) == self.a[b],
                name=f"depot_in_{b}",
            )

        # (8) MTZ subtour elimination
        for b in B:
            for i in I:
                for j in I:
                    if i != j:
                        self.mdl.addConstr(
                            self.t[i, b] - self.t[j, b] + n * self.x[i, j, b]
                            <= n - 1,
                            name=f"mtz_{i}_{j}_{b}",
                        )

        # (9) Symmetry breaking: batch indices used in order
        # Batch b+1 can only be active if batch b is active.
        for b in B:
            if b + 1 in B:
                self.mdl.addConstr(
                    self.a[b] >= self.a[b + 1],
                    name=f"sym_batch_{b}",
                )

    def _extract_solution(self, execution_time: float) -> RoutingSolution:
        routes: list[Route] = []

        orders_by_id = {o.order_id: o for o in self.orders}

        time_limit_reached = check_solved(self.mdl, self.time_limit)
        # Collect batches
        for b in self.set_batch_numbers:
            if self.a[b].X > 0.5:
                self._construct_nodes(b)

                batch_order_ids = [
                    o for o in self.set_order_numbers
                    if self.y[o, b].X > 0.5
                ]
                batch_distance = self._compute_batch_distance(b)

                batch_orders = [orders_by_id[i] for i in batch_order_ids]

                # pl = build_pick_lists(batch_orders)
                batch = BatchObject(batch_id=b, orders=batch_orders)
                routes.append(
                    Route(
                        distance=batch_distance,
                        nodes=self.nodes,
                        batch=batch,
                    )
                )

        return RoutingSolution(algo_name=self.algo_name, routes=routes,
                               time_limit_reached=time_limit_reached)

    def _compute_batch_distance(self, b: int) -> float:
        """Compute total travel distance for a single batch from solution values."""
        dist = self.distance_matrix
        locs = self.list_item_pick_locations
        I = self.range_item_number

        return (
            sum(
                dist[self.start_node][locs[j]] * self.x_start[j, b].X
                for j in I
            )
            + sum(
                dist[locs[j]][self.end_node] * self.x_end[j, b].X
                for j in I
            )
            + sum(
                dist[locs[i]][locs[j]] * self.x[i, j, b].X
                for i in I for j in I if i != j
            )
        )
