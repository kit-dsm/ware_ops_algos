from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import count
from typing import Generic, TypeVar, Optional, Any, NamedTuple, Deque
import time
import logging

from ware_ops_algos.domain_models import Location, Order, ResolvedOrderPosition, OrderPosition, Resource

I = TypeVar("I")  # input type
O = TypeVar("O")  # output type

@dataclass
class AlgorithmSolution:
    algo_name: str = ""
    execution_time: float = 0.0
    objective_trajectory: list[tuple[float, float]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    time_limit_reached: bool = False  # a better solution may exist


@dataclass(frozen=True)
class PickPosition:
    """Items of one article that are picked for one order at one storage location.

    Attributes:
        order_number: The `order_id` of the order.
        article_id: Identifier of the article.
        location: The storage location.
        amount: Number of items that are picked at this location. If an order requests more, the other items
            are in further pick positions.
        article_name: Name for display. It is not used by the algorithms.
    """
    order_number: int
    article_id: int
    location: Location
    amount: int
    article_name: Optional[str] = None

    @property
    def pick_node(self):
        """Node from which the items are picked."""
        return self.location.node


@dataclass
class WarehouseOrder:
    """An order after item assignment, with the selected storage locations.

    Attributes:
        order_id: Identifier of the order.
        due_date: As in `Order`.
        order_date: As in `Order`.
        pick_positions: Picks of the order.
    """
    order_id: int
    parent_order_id: Optional[int] = None
    due_date: Optional[float] = None
    order_date: Optional[float] = None
    pick_positions: tuple[PickPosition, ...] = ()


@dataclass
class BatchObject:
    """Orders that are picked in one tour.

    Attributes:
        batch_id: Identifier of the batch.
        orders: Orders of the batch.
    """
    batch_id: int
    orders: list[WarehouseOrder]

    @property
    def pick_positions(self) -> list[PickPosition]:
        return [pp for o in self.orders for pp in o.pick_positions]

    @property
    def order_numbers(self) -> frozenset[int]:
        return frozenset(o.order_id for o in self.orders)

    @property
    def earliest_due_date(self) -> float:
        dues = [o.due_date for o in self.orders if o.due_date is not None]
        return min(dues) if dues else float("inf")

    @property
    def arrival_time(self) -> float:
        """The time at which all orders in this batch had arrived."""
        dates = [o.order_date for o in self.orders if o.order_date is not None]
        return max(dates) if dates else 0.0


class NodeType(Enum):
    PICK = auto()
    ROUTE = auto()


class RouteNode(NamedTuple):
    position: tuple[int, int]
    node_type: NodeType

@dataclass
class Route:
    """Tour of a picker.

    A router that receives only a pick list does not know the batch. In this case, `batch` has to be set
    before scheduling.

    Attributes:
        distance: Length of the tour from start to end, in the unit of the layout.
        route: Nodes of the path including start and end, available with `gen_tour`. Nodes on a cross aisle
            can be omitted.
        item_sequence: Nodes of the picks in the order in which they are visited, available with
            `gen_item_sequence`. Two picks at the same node result in two entries.
        batch: Batch that is picked in the tour.
        annotated_route: Nodes of the path, each marked as a pick or as a part of the path.
    """
    distance: float
    route: Optional[list[tuple[float, float]]] = None
    item_sequence: Optional[list] = None
    batch: Optional[BatchObject] = None
    annotated_route: Optional[list[RouteNode]] = None
    service_time: Optional[float] = None

    @property
    def has_sequence(self) -> bool:
        return self.annotated_route is not None

    @property
    def node_sequence(self) -> list[tuple[int, int]]:
        if self.annotated_route is None:
            raise ValueError("Route was not constructed with sequence information.")
        return [n.position for n in self.annotated_route]

    # @property
    # def item_sequence(self) -> list[tuple[int, int]]:
    #     if self.annotated_route is None:
    #         raise ValueError("Route was not constructed with sequence information.")
    #     return [n.position for n in self.annotated_route if n.node_type == NodeType.PICK]

    @property
    def n_picks(self) -> int:
        """The picks of the tour. Some routers return only the distance and no sequence."""
        if self.item_sequence:
            return len(self.item_sequence)
        return len(self.batch.pick_positions) if self.batch else 0

    @property
    def earliest_due_date(self) -> float:
        return self.batch.earliest_due_date

    @property
    def arrival_time(self) -> float:
        return self.batch.arrival_time

    @property
    def order_numbers(self) -> frozenset[int]:
        return self.batch.order_numbers


@dataclass(frozen=True)
class Job:
    """A tour with its processing time, created by `build_jobs` as input for scheduling.

    Attributes:
        job_id: Identifier of the job.
        processing_time: Time for traveling and picking, without setup. `build_jobs` calculates it for the
            first picker.
        release_time: Earliest time at which the job can begin. By default, this is the arrival of the last
            order of the tour.
        due_date: Earliest due date of the orders, or infinity if no order has a due date.
        n_picks: Number of picks.
        route: Tour of the job.
    """
    job_id: int
    processing_time: float
    release_time: float
    due_date: float
    n_picks: int
    route: Optional[Route] = None
    batch: Optional[BatchObject] = None

    @property
    def distance(self) -> float:
        return self.route.distance

    @property
    def order_numbers(self) -> frozenset[int]:
        return self.route.order_numbers


@dataclass(frozen=True)
class ScheduledJob:
    """A job that has been assigned to a picker and a time.

    Attributes:
        job: The job, with the `processing_time` of the assigned picker.
        picker_id: The `id` of the picker.
        start_time: Time at which the picker leaves the start point, after the setup.
        end_time: Time at which the picker completes the tour.
    """
    job: Job
    picker_id: str
    start_time: float
    end_time: float

    @property
    def tardiness(self) -> float:
        return max(0.0, self.end_time - self.job.due_date)

    @property
    def lateness(self) -> float:
        return self.end_time - self.job.due_date

    @property
    def is_on_time(self) -> bool:
        return self.end_time <= self.job.due_date

    @property
    def order_numbers(self) -> frozenset[int]:
        return self.job.order_numbers


@dataclass
class ItemAssignmentSolution(AlgorithmSolution):
    resolved_orders: list[WarehouseOrder] = field(default_factory=list)

@dataclass
class BatchingState:
    """Common dataclass to represent a solution state for search-based batching approaches."""
    batches: list[BatchObject]
    unassigned: list[WarehouseOrder] = field(default_factory=list)

@dataclass
class BatchingSolution(AlgorithmSolution):
    batches: list[BatchObject] = field(default_factory=list)

@dataclass
class RoutingSolution(AlgorithmSolution):
    route: Route = field(default_factory=Route)


@dataclass
class CombinedRoutingSolution(AlgorithmSolution):
    routes: list[Route] = field(default_factory=list)


@dataclass
class SchedulingSolution(AlgorithmSolution):
    jobs: list[ScheduledJob] = field(default_factory=list)


class Algorithm(ABC, Generic[I, O]):
    """
    Abstract base class for all algorithms (routing, batching, etc.).
    Handles timing, algo naming, and ensures consistent result metadata.
    """

    algo_name: str = "Algorithm"

    def __init__(self, seed: Optional[int] = None):
        self._seed = seed
        self.logger = logging.getLogger(self.__class__.__name__)
        self._solve_start_time: float | None = None
        self._objective_trajectory: list[tuple[float, float]] = []

    def _record_objective(self, objective: float) -> None:
        if self._solve_start_time is None:
            return

        self._objective_trajectory.append(
            (
                time.perf_counter() - self._solve_start_time,
                objective,
            )
        )

    def solve(self, input_data: I) -> O:
        start_time = time.perf_counter()
        self._solve_start_time = start_time
        self._objective_trajectory = []

        try:
            result: O = self._run(input_data)
        except Exception as e:
            raise RuntimeError(f"Algorithm '{self}' failed: {e}") from e

        elapsed = time.perf_counter() - start_time

        if not result.algo_name:
            result.algo_name = self.algo_name
        result.execution_time = elapsed
        result.objective_trajectory = self._objective_trajectory

        return result

    @abstractmethod
    def _run(self, input_data: I) -> O:
        """
        Concrete algorithms implement this method.
        Must return a subclass of AlgorithmResult.
        """
        ...