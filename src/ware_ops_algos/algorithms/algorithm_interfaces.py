from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Generic, TypeVar, Optional, Any, NamedTuple, Literal
import time
import logging

from ware_ops_algos.domain_models import (
    LayoutData, Order, PickCart,
    PlannerInformation, Resource,
)

if TYPE_CHECKING:
    from ware_ops_algos.planning.models import TourView

I = TypeVar("I")  # input type
O = TypeVar("O")  # output type

@dataclass
class AlgorithmSolution:
    algo_name: str = ""
    execution_time: float = 0.0
    objective_trajectory: list[tuple[float, float]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderSplittingSolution(AlgorithmSolution):
    orders: list[Order] = field(default_factory=list)


@dataclass(frozen=True)
class PickPosition:
    order_number: int
    article_id: int
    amount: int
    pick_node: tuple[int, int]
    in_store: int
    article_name: Optional[str] = None,

    def __deepcopy__(self, memo):
        # Immutable: a deep copy shares it, as it shares a tuple of atoms.
        return self


@dataclass
class WarehouseOrder:
    order_id: int
    parent_order_id: Optional[int] = None
    due_date: Optional[float] = None
    order_date: Optional[float] = None
    pick_positions: tuple[PickPosition, ...] = ()


@dataclass
class BatchObject:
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

    def __deepcopy__(self, memo):
        # Immutable: a deep copy shares it, as it shares a tuple of atoms.
        return self


@dataclass(frozen=True)
class RoutingOrigin:
    """Observed origin; a picker on an edge must continue to its destination."""

    position: tuple[float, float]
    edge_destination: tuple[float, float] | None = None
    distance_to_destination: float = 0.0

@dataclass
class Route:
    distance: float
    routing_origin: RoutingOrigin | None = None
    route: Optional[list[tuple[float, float]]] = None
    item_sequence: Optional[list] = None
    batch: Optional[BatchObject] = None
    annotated_route: Optional[list[RouteNode]] = None
    service_time: Optional[float] = None
    # An exact recorded route can distinguish consecutive picks at one node.
    pick_sequence: Optional[list[PickPosition]] = None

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

    # @property
    # def n_picks(self):
    #     return len(self.item_sequence)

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
    """
    Scheduler input. Stores only what's new at this stage:
    a stable id and the resource-dependent processing time.
    Everything else is forwarded from the route.
    """
    job_id: int
    processing_time: float
    release_time: float
    due_date: float
    n_picks: int
    route: Optional[Route] = None
    batch: Optional[BatchObject] = None
    # The planning parameters processing_time was computed with, if known.
    timed_with: Optional[tuple] = field(default=None, compare=False, repr=False)

    @property
    def distance(self) -> float:
        return self.route.distance

    @property
    def order_numbers(self) -> frozenset[int]:
        return self.route.order_numbers


@dataclass(frozen=True)
class ScheduledJob:
    """
    A Job placed on a picker at a concrete start/end time.
    Performance metrics are properties.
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


@dataclass(frozen=True)
class AdmissionInput:
    """Visible orders and the started tours they may join.

    Every tour is a started ``TourView`` with its picker, cart and progress.
    ``input_closed`` says that no further order will arrive.
    """

    orders: tuple[WarehouseOrder, ...]
    tours: tuple[TourView, ...]
    candidate_order_ids: frozenset[int]
    considered_pairs: frozenset[tuple[int, int]] = frozenset()
    input_closed: bool = False

    def __post_init__(self) -> None:
        for tour in self.tours:
            if (tour.picker_id is None or tour.pick_cart is None
                    or tour.progress is None):
                raise ValueError(f"Tour {tour.tour_id} lacks admission execution facts")


@dataclass
class AdmissionSolution(AlgorithmSolution):
    """Accepted (tour, order) pairs, the pairs evaluated, and the tours sent back.

    ``return_tour_ids`` are tours that receive no order and are routed back to
    the depot: a holding tour without orders once the input is closed.
    """

    assignments: tuple[tuple[int, int], ...] = ()
    considered_pairs: tuple[tuple[int, int], ...] = ()
    return_tour_ids: tuple[int, ...] = ()

@dataclass
class RoutingSolution(AlgorithmSolution):
    route: Route = field(default_factory=Route)


@dataclass
class CombinedRoutingSolution(AlgorithmSolution):
    routes: list[Route] = field(default_factory=list)


@dataclass
class ActiveTourRoutingSolution(CombinedRoutingSolution):
    assignments: tuple[tuple[int, int], ...] = ()
    considered_pairs: tuple[tuple[int, int], ...] = ()


@dataclass
class SchedulingSolution(AlgorithmSolution):
    jobs: list[ScheduledJob] = field(default_factory=list)


@dataclass(frozen=True)
class PositioningInput:
    schedule: SchedulingSolution
    resources: tuple[Resource, ...]
    layout: LayoutData
    current_time: float
    input_closed: bool
    occupied_picker_ids: frozenset[int] = frozenset()


@dataclass
class PositioningSolution(SchedulingSolution):
    """A complete schedule including ordinary empty positioning tours."""


@dataclass(frozen=True)
class WaitingInput:
    candidates: tuple[ScheduledJob, ...]
    current_time: float
    input_closed: bool
    picker: Resource
    layout: LayoutData
    information: PlannerInformation | None
    deadline_reached: bool = False


@dataclass
class WaitingSolution(AlgorithmSolution):
    """A release decision over scheduled candidates, without state changes."""

    action: Literal["release", "wait"] = "release"
    jobs: tuple[ScheduledJob, ...] = ()
    reconsider_at: float | None = None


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
