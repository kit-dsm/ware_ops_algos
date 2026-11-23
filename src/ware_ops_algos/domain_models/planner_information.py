"""Information available to algorithms, separate from realized simulation events.

A process model describes one exogenous process of the warehouse: its
distributions, the dependencies between related observations, and how to draw
from it. It is a frozen dataclass with a ``representation`` (its type on the
data card) and scalar or tuple fields (its card features), and it draws only
through ``RandomStreams``. One model type serves two roles, whose values need
not be the same:

- generating model: the emulator draws the realization from it before the
  first decision, with streams of purpose ``REALIZATION`` (in casim the
  ``ProcessTruth`` and the exogenous events); no decision sees it;
- predictive model: the planner's belief, an entry of ``PlannerInformation``
  in every decision snapshot. Deterministic planning reads its expectations; a
  planner that samples uses streams of purpose ``PREDICTION``, which never
  repeat a realization's draws.

``PlannerInformation`` also carries the decisions a WMS recorded, which a
replay hands to the planner instead of computing them.
"""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import Enum
from math import isfinite
from numbers import Number
from typing import Any, ClassVar

import numpy as np

from .base_domain_object import BaseDomainObject
from .resources.models import ClassPickTime


class InformationType(str, Enum):
    PROCESS_INFORMATION = "process_information"


class StreamPurpose(str, Enum):
    REALIZATION = "realization"
    PREDICTION = "prediction"


@dataclass(frozen=True)
class RandomStreams:
    """Reproducible, independent random streams, one per (stream, entity).

    ``stream`` names a model's source of randomness (its ``*_STREAM``
    constants), ``entity`` what is drawn for (an order, a picker). The
    generator of (stream, entity) depends on nothing else, so an entity meets
    the same draws whatever else is drawn and in which order: every policy of a
    replication meets the same realization (common random numbers). ``key``
    separates the runs of one seed, for example the days of a study. Streams of
    purpose ``PREDICTION`` extend the seed sequence by a tag, so a planner that
    samples with the realization's seed and key still draws independently.
    """

    seed: int
    key: int = 0
    purpose: StreamPurpose = StreamPurpose.REALIZATION

    def rng(self, stream: int, entity: int) -> np.random.Generator:
        entropy = [int(self.seed), int(self.key), int(stream), int(entity)]
        if self.purpose is StreamPurpose.PREDICTION:
            entropy.append(1)
        return np.random.default_rng(entropy)


@dataclass(frozen=True)
class ExponentialSingleLineUniformLocationOrderStream:
    """Exponential arrivals, one order line, and uniformly distributed picks."""

    representation: ClassVar[str] = "exponential_single_line_uniform_location_order_stream"
    ARRIVAL_STREAM: ClassVar[int] = 4
    LOCATION_STREAM: ClassVar[int] = 5
    mean_interarrival_time_s: float

    def __post_init__(self) -> None:
        mean = self.mean_interarrival_time_s
        if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not isfinite(mean) or mean <= 0:
            raise ValueError("mean_interarrival_time_s must be a finite positive number")

    def sample(self, streams: RandomStreams, start_s: float, end_s: float,
               n_locations: int) -> tuple[tuple[float, int], ...]:
        """The orders arriving in [start_s, end_s): (arrival time, index of the
        pick location among ``n_locations``), one line each."""
        gaps = streams.rng(self.ARRIVAL_STREAM, 0)
        locations = streams.rng(self.LOCATION_STREAM, 0)
        orders, time = [], float(start_s)
        while True:
            time += float(gaps.exponential(self.mean_interarrival_time_s))
            if time >= end_s:
                return tuple(orders)
            orders.append((time, int(locations.integers(n_locations))))


@dataclass(frozen=True)
class EmpiricalProcessingTimes:
    """Line and setup times of manual pickers, resampled from observed times.

    A line of ``amount`` packages falls in the first quantity class whose upper
    bound in ``quantity_bounds`` is at least ``amount``, or in the last class
    above all bounds; its time is drawn from the class's observed seconds in
    ``line_s``. The lines of an order are slow or fast together: each is
    multiplied by the order's factor, lognormal with mean 1 and standard
    deviation ``order_sd``. A setup is drawn from ``setup_s``. ``line_scale``
    multiplies every line time, so that a generating model can differ from the
    planner's (a sensitivity); a predictive model keeps 1.

    Because the order factor has mean 1, a line's expected time is the mean of
    its class times ``line_scale``, and a setup's the mean of ``setup_s``.
    """

    representation: ClassVar[str] = "empirical_processing_times"
    LINE_STREAM: ClassVar[int] = 1
    SETUP_STREAM: ClassVar[int] = 2
    ORDER_STREAM: ClassVar[int] = 3
    quantity_bounds: tuple[float, ...]
    line_s: tuple[tuple[float, ...], ...]
    setup_s: tuple[float, ...]
    order_sd: float = 0.0
    line_scale: float = 1.0

    def __post_init__(self) -> None:
        # The observed times as tuples, whatever sequences were given: the model
        # is part of the immutable planner information.
        object.__setattr__(self, "quantity_bounds", tuple(self.quantity_bounds))
        object.__setattr__(self, "line_s", tuple(tuple(pool) for pool in self.line_s))
        object.__setattr__(self, "setup_s", tuple(self.setup_s))
        if len(self.line_s) != len(self.quantity_bounds) + 1:
            raise ValueError("EmpiricalProcessingTimes needs one pool of line times per class, "
                             "len(quantity_bounds) + 1")
        if list(self.quantity_bounds) != sorted(self.quantity_bounds):
            raise ValueError("EmpiricalProcessingTimes quantity_bounds must be ascending")
        if not self.setup_s or not all(self.line_s):
            raise ValueError("EmpiricalProcessingTimes needs observed times in every pool")
        if self.order_sd < 0 or self.line_scale <= 0:
            raise ValueError("EmpiricalProcessingTimes needs order_sd >= 0 and line_scale > 0")

    @classmethod
    def from_fit(cls, fit: Mapping) -> "EmpiricalProcessingTimes":
        """The model of a fit with ``quantity_bounds``, ``line_s`` (one list of
        seconds per class), ``setup_s`` and optionally ``order_sd``."""
        return cls(quantity_bounds=fit["quantity_bounds"],
                   line_s=tuple(tuple(float(s) for s in pool) for pool in fit["line_s"]),
                   setup_s=tuple(float(s) for s in fit["setup_s"]),
                   order_sd=float(fit.get("order_sd", 0.0)))

    def expected_pick_time(self) -> ClassPickTime:
        """The expected time of one line by quantity class, for deterministic planning."""
        return ClassPickTime(self.quantity_bounds, tuple(
            self.line_scale * float(np.mean(pool)) for pool in self.line_s))

    @property
    def expected_setup_s(self) -> float:
        return float(np.mean(self.setup_s))

    def line_times(self, streams: RandomStreams, order_id: int,
                   amounts: Sequence[float]) -> tuple[float, ...]:
        """The times of one order's lines of ``amounts``, in position order.

        One draw per position from the order's line stream; the order's factor
        comes from a stream of its own, so the line draws do not change with
        ``order_sd``.
        """
        uniforms = streams.rng(self.LINE_STREAM, order_id).random(len(amounts))
        sigma = float(np.sqrt(np.log1p(self.order_sd ** 2)))
        factor = 1.0 if sigma == 0.0 else float(np.exp(
            streams.rng(self.ORDER_STREAM, order_id).normal(-sigma ** 2 / 2, sigma)))
        times = []
        for amount, u in zip(amounts, uniforms):
            pool = self.line_s[bisect_left(self.quantity_bounds, amount)]
            time = factor * pool[int(u * len(pool))]
            times.append(time if self.line_scale == 1.0 else self.line_scale * time)
        return tuple(times)

    def setup_times(self, streams: RandomStreams, picker_id: int,
                    count: int) -> tuple[float, ...]:
        """The times of a picker's next ``count`` setups, from its setup stream."""
        uniforms = streams.rng(self.SETUP_STREAM, picker_id).random(count)
        return tuple(self.setup_s[int(u * len(self.setup_s))] for u in uniforms)


@dataclass(frozen=True)
class RecordedLine:
    """One recorded order line: its order, article and pick node."""

    order_id: int
    article_id: int
    pick_node: tuple[float, float]


@dataclass(frozen=True)
class RecordedTour:
    """The lines one picker picked in one tour, in the recorded sequence.

    ``start_s``, if given, is the tour's recorded start: a plan anchored to the
    record starts the tour no earlier. ``start_node`` is an explicit route
    origin when known; otherwise the layout's start node is used.
    """

    tour_id: int
    picker_id: int
    lines: tuple[RecordedLine, ...]
    start_s: float | None = None
    start_node: tuple[float, float] | None = None

    @property
    def order_ids(self) -> tuple[int, ...]:
        """The tour's orders in the order of their first recorded line."""
        return tuple(dict.fromkeys(line.order_id for line in self.lines))


@dataclass(frozen=True)
class RecordedPickingPlan:
    """The tours a WMS recorded, per picker in the order picked, with their lines.

    Feature ``tours`` is the number of tours, so that a card can require a
    recorded plan without its content.
    """

    representation: ClassVar[str] = "recorded_picking_plan"
    tours: tuple[RecordedTour, ...]

    def __post_init__(self) -> None:
        if len({tour.tour_id for tour in self.tours}) != len(self.tours):
            raise ValueError("recorded tour ids must be unique")
        if any(not tour.lines for tour in self.tours):
            raise ValueError("a recorded tour needs at least one line")
        orders = [order for tour in self.tours for order in tour.order_ids]
        if len(set(orders)) != len(orders):
            raise ValueError("an order may belong to one recorded tour only")

    def tour(self, tour_id: int) -> RecordedTour:
        return next(tour for tour in self.tours if tour.tour_id == tour_id)


def _deeply_immutable(value) -> bool:
    """Whether nothing reachable from ``value`` can be changed in place."""
    if value is None or isinstance(value, (str, bytes, Number, Enum)):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_deeply_immutable(item) for item in value)
    params = getattr(value, "__dataclass_params__", None)
    return (params is not None and params.frozen
            and all(_deeply_immutable(getattr(value, f.name)) for f in fields(value)))


@dataclass
class PlannerInformation(BaseDomainObject):
    """What the planner knows at a decision: predictive process models, and a
    replay's recorded decisions, by name.

    Deeply immutable. ``processes`` is given as a mapping and kept as a tuple
    of (name, model) pairs; every entry must be a frozen dataclass with a
    ``representation`` whose fields hold only numbers, strings, enums, tuples
    and frozen dataclasses, checked when the object is built; and the object
    refuses attribute assignment afterwards. A decision snapshot can therefore
    share it with the state. A new forecast replaces the whole object (``with_process``); it is
    never changed in place. A realization, such as casim's ``ProcessTruth``,
    has no representation and is rejected.
    """

    tpe: InformationType
    processes: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        items = tuple(self.processes.items() if isinstance(self.processes, Mapping)
                      else self.processes)
        for name, model in items:
            params = getattr(model, "__dataclass_params__", None)
            if params is None or not params.frozen or not hasattr(model, "representation"):
                raise TypeError(f"planner information {name!r} must be a frozen model "
                                "with a representation")
            if not _deeply_immutable(model):
                raise TypeError(f"planner information {name!r} must be deeply immutable "
                                "(numbers, strings, tuples and frozen dataclasses)")
        if len({name for name, _ in items}) != len(items):
            raise ValueError("planner information names must be unique")
        self.processes = items
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value) -> None:
        if getattr(self, "_sealed", False):
            raise AttributeError("PlannerInformation is immutable; build a new one "
                                 "with with_process")
        object.__setattr__(self, name, value)

    def require(self, name: str, expected_type: type):
        description = dict(self.processes)[name]
        if not isinstance(description, expected_type):
            raise TypeError(f"{name} requires {expected_type.__name__}")
        return description

    def with_process(self, name: str, model) -> "PlannerInformation":
        """A copy in which ``name`` is ``model``, added or replaced."""
        return PlannerInformation(self.tpe, {**dict(self.processes), name: model})

    def get_features(self) -> dict[str, Any]:
        features = {}
        for name, description in self.processes:
            features[f"{name}.type"] = description.representation
            for field in fields(description):
                value = getattr(description, field.name)
                if isinstance(value, tuple):
                    value = len(value)
                if value is not None:
                    features[f"{name}.{field.name}"] = value
        return features
