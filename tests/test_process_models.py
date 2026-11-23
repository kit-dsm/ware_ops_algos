"""Process models, random streams and the planner information that carries them."""

import importlib
import pickle
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from ware_ops_algos.algorithms.algorithm_interfaces import (
    BatchObject, Job, PickPosition, Route, WarehouseOrder,
)
from ware_ops_algos.algorithms.scheduling.scheduling import SAVScheduling
from ware_ops_algos.algorithms.waiting.analytic_progress import geometry
from ware_ops_algos.domain_models import (
    ClassPickTime, EmpiricalProcessingTimes, ExponentialSingleLineUniformLocationOrderStream,
    InformationType, PlannerInformation, RandomStreams, Resource, Resources, ResourceType,
    StreamPurpose, order_pick_time,
)

scheduling_module = importlib.import_module("ware_ops_algos.algorithms.scheduling.scheduling")

FIT = {"quantity_bounds": [6, 12, 24],
       "line_s": [[float(s) for s in range(1, 60)], [70.0, 80.0, 95.0], [120.0], [200.0, 260.0]],
       "setup_s": [float(s) for s in range(100, 400, 7)], "order_sd": 0.36}
AMOUNTS = (1, 6, 7, 13, 30, 2, 2)


def legacy_line_times(fit, seed, key, order_id, amounts):
    """The line draws of the IJPE fit before the process model (process_truth.drawn)."""
    sigma = float(np.sqrt(np.log1p(float(fit.get("order_sd", 0.0)) ** 2)))
    uniforms = np.random.default_rng([seed, key, 1, order_id]).random(len(amounts))
    factor = 1.0 if sigma == 0.0 else float(np.exp(
        np.random.default_rng([seed, key, 3, order_id]).normal(-sigma ** 2 / 2, sigma)))
    pools, bounds = fit["line_s"], fit["quantity_bounds"]
    return tuple(factor * float(pools[bisect_left(bounds, q)][int(u * len(pools[bisect_left(
        bounds, q)]))]) for q, u in zip(amounts, uniforms))


def test_line_and_setup_draws_keep_the_ijpe_stream_identities():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    streams = RandomStreams(seed=3, key=20260413)
    for order_id in (0, 17, 90210):
        assert model.line_times(streams, order_id, AMOUNTS) == legacy_line_times(
            FIT, 3, 20260413, order_id, AMOUNTS)
    uniforms = np.random.default_rng([3, 20260413, 2, 5]).random(4)
    setups = FIT["setup_s"]
    assert model.setup_times(streams, 5, 4) == tuple(
        setups[int(u * len(setups))] for u in uniforms)


def test_the_lines_of_an_order_share_one_factor_and_keep_their_draws():
    correlated = EmpiricalProcessingTimes.from_fit(FIT)
    independent = replace(correlated, order_sd=0.0)
    streams = RandomStreams(seed=1)
    for order_id in range(20):
        ratios = {round(c / i, 12) for c, i in zip(
            correlated.line_times(streams, order_id, AMOUNTS),
            independent.line_times(streams, order_id, AMOUNTS))}
        assert len(ratios) == 1   # one factor per order, the line draws unchanged
    factors = [correlated.line_times(streams, o, (30,))[0] / 200.0 for o in range(4000)
               if independent.line_times(streams, o, (30,))[0] == 200.0]
    assert np.mean(factors) == pytest.approx(1.0, abs=0.05)


def test_expectations_are_the_class_means_and_the_mean_setup():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    assert model.expected_pick_time() == ClassPickTime(
        (6, 12, 24), (30.0, np.mean([70.0, 80.0, 95.0]), 120.0, 230.0))
    assert model.expected_setup_s == float(np.mean(FIT["setup_s"]))
    scaled = replace(model, line_scale=1.1)
    assert scaled.expected_pick_time().means_s == pytest.approx(
        tuple(1.1 * m for m in model.expected_pick_time().means_s))
    streams = RandomStreams(seed=2)
    assert scaled.line_times(streams, 4, AMOUNTS) == tuple(
        1.1 * t for t in model.line_times(streams, 4, AMOUNTS))


def test_prediction_streams_never_repeat_the_realization():
    model = EmpiricalProcessingTimes.from_fit(FIT)
    truth = RandomStreams(seed=3, key=7)
    forecast = RandomStreams(seed=3, key=7, purpose=StreamPurpose.PREDICTION)
    assert all(model.line_times(truth, o, AMOUNTS) != model.line_times(forecast, o, AMOUNTS)
               for o in range(50))
    assert model.line_times(forecast, 1, AMOUNTS) == model.line_times(
        RandomStreams(seed=3, key=7, purpose=StreamPurpose.PREDICTION), 1, AMOUNTS)
    stream = ExponentialSingleLineUniformLocationOrderStream(28.8)
    assert stream.sample(truth, 0, 3600, 10) != stream.sample(forecast, 0, 3600, 10)


def test_arrivals_are_reproducible_exponential_and_uniform():
    stream = ExponentialSingleLineUniformLocationOrderStream(28.8)
    orders = stream.sample(RandomStreams(seed=5), 100.0, 100.0 + 288_000.0, 4)
    assert orders == stream.sample(RandomStreams(seed=5), 100.0, 100.0 + 288_000.0, 4)
    times = [t for t, _ in orders]
    assert times == sorted(times) and 100.0 < times[0] and times[-1] < 288_100.0
    assert np.mean(np.diff(times)) == pytest.approx(28.8, rel=0.03)
    assert {location for _, location in orders} == {0, 1, 2, 3}


@dataclass
class MutableModel:
    representation: ClassVar[str] = "mutable"
    value: float


def test_planner_information_is_immutable_and_holds_models_only():
    stream = ExponentialSingleLineUniformLocationOrderStream(28.8)
    info = PlannerInformation(InformationType.PROCESS_INFORMATION, {"incoming_orders": stream})
    assert info.processes == (("incoming_orders", stream),)
    updated = info.with_process("incoming_orders",
                                ExponentialSingleLineUniformLocationOrderStream(10.0))
    assert info.require("incoming_orders", type(stream)).mean_interarrival_time_s == 28.8
    assert updated.require("incoming_orders", type(stream)).mean_interarrival_time_s == 10.0
    assert info.get_features() == {
        "incoming_orders.type": stream.representation,
        "incoming_orders.mean_interarrival_time_s": 28.8}
    with pytest.raises(TypeError, match="frozen model"):
        PlannerInformation(InformationType.PROCESS_INFORMATION, {"x": MutableModel(1.0)})
    with pytest.raises(TypeError, match="frozen model"):
        PlannerInformation(InformationType.PROCESS_INFORMATION, {"x": {"line_s": {}}})


def test_planner_information_is_deeply_immutable():
    model = EmpiricalProcessingTimes(quantity_bounds=[6], line_s=[[1.0, 2.0], [3.0]],
                                     setup_s=[5.0])
    assert model.quantity_bounds == (6,) and model.line_s == ((1.0, 2.0), (3.0,))
    assert model.setup_s == (5.0,)
    info = PlannerInformation(InformationType.PROCESS_INFORMATION, {"processing_times": model})
    with pytest.raises(AttributeError, match="immutable"):
        info.processes = ()
    with pytest.raises(AttributeError):
        model.line_s = ((9.0,), (9.0,))
    with pytest.raises(TypeError):
        model.line_s[0][0] = 9.0

    @dataclass(frozen=True)
    class FrozenWithList:
        representation: ClassVar[str] = "frozen_with_list"
        samples: list

    with pytest.raises(TypeError, match="deeply immutable"):
        PlannerInformation(InformationType.PROCESS_INFORMATION,
                           {"x": FrozenWithList([1.0, 2.0])})
    restored = pickle.loads(pickle.dumps(info))
    assert restored == info and deepcopy(info) == info
    with pytest.raises(AttributeError, match="immutable"):
        restored.tpe = None


def _picker(**time_model):
    return Resource(id=0, speed=1.0, tour_setup_time=0.0, **time_model)


LINES = (PickPosition(order_number=1, article_id=1, amount=1, pick_node=(1, 0), in_store=1),
         PickPosition(order_number=1, article_id=2, amount=8, pick_node=(2, 0), in_store=8))


def test_single_order_service_uses_the_line_model_where_one_is_installed():
    # Without a model: Henn's time per resolved pick, unchanged.
    assert order_pick_time(_picker(time_per_pick=2.5), LINES) == 9 * 2.5
    model = ClassPickTime((6,), (10.0, 30.0))
    assert order_pick_time(_picker(pick_time_model=model), LINES) == 40.0
    # The analytical waiting rule's t_p: a one-unit line under either model.
    data = SimpleNamespace(picker=_picker(pick_time_model=model))
    assert geometry.t_p(data) == 10.0
    assert geometry.t_p(SimpleNamespace(picker=_picker(time_per_pick=2.5))) == 2.5


def test_sav_plans_with_the_line_model():
    class Router:
        def reset_parameters(self):
            pass

        def solve(self, _positions):
            return SimpleNamespace(route=SimpleNamespace(distance=10.0))

    orders = [WarehouseOrder(order_id=i, order_date=0.0, pick_positions=(PickPosition(
        order_number=i, article_id=i, amount=1, pick_node=(i, 0), in_store=1),))
        for i in range(3)]
    routes = [Route(distance=10.0, batch=BatchObject(0, orders[:1]), item_sequence=[0]),
              Route(distance=12.0, batch=BatchObject(1, orders[1:]), item_sequence=[1, 2])]
    jobs = [Job(job_id=i, processing_time=route.distance, release_time=0.0,
                due_date=float("inf"), n_picks=len(route.item_sequence), route=route)
            for i, route in enumerate(routes)]
    picker = _picker(pick_time_model=ClassPickTime((6,), (4.0, 9.0)))
    scheduled = SAVScheduling(Resources(ResourceType.HUMAN, [picker]),
                              router=Router())._schedule(jobs)
    assert [item.job.job_id for item in scheduled] == [1, 0]


def test_a_route_without_lines_fails_clearly_under_a_line_model():
    picker = _picker(pick_time_model=ClassPickTime((6,), (4.0, 9.0)))
    with pytest.raises(ValueError, match="needs the route's batch"):
        scheduling_module._processing_time(
            SimpleNamespace(distance=5.0, batch=None, item_sequence=[0, 1]), picker)
