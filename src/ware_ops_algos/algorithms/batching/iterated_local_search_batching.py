import random
import time
from abc import ABC, abstractmethod

from ware_ops_algos.algorithms.algorithm_interfaces import BatchObject
from ware_ops_algos.algorithms.batching.local_search_batching import LocalSearchBatching


class AcceptanceCriterion(ABC):
    """Decides whether iterated local search continues from a new local optimum."""
    name: str

    @abstractmethod
    def __call__(self, candidate_cost: float, current_cost: float,
                 best_cost: float) -> bool:
        ...


class BetterAcceptance(AcceptanceCriterion):
    """Continue only from improvements of the current solution."""
    name = "Better"

    def __call__(self, candidate_cost, current_cost, best_cost):
        return candidate_cost < current_cost - 1e-6


class RandomWalkAcceptance(AcceptanceCriterion):
    """Always continue from the new local optimum."""
    name = "RandomWalk"

    def __call__(self, candidate_cost, current_cost, best_cost):
        return True


class ThresholdAcceptance(AcceptanceCriterion):
    """Continue from local optima within ``threshold`` (relative) of the best."""
    name = "Threshold"

    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold

    def __call__(self, candidate_cost, current_cost, best_cost):
        return candidate_cost <= best_cost + self.threshold * abs(best_cost)


class IteratedLocalSearchBatching(LocalSearchBatching):
    """Iterated local search over the local search's descent: each local optimum
    is perturbed by ``perturbation_strength`` random moves of the configured
    neighbourhoods and descended again until the time limit. The acceptance
    criterion decides which local optimum the next perturbation starts from;
    the best one found is returned."""

    def __init__(
        self,
        *args,
        perturbation_strength: int = 3,
        acceptance_criterion: AcceptanceCriterion | None = None,
        seed: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.perturbation_strength = perturbation_strength
        self.acceptance_criterion = acceptance_criterion or BetterAcceptance()
        self.seed = seed
        self._search_start_time = None
        self.algo_name = self.algo_name.replace(
            "LocalSearchBatching",
            f"ILS{perturbation_strength}_{self.acceptance_criterion.name}_"
            f"IteratedLocalSearchBatching")

    def _local_search(self, batches: list[BatchObject]) -> list[BatchObject]:
        self._search_start_time = time.time()
        rng = random.Random(self.seed)
        current = super()._local_search(batches)
        current_cost = best_cost = self._solution_cost(current)
        best = _copy(current)
        while not self._time_limit_exceeded():
            candidate = _copy(current)
            for _ in range(self.perturbation_strength):
                rng.choice(self.neighborhoods).random_move(candidate, rng)
            candidate = super()._local_search(candidate)
            candidate_cost = self._solution_cost(candidate)
            if candidate_cost < best_cost - 1e-6:
                best, best_cost = _copy(candidate), candidate_cost
            if self.acceptance_criterion(candidate_cost, current_cost, best_cost):
                current, current_cost = candidate, candidate_cost
        self._record_objective(best_cost)
        return best

    def _time_limit_exceeded(self) -> bool:
        # Each descent restarts the local search's clock; the limit covers the whole search.
        return time.time() - self._search_start_time > self.time_limit


def _copy(batches: list[BatchObject]) -> list[BatchObject]:
    """Batches with their own order lists; moves edit order lists in place."""
    return [BatchObject(batch.batch_id, list(batch.orders)) for batch in batches]
