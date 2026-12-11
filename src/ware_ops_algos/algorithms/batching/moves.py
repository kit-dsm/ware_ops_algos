import random
from abc import ABC, abstractmethod
from typing import Callable

from .batching_utils import CapacityChecker
from ..algorithm_interfaces import BatchObject, WarehouseOrder


class Neighborhood(ABC):
    @abstractmethod
    def improve(
        self,
        batches: list[BatchObject],
        should_stop: Callable[[], bool]
    ) -> tuple[list[BatchObject], bool]:
        ...

    @abstractmethod
    def random_move(self, batches: list[BatchObject], rng: random.Random,
                    attempts: int = 100) -> bool:
        """Apply one random feasible move in place, regardless of cost (used to
        perturb a local optimum). Returns False if none was found."""
        ...

class ShiftNeighborhood(Neighborhood):
    def __init__(self,
                 capacity_checker: CapacityChecker,
                 cost_function: Callable[[list[WarehouseOrder]], float],
                 solution_cost_function: Callable[[list[BatchObject]], float] | None = None,
                 preserve_batch_count: bool = False):
        super().__init__()
        self.capacity_checker = capacity_checker
        self.cost_function = cost_function
        self.solution_cost_function = solution_cost_function
        self.preserve_batch_count = preserve_batch_count

    def improve(
        self,
        batches: list[BatchObject],
        should_stop: Callable[[], bool],
    ) -> tuple[list[BatchObject], bool]:
        # Batches stay unchanged until a move is applied, so score them once.
        current_total = (self.solution_cost_function(batches)
                         if self.solution_cost_function is not None else None)
        for i in range(len(batches)):
            batch_i = batches[i]

            for order_idx, order in enumerate(batch_i.orders):
                for j in range(len(batches)):
                    if should_stop():
                        return batches, False

                    if i == j:
                        continue

                    batch_j = batches[j]

                    # Check capacity BEFORE computing costs
                    temp_orders_i = batch_i.orders[:order_idx] + batch_i.orders[order_idx + 1:]
                    temp_orders_j = batch_j.orders + [order]

                    if self.preserve_batch_count and not temp_orders_i:
                        continue

                    if not self.capacity_checker.orders_fit(temp_orders_i) or \
                            not self.capacity_checker.orders_fit(temp_orders_j):
                        continue

                    # Compute costs
                    if self.solution_cost_function is None:
                        old_total = (self.cost_function(batch_i.orders)
                                     + self.cost_function(batch_j.orders))
                        new_total = (self.cost_function(temp_orders_i)
                                     + self.cost_function(temp_orders_j))
                    else:
                        candidate = [BatchObject(batch.batch_id,
                                     temp_orders_i if index == i else
                                     temp_orders_j if index == j else batch.orders)
                                     for index, batch in enumerate(batches)]
                        old_total = current_total
                        new_total = self.solution_cost_function(candidate)

                    if new_total < old_total - 1e-6:
                        # Apply improvement IN PLACE
                        batch_i.orders.pop(order_idx)
                        batch_j.orders.append(order)

                        # Clean up empty batches if needed
                        if not batch_i.orders:
                            batches.pop(i)

                        return batches, True

        return batches, False

    def random_move(self, batches: list[BatchObject], rng: random.Random,
                    attempts: int = 100) -> bool:
        if len(batches) < 2:
            return False
        for _ in range(attempts):
            i, j = rng.sample(range(len(batches)), 2)
            if not batches[i].orders:
                continue
            order_idx = rng.randrange(len(batches[i].orders))
            remaining = batches[i].orders[:order_idx] + batches[i].orders[order_idx + 1:]
            moved = batches[j].orders + [batches[i].orders[order_idx]]
            if self.preserve_batch_count and not remaining:
                continue
            if not (self.capacity_checker.orders_fit(remaining)
                    and self.capacity_checker.orders_fit(moved)):
                continue
            batches[j].orders.append(batches[i].orders.pop(order_idx))
            if not batches[i].orders:
                batches.pop(i)
            return True
        return False


class SwapNeighborhood(Neighborhood):
    def __init__(self,
                 capacity_checker: CapacityChecker,
                 cost_function: Callable[[list[WarehouseOrder]], float],
                 solution_cost_function: Callable[[list[BatchObject]], float] | None = None,
                 preserve_batch_count: bool = False):
        super().__init__()
        self.capacity_checker = capacity_checker
        self.cost_function = cost_function
        self.solution_cost_function = solution_cost_function

    def improve(self,
                batches: list[BatchObject],
                should_stop: Callable[[], bool]) -> tuple[list[BatchObject], bool]:
        # Batches stay unchanged until a move is applied, so score them once.
        current_total = (self.solution_cost_function(batches)
                         if self.solution_cost_function is not None else None)
        for i in range(len(batches)):
            for j in range(i + 1, len(batches)):
                if should_stop():
                    return batches, False

                batch_i = batches[i]
                batch_j = batches[j]

                old_total = (self.cost_function(batch_i.orders)
                             + self.cost_function(batch_j.orders)) if self.solution_cost_function is None else current_total

                for i_idx, order_i in enumerate(batch_i.orders):
                    for j_idx, order_j in enumerate(batch_j.orders):
                        temp_orders_i = batch_i.orders[:i_idx] + [order_j] + batch_i.orders[i_idx + 1:]
                        temp_orders_j = batch_j.orders[:j_idx] + [order_i] + batch_j.orders[j_idx + 1:]

                        if not self.capacity_checker.orders_fit(temp_orders_i) or \
                                not self.capacity_checker.orders_fit(temp_orders_j):
                            continue

                        # Compute new costs
                        if self.solution_cost_function is None:
                            new_total = (self.cost_function(temp_orders_i)
                                         + self.cost_function(temp_orders_j))
                        else:
                            candidate = [BatchObject(batch.batch_id,
                                         temp_orders_i if index == i else
                                         temp_orders_j if index == j else batch.orders)
                                         for index, batch in enumerate(batches)]
                            new_total = self.solution_cost_function(candidate)

                        if new_total < old_total - 1e-6:
                            batch_i.orders[i_idx] = order_j
                            batch_j.orders[j_idx] = order_i
                            return batches, True

        return batches, False

    def random_move(self, batches: list[BatchObject], rng: random.Random,
                    attempts: int = 100) -> bool:
        if len(batches) < 2:
            return False
        for _ in range(attempts):
            i, j = rng.sample(range(len(batches)), 2)
            if not batches[i].orders or not batches[j].orders:
                continue
            i_idx = rng.randrange(len(batches[i].orders))
            j_idx = rng.randrange(len(batches[j].orders))
            orders_i, orders_j = list(batches[i].orders), list(batches[j].orders)
            orders_i[i_idx], orders_j[j_idx] = orders_j[j_idx], orders_i[i_idx]
            if not (self.capacity_checker.orders_fit(orders_i)
                    and self.capacity_checker.orders_fit(orders_j)):
                continue
            batches[i].orders[i_idx], batches[j].orders[j_idx] = orders_i[i_idx], orders_j[j_idx]
            return True
        return False
