"""Algorithms implementing a subproblem share its typed base."""

from ware_ops_algos.algorithms import HennWaiting, NoWaiting, OrderCountWaiting, Waiting


def test_waiting_algorithms_share_the_waiting_contract():
    for implementation in (NoWaiting, OrderCountWaiting, HennWaiting):
        assert issubclass(implementation, Waiting)
