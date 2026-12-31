Algorithms
==========

Algorithms use a common ``solve`` interface and return solution objects with
runtime and result metadata. The repository contains implementations for item
assignment, batching, routing, integrated batching and routing, and scheduling.

Base interface
--------------

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.Algorithm
   :members:
   :show-inheritance:

Canonical configurable batching implementations
------------------------------------------------

.. autoclass:: ware_ops_algos.algorithms.batching.seed_batching.SeedBatching
   :members:
   :show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.batching.local_search_batching.LocalSearchBatching
   :members:
   :show-inheritance:

Algorithm cards
---------------

Algorithm cards are stored under
``src/ware_ops_algos/algorithms/algorithm_cards``. They declare the subproblem,
objective, domain requirements, and parameters used to generate executable
algorithm configurations.

A data card describes the instances in the same way, for example
``examples/data_card.yaml``. A feature is a field of the domain model, such as
``n_blocks`` of ``LayoutParameters``, and has the same name in both cards.
``DomainAlgoMapper`` selects the algorithms whose requirements the data card
meets. A feature that is used in a constraint needs its value in the data card.
