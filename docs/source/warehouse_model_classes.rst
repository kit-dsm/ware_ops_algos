Classes of the warehouse model
==============================

This page describes the classes that are used in :doc:`warehouse_model`. A solid line means that an object
contains the others, and the number at its end says how many. A dashed line means that it only refers to
an object that belongs elsewhere.

.. image:: _generated/classes_data.svg
   :alt: Class diagram of the warehouse data, from BaseWarehouseDomain to the single articles and orders.

The warehouse data do not change during the planning. ``StorageLocations`` contains all locations, also the
empty ones, and every ``Stock`` entry refers to one of them. Several resources can share a pick cart.

Layout
------

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutData
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutParameters
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutNetwork
   :no-members:

.. autofunction:: ware_ops_algos.domain_models.layout.graph_generators.generate_parallel_aisles

.. autofunction:: ware_ops_algos.domain_models.layout.graph_generators.generate_from_arcs

Storage
-------

.. autoclass:: ware_ops_algos.domain_models.storage.models.StorageLocations
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.storage.models.Location
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.storage.models.Stock
   :no-members:

Orders
------

.. autoclass:: ware_ops_algos.domain_models.orders.models.Order
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.orders.models.OrderPosition
   :no-members:

Resources
---------

.. autoclass:: ware_ops_algos.domain_models.resources.models.Resource
   :no-members:

.. autoclass:: ware_ops_algos.domain_models.resources.models.PickCart
   :no-members:

Results of the planning steps
-----------------------------

.. image:: _generated/classes_results.svg
   :alt: Class diagram of the planning results, from ItemAssignmentSolution to SchedulingSolution.

Every step has its own solution class. Its results refer to those of the step before, so a scheduled job
leads back to its tour, the batch and the orders.

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.WarehouseOrder
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.PickPosition
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.BatchObject
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.Route
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.Job
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.ScheduledJob
   :no-members:

Solution check
--------------

.. autofunction:: ware_ops_algos.algorithms.solution_check.check_solution
