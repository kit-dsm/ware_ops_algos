Classes of the warehouse model
==============================

This page describes the classes that are used in :doc:`warehouse_model`.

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
