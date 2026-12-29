Warehouse model
===============

A shop receives two orders. Order 7 asks for five shirts and one mug, order 8 for two mugs. This page
follows both orders until the picker is back with the goods. The code is in
``examples/pick_two_orders.py``.

.. image:: _generated/warehouse_chain.svg
   :alt: Six objects from Order to ScheduledJob, the algorithm between two objects, and what it needs.

The left side shows which object comes next. The algorithm in the middle makes it. The right side shows
what the algorithm needs from the warehouse.

The model has no fixed units. Distances, speed and times only have to fit together. This page uses
meters and seconds.

Layout
------

.. image:: _generated/warehouse_layout.svg
   :alt: The network of the warehouse and the shortest way between two nodes.

The layout comes first, because all distances come from it. ``LayoutParameters`` describes the
warehouse with numbers.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [parameters]
   :end-before: # [network]
   :dedent: 4

``LayoutNetwork`` contains the nodes where the picker can stand, and the distances between them. Node
``(2, 1)`` is the first location in aisle 2. ``y`` is 0 in the front cross aisle and 5 in the rear one.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [network]
   :end-before: # [storage]
   :dedent: 4

.. code-block:: text

   4 m

This is the length of the green way.

Storage
-------

.. image:: _generated/warehouse_storage.svg
   :alt: The same warehouse with shirts at two locations and mugs at one.

The storage says which goods lie at which node, and how many.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [storage]
   :end-before: # [orders]
   :dedent: 4

.. code-block:: text

   3 shirts at (2, 2)
   2 shirts at (3, 4)

No location has five shirts, so the picker has to visit two.

Orders
------

.. image:: _generated/warehouse_orders.svg
   :alt: The two orders, and the locations from which their goods are taken.

An ``Order`` says what the customer wants. It does not say where the goods are.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [orders]
   :end-before: # [assignment]
   :dedent: 4

Item assignment chooses the locations. The result is a ``WarehouseOrder`` with one ``PickPosition`` for
each article and location. ``in_store`` is the number of pieces taken there, ``amount`` is what the order
wants in total.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [assignment]
   :end-before: # [picker]
   :dedent: 4

.. code-block:: text

   order 7: 3 of 5 shirt at (2, 2)
   order 7: 2 of 5 shirt at (3, 4)
   order 7: 1 of 1 mug at (3, 1)
   order 8: 2 of 2 mug at (3, 1)

The orders are planned one after another, and each one takes its goods from the stock. So the first
orders choose first, and another sequence can give other tours. It is an error if the stock does not
cover all orders together.

Tour
----

.. image:: _generated/warehouse_tour.svg
   :alt: The tour through aisles 2 and 3, the cart with both orders, and the time that the tour takes.

A ``Resource`` is a picker with a speed, a time per pick, a setup time and a cart. This cart has two
boxes for six pieces each. A box holds only one order.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [picker]
   :end-before: # [batching]
   :dedent: 4

Batching decides which orders share a cart. Order 7 fills one box and order 8 the other, so both fit.
The articles are needed only if the cart is limited by weight or volume.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [batching]
   :end-before: # [routing]
   :dedent: 4

.. code-block:: text

   batch 0: orders [7, 8]

Routing decides the way. :doc:`routing` shows the other routers. The router gets only the picks, so the
example stores the batch in the route afterwards.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [routing]
   :end-before: # [scheduling]
   :dedent: 4

.. code-block:: text

   16 m, picks at [(2, 2), (3, 4), (3, 1), (3, 1)]

``build_jobs`` calculates how long the tour takes: 16 s for walking and four picks of 5 s. Scheduling
decides which picker does it and when. ``start_time`` is after the setup of 10 s.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [scheduling]
   :end-before: # [check]
   :dedent: 4

.. code-block:: text

   picker 0: 10 s to 46 s, on time: True

Checking a solution
-------------------

``check_solution`` does nothing if the solution is possible. Otherwise it raises a ``ValueError`` with
all errors.

==========  ==========================================================================================
Goods       Every order gets exactly the pieces that it wants, and the article lies where it is picked.
Stock       All orders together take no more from a location than its stock.
Cart        The goods of a tour fit on the cart.
Route       The tour leads from the start to the end, passes every pick, and its distance is right.
Schedule    Every tour is done once. The picker has enough time for setup, walking and picking, and
            does one tour at a time.
==========  ==========================================================================================

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [check]
   :end-before: # [error]
   :dedent: 4

The same tour without order 8 is an error:

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [error]
   :end-before: # [end]
   :dedent: 4

.. code-block:: text

   order 8: article 2 misses 2

A late order is not an error. Without the scheduled jobs, the schedule is not checked.

Classes
-------

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutData
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutParameters
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.layout.models.LayoutNetwork
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.storage.models.StorageLocations
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.storage.models.Location
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.orders.models.Order
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.orders.models.OrderPosition
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.resources.models.Resource
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.domain_models.resources.models.PickCart
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.WarehouseOrder
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.PickPosition
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.BatchObject
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.Route
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.Job
   :no-members:
   :no-show-inheritance:

.. autoclass:: ware_ops_algos.algorithms.algorithm_interfaces.ScheduledJob
   :no-members:
   :no-show-inheritance:

.. autofunction:: ware_ops_algos.algorithms.solution_check.check_solution
