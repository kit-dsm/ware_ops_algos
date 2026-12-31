Warehouse model
===============

The domain model describes a warehouse by its layout, storage locations, articles, orders and resources.
The planning steps build on each other: item assignment selects the storage locations for each order,
batching groups orders into tours, routing determines the path of each tour, and scheduling assigns the
tours to pickers. The following example traces two orders through all four steps.

.. image:: _generated/warehouse_chain.svg
   :alt: Objects from Order to ScheduledJob, the algorithms between them and their input.

The complete code is available in ``examples/pick_two_orders.py``, and :doc:`warehouse_model_classes`
describes the attributes of all classes. The model does not prescribe units, but distances, speeds and
times have to be consistent. The example uses meters and seconds.

Layout
------

.. image:: _generated/warehouse_layout.svg
   :alt: Graph of the warehouse and the shortest path between two nodes.

The layout provides the distances for all planning steps. It is created in three steps.

**1. The graph.** ``LayoutParameters`` describes a warehouse with parallel aisles by its dimensions.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [parameters]
   :end-before: # [graph]
   :dedent: 4

``generate_parallel_aisles`` creates the graph from them. Each node is a position that the picker can take. Node
``(2, 1)`` is the first storage location in aisle 2, and the front and the rear cross aisle are located at
``y = 0`` and ``y = 5``.

**2. The depot.** It is not part of the generated graph, because it can be anywhere. ``add_edge`` connects it to
one node or to several.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [graph]
   :end-before: # [layout]
   :dedent: 4

**3. The layout.** ``LayoutNetwork`` gets the graph, the start and the end. It calculates the distances and the
shortest paths. ``LayoutData`` checks that the graph and the parameters describe the same warehouse.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [layout]
   :end-before: # [storage]
   :dedent: 4

.. code-block:: text

   4 m

Nodes and assumptions
~~~~~~~~~~~~~~~~~~~~~

.. image:: _generated/warehouse_nodes.svg
   :alt: Graph with start node, entry node, cross aisles, storage locations and distances.

The ``weight`` of an edge is its length. In a directed graph, an edge can be used only in its direction, for
example in a one-way aisle. With parallel aisles, a node is a pair ``(x, y)``. In other layouts, it can also have
a name. The coordinates and names only identify the nodes, whereas all distances result from the edge weights,
unless the data states its own ``distance_matrix``. A storage location refers to the node at which its items are
picked. The picker has to be able to walk from the start to every storage location and from there to the end.

Every tour starts at ``start_node`` and ends at ``end_node``, which can be different nodes.
``closest_node_to_start`` is the node at which the tour reaches the aisles. It is the nearest neighbor of the
start. If the start itself lies in an aisle or a cross aisle, so that a shortest path between two of its neighbors
leads through it, it is the start. ``closest_node_to_end``, ``dist_start`` and ``dist_end`` are calculated in the
same way.

In a warehouse with parallel aisles, the nodes of an aisle have the same ``x``, the aisles are numbered from left
to right, and ``y`` increases from front to rear. Further nodes, for example a packing station, need a name.

.. list-table:: Requirements of the routers
   :header-rows: 1

   * - Router
     - Layout
     - Blocks
     - Beginning of the tour
   * - Nearest neighbor
     - Any
     - Any number
     - At ``closest_node_to_start``
   * - S-shape, Return
     - Parallel aisles
     - Any number
     - At ``closest_node_to_start``, at the front or at the rear
   * - Midpoint, Largest gap
     - Parallel aisles
     - Any number
     - At ``closest_node_to_start``. At the rear, the tour is valid, but it can be long.
   * - U-shape
     - Parallel aisles with two lanes each, see :doc:`routing`
     - Any number
     - At ``closest_node_to_start``, meant for the front
   * - Ratliff/Rosenthal, also for scattered storage
     - Parallel aisles with equal distances at the front and at the rear
     - One
     - At the front, in the same aisle as the end
   * - Models for the traveling salesman problem, also with batching
     - Any
     - Any number
     - At ``start_node``

The following simplifications apply:

- In a warehouse with several blocks, the heuristics for parallel aisles treat an aisle as one long aisle.
- Midpoint divides an aisle by the number of the storage location and not by the distance.
- The heuristics do not consider one-way aisles. They follow their rule, even if this causes a detour.
- The width of the aisles, the change between the two sides of an aisle and other pickers have no influence on the
  distance.
- Several storage locations, for example on different levels, can have the same node.
- Ratliff/Rosenthal calculates the distances from ``LayoutParameters`` instead of the graph.

``layout.router_arguments()`` returns the values of the layout that a router needs. With ``aisles=True``, it also
returns the dimensions for Ratliff/Rosenthal.

A layout with ``LayoutType.CONVENTIONAL`` is checked when it is created. ``n_pick_locations`` is not compared with
the graph, because some data sets contain only the locations that are used. An error names the problem if

- an edge has no length, or a negative one,
- the graph has another number of aisles than ``n_aisles``, or than ``n_aisles * lanes_per_aisle`` if each side of
  an aisle has its own nodes,
- an aisle has no node on the front or on the rear cross aisle,
- two adjacent aisles are not connected there,
- a distance in the parameters differs from the graph, or
- the graph has a shorter way between two aisles than the cross aisle, for example through the depot.

A layout with ``LayoutType.UNCONVENTIONAL`` has no parameters. Routers that need parallel aisles raise an error
for it.

Several blocks
~~~~~~~~~~~~~~

.. image:: _generated/warehouse_blocks.svg
   :alt: Graph with three aisles and two blocks that share the cross aisle in the middle.

The blocks are arranged one behind the other, and two adjacent blocks share one cross aisle. ``n_pick_locations``
is the number of storage locations of an aisle in one block. With ``n`` of them, the cross aisles are located at
``y = 0``, ``n + 1``, ``2 * (n + 1)`` and so on. In this example, the depot is in front of the middle aisle. The
complete code of this and the following examples is available in ``examples/layouts.py``.

.. literalinclude:: ../../examples/layouts.py
   :pyobject: two_blocks

Start and end at any aisle
~~~~~~~~~~~~~~~~~~~~~~~~~~

If the picker can start and end at any aisle, the start leads to the front of every aisle and each of them leads
to the end, all with distance 0. These edges have to be one-way. Otherwise, the picker could walk through the
start or the end from one aisle to another without any distance. ``to_directed`` keeps both directions of all
other edges.

.. literalinclude:: ../../examples/layouts.py
   :pyobject: start_at_any_aisle

At present, only the exact methods choose the best aisle for the start. The heuristics always begin at
``closest_node_to_start``.

Your own layout
~~~~~~~~~~~~~~~

A layout of any shape is a graph that is created with ``networkx``. The nodes can have names, and a directed
graph can contain one-way aisles. For a drawing, a node with a name needs its coordinates in the attribute
``pos``.

.. literalinclude:: ../../examples/layouts.py
   :pyobject: own_layout

If the vertices and arcs come from a data file, ``generate_from_arcs`` creates the graph. Each vertex is given by
its coordinates and a name for its type, and each arc by two vertices and its length. The following layout has
parallel aisles, so it states the parameters. The distances between its aisles differ, and therefore
``dist_aisle`` is not stated. The complete code is available in ``examples/explicit_layout.py``.

.. image:: _generated/warehouse_explicit.svg
   :alt: Graph with three aisles, the lengths of all arcs and different start and end nodes.

.. literalinclude:: ../../examples/explicit_layout.py
   :pyobject: explicit_graph

.. literalinclude:: ../../examples/explicit_layout.py
   :pyobject: explicit_layout

Storage
-------

.. image:: _generated/warehouse_storage.svg
   :alt: Warehouse with shirts at two storage locations and mugs at one.

A ``Location`` is a place, and a ``Stock`` is the number of items of one article at a location.
``StorageLocations`` contains all locations and the stock. An article can be stored at one location (dedicated
storage) or at several locations (scattered storage).

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [storage]
   :end-before: # [orders]
   :dedent: 4

.. code-block:: text

   3 shirts at (2, 2)
   2 shirts at (3, 4)

Orders
------

.. image:: _generated/warehouse_orders.svg
   :alt: The two orders and the storage locations selected for them.

An ``Order`` contains the requested articles and quantities, but no storage locations.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [orders]
   :end-before: # [assignment]
   :dedent: 4

Item assignment selects the storage locations and returns a ``WarehouseOrder`` for each order. It contains
one ``PickPosition`` for each combination of article and storage location, where ``amount`` is the number of
items picked at this location. Since no location holds five shirts, order 7 is supplied from two locations.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [assignment]
   :end-before: # [picker]
   :dedent: 4

.. code-block:: text

   order 7: 3 shirt at (2, 2)
   order 7: 2 shirt at (3, 4)
   order 7: 1 mug at (3, 1)
   order 8: 2 mug at (3, 1)

The orders are processed in the given sequence, and the stock is reduced after each order. The sequence can
therefore influence the selected locations and the resulting tours. An error is raised if the stock does not
cover all orders together.

Tour
----

.. image:: _generated/warehouse_tour.svg
   :alt: Tour through aisles 2 and 3, cart with both orders and duration of the tour.

A ``Resource`` represents a picker with a travel speed, a time per pick, a setup time and a cart. All pickers of a
warehouse have the same cart. The cart in this example has two boxes with a capacity of six items each, and a
box must not contain items of different orders.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [picker]
   :end-before: # [batching]
   :dedent: 4

Batching groups the orders into tours without exceeding the capacity of the cart. Here, each order occupies
one box, so both orders are picked in the same tour. The weight and the volume of the articles are required
only if they limit the capacity of the cart.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [batching]
   :end-before: # [routing]
   :dedent: 4

.. code-block:: text

   batch 0: orders [7, 8]

Routing determines the path of the tour. The available methods are described in :doc:`routing`. The
result contains one route for each batch.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [routing]
   :end-before: # [scheduling]
   :dedent: 4

.. code-block:: text

   16 m, picks at [(2, 2), (3, 4), (3, 1), (3, 1)]

``build_jobs`` creates one job for each tour, with the arrival and the due date of its orders. Scheduling then
assigns the tour to a picker and calculates the time that this picker needs: 16 s of travel and four picks of
5 s each. The setup of 10 s is completed before ``start_time``.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [scheduling]
   :end-before: # [check]
   :dedent: 4

.. code-block:: text

   picker 0: 10 s to 46 s, on time: True

Checking a solution
-------------------

``check_solution`` verifies that a solution is feasible. If a condition is violated, it raises a
``ValueError`` that lists all violations.

.. list-table::
   :header-rows: 1

   * - Part
     - Condition
   * - Orders
     - Each order receives exactly the requested items, and each article is stored where it is picked.
   * - Stock
     - The picks of all orders together do not exceed the stock of any storage location.
   * - Cart
     - The items of each tour fit on the cart.
   * - Batches
     - Each batch has its own ``batch_id``.
   * - Route
     - The path leads from the start to the end and visits every pick, and its length equals the distance.
   * - Schedule
     - Each tour is performed once. The picker has sufficient time for setup, travel and picking and
       performs one tour at a time.

The schedule is checked only if the scheduled jobs are given.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [check]
   :end-before: # [error]
   :dedent: 4

If order 8 is removed from the batch, the check reports the missing items. Late orders, in contrast, are not
a violation.

.. literalinclude:: ../../examples/pick_two_orders.py
   :start-after: # [error]
   :end-before: # [end]
   :dedent: 4

.. code-block:: text

   order 8: article 2 misses 2
