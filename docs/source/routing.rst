Routing
=======

A router determines the tour of the picker for a given batch. The result contains the distance of the tour.
With ``gen_tour`` and ``gen_item_sequence``, it also contains the nodes of the path and the picks in the
order in which they are visited. ``solve_batches`` determines one tour for each of several batches.

The layout, the blocks and the lanes state what a router requires. They are taken from its algorithm card.

.. include:: _generated/routing_table.rst

Except for U-shape, all drawings show the same warehouse and the same pick list. The tour starts and ends
at the bottom left, and the number at the bottom right is its distance. All steps have length 1, including
the step from the start point to the first aisle.

Heuristics
----------

.. autoclass:: ware_ops_algos.algorithms.routing.routing.HeuristicRouting
   :no-members:

S-shape
~~~~~~~

.. container:: router

   .. image:: _generated/s_shape.svg
      :alt: Tour of S-shape in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.SShapeRouting
      :no-members:

Return
~~~~~~

.. container:: router

   .. image:: _generated/return.svg
      :alt: Tour of Return in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.ReturnRouting
      :no-members:

Midpoint
~~~~~~~~

.. container:: router

   .. image:: _generated/midpoint.svg
      :alt: Tour of Midpoint in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.MidpointRouting
      :no-members:

Largest gap
~~~~~~~~~~~

.. container:: router

   .. image:: _generated/largest_gap.svg
      :alt: Tour of Largest gap in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.LargestGapRouting
      :no-members:

Nearest neighbor
~~~~~~~~~~~~~~~~

.. container:: router

   .. image:: _generated/nearest_neighbor.svg
      :alt: Tour of Nearest neighbor in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.NearestNeighbourhoodRouting
      :no-members:

Aisles with two lanes
---------------------

U-shape applies to aisles in which the picker reaches only one side at a time. The graph contains a
separate lane for each side of an aisle. A lane consists of the nodes with the same x coordinate, from
``min_aisle_position`` at the front to ``max_aisle_position`` at the rear, and each storage location is a
node of the lane on its side. ``LayoutParameters`` states this with ``lanes_per_aisle=2``. The lanes are connected
only at the cross aisles, which can also be in the middle if there are several blocks. The picker can therefore
change to the other side only there and not within the aisle, and the way is as long as the edge between the lanes.

U-shape
~~~~~~~

.. container:: router

   .. image:: _generated/u_shape.svg
      :alt: Tour of U-shape in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.UShapeRouting
      :no-members:

Exact methods
-------------

The exact methods determine a tour with minimal distance. Ratliff/Rosenthal is based on dynamic programming
and does not require Gurobi, in contrast to the other methods.

Ratliff/Rosenthal
~~~~~~~~~~~~~~~~~

.. container:: router

   .. image:: _generated/ratliff_rosenthal.svg
      :alt: Tour of Ratliff/Rosenthal in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.RatliffRosenthalRouting
      :no-members:

Scattered Ratliff/Rosenthal
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: ware_ops_algos.algorithms.routing.routing.RatliffRosenthalScatteredRouting
   :no-members:

Traveling salesman problem
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRouting
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingDistance
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingDistanceWithWeightPrecedence
   :no-members:

References
----------

.. automodule:: ware_ops_algos.algorithms.routing.routing
   :no-members:
   :no-index:
