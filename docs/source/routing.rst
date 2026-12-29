Routing
=======

A router gets the locations of the picks and returns the tour of the picker.

.. include:: _generated/routing_table.rst

All drawings show the same warehouse and the same picks, except U-shape. The start point is at the
bottom left. The number is the distance. All steps have length 1, also the step from the start
point to the first aisle.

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

U-shape
~~~~~~~

.. container:: router

   .. image:: _generated/u_shape.svg
      :alt: Tour of U-shape in the example

   .. autoclass:: ware_ops_algos.algorithms.routing.routing.UShapeRouting
      :no-members:

Exact methods
-------------

They find a tour with the best value of their objective, if the time limit is long enough.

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

Sequence of the picks with Gurobi
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRouting
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingDistance
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingDistanceWithWeightPrecedence
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingTime
   :no-members:

.. autoclass:: ware_ops_algos.algorithms.routing.routing.ExactTSPRoutingMaxCompletionTime
   :no-members:
