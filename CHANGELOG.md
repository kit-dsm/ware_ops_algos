# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, a new minor version
(0.x) may change the interface and a new patch version (0.x.y) only corrects errors.

## Unreleased

### Changed

- `Location` is only the place. The new class `Stock` holds the items: `Location(x=1, y=2, article_id=7,
  amount=5)` becomes `Stock(Location((1, 2)), article_id=7, amount=5)`.
- `StorageLocations` has the fields `stock` and `locations`. It finds the stock of an article without
  `build_article_location_mapping()`: `stock_of(article_id)` replaces `get_locations_by_article_id` and
  `article_location_mapping`. More items are stored with `add`. Two different locations with the same
  `location_id` are an error.
- `PickPosition.amount` is the number of items that are picked at the location. Before, this was
  `in_store`, and `amount` was the total of the order. `location` replaces `pick_node` in the constructor.
  `pick_node` can still be read.
- `Resource.id` is now `resource_id`, and `ScheduledJob.picker_id` as well.
- The capacity is only in `PickCart`. `n_dimension` is calculated: `PickCart(n_dimension=1, capacities=[6],
  dimensions=[DimensionType.ITEMS])` becomes `PickCart([DimensionType.ITEMS], [6])`. By default, there is one
  box, and it can contain several orders.
- `Resources.pick_cart` returns the cart that all pickers have. Different carts are an error, and so are two
  pickers with the same `resource_id` and a cart with a different number of dimensions and capacities.
- `CombinedBatchingRouting` gets the `pick_cart`. The other routers do not need the `picker` any more.
- `build_jobs(routes)` does not need the pickers any more. `ScheduledJob.processing_time` replaces
  `Job.processing_time`.
- A missing `speed`, `time_per_pick` or `tour_setup_time` is an error that names the value.
- Routers get a batch and return it in the route: `router.solve(batch)` replaces
  `router.solve(batch.pick_positions)`. `solve_batches(batches)` determines the tours of several batches.
- `Route.nodes` replaces the lists `route`, `item_sequence` and `annotated_route`. `Route.path` is the path and
  `Route.pick_nodes` are the picks in the order in which they are visited.
- Every router returns a `RoutingSolution` with one route per batch in `routes` and the time of each tour in
  `execution_times`. `route` returns the only route and is an error if there are several.
- `RatliffRosenthalRoutingNF.solve_orders(orders)` determines one tour for each order. It takes the
  items from a copy of the stock and keeps `order_id` and the dates.
- `check_solution` raises an error if several batches have the same `batch_id`.
- `LayoutNetwork` gets only the graph, the start and the end. It calculates `distance_matrix`,
  `predecessor_matrix` and `node_list`. Distances that the data states are kept. The direction of a directed graph is
  respected.
- `generate_parallel_aisles(parameters)` returns the graph of one or several blocks, and
  `generate_from_arcs(vertices, arcs)` the graph of a data file. The depot is connected with `graph.add_edge`.
  Two blocks share one cross aisle. The distances at the front and at the rear of the aisles can differ.
- `LayoutParameters` describes only the aisles. It now has `front_cross_aisle` and `rear_cross_aisle`. A value
  that the data does not state is `None`. The positions of the cross aisles are calculated if they are not
  stated.
- `LayoutData` always has a `layout_network`. A conventional layout needs its parameters, and an unconventional
  one has none.
- `LayoutParameters.lanes_per_aisle` is the number of lanes of an aisle, for example 2 if each side has its own
  nodes. `cross_aisles` returns the positions of the front and rear cross aisle.
- `LayoutNetwork` raises an error if an edge has no weight, or if the weight is negative or not a number. Before,
  a missing weight counted as 1.
- `LayoutData` checks a conventional layout: the number of aisles is right, every aisle reaches the front and rear
  cross aisle, adjacent aisles are connected there, no way between them is shorter, and the stated distances are
  those of the graph.
- Drawings use the coordinates of a node if it has no attribute `pos`.
- Classes have the names of the paper: `NearestNeighbourhoodRouting` is now `NearestNeighborRouting`,
  `RatliffRosenthalScatteredRouting` is `RatliffRosenthalRoutingNF`, `ExactCombinedBatchingRouting` is
  `CombinedBatchingRouting`, `SinglePositionItemAssignment` is `SinglePosItemAssignment`, and `DomainAlgorithmMapper`
  is `DomainAlgoMapper`. The `algo_name` in the algorithm cards does not change.
- Fields have clearer names: `min_aisle_position` and `max_aisle_position` are now `front_cross_aisle` and
  `rear_cross_aisle`, `dist_bottom_to_pick_location` and `dist_top_to_pick_location` are `dist_front_to_pick_location` and
  `dist_rear_to_pick_location`, `LayoutData.graph_data` is `layout_parameters`, `order_number` and `order_numbers` are
  `order_id` and `order_ids`, and `ItemAssignmentSolution.resolved_orders` is `warehouse_orders`.
  `PickCart.dimensions` is `dimensions_type`, as in the cards.
- The algorithms are selected only with data cards, and every feature is a field of the domain model. The object
  `LayoutParams` in a data card is now `LayoutParameters`. `dist_aisle_location` is replaced by
  `dist_front_to_pick_location` and `dist_rear_to_pick_location`.
- The problem classes have the names of the paper: `SPRP` and `SPRP-SS` are now `PRP`, and `OBSRP` is `OBRSP`. `OBRSP`
  also contains `batching_routing`. `item_assignment_routing` is a new subproblem of `PRP` for `RatliffRosenthalNF`.
- The scheduling cards ask for `tour_setup_time`, and those of SPT and LPT do not ask for `due_date`. The cards of
  `MinMaxIA`, `MinMinIA` and `SinglePosIA` ask only for the distances, so they can be selected for several blocks.
- `DimensionType.ORDERLINES` has the value `orderlines`, as in the data cards.
- `check_solution` raises an error if two consecutive nodes of a path are not connected by an edge.
- `CombinedBatchingRouting` raises an error if the cart is not measured in items only, or if it has several boxes that
  orders cannot share.
- Routers get the layout: `SShapeRouting(layout, gen_tour=True)`. `start_node` and `end_node` can be given if the
  tours start or end somewhere else. `RatliffRosenthalRoutingNF(layout, storage_locations)` and
  `CombinedBatchingRouting(layout, pick_cart)` also get the layout first.
- `ClarkAndWrightBatching`, `LocalSearchBatching` and `SinglePosItemAssignment` get the `layout` for their
  router. `routing_class_kwargs` contains only further options and can be omitted.
- Routers that need parallel aisles raise an error for an unconventional layout.
- The algorithm cards ask only for the data that a router needs. Nearest neighbor can be selected for any layout.
  U-shape has a card and requires `lanes_per_aisle: 2`, Ratliff/Rosenthal requires 1. The data cards have to state
  `lanes_per_aisle`.
- Ratliff/Rosenthal raises an error for several blocks, for several lanes per aisle, for different distances at the
  front and at the rear, and if the start and the end are not at the front of the same aisle. Each of them is the front
  node of this aisle or is connected only to it. Before, the distance could be wrong.

### Corrected

- The picker can walk from the depot directly to any aisle that it is connected to. Before, the picker always walked
  to the nearest one first. Results change only if the depot is connected to several aisles.
- The path of a tour also contains the nodes at which it passes an aisle without picks.
- Ratliff/Rosenthal counts the distance from the start and the distance to the end. Before, it counted the distance
  to the end twice.
- `check_solution` accepts layouts in which the nodes have names.
- `CombinedBatchingRouting` uses the distances in the right direction. Results change only if the way from a
  to b is not as long as the way back.
- The nodes of `CombinedBatchingRouting` contain only the tour of the batch and its picks. Before,
  `annotated_route` contained the tours of the previous batches as well and no picks.
- SPT, LPT, MS, MDD and EDD with SPT sort the tours by the times of the picker who is free. Before, they
  used the times of the first picker. Results change only if the pickers are different.

### Removed

- `CobotPicker` and `ManualPicker`, and `tpe`, `capacity`, `available`, `occupied` and `current_location` of
  `Resource`. The state of a run belongs to the simulation.
- `StorageLocation`, `StorageSlot`, `Position` and `StorageLocations.location_article_mapping`.
- `start_location`, `end_location`, `start_connection_point`, `end_connection_point`, `dist_start`, `dist_end`,
  `dist_change_aisle`, `dist_cross_aisle` and `depot_location` of `LayoutParameters`, and `shortest_paths` of
  `LayoutNetwork`.
- `ShelfStorageGraphGenerator`, `MultiBlockShelfStorageGraphGenerator`, `ExplicitGraphGenerator`,
  `GraphGeneratorBase`, `GraphParameters` and `GraphExplicitRepresentation`.
- `distance_matrix_generator`, `distance_matrix_generator_scipy`, `distance_matrix_generator_from_shortest_paths`,
  `tour_matrix_generator` and `predecessor_matrix_generator`. `LayoutNetwork` calculates these values.
- The module `algorithms.routing.routing_and_batching`, which nothing used.
- `closest_node_to_start` and `fixed_depot` of the routers, and `closest_node_to_start`, `closest_node_to_end`,
  `dist_start` and `dist_end` of `LayoutNetwork`.
- `CombinedRoutingSolution`, `Route.service_time` and `AlgorithmSolution.provenance`.
- `get_features`, `datacard_from_instance`, `validate_against_card`, `create_domain_from_data_card`, `save_card_yaml`,
  `load_card_yaml`, `build_domain_from_card_path`, and
  `order_selection` in the taxonomy.
- `PickListRouting`, `ResolvedOrderPosition`, `Pallet`, `PalletSpec`, `Job.batch`, and `parent_order_id` of `Order` and
  `WarehouseOrder`.

## 0.4.0 (2026-12-29)

Results change only if several orders need the same article and it is at several locations.

### Added

- `StorageLocations.copy()` and `StorageLocations.take()`. `take` lowers the stock by the picked pieces
  and raises an error if more is taken than is there.

### Changed

- Item assignment plans the orders one after another, and each order takes its goods from the stock.
  Before, every order saw the full stock. Results change only if several orders need the same article
  and it is at several locations. An error is raised only if the stock does not cover all orders
  together.
- The methods with Gurobi raise an error if they find no solution. Before, they returned the
  distance 0 or no tours. `time_limit_reached` in the result says that the time ran out and a
  better solution may exist.
- `check_solution` raises an error if all orders together take more from a location than its stock.

### Removed

- `ExactTSPRoutingTime` and `ExactTSPRoutingMaxCompletionTime`. The first one
  returned a time as the distance and left out picks at the same location. The second one always
  failed.
- `ExactTSPBatchingAndRoutingDistance` and `ExactTSPBatchingAndRoutingMaxCompletionTime`. They always
  failed.
- `article_location_mapping` and `location_article_mapping` of `NearestNeighborItemAssignment`. The
  storage has the same information.

### Fixed

- A router can solve several tours without `reset_parameters()` in between. Before, some routers
  added the distances of the tours.

## 0.3.0 (2026-12-29)

Results with Midpoint routing and with nearest neighbor item assignment change.

### Changed

- Midpoint routing turns around at the front in every aisle if nothing is picked in the rear half.
  In 0.2.1 it walked through the first and the last aisle in this case. The sources differ here:
  Lüke, Heßler and Irnich (2024) walk through in the rules (p. 923), but turn around in the example
  (p. 933).
- Batching raises an error if an order does not fit on the cart. Before, some algorithms left the
  order out and others put it on an overfull cart.
- Nearest neighbor item assignment always goes to the nearest location of any article that the
  order still needs, as in Weidinger, Boysen and Schneider (2019). Before, it went through the
  order lines one after the other. Results for scattered storage change.

### Added

- `check_solution` raises an error if a solution cannot be carried out: wrong goods, overfull
  carts, wrong distances or impossible schedules.
- Scattered Ratliff/Rosenthal routing returns the chosen locations in the batch of its route, so
  its tours can be scheduled and checked.
- Ratliff/Rosenthal routing returns the tour and the pick sequence with `gen_tour` and
  `gen_item_sequence`, as the heuristics do. Before, it returned only the distance. With
  `gen_tour`, it now needs the predecessor matrix and the node indices.

### Fixed

- Item assignment picks all pieces of an article that an order lists twice. It joins the order
  lines of this article to one.
- Single position item assignment counted storage records with the same location, article and
  stock only once.

## 0.2.1 (2026-12-29)

Results computed with earlier versions can change.

### Fixed

- Return routing walked back and forth in some aisles. It now enters and leaves every aisle
  at the front.
- Midpoint routing rounded the middle of the aisle, assumed that aisles start at position 0,
  picked a location exactly in the middle from the rear, and turned around at the front if
  nothing was picked in the rear half. It now picks the middle from the front and always walks
  through the first and the last aisle.
- Largest Gap routing compared location numbers instead of distances and assumed that aisles
  start at position 0.
- Ratliff/Rosenthal routing ignored the distance between locations when it skipped a gap, so
  the tour could be longer than necessary.
- A tour is timed with the speed and pick time of the picker who does it. Before, all tours
  took the times of the first picker.
- Tours of routers that return no item sequence had a pick time of 0.
- An article taken from several locations was counted several times against the weight of the cart.
- Item assignment left out pieces that the stock does not cover, some algorithms without a message.
  It now raises an error. Instances have to state enough stock.
- A piece larger than a box is no longer accepted.
- Three algorithm cards named classes that do not exist.
- `LayoutParameters.end_connection_point` was `(None,)` instead of `None` by default.
