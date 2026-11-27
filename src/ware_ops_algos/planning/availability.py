"""When a resource can begin its next tour, from facts and its planning model.

The simulator holds facts only (``ResourceFacts``, ``TourView``) and gives a
decision the result as ``PlanView.available_from``. The current tour ends after
what is left of it at expected times: the rest of a pending tour's setup, then
its route; for a started tour the remaining walk at the resource's speed and the
expected time of each remaining pick under the resource's planning model (a pick
in progress until its end). The requested breaks follow; an absent resource is
free at its known return. Each committed tour the decision must keep, other than
the current one, follows in queue order with its planned duration, from the later
of its predecessor's end and its binding earliest start, as the engine projects
its queue. Their stored planned times are not used: the engine projected them
from the current tour's planned end, which a tour behind its plan has passed.

A tour that runs to plan ends at its planned end either way; a tour that is
behind its plan keeps its resource busy for what is left of it, and the kept
tours behind it move with it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from ware_ops_algos.domain_models.resources.models import pick_time

from .lifecycle import TourStates
from .models import ResourceFacts, TourView

if TYPE_CHECKING:
    from ware_ops_algos.domain_models.resources.models import Resource


def next_tour_start(now: float, facts: ResourceFacts, resource: Resource,
                    kept: Iterable[TourView] = ()) -> float:
    """The earliest time ``resource`` can begin a new tour.

    ``kept`` are its committed tours the decision must keep (scheduled, pending
    or started and not rebuildable), in queue order; the current tour among them
    counts through what is left of it, each other one through its planned
    duration after its predecessor."""
    current = facts.current_tour
    free = now if current is None else max(now, tour_end(current, resource, now))
    if not facts.present:
        free = facts.return_at
    start = now if free is None or None in facts.requested_breaks else (
        free + sum(facts.requested_breaks))
    for view in kept:
        if current is not None and view.tour_id == current.tour_id:
            continue
        if view.start_time is None or view.end_time is None:
            start = max(start, view.end_time or now)
            continue
        if view.earliest_start is not None:
            start = max(start, view.earliest_start)
        # Where the projection already starts the tour here, its end is exact.
        start = (view.end_time if start == view.start_time
                 else start + (view.end_time - view.start_time))
    return start


def tour_end(view: TourView, resource: Resource, now: float) -> float:
    """When the pending or started tour ``view`` ends at expected times from ``now``."""
    progress = view.progress
    if view.status is TourStates.STARTED and progress is not None:
        picks = list(progress.remaining_picks)
        begin = now
        if progress.picking_until is not None and progress.picking_until > now:
            begin = progress.picking_until
            here = tuple(float(c) for c in progress.routing_origin.position)
            for index, pick in enumerate(picks):
                if tuple(float(c) for c in pick.pick_node) == here:
                    del picks[index]
                    break
        return (begin + (progress.remaining_distance or 0.0) / resource.speed
                + sum(pick_time(resource, pick.amount) for pick in picks))
    if view.status is TourStates.PENDING:
        dispatched = now if view.start_time is None else view.start_time
        setup_end = max(now, dispatched + (resource.tour_setup_time or 0.0))
        distance = view.route.distance if view.route is not None else 0.0
        picks = view.batch.pick_positions if view.batch is not None else ()
        return (setup_end + distance / resource.speed
                + sum(pick_time(resource, pick.amount) for pick in picks))
    return now if view.end_time is None else view.end_time
