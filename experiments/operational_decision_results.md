# Operational decision experiments (2026-10-11)

These are executable small cases in `tests/test_tour_intervention.py` and
`tests/test_constrained_scheduling.py`. Run with `python -m pytest tests`.
They are derived validation instances, not reproductions of published numerical
tables.

The formal constraints are grounded in Lorenz et al., *Picking Operations in
Warehouses with Dynamically Arriving Orders* (2024), Section 2 and Example 1,
https://arxiv.org/html/2409.12619. In particular, picking the first item of
an order commits its remaining items to the current tour. Ek et al.,
*Modelling and Solving Online Optimisation Problems* (2019), Section 5,
https://ojs.aaai.org/index.php/AAAI/article/download/5506/5362, distinguish
preserving an existing value from forbidding a new value. The regression tests
exercise both relations, including a split obligation of a partly picked order.

## Active-cart intervention

The derived grid uses Manhattan shortest-path distances and depot `(0, 0)`.
One picker is midway through the edge toward `(1, 0)` with 0.5 distance left.
Cart capacity is two separate order bins. A has a picked unit in bin 0 and
remaining work at `(2, 0)`. B is planned in bin 1 but entirely unpicked at
`(0, 2)`. C arrives with work at `(2, 1)`.

| Active cart remaining work | Future cart work | Total distance |
| --- | --- | ---: |
| A | B, C | 11.5 |
| A, B | C | 13.5 |
| A, C | B | **9.5** |

The joint enumerator checks all three feasible cart allocations and exact
permutations of remaining pick locations. `adopt_revision` confirms A stays on
the active tour and in its occupied bin, B is transferred, C uses the empty
bin, no work is duplicated, and the route starts from the observed mid-edge
origin. A depot-only noninterventionist regime retains A+B and scores 13.5.
The restricted `RemainingRouteAdmission` is a separate admission heuristic;
it is not the joint optimizer.

## Rolling schedule

Two picker resources, six jobs, differing release times, durations and due
dates appear in `tests/test_constrained_scheduling.py`. Five jobs have a prior
adopted schedule; job 6 is the urgent newly available job. The objective is
sum of tardiness, with makespan as tie breaker.

| Policy at current time 5 | Tardiness | Makespan | Feasible candidates evaluated |
| --- | ---: | ---: | ---: |
| Unrestricted | 0 | 17 | 5145 |
| Frozen starts within 7, no new starts within 7, picker lock within 9 | 2 | 18 | 3 |
| Picker lock within 9, starts revisable | 0 | 22 | 6 |
| Frozen starts within 9, no new starts within 9, picker lock within 9 | 4 | 18 | 2 |

The scheduler uses the existing `Job`, `ScheduledJob`, `Resources`, and
`SchedulingSolution` contracts. It reserves fixed jobs in each picker calendar
before enumeration. The same `Commitments` value relations and time-cutoff
extension validate its final schedule. This exact enumeration is intended for
small instances; it is not a scalable production MILP.
