"""Per-tick payments: staircase Myerson payment.

Outcome x_i in {-2, -1, 0}: time lost this step (moved away, stayed, moved
closer); an agent at its goal that stays has x_i = 0. Lowering i's bid only
changes its rank where it crosses a same-tier lower neighbour j, at
theta_j = bid_threshold(P_j, d_i, eps_i) (protocol/priority.py). For each level
l in {-1, 0} with l <= x_i, theta_i^l is the smallest such threshold at which i
still gets outcome >= l; the payment is p_i = sum_l theta_i^l (burned).

Counterfactual outcomes come from a LOCAL rerun of PIBT
(validate.reference_pibt_step): only the agents within comm_range r of i
(i included) are replanned; everyone else is parked on the cell it stands on at
the start of the tick. Starting cells are distinct, so no parked agent holds a
replanned agent's cell and staying put is always legal, and they are fixed
before anyone bids, so i's bid cannot influence them. (i does need to know which
cells at distance r + 1 are occupied.) The price is that x_i is an estimate: the
parked agents may really have moved, or a push chain left the radius. The
outcome at the true bid comes from the same rerun, so every x_i(b) is from one
function.
"""

from __future__ import annotations

from typing import Sequence

from ..maps.movingai import Cell, Instance
from .heatmap_delay import distances_to
from .priority import bid_threshold, priority_value
from .tick_runner import ProtocolConfig, TickRecord

DistCache = dict[Cell, dict[Cell, int]]
NUDGE = 1e-9  # relative: bid just above a threshold, so i beats that neighbour outright


def outcome(old: Cell, new: Cell, goal: Cell, dist: dict[Cell, int]) -> int:
    # In:  cells before/after the move, the goal, and BFS distances to that goal.
    # Out: x_i: 0 closer (or staying on the goal), -1 same distance, -2 further.
    if old == new == goal:
        return 0
    return dist[old] - dist[new] - 1


def local_agents(record: TickRecord, config: ProtocolConfig, i: int) -> list[int]:
    # In:  one tick's record and agent i.
    # Out: agents within comm_range of i at the start of the tick, i included.
    r0, c0 = record.positions[i]
    return [
        j for j, (r1, c1) in enumerate(record.positions)
        if abs(r1 - r0) + abs(c1 - c0) <= config.comm_range
    ]


def local_rerun(
    record: TickRecord,
    instance: Instance,
    config: ProtocolConfig,
    i: int,
    bid: float,
    dist_cache: DistCache | None = None,
) -> list[Cell]:
    # In:  one tick's record and agent i's counterfactual bid (others' bids fixed).
    # Out: every agent's next cell: PIBT within radius r of i, everyone else parked where it stands.
    from ..validate import reference_pibt_step  # validate imports the protocol package

    cache = dist_cache if dist_cache is not None else {}
    for g in instance.goals:  # BFS per goal is cached per map in heatmap_delay
        if tuple(g) not in cache:
            cache[tuple(g)] = distances_to(instance.grid, g)
    priorities = list(record.priorities)
    tier, _, _ = priorities[i]
    priorities[i] = (tier, priority_value(bid, record.delays[i], record.ages[i], config), i)
    local = set(local_agents(record, config, i))
    fixed = {j: tuple(cell) for j, cell in enumerate(record.positions) if j not in local}
    return reference_pibt_step(
        instance.grid, record.positions, instance.goals, priorities, cache, record.t, config, fixed
    )


def allocation(
    record: TickRecord,
    instance: Instance,
    config: ProtocolConfig,
    i: int,
    bid: float,
    dist_cache: DistCache | None = None,
) -> int:
    # In:  one tick's record and agent i's counterfactual bid (others' bids fixed).
    # Out: x_i in the local rerun at that bid.
    new = local_rerun(record, instance, config, i, bid, dist_cache)[i]
    goal = tuple(instance.goals[i])
    return outcome(tuple(record.positions[i]), tuple(new), goal, distances_to(instance.grid, goal))


def candidate_thresholds(record: TickRecord, config: ProtocolConfig, i: int) -> list[float]:
    # In:  one tick's record and agent i.
    # Out: sorted, distinct theta_j for same-tier, in-range, lower-priority j.
    mine = record.priorities[i]
    return sorted({
        bid_threshold(record.priorities[j][1], record.delays[i], record.ages[i], config)
        for j in local_agents(record, config, i)
        if j != i and record.priorities[j][0] == mine[0] and record.priorities[j] < mine
    })


def level_threshold(
    record: TickRecord,
    instance: Instance,
    config: ProtocolConfig,
    i: int,
    level: int,
    thresholds: Sequence[float],
    x_at: dict[float, int] | None = None,
    dist_cache: DistCache | None = None,
) -> float:
    # In:  agent i, a level in {-1, 0}, and i's sorted candidate thresholds.
    # Out: smallest threshold giving x_i >= level (0 if bid 0 already does).
    seen = x_at if x_at is not None else {}

    def x(bid: float) -> int:
        if bid not in seen:
            seen[bid] = allocation(record, instance, config, i, bid, dist_cache)
        return seen[bid]

    def above(theta: float) -> float:
        return theta * (1 + NUDGE) + NUDGE

    if x(0.0) >= level:
        return 0.0
    if not thresholds or x(above(thresholds[-1])) < level:
        raise ValueError(
            f"t={record.t}: agent {i} cannot reach outcome {level} by outbidding its "
            f"in-range neighbours (thresholds {list(thresholds)}); x_i is not monotone here"
        )
    lo, hi = 0, len(thresholds) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if x(above(thresholds[mid])) >= level:
            hi = mid
        else:
            lo = mid + 1
    return thresholds[lo]


def critical_bids(record: TickRecord, instance: Instance, config: ProtocolConfig) -> list[float]:
    # In:  one tick's record, the instance (grid, goals) and the config.
    # Out: p_i for every agent: sum of level_threshold over levels l <= x_i.
    dist_cache: DistCache = {}
    payments = []
    for i, bid in enumerate(record.bids):
        x_at: dict[float, int] = {bid: allocation(record, instance, config, i, bid, dist_cache)}
        x_i = x_at[bid]
        if x_i == -2:
            payments.append(0.0)
            continue
        thresholds = candidate_thresholds(record, config, i)
        payments.append(sum(
            level_threshold(record, instance, config, i, level, thresholds, x_at, dist_cache)
            for level in (-1, 0)
            if level <= x_i
        ))
    return payments
