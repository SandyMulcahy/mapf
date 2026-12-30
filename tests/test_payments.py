"""Staircase Myerson payments (protocol/payments.py)."""

from __future__ import annotations

import pytest

from conftest import DATA, instance_from_rows  # noqa: E402
from mapf_gt.agents.bidding import draw_urgencies, make_bidding_agents  # noqa: E402
from mapf_gt.maps import load_instance  # noqa: E402
from mapf_gt.protocol import ProtocolConfig, TickRecord  # noqa: E402
from mapf_gt.protocol.heatmap_delay import distances_to  # noqa: E402
from mapf_gt.protocol.payments import (  # noqa: E402
    allocation,
    candidate_thresholds,
    critical_bids,
    local_agents,
    local_rerun,
    outcome,
)
from mapf_gt.protocol.priority import priority_value  # noqa: E402
from mapf_gt.rollout import run_protocol  # noqa: E402
from mapf_gt.validate import find_protocol_problems  # noqa: E402

# A cross: A (row 1) and B (column 1) both need the centre (1, 1). The loser
# can only stay. Column 3 holds an optional third agent.
CROSS = ["#.#.", "....", "#.#."]


def cross_record(config, bids=(6.0, 4.0), delays=(1.0, 1.5), ages=(2, 0), extra=()):
    """One tick on CROSS: A at (1,0) -> goal (1,2), B at (0,1) -> goal (2,1),
    plus ``extra`` (start, goal, reserved) agents."""
    starts = [(1, 0), (0, 1), *(s for s, _, _ in extra)]
    goals = [(1, 2), (2, 1), *(g for _, g, _ in extra)]
    instance = instance_from_rows(CROSS, starts, goals)
    bids, delays, ages = (tuple(v) + (fill,) * len(extra) for v, fill in ((bids, 1.0), (delays, 1.0), (ages, 0)))
    priorities = tuple(
        (0, priority_value(b, d, a, config), i) for i, (b, d, a) in enumerate(zip(bids, delays, ages))
    )
    winner = max(range(2), key=lambda i: priorities[i])
    reserved = [(1, 1) if i == winner else starts[i] for i in range(2)] + [r for _, _, r in extra]
    record = TickRecord(
        t=0,
        positions=tuple(starts),
        bids=tuple(bids),
        delays=tuple(delays),
        priorities=priorities,
        emergency=(False,) * len(starts),
        reserved=tuple(reserved),
        payments=(0.0,) * len(starts),
        ages=tuple(ages),
    )
    return instance, record


def test_outcome_levels():
    grid = instance_from_rows(["....."], [(0, 0)], [(0, 4)]).grid
    dist = distances_to(grid, (0, 4))
    assert outcome((0, 1), (0, 2), (0, 4), dist) == 0  # closer
    assert outcome((0, 1), (0, 1), (0, 4), dist) == -1  # stayed
    assert outcome((0, 1), (0, 0), (0, 4), dist) == -2  # further
    assert outcome((0, 4), (0, 4), (0, 4), dist) == 0  # stayed on goal
    assert outcome((0, 4), (0, 3), (0, 4), dist) == -2  # pushed off goal


def test_cross_winner_pays_the_losers_threshold():
    config = ProtocolConfig()
    instance, record = cross_record(config)
    # A: 6 * (1 + 2) = 18 beats B: 4 * 1.5 = 6
    assert allocation(record, instance, config, 0, 6.0) == 0
    assert allocation(record, instance, config, 0, 0.0) == -1
    assert allocation(record, instance, config, 1, 4.0) == -1
    assert candidate_thresholds(record, config, 0) == [pytest.approx(6 / 3)]
    assert candidate_thresholds(record, config, 1) == []
    paid = critical_bids(record, instance, config)
    assert paid[0] == pytest.approx(2.0)  # theta = P_B / (d_A + alpha eps_A)
    assert paid[1] == 0.0  # lost, and losing needs no bid


def test_payment_does_not_depend_on_own_bid():
    config = ProtocolConfig()
    for bid in (2.5, 6.0, 50.0):  # any bid above the threshold 2 wins and pays 2
        instance, record = cross_record(config, bids=(bid, 4.0))
        assert critical_bids(record, instance, config)[0] == pytest.approx(2.0)


def test_agents_out_of_range_are_parked():
    config = ProtocolConfig(comm_range=2)
    # C at (0,3) is 4 from A and 2 from B: parked where it stands in
    # A's rerun, replanned in B's
    instance, record = cross_record(config, extra=[((0, 3), (2, 3), (0, 3))])
    assert local_agents(record, config, 0) == [0, 1]
    assert 2 in local_agents(record, config, 1)
    assert critical_bids(record, instance, config)[0] == pytest.approx(2.0)


def brute_force_payment(record, instance, config, i):
    """Staircase sum by scanning every threshold, with no binary search."""
    x_i = allocation(record, instance, config, i, record.bids[i])
    total = 0.0
    for level in (-1, 0):
        if level > x_i:
            continue
        if allocation(record, instance, config, i, 0.0) >= level:
            continue
        thresholds = candidate_thresholds(record, config, i)
        total += next(
            th for th in thresholds
            if allocation(record, instance, config, i, th * (1 + 1e-9) + 1e-9) >= level
        )
    return total


@pytest.mark.parametrize("map_name", ["toy-empty-8", "toy-walls-8"])
def test_payments_match_brute_force_and_pass_checks(map_name):
    instance = load_instance(DATA / f"{map_name}.map", DATA / f"{map_name}.scen", 8)
    config = ProtocolConfig(comm_range=3)
    result = run_protocol(
        instance, make_bidding_agents(instance, draw_urgencies(8, 3)), config=config, max_episode_steps=60
    )
    assert find_protocol_problems(result) == []  # includes p_i <= b_i (x_i - x_i(0))
    paid_any = False
    for tick in result.ticks:
        for i in range(instance.num_agents):
            assert tick.payments[i] == pytest.approx(brute_force_payment(tick, instance, config, i))
            assert 0.0 <= tick.payments[i] <= 2 * tick.bids[i] + 1e-9
            paid_any |= tick.payments[i] > 0
    assert paid_any


def test_parked_agents_hold_their_starting_cells():
    """C is out of A's range and really moves away, but A's rerun keeps it at
    (0,3): what C reserved this tick must not matter."""
    config = ProtocolConfig(comm_range=2)
    for reserved in ((0, 3), (1, 3)):
        instance, record = cross_record(config, extra=[((0, 3), (2, 3), reserved)])
        assert tuple(local_rerun(record, instance, config, 0, 6.0)[2]) == (0, 3)


def test_reruns_never_put_two_agents_on_one_cell():
    """Holds for any bid, so staying put is always legal in a rerun. (Parking
    agents on their reserved cells broke this.)"""
    instance = load_instance(DATA / "monotone-8.map", DATA / "monotone-8.scen", 8)
    config = ProtocolConfig(comm_range=2)
    result = run_protocol(
        instance, make_bidding_agents(instance, draw_urgencies(8, 1)), config=config, max_episode_steps=60
    )
    for tick in result.ticks:
        for i in range(instance.num_agents):
            for bid in (0.0, tick.bids[i], 1e6):
                cells = [tuple(c) for c in local_rerun(tick, instance, config, i, bid)]
                assert len(set(cells)) == len(cells)
