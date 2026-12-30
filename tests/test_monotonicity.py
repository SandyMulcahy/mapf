"""The checker in experiments/monotonicity.py."""

from __future__ import annotations

import sys
from pathlib import Path

from conftest import DATA, grid_from_rows

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from monotonicity import by_rank, check_layout, check_run, check_sample, drops  # noqa: E402

from mapf_gt.protocol.heatmap_delay import distances_to  # noqa: E402
from mapf_gt.validate import reference_pibt_step  # noqa: E402


def test_drops():
    assert not drops([-2, -1, -1, 0])
    assert drops([-1, 0, -1])


def test_checker_catches_a_non_monotone_rule():
    """Plan lowest priority first: a higher bid now does worse."""
    grid = grid_from_rows(["@.@", "...", "@.@"])
    positions, goals = ((1, 0), (0, 1)), ((1, 2), (2, 1))
    dist = {goal: distances_to(grid, goal) for goal in goals}

    def reversed_step(grid, positions, goals, priorities, dist):
        return reference_pibt_step(grid, positions, goals, [-p for p in priorities], dist)

    assert [x for x, _ in by_rank(grid, positions, goals, dist)] == [-1, 0]
    assert [x for x, _ in by_rank(grid, positions, goals, dist, reversed_step)] == [0, -1]


def test_two_agents_exhaustively_on_a_few_layouts():
    for mask in (0, 0b000010000, 0b101000101):  # open, blocked centre, cross
        _, count, example = check_layout((mask, 2))
        assert count["cases"] > 0 and count["varies"] > 0
        assert example is None


def test_random_5x5_windows():
    job = (5, 6, 1, 0, 60)  # size, agents, seed, block, cases
    _, count, example = check_sample(job)
    assert count["cases"] == 60 and count["varies"] > 0
    assert example is None
    assert check_sample(job)[1] == count  # reproducible


def test_local_rerun_on_the_monotone_map():
    for random_tiebreak in (False, True):
        _, count, example = check_run(
            (DATA / "monotone-8.map", DATA / "monotone-8.scen", 8, 1, 2, random_tiebreak, 30)
        )
        assert count["varies"] > 0
        assert example is None  # no drops in x_i and no profitable bid
