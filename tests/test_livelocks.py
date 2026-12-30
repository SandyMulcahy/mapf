"""The stuck-group classifier in experiments/livelocks.py."""

from __future__ import annotations

import sys
from pathlib import Path

from conftest import instance_from_rows

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from livelocks import find_groups  # noqa: E402

from mapf_gt.agents.bidding import make_bidding_agents  # noqa: E402
from mapf_gt.protocol import ProtocolConfig  # noqa: E402
from mapf_gt.rollout import run_protocol  # noqa: E402


def stuck(rows, starts, goals, urgencies, steps=120, **config):
    instance = instance_from_rows(rows, starts, goals)
    run = run_protocol(instance, make_bidding_agents(instance, urgencies),
                       config=ProtocolConfig(**config), max_episode_steps=steps)
    assert not run.reached_goals
    return find_groups(run, window=40)


def test_freeze_in_a_dead_end():
    """Agent 0 wants the closed end of a corridor; agent 1 inside cannot get out."""
    (group,) = stuck(["....."], [(0, 3), (0, 4)], [(0, 4), (0, 0)], [9.0, 1.0])
    assert group["kind"] == "freeze-pibt"
    assert group["size"] == 2 and group["moving"] == 0 and group["head_on"]


def test_shuttling_pair():
    """Goals in the wrong order in a corridor: each pushes the other off its goal."""
    (group,) = stuck(["........."], [(0, 2), (0, 6)], [(0, 5), (0, 3)], [2.0, 2.0])
    assert group["kind"] == "shuttle-pair"
    assert group["moving"] == 2 and group["narrow"] == 1.0


def test_separate_groups_and_settled_agents():
    rows = [".....", "@@@@@", ".....", "@@@@@", "....."]
    groups = stuck(rows, [(0, 3), (0, 4), (2, 3), (2, 4), (4, 0)],
                   [(0, 4), (0, 0), (2, 4), (2, 0), (4, 0)], [9.0, 1.0, 9.0, 1.0, 5.0])
    assert [g["size"] for g in groups] == [2, 2]  # agent 4 is on its goal: not counted


def test_clashing_chains_either_side_of_a_parked_agent():
    """Two push chains meet at an agent parked on its goal. Each ends at the
    other, so nobody moves, although centralised PIBT would clear the way."""
    (group,) = stuck(["@.........@"], [(0, 3), (0, 4), (0, 5), (0, 6), (0, 7)],
                     [(0, 8), (0, 9), (0, 5), (0, 1), (0, 2)], [9.0, 9.0, 1.0, 8.0, 8.0])
    assert group["kind"] == "freeze-clash"
    assert group["size"] == 4 and group["parked"] == 1
