"""Which deadlocks and livelocks stop protocol runs, and how often?

    .venv/bin/python experiments/livelocks.py --workers 7           # base grid
    .venv/bin/python experiments/livelocks.py --settings random random-r4 --agents 40

Every run lasts until all agents are at their goals or for
max(300, 3 x the longest start-goal distance) ticks. The last WINDOW ticks of an
unsolved run are then analysed:

* an agent is UNSETTLED if it is off its goal at any tick of the window;
* unsettled agents are linked if one pushed the other, or stood on a cell that
  would take the other closer to its goal. Each connected set is one GROUP.
  Settled agents that are pushed or in the way also connect agents, but are
  counted separately, as ``parked``;
* each group gets one kind:
    freeze-pibt    nobody moves, and centralised PIBT with the same positions
                   and priorities would not move them either
    freeze-clash   nobody moves, but centralised PIBT would move somebody: the
                   standstill comes from chains running concurrently
    shuttle-pair   two agents moving back and forth
    shuttle-group  three or more, all of them moving
    mixed          some move and some never do
    progressing    not stuck: some agent got closer to its goal in the second
                   half of the window than it had ever been before

The same instance is also run with ``UrgencyPIBT`` (centralised, same
priorities and tie-break), to separate PIBT's own failures from those of the
decentralised version. Payments are switched off: they never affect moves.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from unittest.mock import patch

from mapf_gt.agents.bidding import draw_urgencies, make_bidding_agents
from mapf_gt.maps import load_instance
from mapf_gt.protocol import ProtocolConfig
from mapf_gt.protocol.heatmap_delay import distances_to, heatmap_delay
from mapf_gt.rollout import run_protocol
from mapf_gt.solvers.urgency_pibt import UrgencyPIBT
from mapf_gt.validate import find_protocol_problems, reference_pibt_step

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "movingai"
WINDOW = 60
MAPS = [
    "empty-16-16", "empty-32-32", "random-32-32-10", "random-32-32-20", "random-64-64-20",
    "room-32-32-4", "room-64-64-8", "maze-32-32-2", "maze-32-32-4",
    "warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2", "den312d",
]
SETTINGS = {  # changes to the default ProtocolConfig (rule E, r = 2, no heat)
    "fixed": {},
    "random": dict(random_tiebreak=True),
    "random-r4": dict(random_tiebreak=True, comm_range=4),
    "random-r8": dict(random_tiebreak=True, comm_range=8),
    "random-free": dict(random_tiebreak=True, tiebreak_prefer_free=True),
    "random-emergency": dict(random_tiebreak=True, emergency_wait=20),
    "random-keskin": dict(random_tiebreak=True, heat_model="keskin"),
}
KINDS = ["freeze-pibt", "freeze-clash", "shuttle-pair", "shuttle-group", "mixed", "progressing"]


def find_groups(run, window: int = WINDOW) -> list[dict]:
    """The stuck groups in the last ``window`` ticks of a run."""
    instance, grid = run.instance, run.instance.grid
    goals = [tuple(g) for g in instance.goals]
    dist = [distances_to(grid, g) for g in goals]
    n = len(goals)
    paths = [[tuple(c) for c in p] for p in run.paths]
    ticks = run.ticks[-window:]
    tail = [p[-len(ticks) - 1:] for p in paths]
    unsettled = {i for i in range(n) if any(c != goals[i] for c in tail[i])}

    links, blockers = {i: set() for i in unsettled}, {i: set() for i in unsettled}
    for k, tick in enumerate(ticks):
        at = {tail[i][k]: i for i in range(n)}
        pairs = {(m.sender, m.receiver) for m in tick.messages if m.kind == "push"}
        for i in unsettled:
            here = tail[i][k]
            pairs |= {(i, at[c]) for c in grid.neighbours(here)
                      if c in at and dist[i][c] < dist[i][here]}
        for i, j in pairs:
            if i in unsettled and j in unsettled:
                links[i].add(j)
                links[j].add(i)
            elif i in unsettled:
                blockers[i].add(j)
    for i in unsettled:  # two agents held up by the same settled agent
        links[i] |= {j for j in unsettled if j != i and blockers[i] & blockers[j]}

    # does centralised PIBT, from the same positions, move this agent at any tick?
    cache = {g: d for g, d in zip(goals, dist)}
    pibt_moves = set()
    for tick in ticks:
        nxt = reference_pibt_step(grid, tick.positions, goals, tick.priorities, cache, tick.t, run.config)
        pibt_moves |= {i for i in unsettled if tuple(nxt[i]) != tuple(tick.positions[i])}

    groups, left = [], set(unsettled)
    while left:
        stack, members = [left.pop()], set()
        while stack:
            i = stack.pop()
            members.add(i)
            stack.extend(links[i] - members)
        left -= members
        moving = {i for i in members if len(set(tail[i])) > 1}
        half = len(ticks) // 2
        improving = any(
            min(dist[i][c] for c in paths[i][-half:]) < min(dist[i][c] for c in paths[i][:-half])
            for i in members
        )
        if improving:
            kind = "progressing"
        elif not moving:
            kind = "freeze-clash" if members & pibt_moves else "freeze-pibt"
        elif moving != members:
            kind = "mixed"
        else:
            kind = "shuttle-pair" if len(members) == 2 else "shuttle-group"
        cells = {c for i in members for c in tail[i]}
        groups.append(dict(
            kind=kind,
            size=len(members),
            moving=len(moving),
            visit_goal=sum(goals[i] in tail[i] for i in members),
            parked=len(set().union(*(blockers[i] for i in members))),
            narrow=round(sum(len(grid.neighbours(c)) <= 2 for c in cells) / len(cells), 2),
            head_on=any(
                dist[i].get(tail[j][k], 1e9) < dist[i][tail[i][k]]
                and dist[j].get(tail[i][k], 1e9) < dist[j][tail[j][k]]
                for i in members for j in links[i] if i < j for k in range(len(ticks))
                if abs(tail[i][k][0] - tail[j][k][0]) + abs(tail[i][k][1] - tail[j][k][1]) == 1
            ),
            members=" ".join(map(str, sorted(members))),
        ))
    return groups


def cached_delay():
    """``heatmap_delay`` with a memory: same values, computed once per input.
    Without heat the neighbours do not matter, so they are left out of the key."""
    seen = {}

    def delay(grid, pos, goal, neighbours, config):
        near = () if config.heat_model == "none" else tuple(neighbours)
        key = (tuple(pos), tuple(goal), near)
        if key not in seen:
            seen[key] = heatmap_delay(grid, pos, goal, neighbours, config)
        return seen[key]

    return delay


def run_one(job):
    setting, name, agents, seed, max_steps = job
    instance = load_instance(
        DATA / "maps" / f"{name}.map",
        DATA / "scen-random" / "scen-random" / f"{name}-random-{seed}.scen", agents,
    )
    config = ProtocolConfig(tiebreak_seed=seed, **SETTINGS[setting])
    longest = max(distances_to(instance.grid, tuple(g))[tuple(s)]
                  for s, g in zip(instance.starts, instance.goals))
    horizon = max_steps or max(300, 3 * longest)
    urgencies = draw_urgencies(agents, seed)
    delay = cached_delay()  # one map and one config per run
    with (
        patch("mapf_gt.protocol.payments.critical_bids", lambda r, i, c: [0.0] * len(r.bids)),
        patch("mapf_gt.agents.bidding.heatmap_delay", delay),
        patch("mapf_gt.solvers.urgency_pibt.heatmap_delay", delay),
    ):
        run = run_protocol(instance, make_bidding_agents(instance, urgencies), config=config,
                           seed=seed, max_episode_steps=horizon)
        oracle = UrgencyPIBT(urgencies, config, max_timestep=horizon).rollout(instance)
    groups = [] if run.reached_goals else find_groups(run)
    key = dict(setting=setting, map=name, agents=agents, seed=seed)
    row = key | dict(
        solved=run.reached_goals, steps=run.steps, horizon=horizon, longest=longest,
        off_goal=sum(tuple(p[-1]) != tuple(g) for p, g in zip(run.paths, instance.goals)),
        unsettled=sum(g["size"] for g in groups), groups=len(groups),
        oracle_solved=all(tuple(p[-1]) == tuple(g) for p, g in zip(oracle, instance.goals)),
        problems=len(find_protocol_problems(run)),
    )
    return row, [key | g for g in groups]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", nargs="+", default=["fixed", "random"], choices=list(SETTINGS))
    parser.add_argument("--maps", nargs="+", default=MAPS)
    parser.add_argument("--agents", nargs="+", type=int, default=[10, 20, 40, 60])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--max-steps", type=int, help="default: max(300, 3 x longest distance)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "livelocks.csv",
                        help="one row per run; groups go to <out>-groups.csv")
    args = parser.parse_args()

    jobs = [(s, m, k, seed, args.max_steps) for k in sorted(args.agents, reverse=True)
            for m in args.maps for s in args.settings for seed in args.seeds]
    started = time.perf_counter()
    rows, groups = [], []
    with Pool(args.workers) as pool:
        for row, found in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            groups += found
    order = lambda r: (r["setting"], r["map"], r["agents"], r["seed"])  # noqa: E731
    write(args.out, sorted(rows, key=order))
    if groups:
        write(args.out.with_name(args.out.stem + "-groups.csv"), sorted(groups, key=order))

    print(f"{len(rows)} runs in {time.perf_counter() - started:.0f}s; "
          f"{sum(r['problems'] > 0 for r in rows)} failed validation")
    for s in args.settings:
        mine = [r for r in rows if r["setting"] == s]
        kinds = Counter(g["kind"] for g in groups if g["setting"] == s)
        print(f"{s:17} unsolved {sum(not r['solved'] for r in mine)}/{len(mine)}, "
              f"oracle unsolved {sum(not r['oracle_solved'] for r in mine)}; groups:",
              ", ".join(f"{k} {kinds[k]}" for k in KINDS if kinds[k]))


if __name__ == "__main__":
    main()
