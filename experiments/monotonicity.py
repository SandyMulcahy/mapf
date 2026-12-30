"""Is an agent's one-step outcome x_i monotone in its bid? (Chapter 4.1)

    .venv/bin/python experiments/monotonicity.py exhaustive --agents 2 3 --workers 6
    .venv/bin/python experiments/monotonicity.py sample --agents 2 4 6 8 --workers 6
    .venv/bin/python experiments/monotonicity.py runs --workers 6

Everything but agent i's bid is held fixed. x_i then depends only on i's rank
among the others, so one bid in each gap between thresholds covers every bid.

``exhaustive``: centralised PIBT on every 3x3 wall layout, start and goal.
Checks x_i, and the stronger property that the cell i gets never moves down
its own preference list. All orders of the other agents are covered, because
every assignment of starts and goals to labels is enumerated.

``sample``: the same check on random 5x5 windows (--size), where covering every
case is impossible (about 10^12 for 2 agents). Wall density is drawn from
DENSITIES; starts and goals are drawn from the largest connected area.

``runs``: the payments' LOCAL rerun (``payments.allocation``) on every tick of
real protocol runs. For each agent and tick it checks
  * drops: x_i falls somewhere as the bid rises (bids above b_i included);
  * gains: some bid beats bidding the urgency c_i on c_i * x_i - p_i, with x_i
    and p_i both from the rerun;
  * mismatch: the rerun's x_i at the true bid differs from what happened.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from mapf_gt.agents.bidding import draw_urgencies, make_bidding_agents, pibt_candidates
from mapf_gt.maps import GridMap, load_instance
from mapf_gt.protocol import ProtocolConfig
from mapf_gt.protocol.heatmap_delay import distances_to
from mapf_gt.protocol.payments import (
    allocation,
    candidate_thresholds,
    level_threshold,
    local_agents,
    outcome,
)
from mapf_gt.protocol.priority import bid_threshold, priority_value
from mapf_gt.rollout import run_protocol
from mapf_gt.validate import reference_pibt_step

ROOT = Path(__file__).parent.parent
MOVINGAI = ROOT / "data" / "movingai"
MAPS = ["empty-32-32", "random-32-32-20", "room-32-32-4", "maze-32-32-4", "warehouse-10-20-10-2-1"]


DENSITIES = (0.0, 0.1, 0.2, 0.3, 0.4)  # wall densities in the sample mode
CASES_PER_LAYOUT = 50
CASES_PER_JOB = 1000


def drops(values) -> bool:
    """True if the sequence (in increasing bid) ever falls."""
    return any(b < a for a, b in zip(values, values[1:]))


# ------------------------------------------------------------- small windows


def by_rank(grid, positions, goals, dist, step=reference_pibt_step):
    """Agent 0's (x, -preference index) at each rank, lowest first. The others
    keep the order 1 < 2 < ..."""
    here, goal = positions[0], goals[0]
    order = sorted(pibt_candidates(grid, here), key=lambda v: dist[goal][v])
    out = []
    for rank in range(len(positions)):
        priorities = [2 * rank - 1, *range(0, 2 * (len(positions) - 1), 2)]
        cell = tuple(step(grid, positions, goals, priorities, dist)[0])
        out.append((outcome(here, cell, goal, dist[goal]), -order.index(cell)))
    return out


def tally(count, found) -> bool:
    """Add one case to ``count``; True if x_i or the preference ever drops."""
    xs, prefs = [x for x, _ in found], [p for _, p in found]
    count["cases"] += 1
    count["varies"] += len(set(prefs)) > 1
    count["x_drops"] += drops(xs)
    count["preference_drops"] += drops(prefs)
    return drops(xs) or drops(prefs)


def check_layout(job):
    """Every start and goal of ``agents`` agents on one 3x3 layout (a bitmask)."""
    mask, agents = job
    obstacles = np.array([[bool(mask >> (3 * r + c) & 1) for c in range(3)] for r in range(3)])
    grid = GridMap(f"3x3-{mask}", obstacles)
    free = [(r, c) for r in range(3) for c in range(3) if not obstacles[r, c]]
    dist = {goal: distances_to(grid, goal) for goal in free}
    count, example = Counter(), None
    for positions in itertools.permutations(free, agents):
        for goals in itertools.permutations(free, agents):
            if any(p not in dist[g] for p, g in zip(positions, goals)):
                continue  # unreachable goal
            found = by_rank(grid, positions, goals, dist)
            if tally(count, found) and example is None:
                example = (mask, positions, goals, found)
    return agents, count, example


def check_sample(job):
    """``cases`` random cases on size x size layouts, reproducible from the job."""
    size, agents, seed, block, cases = job
    rng = np.random.default_rng([size, agents, seed, block])
    count, example = Counter(), None
    while count["cases"] < cases:
        obstacles = rng.random((size, size)) < rng.choice(DENSITIES)
        grid = GridMap(f"{size}x{size}-sample", obstacles)
        free = [(r, c) for r in range(size) for c in range(size) if not obstacles[r, c]]
        dist = {goal: distances_to(grid, goal) for goal in free}
        # Separate areas cannot interact, so use only the largest one.
        area = sorted(max(dist.values(), key=len, default=()))
        if len(area) < agents:
            continue
        for _ in range(min(CASES_PER_LAYOUT, cases - count["cases"])):
            positions = tuple(area[k] for k in rng.choice(len(area), agents, replace=False))
            goals = tuple(area[k] for k in rng.choice(len(area), agents, replace=False))
            found = by_rank(grid, positions, goals, dist)
            if tally(count, found) and example is None:
                rows = ["".join("@" if wall else "." for wall in row) for row in obstacles]
                example = (rows, positions, goals, found)
    return agents, count, example


# ----------------------------------------------------------------- real runs


def rebid(record, config, i, bid):
    """The record with agent i's bid (and priority) replaced."""
    bids, priorities = list(record.bids), list(record.priorities)
    bids[i] = bid
    priorities[i] = (priorities[i][0], priority_value(bid, record.delays[i], record.ages[i], config), i)
    return replace(record, bids=tuple(bids), priorities=tuple(priorities))


def check_tick(record, instance, config, i, urgency, cache):
    """The ``runs`` checks for one agent on one tick, or None if it is alone."""
    local = local_agents(record, config, i)
    if len(local) == 1:
        return None
    tier = record.priorities[i][0]
    thresholds = sorted({
        bid_threshold(record.priorities[j][1], record.delays[i], record.ages[i], config)
        for j in local if j != i and record.priorities[j][0] == tier
    })
    bids = [0.0, *(th * (1 + 1e-9) + 1e-9 for th in thresholds)]
    x_at = {b: allocation(record, instance, config, i, b, cache) for b in {*bids, urgency}}
    xs = [x_at[b] for b in bids]

    def utility(bid):
        asked = rebid(record, config, i, bid)
        below = candidate_thresholds(asked, config, i)
        paid = sum(
            level_threshold(asked, instance, config, i, level, below, dict(x_at), cache)
            for level in (-1, 0) if level <= x_at[bid]
        )
        return urgency * x_at[bid] - paid

    result = Counter(cases=1, varies=len(set(xs)) > 1, drops=drops(xs))
    if len(set(xs)) > 1 and not drops(xs):
        result["gains"] = max(map(utility, bids)) > utility(urgency) + 1e-6
    goal = tuple(instance.goals[i])
    happened = outcome(tuple(record.positions[i]), tuple(record.reserved[i]), goal, cache[goal])
    result["mismatch"] = x_at[urgency] != happened
    return result


def check_run(job):
    map_path, scen_path, agents, seed, comm_range, random_tiebreak, max_steps = job
    instance = load_instance(map_path, scen_path, agents)
    config = ProtocolConfig(
        comm_range=comm_range, random_tiebreak=random_tiebreak, tiebreak_seed=seed
    )
    urgencies = draw_urgencies(agents, seed)
    run = run_protocol(
        instance, make_bidding_agents(instance, urgencies), config=config, seed=seed,
        max_episode_steps=max_steps,
    )
    cache = {tuple(g): distances_to(instance.grid, g) for g in instance.goals}
    count, example = Counter(), None
    for record in run.ticks:
        for i in range(agents):
            result = check_tick(record, instance, config, i, urgencies[i], cache)
            if result is None:
                continue
            count.update(result)
            if example is None and (result["drops"] or result["gains"]):
                example = (record.t, i, dict(result))
    row = dict(map=Path(map_path).stem, agents=agents, seed=seed, range=comm_range,
               tiebreak="random" if random_tiebreak else "fixed")
    return row, count, example


# ----------------------------------------------------------------------- CLI

RUN_FIELDS = ["map", "agents", "seed", "range", "tiebreak", "cases", "varies", "drops", "gains",
              "mismatch"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["exhaustive", "sample", "runs"])
    parser.add_argument("--agents", type=int, nargs="+",
                        help="default: 2 3 (exhaustive), 2 4 6 8 (sample), 20 40 (runs)")
    parser.add_argument("--size", type=int, default=5, help="window side (sample)")
    parser.add_argument("--cases", type=int, default=100_000,
                        help="cases per agent count and seed (sample)")
    parser.add_argument("--ranges", type=int, nargs="+", default=[2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "monotonicity.csv",
                        help="CSV for the runs mode")
    args = parser.parse_args(argv)

    failed = False
    with mp.Pool(args.workers) as pool:
        if args.mode in ("exhaustive", "sample"):
            if args.mode == "exhaustive":
                check = check_layout
                jobs = [(mask, n) for n in args.agents or [2, 3] for mask in range(512)]
            else:
                check = check_sample
                jobs = [
                    (args.size, n, s, block, min(CASES_PER_JOB, args.cases - start))
                    for n in args.agents or [2, 4, 6, 8] for s in args.seeds
                    for block, start in enumerate(range(0, args.cases, CASES_PER_JOB))
                ]
            totals: dict[int, Counter] = {}
            for n, count, example in pool.imap_unordered(check, jobs, chunksize=1):
                totals.setdefault(n, Counter()).update(count)
                if example:
                    failed = True
                    print("counterexample:", example, flush=True)
            for n, count in sorted(totals.items()):
                print(f"{n} agents: {dict(count)}")
        else:
            small = ROOT / "data" / "small" / "monotone-8"
            jobs = [
                (small.with_suffix(".map"), small.with_suffix(".scen"), 8, s, r, tb, args.max_steps)
                for s in args.seeds for r in args.ranges for tb in (False, True)
            ] + [
                (MOVINGAI / f"maps/{m}.map",
                 MOVINGAI / f"scen-random/scen-random/{m}-random-{s}.scen", n, s, r, tb, args.max_steps)
                for m in MAPS for n in args.agents or [20, 40] for s in args.seeds
                for r in args.ranges for tb in (False, True)
            ]
            total = Counter()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, RUN_FIELDS)
                writer.writeheader()
                for row, count, example in pool.imap(check_run, jobs):
                    total.update(count)
                    writer.writerow(row | {k: int(count[k]) for k in RUN_FIELDS[5:]})
                    if example:
                        failed = True
                        print("counterexample:", row, example, flush=True)
            print(f"{len(jobs)} runs:", {k: int(total[k]) for k in RUN_FIELDS[5:]})
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
