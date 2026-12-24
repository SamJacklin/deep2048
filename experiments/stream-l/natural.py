"""Natural late positions for L3: whole games from the deal by Main then frozen P7 at depth 3, each stopped at its
gate arrival, the first board after a spawn whose largest tile is 16384 and whose mass is at least 31,744. From the
repository root:
    uv run python experiments/stream-l/natural.py BLOCK [--workers N]
BLOCK is training, held-out, development or second (plan.json's seed blocks). Writes data/natural-BLOCK.pkl:
{seed: (score, board, moves, generator state)} for a game that arrives, {seed: (score, 0, moves, last board)} for one
that ends first. The development block plays seeds in order until it holds 512 arrivals."""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "experiments/stream-l")
sys.path.insert(0, "experiments/stream-k")
import common  # noqa: E402
import player as k_player  # noqa: E402
from policy import X  # noqa: E402

BLOCKS = {"training": (6_000_000, 6_001_535), "held-out": (6_001_536, 6_001_791), "development": (6_010_000, 6_010_999), "second": (6_020_000, 6_020_639)}
DEVELOPMENT_ARRIVALS, STEP = 512, 128


def arrival(nets, seed):
    """One game to its gate arrival, with K's own leg and P7 in Split512's place."""
    rng, counts = np.random.default_rng(seed), k_player.new_counts()
    score, board, why = k_player.leg(nets.main.weights, nets.main.layout, nets.p7.weights, nets.p7.layout, nets.p7.weights, nets.p7.layout, common.ENTER, common.LEAVE, X, X, X, False, 3, common.GATE_MASS, True,
                                     np.uint64(0), 0, rng, counts, np.zeros(1, np.uint64), np.zeros(8))
    moves = int(counts[k_player.MOVES])
    if why != k_player.STOP:
        return int(score), 0, moves, int(board)
    assert common.bb.max_exponent(np.uint64(board)) == 14, f"seed {seed} crossed the gate's mass without a 16384"
    return int(score), int(board), moves, rng.bit_generator.state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block", choices=BLOCKS)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    low, high = BLOCKS[args.block]
    assert not any(s in common.FINAL_SEEDS for s in (low, high))
    nets = common.load("main", "p7")
    arrival(nets, low)  # compiled before the threads start
    games, began = {}, time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(low, high + 1, STEP):
            chunk = list(range(start, min(start + STEP, high + 1)))
            games.update(common.sharded(f"natural-{args.block}-{start}", chunk, ("natural", common.CHECKPOINTS["main"][1], common.CHECKPOINTS["p7"][1], start), lambda s: arrival(nets, s), pool, size=STEP))
            arrived = sum(g[1] != 0 for g in games.values())
            print(f"[natural-{args.block}] {len(games):,} games in {time.perf_counter() - began:,.0f} s: {arrived:,} gate arrivals ({arrived / len(games):.1%}), mean score there {np.mean([g[0] for g in games.values() if g[1]]):,.0f}", flush=True)
            if args.block == "development" and arrived >= DEVELOPMENT_ARRIVALS:
                break
    common.write(common.DATA + f"natural-{args.block}.pkl", {"block": args.block, "seeds": sorted(games), "checkpoints": {k: common.CHECKPOINTS[k] for k in ("main", "p7")}, "gate_mass": common.GATE_MASS, "seconds": round(time.perf_counter() - began), "games": games})
    print(f"[natural-{args.block}] done: {len(games):,} games, {sum(g[1] != 0 for g in games.values()):,} gate arrivals, {time.perf_counter() - began:,.0f} s", flush=True)
