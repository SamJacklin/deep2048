"""The audit's sample of real boards the reference player chose a move from. Plays whole development games with
player.py at flags 0, checks each against the saved reference game, and keeps a random sample of the boards by part of
the game. From the repository root:
    uv run python experiments/audit/roots.py [GAMES] [EACH] [AFTER32]     default 100 games, 1,250 a part, 4,000 after the 32768
Writes experiments/audit/data/roots.npz: boards, stages (0 before the first 16384, 1 from it to the first board holding
the 16384, 8192 and 4096, 2 from there to the first 32768, 3 after it) and the seed of each board's game."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork

DEAD_BOARD = np.uint64(0x1212212112122121)


def load():
    """The two reference networks, with the player compiled before any thread calls it."""
    e, a = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]
    none = np.zeros(0, np.uint64)
    player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, DEAD_BOARD, 0, np.random.default_rng(0), none, np.zeros(0, np.int64))
    return e, a


if __name__ == "__main__":
    games, each, after = (int(v) for v in (sys.argv[1:4] + ["100", "1250", "4000"][len(sys.argv) - 1:]))
    e, a = load()
    began = time.perf_counter()

    def play(seed):
        trace, stages = np.zeros(80_000, np.uint64), np.zeros(80_000, np.int64)
        score, tile, _, _, n = player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, np.uint64(0), 0, np.random.default_rng(seed), trace, stages)
        assert n < len(trace)
        return score, tile, trace[:n], stages[:n]

    with ThreadPoolExecutor() as pool:
        played = list(pool.map(play, range(games)))
    x = np.array([g[:2] for g in played], float)
    saved = np.load(ref.GAMES + "two-three-split512-beta0-boundary-d3-2000.npy")[:games]
    print(f"{games} whole games, seeds 0 to {games - 1}, in {time.perf_counter() - began:,.0f} s: {int((x == saved).all(axis=1).sum())} of {games} score and largest tile as the saved reference games; avg {x[:, 0].mean():,.0f}")
    boards = np.concatenate([g[2] for g in played])
    stages = np.concatenate([g[3] for g in played])
    seeds = np.concatenate([np.full(len(g[2]), s) for s, g in enumerate(played)])
    rng, keep = np.random.default_rng(2026), []
    for stage, n in ((0, each), (1, each), (2, each), (3, after)):
        at = np.flatnonzero(stages == stage)
        keep.append(rng.choice(at, min(n, len(at)), replace=False))
        print(f"part {stage}: {len(at):,} decisions in {len(np.unique(seeds[at]))} games, {len(keep[-1]):,} kept")
    keep = np.concatenate(keep)
    os.makedirs("experiments/audit/data", exist_ok=True)
    np.savez("experiments/audit/data/roots.npz", boards=boards[keep], stages=stages[keep], seeds=seeds[keep])
