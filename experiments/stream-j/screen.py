"""Stream J: a candidate second network in the reference player (the main network to the first 16384, the candidate
after, BOUNDARY, depth 3) on the audit's benchmarks, against the reference's saved games and against any other
checkpoint already screened here, in Stream F or in Stream E, game for game. From the repository root:
    uv run python experiments/stream-j/screen.py CHECKPOINT NAME [KIND ...] [--games N] [--against NAME ...]
KINDs: chain and chain512 (the default; one sample of source games, seeds 300,000 on, as is quarter-b), quarter and
post32 (one sample, seeds 0 on) and whole (whole games, seeds 0 on, 1,000 unless --games).
Writes experiments/stream-j/data/screen-KIND-NAME.npy: (score, largest tile) by benchmark board."""
import os, sys, time
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import bench, player, ref
from experiments.audit.roots import DEAD_BOARD
from deep_2048.agents.ntuple import NTupleNetwork

se = lambda v: v.std(ddof=1) / len(v) ** .5
DATA = "experiments/stream-j/data/"


def saved(kind, name):
    """A screened checkpoint's games: this stream's, Stream F's or Stream E's."""
    for folder in (DATA, "experiments/stream-f/data/", "experiments/stream-e/data/"):
        if os.path.exists(f"{folder}screen-{kind}-{name}.npy"):
            return np.load(f"{folder}screen-{kind}-{name}.npy")
    raise FileNotFoundError(f"screen-{kind}-{name}")


def outcome(kind, seeds, prefix, x):
    """(carried-on games' made-the-32768 flags, rewards from the start board)."""
    carried = np.array([prefix[s][2] != 0 for s in seeds]) if prefix else np.ones(len(seeds), bool)
    start = np.array([prefix[s][0] for s in seeds], float) if prefix else np.zeros(len(seeds))
    return (x[carried, 1] >= 32768).astype(float), x[carried, 0] - start[carried]


if __name__ == "__main__":
    args = sys.argv[1:]
    against = args[args.index("--against") + 1:] if "--against" in args else []
    args = args[: args.index("--against")] if "--against" in args else args
    games = int(args.pop(args.index("--games") + 1)) if "--games" in args else None
    args = [a for a in args if a != "--games"]
    path, name, kinds = args[0], args[1], args[2:] or ["chain", "chain512"]
    e, a = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(path)[0]
    none = np.zeros(0, np.uint64)
    player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, DEAD_BOARD, 0, np.random.default_rng(0), none, np.zeros(0, np.int64))
    for kind in kinds:
        seeds, prefix, played, seconds = bench.run(kind, 0, games or {"whole": 1000}.get(kind, 4000), e, a)
        x = np.array([g[:2] for g in played], float)
        np.save(f"{DATA}screen-{kind}-{name}.npy", x)
        made, gained = outcome(kind, seeds, prefix, x)
        to32 = bench.KINDS[kind][1]
        print(f"{name} on {kind}: {len(made):,} boards in {seconds:,.0f} s; makes the 32768 {100 * made.mean():.1f}% ± {100 * se(made):.1f}, rewards {gained.mean():,.0f} ± {se(gained):,.0f}" if to32
              else f"{name} on {kind}: {len(made):,} games in {seconds:,.0f} s; points {gained.mean():,.0f} ± {se(gained):,.0f}", flush=True)
        others = [("the reference", np.load(ref.GAMES + bench.KINDS[kind][2])[: len(seeds)])] + [(o, saved(kind, o)) for o in against]
        for other, y in others:
            m2, g2 = outcome(kind, seeds, prefix, y)
            print(f"    against {other}: " + (f"the 32768 {100 * (made - m2).mean():+.2f} ± {100 * se(made - m2):.2f} points ({100 * m2.mean():.1f}%), " if to32 else "")
                  + f"rewards {(gained - g2).mean():+,.0f} ± {se(gained - g2):,.0f} ({g2.mean():,.0f})", flush=True)
