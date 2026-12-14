"""A candidate of player.py on the reference benchmarks, saved beside the reference's games for quarter.py and
post32.py to pair. From the repository root:
    uv run python experiments/audit/bench.py KIND FLAGS NAME [GAMES]
KIND is quarter (the 3,585 arrivals, to the first 32768), quarter-b (the second set, 3,626), chain or chain512 (the
last-stretch boards of chain.py, to the first 32768), post32 (the 2,313 boards at the first 32768, to the end of the
game) or whole (development seeds 0 on, whole games). FLAGS is player.py's sum
of corrections (0 is the reference). Writes experiments/paired-games/games/audit-KIND-NAME.npy (score, largest tile) and
-boards.npy (first board with a 16384, last board), then prints the paired difference from the reference's file."""
import pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import player, ref
from experiments.audit.roots import load

KINDS = {
    "quarter": (ref.QUARTER, True, "q4-split512-beta0-boundary-to32-d3-4000.npy"),
    "quarter-b": (ref.QUARTER_B, True, "q4b-split512-beta0-boundary-to32-d3-4000-from300000.npy"),
    "chain": (ref.CHAIN, True, "chain-split512-beta0-boundary-to32-d3-4000-from300000.npy"),
    "chain512": (ref.CHAIN512, True, "chain512-split512-beta0-boundary-to32-d3-4000-from300000.npy"),
    "post32": (ref.POST32, False, "post32-split512-beta0-boundary-d3-4000.npy"),
    "whole": (None, False, "two-three-split512-beta0-boundary-d3-2000.npy"),
}
se = lambda v: v.std(ddof=1) / len(v) ** .5
NONE, NO_STAGES = np.zeros(0, np.uint64), np.zeros(0, np.int64)


def run(kind, flags, games, e, a, every=300):
    """The games of one benchmark with these flags, in seed order: (score, largest tile, handover board, last board)."""
    source, to32, _ = KINDS[kind]
    prefix = pickle.load(open(source, "rb"))["games"] if source else None
    seeds = sorted(prefix)[:games] if prefix else list(range(games))

    def play(seed):
        rng, board, score = np.random.default_rng(seed), 0, 0
        if prefix is not None:
            score, tile, board, last, state = prefix[seed]
            if board == 0:
                return score, tile, 0, last
            rng.bit_generator.state = state
        return player.game(e.weights, e.layout, a.weights, a.layout, flags, 3, to32, np.uint64(board), score, rng, NONE, NO_STAGES)[:4]

    played, began, told = [], time.perf_counter(), time.perf_counter()
    with ThreadPoolExecutor() as pool:
        for g in pool.map(play, seeds):
            played.append(g)
            if time.perf_counter() - told > every and len(played) < len(seeds):
                told = time.perf_counter()
                x = np.array([q[:2] for q in played], float)
                print(f"  {len(played):,} of {len(seeds):,} games in {told - began:,.0f} s: avg {x[:, 0].mean():,.0f}, >=32768 {(x[:, 1] >= 32768).mean():.1%}", flush=True)
    return seeds, prefix, played, time.perf_counter() - began


def report(kind, name, seeds, prefix, x):
    """The candidate's games against the reference's saved ones, game for game."""
    base = np.load(ref.GAMES + KINDS[kind][2])[: len(seeds)]
    carried = np.array([prefix[s][2] != 0 for s in seeds]) if prefix else np.ones(len(seeds), bool)
    start = np.array([prefix[s][0] for s in seeds], float) if prefix else np.zeros(len(seeds))
    x, base, start = x[carried], base[carried], start[carried]
    made, base_made = (x[:, 1] >= 32768).astype(float), (base[:, 1] >= 32768).astype(float)
    gained, base_gained = x[:, 0] - start, base[:, 0] - start
    differ = (x != base).any(axis=1).mean()
    line = f"{name} on {kind}: {len(x):,} games carried on, {differ:.1%} differ from the reference's."
    if KINDS[kind][1]:
        line += f" Makes the 32768 {made.mean():.1%} against {base_made.mean():.1%}: {100 * (made - base_made).mean():+.2f} ± {100 * se(made - base_made):.2f} points. Rewards to there {gained.mean():,.0f} against {base_gained.mean():,.0f}: {(gained - base_gained).mean():+,.0f} ± {se(gained - base_gained):,.0f}."
    else:
        line += f" Points added {gained.mean():,.0f} against {base_gained.mean():,.0f}: {(gained - base_gained).mean():+,.0f} ± {se(gained - base_gained):,.0f}. Makes a 32768 (whole) or a second 16384 (post32): see the files."
    print(line)


if __name__ == "__main__":
    kind, flags, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    games = int(sys.argv[4]) if len(sys.argv) > 4 else {"whole": 1000}.get(kind, 4000)
    e, a = load()
    seeds, prefix, played, seconds = run(kind, flags, games, e, a)
    x = np.array([g[:2] for g in played], float)
    np.save(f"{ref.GAMES}audit-{kind}-{name}.npy", x)
    np.save(f"{ref.GAMES}audit-{kind}-{name}-boards.npy", np.array([g[2:4] for g in played], np.uint64))
    print(f"{len(seeds):,} games in {seconds:,.0f} s")
    report(kind, name, seeds, prefix, x)
