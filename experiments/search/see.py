"""Which values see a death coming in the last stretch of the 16384 stage, and how early? PLAYER's greedy games
(repeated halving) to their end or first 32768. From each game that dies in the last stretch (16384 on top with 8192,
4096 and 2048 on the board), the afterstate chosen 4, 16, 64 and 256 moves before the death; from each game that makes
the 32768, one last-stretch afterstate drawn at random. Every value function then scores the same boards, and its
mark is the share of (safe, doomed) pairs in which it values the safe board higher: 50% is blind, 100% never wrong.
Only pairs whose boards' tiles sum to within the same 128 count: a doomed board sits later in the stretch than a safe
one drawn at random, and the values trend with progress, each in its own way. Ranks only, so values on different
scales compare. A game is one board in each group, so the boards are independent;
the standard errors are from resampling them. "Doomed" is under PLAYER's greedy play: another player might have lived,
which matters less the nearer the death. VALUES may be a network or one of leaf.py's. From the repository root:
    uv run python experiments/search/see.py PLAYER.npz GAMES NAME=VALUES.npz [NAME=VALUES.npz ...]"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, with_repeated_halving
from deep_2048.agents.ntuple.residual import CorrectedNetwork, is_corrected_checkpoint
from deep_2048.game import bitboard as bb

LAGS = np.array([4, 16, 64, 256])


@njit(nogil=True)
def trace(w, play, rng, afters, last):
    """One greedy game: (1 died in the last stretch, 2 made the 32768, 0 neither; the afterstates chosen LAGS moves
    before a death there, 0 where the game was not yet in the last stretch; one last-stretch afterstate at random)."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n, alive = 0, True
    while alive and bb.max_exponent(board) <= 14:
        best, bv = board, -np.inf
        for a in range(4):
            after, r = bb.move(board, a)
            if after != board:
                v = r + evaluate(w, play, after, board)
                if v > bv:
                    best, bv = after, v
        if bv == -np.inf:
            alive = False
        else:
            if bb.max_exponent(board) == 14:
                afters[n], last[n] = best, bb.largest_gap(board) < 11
                n += 1
            board = bb.spawn_tile_seeded(best, rng)
    doomed = np.zeros(len(LAGS), np.uint64)
    stretch = np.flatnonzero(last[:n])
    pick = afters[stretch[int(rng.random() * len(stretch))]] if len(stretch) > 0 else np.uint64(0)
    if alive:
        return 2, doomed, pick
    if bb.max_exponent(board) == 14 and bb.largest_gap(board) < 11:
        for i in range(len(LAGS)):
            if n >= LAGS[i] and last[n - LAGS[i]]:
                doomed[i] = afters[n - LAGS[i]]
        return 1, doomed, pick
    return 0, doomed, pick


@njit(nogil=True)
def values(w, lay, boards):
    out = np.empty(len(boards))
    for i in range(len(boards)):
        out[i] = evaluate(w, lay, boards[i], boards[i])
    return out


def load(path):
    if is_corrected_checkpoint(path):
        net = CorrectedNetwork.load(path)
        return net.weights, net.layout._replace(base=with_repeated_halving(net.base.layout))
    net = NTupleNetwork.load(path)[0]
    return net.weights, with_repeated_halving(net.layout) if net.downgrade_tile else net.layout  # Guei's reads the real tiles


def progress(boards):
    """How far through the stretch: the sum of a board's tiles, in steps of 128."""
    return sum(np.where((e := (boards >> np.uint64(4 * c)) & np.uint64(15)) > 0, np.int64(1) << e.astype(np.int64), 0) for c in range(16)) // 128


def share(safe, at_safe, doomed, at_doomed):
    """Share of (safe, doomed) pairs at the same progress with the safe board valued higher; a tie counts half."""
    won = pairs = 0
    for step in np.intersect1d(at_safe, at_doomed):
        s, d = safe[at_safe == step], np.sort(doomed[at_doomed == step])
        won += (np.searchsorted(d, s, "left") + np.searchsorted(d, s, "right")).sum() / 2
        pairs += len(s) * len(d)
    return won / pairs


if __name__ == "__main__":
    player, games = sys.argv[1], int(sys.argv[2])
    w, play = load(player)

    def one(seed):
        return trace(w, play, np.random.default_rng(seed), np.empty(60_000, np.uint64), np.zeros(60_000, np.bool_))

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, range(games)))
    del w
    kind = np.array([r[0] for r in rows])
    doomed = np.array([r[1] for r in rows], np.uint64)[kind == 1]
    safe = np.array([np.uint64(r[2]) for r in rows], np.uint64)[kind == 2]
    assert (safe != 0).all(), "a game that made the 32768 passed through the last stretch"
    print(f"{player}: {games:,} greedy games, {(kind == 1).sum():,} died in the last stretch, {(kind == 2).sum():,} made the 32768\n", flush=True)

    at_safe, at_doomed = progress(safe), [progress(doomed[doomed[:, i] != 0, i]) for i in range(len(LAGS))]
    scored = {}
    for name, path in (a.split("=") for a in sys.argv[3:]):
        vw, lay = load(path)
        scored[name] = values(vw, lay, safe), [values(vw, lay, doomed[doomed[:, i] != 0, i]) for i in range(len(LAGS))]
        del vw
    first = next(iter(scored))
    print("| Values | " + " | ".join(f"{k} moves before the death" for k in LAGS) + " |\n|---|" + "---:|" * len(LAGS))
    print("| Doomed boards | " + " | ".join(f"{len(d):,}" for d in scored[first][1]) + " |")
    rng = np.random.default_rng(0)
    draws = [(rng.integers(len(safe), size=(300, len(safe))), rng.integers(len(d), size=(300, len(d)))) for d in scored[first][1]]
    mark = lambda name, i, a=slice(None), b=slice(None): share(scored[name][0][a], at_safe[a], scored[name][1][i][b], at_doomed[i][b])
    boot = {name: np.array([[mark(name, i, a, b) for a, b in zip(*draws[i])] for i in range(len(LAGS))]) for name in scored}
    for name in scored:
        cells = []
        for i in range(len(LAGS)):
            cell = f"{mark(name, i):.1%} ± {boot[name][i].std():.1%}"
            if name != first:
                cell += f" ({100 * (mark(name, i) - mark(first, i)):+.1f} ± {100 * (boot[name][i] - boot[first][i]).std():.1f})"
            cells.append(cell)
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
    print(f"\nIn brackets: minus {first}, on the same boards (± 1 se).")
    np.savez(f"experiments/paired-games/games/see-{os.path.basename(os.path.dirname(player))}-{games}.npz", safe=safe, doomed=doomed,
             **{f"safe {n}": s for n, (s, _) in scored.items()}, **{f"doomed {n} {k}": d for n, (_, ds) in scored.items() for k, d in zip(LAGS, ds)})
