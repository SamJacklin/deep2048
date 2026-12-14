"""Stream E, E1.2: what play goes on to collect from two boards the network cannot tell apart. A lap 2 afterstate with
no 512 reads exactly as the lap 1 board with every tile above 256 one size smaller. Each pair has one genuine member,
sampled from the network's own greedy games (e1.py's sample), and one constructed from it: a legal board, not one
sampled from play. Both are played on by the same greedy network to the end of the game, REPS times, the two members on
the same random streams. From the repository root:
    uv run python experiments/stream-e/e1_alias.py [EACH] [REPS]      default 1500 8
Writes experiments/stream-e/data/e1-alias.npz."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import CELLS, NETWORKS
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.game import bitboard as bb

SEED = 540_000


@njit
def shifted(board, floor, step):
    """The board with every tile of 2**floor and larger moved `step` sizes."""
    out = np.uint64(0)
    for i in range(16):
        e = bb.get_cell(board, i)
        out |= np.uint64(e + step if e >= floor else e) << np.uint64(4 * i)
    return out


@njit
def same_reads(lay, a, b):
    x, y = np.zeros(128, np.int64), np.zeros(128, np.int64)
    n, m = fill_indices(lay, a, a, x), fill_indices(lay, b, b, y)
    return n == m and (x[:n] == y[:m]).all()


@njit(nogil=True)
def carry_on(w, lay, after, rng):
    """Greedy play from an afterstate to the end of the game: (rewards collected, rewards collected up to and with the
    move that makes a larger tile than the afterstate holds, whether one is made, moves played)."""
    top, board, total, lap, grew, moves = bb.max_exponent(after), bb.spawn_tile_seeded(after, rng), 0, 0, False, 0
    while True:
        after, reward, value = _best_move(w, lay, board)
        if value == -np.inf:
            return total, lap, grew, moves
        total += reward
        moves += 1
        if not grew:
            lap += reward
            grew = bb.max_exponent(after) > top
        board = bb.spawn_tile_seeded(after, rng)


def play_all(w, lay, boards, reps, seed):
    """carry_on from each board `reps` times; rep r of board i plays on stream (seed, i, r). Returns [board, rep, 4]."""
    def one(i):
        out = np.zeros((reps, 4))
        for r in range(reps):
            out[r] = carry_on(w, lay, boards[i], np.random.default_rng([seed, i, r]))
        return out
    with ThreadPoolExecutor(10) as pool:
        return np.array(list(pool.map(one, range(len(boards)))))


def pm(x, groups):
    """Mean and standard error of x over groups' means."""
    ids = np.unique(groups, return_inverse=True)[1]
    m = np.bincount(ids, x) / np.bincount(ids)
    return f"{m.mean():+,.0f} ± {m.std(ddof=1) / np.sqrt(len(m)):,.0f}"


if __name__ == "__main__":
    each, reps = (int(v) for v in (sys.argv[1:3] + ["1500", "8"][len(sys.argv) - 1:]))
    net = NTupleNetwork.load(NETWORKS["split512"][0])[0]
    w, lay = net.weights, net.layout
    carry_on(w, lay, np.uint64(0x1122), np.random.default_rng(0))
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    rng, rows = np.random.default_rng(2026), []
    for cell, floor, step in ((2, 9, 1), (3, 9, 1), (4, 10, -1), (5, 10, -1)):
        at = np.flatnonzero(z["cells"] == cell)
        at = rng.choice(at, min(each, len(at)), replace=False)
        genuine = z["afters"][at]
        built = np.array([shifted(b, floor, step) for b in genuine], np.uint64)
        values = np.array([evaluate(w, lay, a, a) for a in genuine])
        other = np.array([evaluate(w, lay, a, a) for a in built])
        alike = np.array([same_reads(lay, a, b) for a, b in zip(genuine, built)])
        assert (values == other).all() and alike.all()
        rows.append((cell, at, genuine, built, values))
        print(f"{CELLS[cell]}: {len(at):,} genuine afterstates from {len(np.unique(z['game'][at])):,} games; each constructed pair reads the same weights and has the same value", flush=True)
    began = time.perf_counter()
    cells = np.concatenate([np.full(len(r[1]), r[0]) for r in rows])
    at, genuine, built, values = (np.concatenate([r[k] for r in rows]) for k in (1, 2, 3, 4))
    lap1 = np.where(cells < 4, genuine, built)
    lap2 = np.where(cells < 4, built, genuine)
    out1, out2 = play_all(w, lay, lap1, reps, SEED), play_all(w, lay, lap2, reps, SEED)
    print(f"{2 * len(at) * reps:,} continuations, {int(out1[..., 3].sum() + out2[..., 3].sum()):,} moves, in {time.perf_counter() - began:,.0f} s", flush=True)
    game = z["game"][at]
    np.savez("experiments/stream-e/data/e1-alias.npz", cells=cells, genuine=genuine, built=built, values=values, lap1=out1, lap2=out2, game=game, sample_row=at)
    g1, g2 = out1[..., 0].mean(1), out2[..., 0].mean(1)
    print("\nRewards collected to the end of the game from two boards of one value (± over source games)")
    print("| Genuine member | Pairs | Value of both | Lap 1 member collects | Lap 2 member collects | Lap 1 less lap 2 | Value less lap 1 | Value less lap 2 | Lap 1 member makes the 16384 | Lap 2 member makes the 32768 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell in (2, 3, 4, 5):
        k = cells == cell
        print(f"| {CELLS[cell]} | {int(k.sum()):,} | {values[k].mean():,.0f} | {g1[k].mean():,.0f} | {g2[k].mean():,.0f} | {pm(g1[k] - g2[k], game[k])} | {pm(values[k] - g1[k], game[k])} | "
              f"{pm(values[k] - g2[k], game[k])} | {100 * out1[k][..., 2].mean():.1f}% | {100 * out2[k][..., 2].mean():.1f}% |")
    print("\nDoes one constant per lap account for it? Each member's rewards against the shared value, over pairs (the halves are the even and odd repetitions)")
    print("| Genuine member | Slope of lap 1's rewards on value | Slope of lap 2's | Correlation of value with lap 1's rewards | with lap 2's | Lap 1's rewards with lap 2's | Reliability of lap 1's mean | of lap 2's | SD over pairs of (lap 1 less lap 2) | of which noise |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    r = lambda x, y: np.corrcoef(x, y)[0, 1]
    for cell in (2, 3, 4, 5):
        k = cells == cell
        a, b = out1[k][..., 0], out2[k][..., 0]
        rel = lambda x: r(x[:, ::2].mean(1), x[:, 1::2].mean(1))
        diff = a - b
        noise = np.sqrt((diff.var(axis=1, ddof=1) / reps).mean())
        print(f"| {CELLS[cell]} | {np.polyfit(values[k], g1[k], 1)[0]:.2f} | {np.polyfit(values[k], g2[k], 1)[0]:.2f} | {r(values[k], g1[k]):+.3f} | {r(values[k], g2[k]):+.3f} | {r(g1[k], g2[k]):+.3f} | "
              f"{rel(a):+.3f} | {rel(b):+.3f} | {diff.mean(1).std(ddof=1):,.0f} | {noise:,.0f} |")
