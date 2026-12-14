"""Stream E, E1.2 under the deployed policy: on boards of the reference player's own depth-3 games (Stream D's roots,
seeds 400,000 on, the 16384 stage's last quarter and the full chain), its first and second choices at depth 3 are each
played on by the reference player at depth 3 to the first 32768 or the end of the game, REPS times on shared random
streams. Kept apart from the greedy measurements: another policy and another reading of the horizon. From the repository root:
    uv run python experiments/stream-e/e1_d3.py [EACH] [REPS]      default 300 8
Writes experiments/stream-e/data/e1-d3.npz."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import has_512
from experiments.audit import player
from experiments.audit.roots import load
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

SEED = 580_000


@njit
def two_best(w0, lay0, wa, la, root):
    """(first afterstate, second, their rewards, their depth-3 values, their own values) or zeros with fewer than two moves."""
    values = player.decide(w0, lay0, wa, la, 0, 3, root, new_transpositions())
    first, second = -1, -1
    for a in range(4):
        if np.isnan(values[a]):
            continue
        if first < 0 or values[a] > values[first]:
            first, second = a, first
        elif second < 0 or values[a] > values[second]:
            second = a
    if second < 0:
        return np.uint64(0), np.uint64(0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    a1, r1 = bb.move(root, first)
    a2, r2 = bb.move(root, second)
    return a1, a2, float(r1), float(r2), values[first], values[second], evaluate(wa, la, a1, root), evaluate(wa, la, a2, root)


@njit(nogil=True)
def carry_on(w0, lay0, wa, la, after, rng):
    """The reference player from an afterstate to the first 32768 or the end: (rewards collected, whether it makes the 32768)."""
    score, tile, _, _, _ = player.game(w0, lay0, wa, la, 0, 3, True, bb.spawn_tile_seeded(after, rng), 0, rng, np.zeros(0, np.uint64), np.zeros(0, np.int64))
    return score, tile >= 32768


if __name__ == "__main__":
    each, reps = (int(v) for v in (sys.argv[1:3] + ["300", "8"][len(sys.argv) - 1:]))
    e, a = load()
    d = np.load("experiments/stream-d/data/roots.npz")
    rng, rows = np.random.default_rng(2026), []
    for part in (2, 3):
        at = np.flatnonzero((d["source"] == 1) & (d["part"] == part))
        for i in rng.permutation(at):
            found = two_best(e.weights, e.layout, a.weights, a.layout, d["roots"][i])
            if found[0] != 0 and bb.max_exponent(np.uint64(found[0])) == 14 and bb.max_exponent(np.uint64(found[1])) == 14:
                rows.append((part, d["seed"][i]) + found)
            if sum(r[0] == part for r in rows) >= each:
                break
    part, seed = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    first, second = (np.array([r[k] for r in rows], np.uint64) for k in (2, 3))
    r1, r2, s1, s2, v1, v2 = (np.array([r[k] for r in rows]) for k in range(4, 10))
    carry_on(e.weights, e.layout, a.weights, a.layout, first[0], np.random.default_rng(0))
    began = time.perf_counter()

    def one(job):
        i, board = job
        return [carry_on(e.weights, e.layout, a.weights, a.layout, board, np.random.default_rng([SEED, i, r])) for r in range(reps)]

    with ThreadPoolExecutor(10) as pool:
        out1 = np.array(list(pool.map(one, enumerate(first))), float)
        out2 = np.array(list(pool.map(one, enumerate(second))), float)
    print(f"{len(rows):,} roots from {len(np.unique(seed))} depth-3 games, {2 * len(rows) * reps:,} depth-3 continuations in {time.perf_counter() - began:,.0f} s", flush=True)
    with512 = np.array([[has_512(b) for b in first], [has_512(b) for b in second]])
    np.savez("experiments/stream-e/data/e1-d3.npz", part=part, seed=seed, first=first, second=second, r1=r1, r2=r2, s1=s1, s2=s2, v1=v1, v2=v2, out1=out1, out2=out2, with512=with512)
    q1, q2 = r1 + out1[..., 0].mean(1), r2 + out2[..., 0].mean(1)
    c1, c2 = out1[..., 1].mean(1), out2[..., 1].mean(1)
    pm = lambda x: f"{x.mean():+,.0f} ± {x.std(ddof=1) / np.sqrt(len(x)):,.0f}" if len(x) > 1 else "few"
    pc = lambda x: f"{100 * x.mean():+.2f} ± {100 * x.std(ddof=1) / np.sqrt(len(x)):.2f}" if len(x) > 1 else "few"
    print("\nThe reference player's first choice at depth 3 less its second, both played on at depth 3 to the first 32768 or the end (± over roots)")
    print("| Roots | n | Margin at depth 3 (median) | First choice makes the 32768 | Second | Difference, points | Rewards to there, first less second |\n|---|---:|---:|---:|---:|---:|---:|")
    groups = [("last quarter before the full chain", part == 2), ("full chain", part == 3), ("all", part > 0),
              ("neither move leaves a 512", ~with512[0] & ~with512[1]), ("both leave a 512", with512[0] & with512[1]),
              ("first leaves a 512, second none", with512[0] & ~with512[1]), ("first leaves none, second a 512", ~with512[0] & with512[1])]
    for name, k in groups:
        if k.sum() > 1:
            print(f"| {name} | {int(k.sum()):,} | {np.median((s1 - s2)[k]):,.0f} | {100 * c1[k].mean():.1f}% | {100 * c2[k].mean():.1f}% | {pc((c1 - c2)[k])} | {pm((q1 - q2)[k])} |")
    mixed = with512[0] != with512[1]
    sign = np.where(with512[0], 1.0, -1.0)[mixed]
    print(f"\nWhere one move leaves a 512 and the other none ({int(mixed.sum()):,} roots): the player takes the 512 move at {100 * with512[0][mixed].mean():.1f}%; "
          f"512 move less the other: depth-3 value {pm(sign * (s1 - s2)[mixed])}, the afterstates' own values with rewards {pm(sign * ((r1 + v1) - (r2 + v2))[mixed])}, "
          f"making the 32768 {pc(sign * (c1 - c2)[mixed])} points, rewards {pm(sign * (q1 - q2)[mixed])}")
