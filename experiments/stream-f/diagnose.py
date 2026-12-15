"""Stream F: how checkpoints value fixed genuine boards of the reference Split512's own greedy games (Stream E's
e1.py sample and e5_boundary.py's roots), so every checkpoint is read on the same boards, alone as it trains.
    milestones   boards where a move makes the first 16384 (352) or the first 32768 (149), and later-stage boards where
                 a move leaves a 512 or merges one away: how often the checkpoint's greedy move is on that side, the
                 best such move's value, the best other move's, and the gap
    later stage  14,181 moves of the later stage before the 32768, by fifth of the stage done: the value of the
                 afterstate the reference chose; the reward of the checkpoint's own greedy move from that board; its
                 margin over its second move; the one-step residual with the spawn's luck taken out (the mean over
                 every spawn of the best next move's reward and value, less the afterstate's value); and, without a
                 512 on the afterstate, its value less that of the earlier-stage board every unsplit network reads it as
    searched     on 400 of those boards, in the reference player at depth 3 (the checkpoint as its second network):
                 the best move's margin over the second, and how often the greedy move is the searched one
A move's value is its reward and its afterstate's value. From the repository root:
    uv run python experiments/stream-f/diagnose.py NAME=CHECKPOINT [NAME=CHECKPOINT ...]"""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
sys.path.insert(0, "experiments/stream-f")
import geometry
from common import load
from e1 import has_512, trace_game
from e1_alias import shifted
from e5_boundary import crossing_roots, split
from experiments.audit import player, ref
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.agents.ntuple.train import expected_target
from deep_2048.game import bitboard as bb


@njit
def anchors(w, lay, states, afters, out):
    """For each move: the reference's afterstate's value, the checkpoint's greedy reward, its margin (nan with one
    legal move), the residual, and the value less the mirror's (nan with a 512)."""
    for i in range(len(states)):
        v = evaluate(w, lay, afters[i], afters[i])
        best, second, reward_of_best = -np.inf, -np.inf, 0.0
        for a in range(4):
            after, reward = bb.move(states[i], a)
            if after == states[i]:
                continue
            x = reward + evaluate(w, lay, after, states[i])
            if x > best:
                best, second, reward_of_best = x, best, reward
            elif x > second:
                second = x
        mirror = shifted(afters[i], 10, -1)
        out[i, 0], out[i, 1], out[i, 2] = v, reward_of_best, best - second if second > -np.inf else np.nan
        out[i, 3] = expected_target(w, lay, afters[i]) - v
        out[i, 4] = np.nan if has_512(afters[i]) else v - evaluate(w, lay, mirror, mirror)


@njit
def searched(w0, lay0, w, lay, states, out):
    """At depth 3 in the reference player: the best move's margin over the second, the greedy margin, and whether
    greedy play takes the searched move."""
    for i in range(len(states)):
        deep = player.decide(w0, lay0, w, lay, 0, 3, states[i], new_transpositions())
        best, second, at, greedy, greedy_second, greedy_at = -np.inf, -np.inf, -1, -np.inf, -np.inf, -1
        for a in range(4):
            if np.isnan(deep[a]):
                continue
            if deep[a] > best:
                best, second, at = deep[a], best, a
            elif deep[a] > second:
                second = deep[a]
            after, reward = bb.move(states[i], a)
            x = reward + evaluate(w, lay, after, states[i])
            if x > greedy:
                greedy, greedy_second, greedy_at = x, greedy, a
            elif x > greedy_second:
                greedy_second = x
        out[i, 0], out[i, 1], out[i, 2] = (best - second, greedy - greedy_second, 1.0 if at == greedy_at else 0.0) if second > -np.inf else (np.nan, np.nan, np.nan)


def milestone(label, d):
    both = ~np.isnan(d).any(1)
    x = d[both, 1] - d[both, 0]
    return (f"| {label} | {int(both.sum()):,} | {100 * (x > 0).mean():.1f}% | {d[both, 1].mean():,.0f} | {d[both, 0].mean():,.0f} | "
            f"{x.mean():+,.0f} ± {x.std(ddof=1) / np.sqrt(len(x)):,.0f} | {np.median(x):+,.0f} |")


if __name__ == "__main__":
    nets = [a.split("=") for a in sys.argv[1:]]
    base, main = load(ref.SPLIT512), load(ref.MAIN)
    room = (np.zeros(250_000, np.uint64), np.zeros(250_000, np.uint64), np.zeros(250_000, np.float32), np.zeros(250_000, np.int32))
    crossing = {14: [], 15: []}
    for seed in range(590_000, 590_400):
        n = trace_game(base.weights, base.layout, np.random.default_rng(seed), *room)
        for top in (14, 15):
            crossing[top].append(room[0][:n][crossing_roots(room[0][:n], room[1][:n], top)])
    r = np.load("experiments/stream-e/data/e1-rank.npz")
    roots512 = r["roots"][r["kind"] == 3]
    held = np.array([has_512(b) for b in roots512])
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    at = np.flatnonzero((z["cells"] >= 4) & (z["cells"] < 8))[::16]
    states, afters = z["states"][at], z["afters"][at]
    done = geometry.all_features(afters)[:, geometry.NAMES.index("share of the lap done")]
    fifth = np.minimum((np.argsort(np.argsort(done)) * 5) // len(done), 4)
    deep = np.arange(len(states))[:: len(states) // 400][:400]
    sets = [("the first 16384", np.concatenate(crossing[14]), 1, 14), ("the first 32768", np.concatenate(crossing[15]), 1, 15),
            ("a 512: the board holds none, a move makes one", roots512[~held], 0, 0), ("a 512: the board holds one, a move merges it away", roots512[held], 0, 0)]
    rows = {k: [] for k in range(7)}
    for name, path in nets:
        net = load(path)
        w, lay = net.weights, net.layout
        print(f"\n{name} ({path})")
        print("| Milestone | Boards with a move on each side | Takes a move that makes it | Best such move's value | Best other move's value | Gap (mean) | (median) |\n|---|---:|---:|---:|---:|---:|---:|")
        for label, roots, kind, top in sets:
            d = np.zeros((len(roots), 2))
            split(w, lay, roots, kind, top, d)
            print(milestone(label, d), flush=True)
        out = np.zeros((len(states), 5))
        anchors(w, lay, states, afters, out)
        for k in range(5):
            x = out[:, k]
            rows[k].append((name, [np.nanmean(x[fifth == f]) for f in range(5)] + [np.nanmean(x)]))
        rows[5].append((name, [np.nanmean(np.abs(out[fifth == f, 3])) for f in range(5)] + [np.nanmean(np.abs(out[:, 3]))]))
        s = np.zeros((len(deep), 3))
        searched(main.weights, main.layout, w, lay, states[deep], s)
        rows[6].append((name, [np.nanmean(s[:, 0]), np.nanmedian(s[:, 0]), np.nanmean(s[:, 1]), np.nanmedian(s[:, 1]), 100 * np.nanmean(s[:, 2])]))
    titles = ("Value of the afterstate the reference chose", "Reward of the checkpoint's own greedy move", "Greedy margin of the best move over the second",
              "One-step residual, the spawn's luck taken out (mean)", "Value less the mirror's, afterstates without a 512", "One-step residual (mean size)")
    print(f"\nLater stage: {len(states):,} moves of the reference's games, by fifth of the stage done (mean share {', '.join(f'{done[fifth == k].mean():.2f}' for k in range(5))})")
    for k in (0, 1, 2, 3, 5, 4):
        print(f"\n| {titles[k]} | First fifth | Second | Third | Fourth | Last | All |\n|---|---:|---:|---:|---:|---:|---:|")
        for name, row in rows[k]:
            print(f"| {name} | " + " | ".join(f"{x:+,.0f}" if k in (3, 4) else f"{x:,.0f}" for x in row) + " |")
    print(f"\n| Searched at depth 3 in the reference player, {len(deep)} of those boards | Margin of the best move (mean) | (median) | Greedy margin on the same boards (mean) | (median) | Greedy move is the searched one |\n|---|---:|---:|---:|---:|---:|")
    for name, row in rows[6]:
        print(f"| {name} | {row[0]:,.0f} | {row[1]:,.0f} | {row[2]:,.0f} | {row[3]:,.0f} | {row[4]:.1f}% |")
