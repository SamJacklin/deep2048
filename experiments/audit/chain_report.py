"""The last-stretch benchmark's reference figures, from the generating run's file (chain.py). From the repository root:
    uv run python experiments/audit/chain_report.py
For each stop: boards, how often the reference player makes the 32768 from them, the rewards from the stop to the first
32768 (or the end before it) and to the end of the game, the moves left, and Split512's own value of the stop boards
beside the rewards the reference player went on to collect. Then where the games that fail come to their end."""
import pickle, sys
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import ref
from experiments.audit.chain import STOPS
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb

se = lambda v: np.std(v, ddof=1) / len(v) ** .5
pm = lambda v: f"{np.mean(v):,.0f} ± {se(v):,.0f}"
spread = lambda v: f"{np.mean(v):,.0f} (median {np.median(v):,.0f}, 5% to 95% {np.percentile(v, 5):,.0f} to {np.percentile(v, 95):,.0f})"
has = lambda board, exponent: any(bb.get_cell(np.uint64(board), i) == exponent for i in range(16))


def greedy(a, board):
    """Split512's value of the best move from a board, each move valued as it is in training."""
    best = -np.inf
    for action in range(4):
        after, reward = bb.move(np.uint64(board), action)
        if after != board:
            best = max(best, reward + evaluate(a.weights, a.layout, np.uint64(after), np.uint64(board)))
    return best


if __name__ == "__main__":
    saved = pickle.load(open(ref.CHAIN_REFERENCE, "rb"))
    games = saved["games"]
    print({k: v for k, v in saved.items() if k != "games"})
    a, table = NTupleNetwork.load(ref.SPLIT512)[0], new_transpositions()
    arrived = [g for g in games.values() if g["arrival"] is not None]
    print(f"\n{len(games):,} games, {len(arrived):,} quarter arrivals (the 16384, 8192 and 4096), {np.mean([g['to32'][1] >= 32768 for g in arrived]):.1%} of them make the 32768")

    for name, _ in STOPS:
        at = [g for g in games.values() if name in g]
        made = np.array([g["to32"][1] >= 32768 for g in at])
        start = np.array([g[name][0] for g in at], float)
        to32, end = np.array([g["to32"][0] for g in at]) - start, np.array([g["end"][0] for g in at]) - start
        left32, left = np.array([g["to32"][3] - g[name][2] for g in at]), np.array([g["end"][3] - g[name][2] for g in at])
        with512 = np.array([has(g[name][1], 9) for g in at])
        print(f"\n== {name}: {len(at):,} boards ({len(at) / len(arrived):.1%} of the quarter arrivals), score at the stop {start.mean():,.0f}, {np.mean([g[name][2] for g in at]):,.0f} moves after the arrival")
        print(f"holds a 512: {with512.sum():,} ({with512.mean():.1%})")
        print(f"makes the 32768: {made.mean():.1%} ± {se(made.astype(float)):.1%} ({made.sum():,} of {len(at):,})")
        print(f"rewards to the first 32768 or the end before it: {pm(to32)}; games that make it {pm(to32[made])}, games that do not {pm(to32[~made])}")
        print(f"rewards to the end of the game: {pm(end)}; games that make the 32768 {pm(end[made])}")
        print(f"moves to the first 32768 or the end before it: {spread(left32)}; games that make it {spread(left32[made])}; games that do not {spread(left32[~made])}")
        print(f"moves to the end of the game: {spread(left)}")
        value = np.array([greedy(a, g[name][1]) for g in at])
        searched = np.array([np.nanmax(ref.dual(a.weights, a.layout, a.weights, a.layout, 0.0, 1, 1.0, 0.0, np.uint64(g[name][1]), 3, table)) for g in at])
        print("| Boards | n | Split512's value of its best move | Depth 3 value | Rewards the reference player collected to the end of the game | Value minus rewards | Makes the 32768 |\n|---|---:|---:|---:|---:|---:|---:|")
        for label, rows in (("all", np.ones(len(at), bool)), ("no 512 on the board", ~with512), ("a 512 on the board", with512)):
            if rows.sum() > 1:
                print(f"| {label} | {rows.sum():,} | {pm(value[rows])} | {pm(searched[rows])} | {pm(end[rows])} | {pm(value[rows] - end[rows])} | {made[rows].mean():.1%} |")

    first, second = STOPS[0][0], STOPS[1][0]
    both = [g for g in games.values() if second in g]
    between = np.array([g[second][2] - g[first][2] for g in both])
    print(f"\nmoves from {first} to {second}: {spread(between)}; the same board in {int((between == 0).sum()):,} of {len(both):,}")
    failed = [g for g in arrived if g["to32"][1] < 32768]
    before, middle = sum(first not in g for g in failed), sum(first in g and second not in g for g in failed)
    print(f"\n{len(failed):,} of {len(arrived):,} quarter arrivals do not make the 32768. Their last board comes")
    print(f"  before {first}: {before:,} ({before / len(failed):.1%})\n  from {first} to before {second}: {middle:,} ({middle / len(failed):.1%})\n  from {second} on: {len(failed) - before - middle:,} ({(len(failed) - before - middle) / len(failed):.1%})")
    after = np.array([g["to32"][3] - g[second][2] for g in failed if second in g])
    print(f"  moves from {second} to the last board, games that fail from there: {spread(after)}")
