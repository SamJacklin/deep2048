"""A3.1 on the roots that matter to it: every board after the 32768 in 100 reference games whose depth 3 tree holds a
move that fills the root's gap, the only roots where the halved tree and the real tree can part. From the repository root:
    uv run python experiments/audit/a3_fills.py [GAMES]      default 100 (seeds 0 on)"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import a3, player
from experiments.audit.roots import load
from deep_2048.game import bitboard as bb


def could_fill(board):
    """A cheap necessary test: the tiles one to three sizes below the gap sum to the gap's size or more."""
    gap = int(bb.largest_gap(board))
    return gap >= 2 and sum(1 << e for e in ((int(board) >> (4 * i)) & 15 for i in range(16)) if gap - 3 <= e < gap) >= 1 << gap


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    e, a = load()
    began = time.perf_counter()

    def play(seed):
        trace, stages = np.zeros(80_000, np.uint64), np.zeros(80_000, np.int64)
        n = player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, np.uint64(0), 0, np.random.default_rng(seed), trace, stages)[4]
        return trace[:n][stages[:n] == 3]

    with ThreadPoolExecutor() as pool:
        traces = list(pool.map(play, range(games)))
    reached = sum(len(t) > 0 for t in traces)
    boards = np.concatenate(traces)
    owner = np.concatenate([np.full(len(t), s) for s, t in enumerate(traces)])
    alive = np.array([not bb.is_game_over(b) for b in boards])
    boards, owner = boards[alive], owner[alive]
    maybe = np.array([could_fill(b) for b in boards])
    print(f"{games} reference games, {reached} reach the 32768: {len(boards):,} roots after it in {time.perf_counter() - began:,.0f} s; {maybe.sum():,} pass the cheap test")
    w = (a.weights, a.layout)
    a3.walk(*w, boards[maybe][0])
    with ThreadPoolExecutor() as pool:
        walked = list(pool.map(lambda b: a3.walk(*w, b), boards[maybe]))
    out, acc, candidates = np.array([x[0] for x in walked]), np.array([x[1] for x in walked]), np.array([x[2] for x in walked])
    fills = acc[:, a3.FILLS] > 0
    boards, owner, out, acc, candidates = boards[maybe][fills], owner[maybe][fills], out[fills], acc[fills], candidates[fills]
    gaps = np.array([bb.largest_gap(b) for b in boards])
    value, parts, filled, reread = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    rows, best = np.arange(len(boards)), np.nanargmax(value, axis=1)
    part_root = acc[:, a3.PARTS] > 0
    print(f"roots whose tree holds a move that fills the gap: {len(boards):,}, {len(boards) / alive.sum():.3%} of all, {len(boards) / reached:.1f} a game that reaches the 32768")
    print(f"of them the tree holds a move where the halved and real trees part at {part_root.sum():,} ({part_root.mean():.1%}); {int(acc[:, a3.PARTS].sum()):,} such moves, {acc[:, a3.ILLEGAL].sum() / max(acc[:, a3.PARTS].sum(), 1):.1%} of them not legal on the real board; merges of two gap-sized tiles {int(acc[:, a3.CROSSINGS].sum())}")
    print(f"the played move's line: passes a parting move with mean chance {parts[rows, best].mean():.2%} (above 0 at {(parts[rows, best] > 0).mean():.1%} of roots), fills the gap with mean chance {filled[rows, best].mean():.1%}, ends on a leaf the player would read otherwise with mean chance {reread[rows, best].mean():.1%}")
    names = ("B: real moves, leaves halved above the root's gap", "C: real moves, leaves halved above their own gap", "D: C with real rewards (the earlier OWN)")
    print("\n| Candidate | Roots whose best move differs from the reference's | Where the tree holds a parting move | Reference value given up by the candidate's move (mean where they differ) | Candidate's value given up by the reference's move (mean where they differ) | Played move's value, candidate minus reference (mean) |\n|---|---:|---:|---:|---:|---:|")
    for mode in range(3):
        c = candidates[:, mode]
        other = np.nanargmax(c, axis=1)
        differs = other != best
        given_up, cost = (value[rows, best] - value[rows, other])[differs], (c[rows, other] - c[rows, best])[differs]
        print(f"| {names[mode]} | {differs.sum()} of {len(boards):,} ({differs.mean():.1%}) | {differs[part_root].mean() if part_root.any() else 0:.1%} of {part_root.sum():,} | {given_up.mean() if len(given_up) else 0:,.0f} | {cost.mean() if len(cost) else 0:,.0f} | {(c[rows, best] - value[rows, best]).mean():+,.0f} |")
    print("\nBy the root's gap: roots, with a parting move in the tree, where B's best move differs, where C's does, where D's does")
    for g in sorted(set(gaps), reverse=True):
        m = gaps == g
        print(f"  gap {1 << g:>6}: {m.sum():>5,}  {part_root[m].sum():>5,}  " + "  ".join(f"{(np.nanargmax(candidates[:, k], axis=1) != best)[m].sum():>5,}" for k in range(3)))
    np.savez("experiments/audit/data/a3_fills.npz", boards=boards, games=owner, gaps=gaps, out=out, acc=acc, candidates=candidates)
