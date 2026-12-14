"""Stream B, B3: where a player's whole games are won and lost, from saved game files only (no play).
    uv run python experiments/streamb/stages.py
Reads two_nets.py / dual.py whole-game files (score, largest tile) with their -boards.npy (first board holding a 16384,
last board), the cached handovers (score at the first 16384) and the benchmark files, and prints the stage table, where
the games that die die, and the sensitivity of the average to each stage.

Stage boundaries (exact, from the boards):
  first 8192 / 16384 / 32768: the largest tile of the game.
  chain stage of a board holding a 16384 and no 32768: '16384' (no 8192), '+8192' (8192, no 4096), '+8192+4096' (the
  benchmark's last quarter, two_nets.py UNTIL=12); a chain says which tiles are present, not how far the lap's tile mass
  has come, so the mass fraction (tiles other than the 16384, over 16384) is given beside it.
  after a 32768: 'second 16384' when a 16384 stands beside the 32768 on the last board.
"""
import pickle, sys
import numpy as np

G = "experiments/paired-games/games/"


def cells(board):
    b = int(board)
    return [(b >> (4 * i)) & 15 for i in range(16)]


def mass(board):
    return sum(1 << e for e in cells(board) if e)


def chain_stage(board):
    c = set(cells(board))
    if 15 in c:
        return "32768"
    if 14 not in c:
        return "before 16384"
    if 13 not in c:
        return "16384"
    if 12 not in c:
        return "+8192"
    return "+8192+4096"


def load(name):
    return np.load(G + name + ".npy"), np.load(G + name + "-boards.npy")


def se(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else float("nan")


def report(title, parts, prefix=None):
    x = np.concatenate([load(p)[0] for p in parts])
    b = np.concatenate([load(p)[1] for p in parts])
    score, tile, hand, last = x[:, 0], x[:, 1], b[:, 0], b[:, 1]
    n = len(score)
    r16, r32 = hand != 0, tile >= 32768
    r8 = tile >= 8192
    print(f"\n## {title}: {n:,} games, average {score.mean():,.0f} ± {se(score):,.0f}")
    print(f"- reach 8192 {r8.mean():.1%}, 16384 {r16.mean():.1%}, 32768 {r32.mean():.1%}; 32768 given 16384 {r32.sum() / r16.sum():.1%}")
    print(f"- average given 32768 {score[r32].mean():,.0f}; given 16384 and no 32768 {score[r16 & ~r32].mean():,.0f}; given no 16384 {score[~r16].mean():,.0f}")
    if prefix is not None:
        at16 = np.array([prefix[s][0] if prefix[s][2] else np.nan for s in sorted(prefix)])[:n]
        assert np.array_equal(~np.isnan(at16), r16), "handover file and games disagree"
        add = score[r16] - at16[r16]
        print(f"- score at the first 16384 {np.nanmean(at16):,.0f}; added after it {add.mean():,.0f} ± {se(add):,.0f}")
    # where the 16384 games that make no 32768 end
    dead = r16 & ~r32
    stages = [chain_stage(v) for v in last[dead]]
    frac = np.array([(mass(v) - 16384) / 16384 for v in last[dead]])
    print(f"- the {dead.sum():,} games with a 16384 and no 32768 end at (share of 16384 games; mean lap mass fraction):")
    for s in ("16384", "+8192", "+8192+4096"):
        m = np.array([t == s for t in stages])
        print(f"    {s:<12} {m.sum() / r16.sum():6.1%}  {frac[m].mean() if m.any() else float('nan'):.2f}")
    qs = np.quantile(frac, [.1, .25, .5, .75, .9])
    print(f"    lap mass fraction at death, 10/25/50/75/90%: {', '.join(f'{q:.2f}' for q in qs)}")
    # after the 32768
    second = np.array([14 in cells(v) for v in last[r32]])
    frac32 = np.array([(mass(v) - 32768) / 16384 for v in last[r32]])
    print(f"- the {r32.sum():,} 32768 games: second 16384 on the last board {second.mean():.1%}; mass past the 32768 at the end in 16384s, 10/50/90%: "
          + ", ".join(f"{q:.2f}" for q in np.quantile(frac32, [.1, .5, .9])))
    # sensitivity, labelled as such
    p16, p32 = r16.mean(), r32.mean()
    conv = r32.sum() / r16.sum()
    d16 = score[r16].mean() - score[~r16].mean()
    d32 = score[r32].mean() - score[r16 & ~r32].mean()
    print("- sensitivity (not a forecast; each alone, not additive):")
    print(f"    +1 point reaching 16384, at the conversion seen ({conv:.1%}): +{0.01 * d16:,.0f}")
    print(f"    +1 point 32768 given 16384: +{0.01 * p16 * d32:,.0f} (a converted game is worth {d32:,.0f} more than a 16384 game that dies)")
    print(f"    +5,000 / +10,000 a 32768 game: +{5000 * p32:,.0f} / +{10000 * p32:,.0f}")
    return dict(score=score, r16=r16, r32=r32, last=last)


if __name__ == "__main__":
    pm = pickle.load(open(G + "prefix-main-d3-4000-from0.pkl", "rb"))["games"]
    ph = pickle.load(open(G + "prefix-holdout-d3-4000-from100000.pkl", "rb"))["games"]
    print("# Stream B, B3: stage decomposition from saved whole games")
    report("Champion, depth 3, seeds 0-3,999 (Main to the first 16384, split512 seed 42 6.6M BOUNDARY=1)",
           ["two-three-split512-beta0-boundary-d3-2000", "two-three-split512-beta0-boundary-d3-2000-from2000"], pm)
    report("Champion, depth 3, seeds 100,000-103,999",
           ["two-three-split512-beta0-boundary-d3-2000-from100000", "two-three-split512-beta0-boundary-d3-2000-from102000"], ph)
    report("Champion, greedy, seeds 0-9,999", ["two-three-split512-beta0-boundary-d1-10000"])
    report("Main then split512 seed 43 BOUNDARY=1, greedy, seeds 0-9,999", ["two-three-split512-seed43-beta0-boundary-d1-10000"])
    report("Main then split512 seed 44 BOUNDARY=1, greedy, seeds 0-9,999", ["two-three-split512-seed44-beta0-boundary-d1-10000"])
    report("split512 seed 42 6.6M alone, depth 3, no BOUNDARY, seeds 0-999", ["one-split512-scratch-6.6M-d3-1000"])
    report("Main then split512 seed 42 6.6M, no BOUNDARY, depth 3, seeds 0-3,999", ["two-three-split512-scratch-6.6M-d3-4000"], pm)


def last_quarter_depth(parts, title):
    """Among games dying in the last quarter (16384, 8192, 4096 present, no 32768): how far down the chain went."""
    x = np.concatenate([load(p)[0] for p in parts]); b = np.concatenate([load(p)[1] for p in parts])
    r16 = b[:, 0] != 0
    rows = [v for v, t, h in zip(b[:, 1], x[:, 1], r16) if h and t < 32768 and chain_stage(v) == "+8192+4096"]
    depth = []
    for v in rows:
        c, k = set(cells(v)), 12
        while k - 1 in c and k > 1:
            k -= 1
        depth.append(k)
    depth = np.array(depth)
    print(f"\n{title}: {len(rows):,} last-quarter deaths ({len(rows) / r16.sum():.1%} of 16384 games); the chain runs down to:")
    for k in range(12, 5, -1):
        print(f"    2^{k} ({1 << k:>5}): {np.mean(depth == k):6.1%}")
    print(f"    lower: {np.mean(depth < 6):6.1%}")


if __name__ == "__main__" and "--depth" in sys.argv:
    last_quarter_depth(["two-three-split512-beta0-boundary-d3-2000", "two-three-split512-beta0-boundary-d3-2000-from2000",
                        "two-three-split512-beta0-boundary-d3-2000-from100000", "two-three-split512-beta0-boundary-d3-2000-from102000"],
                       "Champion depth 3, all 8,000 games")
    last_quarter_depth(["two-three-split512-beta0-boundary-d1-10000"], "Champion greedy, seeds 0-9,999")
