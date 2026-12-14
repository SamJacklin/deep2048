"""Stream E, E1.2: whether the network ranks moves worse where the laps share entries. Roots are genuine boards of the
network's own greedy games (e1.py's sample). On each, two moves are each played on by the same greedy network to the end
of the game, REPS times on shared random streams:
    lap 1, an 8192        the network's first and second choices
    lap 2, no 512         the same, on boards where no move leaves a 512 (every afterstate reads as a lap 1 board)
    lap 2, a 512          the same, on boards where every move leaves a 512
    lap 2, either         the best move that leaves a 512 against the best that leaves none
A decision's pull is how far the entries shared with lap 1 favour the first move: lap 1's mean TD error less lap 2's on
every shared weight a move's afterstate reads (e1.py's bias file), first move less second. From the repository root:
    uv run python experiments/stream-e/e1_rank.py [EACH] [REPS]      default 2000 16
Writes experiments/stream-e/data/e1-rank.npz."""
import sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import NETWORKS, has_512
from e1_alias import play_all, carry_on
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.game import bitboard as bb

SEED = 560_000
KINDS = ("lap 1, an 8192", "lap 2, no move leaves a 512", "lap 2, every move leaves a 512", "lap 2, a move that leaves a 512 against one that leaves none")


@njit
def candidates(w, lay, root):
    """(kind or -1, first afterstate, second, their rewards, their values without the reward). For the last kind the
    first is the network's choice of the two."""
    afters, rewards, values, with512 = np.zeros(4, np.uint64), np.zeros(4), np.full(4, -np.inf), np.zeros(4, np.bool_)
    legal = 0
    for a in range(4):
        after, reward = bb.move(root, a)
        if after != root:
            afters[a], rewards[a], values[a], with512[a] = after, reward, evaluate(w, lay, after, root), has_512(after)
            legal += 1
    none = (-1, afters[0], afters[0], 0.0, 0.0, 0.0, 0.0)
    if legal < 2:
        return none
    top = bb.max_exponent(root)
    order = np.argsort(-(values + rewards))
    first, second = order[0], order[1]
    if top == 13:
        kind = 0
    elif top == 14:
        n = 0
        for a in range(4):
            n += int(values[a] > -np.inf and with512[a])
        if n == 0:
            kind = 1
        elif n == legal:
            kind = 2
        else:
            kind = 3
            for a in order:
                if with512[a] != with512[first]:
                    second = a
                    break
    else:
        return none
    if bb.max_exponent(afters[first]) != top or bb.max_exponent(afters[second]) != top:
        return none
    return kind, afters[first], afters[second], rewards[first], rewards[second], values[first], values[second]


@njit
def pull(lay, after, place, bias):
    idx, total = np.zeros(128, np.int64), 0.0
    for k in range(fill_indices(lay, after, after, idx)):
        if place[idx[k]] >= 0:
            total += bias[place[idx[k]]]
    return total


def pm(x):
    return f"{x.mean():+,.0f} ± {x.std(ddof=1) / np.sqrt(len(x)):,.0f}"


def pc(x):
    return f"{100 * x.mean():+.2f} ± {100 * x.std(ddof=1) / np.sqrt(len(x)):.2f}"


if __name__ == "__main__":
    each, reps = (int(v) for v in (sys.argv[1:3] + ["2000", "16"][len(sys.argv) - 1:]))
    net = NTupleNetwork.load(NETWORKS["split512"][0])[0]
    w, lay = net.weights, net.layout
    carry_on(w, lay, np.uint64(0x1122), np.random.default_rng(0))
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    found = [candidates(w, lay, s) for s in z["states"]]
    kinds = np.array([f[0] for f in found])
    rng, keep = np.random.default_rng(2026), []
    for kind in range(4):
        at = np.flatnonzero(kinds == kind)
        keep.append(rng.choice(at, min(each, len(at)), replace=False))
        print(f"{KINDS[kind]}: {len(at):,} sampled roots, {len(keep[-1]):,} kept", flush=True)
    keep = np.concatenate(keep)
    kind, game, roots = kinds[keep], z["game"][keep], z["states"][keep]
    first, second = (np.array([found[i][k] for i in keep], np.uint64) for k in (1, 2))
    r1, r2, v1, v2 = (np.array([found[i][k] for i in keep]) for k in (3, 4, 5, 6))
    began = time.perf_counter()
    out1, out2 = play_all(w, lay, first, reps, SEED), play_all(w, lay, second, reps, SEED)
    print(f"{2 * len(keep) * reps:,} continuations, {int(out1[..., 3].sum() + out2[..., 3].sum()):,} moves, in {time.perf_counter() - began:,.0f} s", flush=True)

    b = np.load("experiments/stream-e/data/e1-split512-bias.npz")
    visits, sums = b["visits"].sum(2).astype(float), b["sums"].sum(2).astype(float)
    shared = (visits[:, 0] >= 20) & (visits[:, 1] >= 20)
    place = np.full(len(w), -1, np.int32)
    place[b["ids"][shared]] = np.arange(int(shared.sum()), dtype=np.int32)
    bias = (sums[shared, 0] / visits[shared, 0] - sums[shared, 1] / visits[shared, 1])
    tilt = np.array([pull(lay, a, place, bias) - pull(lay, c, place, bias) for a, c in zip(first, second)])
    with512 = np.array([has_512(a) for a in first])
    np.savez("experiments/stream-e/data/e1-rank.npz", kind=kind, game=game, roots=roots, first=first, second=second, r1=r1, r2=r2, v1=v1, v2=v2, out1=out1, out2=out2, tilt=tilt, first_with512=with512)

    q1, q2 = r1 + out1[..., 0].mean(1), r2 + out2[..., 0].mean(1)
    c1, c2 = out1[..., 2].mean(1), out2[..., 2].mean(1)
    margin = (r1 + v1) - (r2 + v2)
    print("\nFirst move less second: what the network expects and what play collects (± over roots)")
    print("| Roots | n | Margin in value (mean, median) | Rewards to the end of the game | Making the next largest tile, points | First move the better in rewards (noisy) |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in range(4):
        at = kind == k
        print(f"| {KINDS[k]} | {int(at.sum()):,} | {margin[at].mean():,.0f}, {np.median(margin[at]):,.0f} | {pm((q1 - q2)[at])} | {pc((c1 - c2)[at])} | {100 * np.mean((q1 - q2)[at] > 0):.1f}% |")
    print("\nBy the margin between the two moves' values")
    print("| Roots | Third | Median margin | Rewards to the end of the game, first less second | Making the next largest tile, points |\n|---|---|---:|---:|---:|")
    for k in range(4):
        at = np.flatnonzero(kind == k)
        order = at[np.argsort(margin[at])]
        for name, part in zip(("closest", "middle", "widest"), np.array_split(order, 3)):
            print(f"| {KINDS[k]} | {name} | {np.median(margin[part]):,.0f} | {pm((q1 - q2)[part])} | {pc((c1 - c2)[part])} |")
    at = kind == 3
    made, w5 = with512[at], np.where(with512[at], 1.0, -1.0)
    print(f"\nThe move that leaves a 512 against the one that leaves none, {int(at.sum()):,} lap 2 roots: the network takes the 512 move at {100 * made.mean():.1f}%")
    print(f"  value, 512 move less the other: {pm(w5 * margin[at])}; rewards to the end of the game: {pm(w5 * (q1 - q2)[at])}; making the 32768, points: {pc(w5 * (c1 - c2)[at])}")
    for label, sel in (("where the network takes the 512 move", made), ("where it takes the other", ~made)):
        x = np.flatnonzero(at)[sel]
        print(f"  {label} ({len(x):,}): its choice less the other, value {pm(margin[x])}, rewards {pm((q1 - q2)[x])}, making the 32768 {pc((c1 - c2)[x])}")
    print("\nThe pull of the entries shared with lap 1 (lap 1's mean error less lap 2's, summed over a move's reads, first move less second)")
    print("| Roots | Third of margin | Lowest third of pull: rewards, first less second | Highest third of pull | Lowest third: making the next tile, points | Highest third |\n|---|---|---:|---:|---:|---:|")
    for k in (1, 2, 3):
        at = np.flatnonzero(kind == k)
        order = at[np.argsort(margin[at])]
        for name, part in zip(("closest", "middle", "widest"), np.array_split(order, 3)):
            by = part[np.argsort(tilt[part])]
            low, high = by[: len(by) // 3], by[-(len(by) // 3):]
            print(f"| {KINDS[k]} | {name} | {pm((q1 - q2)[low])} | {pm((q1 - q2)[high])} | {pc((c1 - c2)[low])} | {pc((c1 - c2)[high])} |")
    lap2 = kind >= 1
    x = np.column_stack([np.ones(lap2.sum()), margin[lap2] / margin[lap2].std(), tilt[lap2] / tilt[lap2].std()])
    y = (q1 - q2)[lap2]
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ coef
    cov = np.linalg.inv(x.T @ x) @ (x.T * resid ** 2) @ x @ np.linalg.inv(x.T @ x)
    print(f"\nLap 2 roots, rewards (first less second) on margin and pull, each in standard deviations: margin {coef[1]:+,.0f} ± {np.sqrt(cov[1, 1]):,.0f}, pull {coef[2]:+,.0f} ± {np.sqrt(cov[2, 2]):,.0f}; "
          f"correlation of margin and pull {np.corrcoef(margin[lap2], tilt[lap2])[0, 1]:+.3f}")
