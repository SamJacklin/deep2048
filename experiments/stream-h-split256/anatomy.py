"""Stream H5: how a network behaves around the tiles its downgrade rule treats specially. One network plays GAMES seeded
greedy games alone, exactly as whole.py's standalone player (depth 1: plain search before the first 16384, then
BOUNDARY=1 and the halved root after a 32768; core.player_values), from seeds START.. (default 700,000; development only).
Recorded at every move: the stage (late = the board holds a 16384 or more), the move values (margin between the best
and second-best legal move), the merged tiles the move creates (256 to 32768), the chosen afterstate's value, the
reward and the score, and how many of the 64 main-tuple reads of the afterstate (8 tuples x 8 symmetries, after the
network's own downgrade) contain the special symbol 15.
Then, from the stored afterstates:
  - cross-stage visitation: weights read by early afterstates, late afterstates, both; the share of late reads landing
    on weights early play also reads (what the late stage inherits);
  - the first 16384: the TD error across the move that makes it (reward + V(new afterstate) - V(previous afterstate));
  - value progression in the late stage: V(afterstate) against the realised rewards to the end of the game, by segment
    (16384 to the last-quarter arrival, to the 32768, after the 32768);
  - greedy against depth 3 agreement on up to AGREE (default 3,000) late boards sampled evenly (core.late_values).
    uv run python experiments/stream-h-split256/anatomy.py CHECKPOINT.npz NAME [GAMES] [START]
Saves experiments/stream-h-split256/anatomy/NAME.npz (per-move arrays) and prints a summary (logs/anatomy-NAME.log)."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.agents.ntuple.search import new_transpositions
from deep_2048.game import bitboard as bb
from experiments.streamb.core import late_values, player_values

MAXM = 80_000


@njit(nogil=True)
def sym15(board, rule, tuples):
    """How many of the 8 x len(tuples) main reads of `board` (after downgrading from 16384 by `rule`) hold symbol 15."""
    d = bb.downgrade(board, 14, False, rule) if bb.max_exponent(board) >= 14 else board
    syms = bb.symmetries(d)
    n = 0
    for s in syms:
        for t in range(tuples.shape[0]):
            for c in range(tuples.shape[1]):
                if bb.get_cell(s, tuples[t, c]) == 15:
                    n += 1
                    break
    return n


@njit(nogil=True)
def count_exp(board, e):
    n = 0
    for i in range(16):
        if bb.get_cell(board, i) == e:
            n += 1
    return n


@njit(nogil=True)
def game(w, l, rule, tuples, rng, stage, maxexp, created, margin, value, reward, score_before, s15, after_out, board_out):
    early, late = new_transpositions(), new_transpositions()
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score, k = 0, 0
    while k < MAXM:
        v = player_values(w, l, w, l, board, 1, early, late)
        best, second = -1, -np.inf
        for a in range(4):
            if not np.isnan(v[a]) and (best < 0 or v[a] > v[best]):
                best = a
        if best < 0:
            break
        for a in range(4):
            if a != best and not np.isnan(v[a]) and v[a] > second:
                second = v[a]
        after, r = bb.move(board, best)
        mask = 0
        for e in range(8, 16):
            if count_exp(after, e) > count_exp(board, e):
                mask |= 1 << (e - 8)
        stage[k] = 1 if bb.max_exponent(board) >= 14 else 0
        maxexp[k] = bb.max_exponent(after)
        created[k] = mask
        margin[k] = v[best] - second if second > -np.inf else np.nan
        value[k] = v[best] - r
        reward[k] = r
        score_before[k] = score
        s15[k] = sym15(after, rule, tuples)
        after_out[k] = after
        board_out[k] = board
        score += r
        k += 1
        board = bb.spawn_tile_seeded(after, rng)
    return k, score


@njit
def mark(l, afters, boards, sel, visited, indices):
    for i in range(afters.size):
        if sel[i]:
            n = fill_indices(l, afters[i], boards[i], indices)
            for j in range(n):
                visited[indices[j]] = True


@njit
def late_reads(l, afters, boards, sel, early_visited, late_visited, indices):
    hit = total = 0
    for i in range(afters.size):
        if sel[i]:
            n = fill_indices(l, afters[i], boards[i], indices)
            for j in range(n):
                total += 1
                hit += early_visited[indices[j]]
                late_visited[indices[j]] = True
    return hit, total


if __name__ == "__main__":
    path, name = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    start = int(sys.argv[4]) if len(sys.argv) > 4 else 700_000
    if start < 210_000 and start + games > 200_000:
        raise SystemExit("seeds 200,000 to 209,999 are the untouched final evaluation seeds")
    agree_n = int(os.environ.get("AGREE", 3000))
    net = NTupleNetwork.load(path)[0]
    w, l = net.weights, net.layout
    rule = int(l.sharing.downgrade_rule)
    tuples = np.array(net.tuples, np.int64)
    began = time.perf_counter()

    def play(seed):
        rng = np.random.default_rng(seed)
        arrs = (np.zeros(MAXM, np.int8), np.zeros(MAXM, np.int8), np.zeros(MAXM, np.int16), np.zeros(MAXM, np.float32), np.zeros(MAXM, np.float32),
                np.zeros(MAXM, np.int32), np.zeros(MAXM, np.int64), np.zeros(MAXM, np.int8), np.zeros(MAXM, np.uint64), np.zeros(MAXM, np.uint64))
        k, score = game(w, l, rule, tuples, rng, *arrs)
        return seed, score, [a[:k].copy() for a in arrs]

    with ThreadPoolExecutor(int(os.environ.get("THREADS", 8))) as pool:
        out = list(pool.map(play, range(start, start + games)))
    keys = ("stage", "maxexp", "created", "margin", "value", "reward", "score_before", "s15", "after", "board")
    D = {k: np.concatenate([o[2][i] for o in out]) for i, k in enumerate(keys)}
    D["game"] = np.concatenate([np.full(len(o[2][0]), j, np.int32) for j, o in enumerate(out)])
    final = np.array([o[1] for o in out], np.int64)
    D["togo"] = (final[D["game"]] - D["score_before"] - D["reward"]).astype(np.float64)  # rewards after this move
    print(f"# {name}: {path} (rule {bb.DOWNGRADE_RULES[rule]}), {games:,} greedy games from seed {start:,}, {len(D['stage']):,} moves "
          f"in {time.perf_counter() - began:,.0f} s; mean score {final.mean():,.0f}")
    st, cr = D["stage"] == 1, D["created"]
    print(f"late moves {st.mean():.1%} of all")

    # symbol 15
    print("\n## Reads holding symbol 15 (of 64 main-tuple reads of the chosen afterstate)")
    for lab, sel in (("early", ~st), ("late", st)):
        x = D["s15"][sel].astype(float)
        print(f"{lab}: mean {x.mean():.2f} reads ({x.mean() / 64:.1%}); afterstates with any {np.mean(x > 0):.1%}")
    seg = np.full(len(st), -1)
    gid = D["game"]

    # merges
    print("\n## Moves that create a tile: count, mean margin (best - second, points), median margin, mean value of the afterstate, by stage")
    print("| Tile | Stage | Moves | Mean margin | Median margin | Margin < 1% of value | Mean value |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for e in range(8, 16):
        hasit = (cr & (1 << (e - 8))) != 0
        for lab, sel in (("early", ~st), ("late", st)):
            s = hasit & sel & ~np.isnan(D["margin"])
            if s.sum() < 20:
                continue
            m = D["margin"][s].astype(float); v = D["value"][s].astype(float)
            print(f"| {1 << e} | {lab} | {s.sum():,} | {m.mean():,.0f} | {np.median(m):,.0f} | {np.mean(m < 0.01 * np.abs(v)):.1%} | {v.mean():,.0f} |")
    for lab, sel in (("early", ~st), ("late", st)):
        s = sel & ~np.isnan(D["margin"])
        m = D["margin"][s].astype(float)
        print(f"| all moves | {lab} | {s.sum():,} | {m.mean():,.0f} | {np.median(m):,.0f} | {np.mean(m < 0.01 * np.abs(D['value'][s])):.1%} | {D['value'][s].mean():,.0f} |")

    # first 16384
    print("\n## The move that makes the first 16384")
    first = []
    for g in range(games):
        idx = np.flatnonzero((gid == g) & ((cr & (1 << 6)) != 0))
        if idx.size and idx[0] > 0:
            i = idx[0]
            first.append((D["value"][i - 1], D["reward"][i], D["value"][i], D["togo"][i], D["togo"][i - 1]))
    if first:
        f = np.array(first, float)
        td = f[:, 1] + f[:, 2] - f[:, 0]
        print(f"{len(f):,} games: V(previous afterstate) {f[:, 0].mean():,.0f} (realised {f[:, 4].mean():,.0f}); reward {f[:, 1].mean():,.0f}; "
              f"V(new afterstate, downgraded) {f[:, 2].mean():,.0f} (realised {f[:, 3].mean():,.0f}); TD error mean {td.mean():+,.0f}, "
              f"mean |TD| {np.abs(td).mean():,.0f}, sd {td.std():,.0f}")

    # late value progression
    print("\n## Late-stage value against realised rewards to go")
    print("| Segment | Moves | Mean V | Mean realised | V - realised | Corr |")
    print("|---|---:|---:|---:|---:|---:|")
    q4 = np.zeros(len(st), bool)
    for e14, e13, e12 in ((14, 13, 12),):
        pass
    # segment by the board's tiles: q4 = holds 16384, 8192, 4096; post32 = holds 32768
    b = D["board"]
    def has(x, e):
        out = np.zeros(x.size, bool)
        for i in range(16):
            out |= ((x >> np.uint64(4 * i)) & np.uint64(15)) == e
        return out
    h15, h14, h13, h12 = has(b, 15), has(b, 14), has(b, 13), has(b, 12)
    reached_q4 = np.zeros(len(st), bool)
    for g in range(games):
        idx = np.flatnonzero(gid == g)
        a = h14[idx] & h13[idx] & h12[idx] & ~h15[idx]
        if a.any():
            reached_q4[idx[np.argmax(a):]] = True
    segs = (("16384 to the last-quarter arrival", st & ~reached_q4 & ~h15), ("last quarter to the 32768", st & reached_q4 & ~h15), ("after the 32768", h15))
    for lab, s in segs:
        if s.sum() < 20:
            continue
        v, gt = D["value"][s].astype(float), D["togo"][s]
        print(f"| {lab} | {s.sum():,} | {v.mean():,.0f} | {gt.mean():,.0f} | {v.mean() - gt.mean():+,.0f} | {np.corrcoef(v, gt)[0, 1]:.3f} |")
    s = ~st
    v, gt = D["value"][s].astype(float), D["togo"][s]
    print(f"| early (below 16384) | {s.sum():,} | {v.mean():,.0f} | {gt.mean():,.0f} | {v.mean() - gt.mean():+,.0f} | {np.corrcoef(v, gt)[0, 1]:.3f} |")

    # cross-stage visitation
    print("\n## Cross-stage weight visitation (weights read when valuing the chosen afterstates)")
    indices = np.zeros(4096, np.int64)
    ev = np.zeros(w.size, np.bool_); lv = np.zeros(w.size, np.bool_)
    mark(l, D["after"], D["board"], ~st, ev, indices)
    hit, total = late_reads(l, D["after"], D["board"], st, ev, lv, indices)
    both = int(np.count_nonzero(ev & lv))
    print(f"weights read: early {int(ev.sum()):,}, late {int(lv.sum()):,}, both {both:,} ({both / max(int(lv.sum()), 1):.1%} of the late-read weights); "
          f"late reads landing on early-read weights {hit / max(total, 1):.1%} of {total:,}")
    del ev, lv

    # greedy vs depth 3
    print("\n## Greedy against depth 3 on late boards (core.late_values, BOUNDARY=1, halved root after a 32768)")
    li = np.flatnonzero(st)
    pick = li[np.linspace(0, li.size - 1, min(agree_n, li.size)).astype(int)] if li.size else li
    same = np.zeros(pick.size, bool); seg_of = np.zeros(pick.size, int)

    def one(i):
        t = new_transpositions()
        v1, v3 = late_values(w, l, D["board"][i], 1, t), late_values(w, l, D["board"][i], 3, new_transpositions())
        a1 = int(np.nanargmax(np.where(np.isnan(v1), -np.inf, v1))); a3 = int(np.nanargmax(np.where(np.isnan(v3), -np.inf, v3)))
        return a1 == a3

    with ThreadPoolExecutor(int(os.environ.get("THREADS", 8))) as pool:
        res = list(pool.map(one, pick))
    same = np.array(res, bool)
    for lab, s in segs:
        m = s[pick]
        if m.sum():
            print(f"{lab}: {same[m].mean():.1%} agree ({m.sum():,} boards)")
    print(f"all late: {same.mean():.1%} agree ({pick.size:,} boards)")
    os.makedirs("experiments/stream-h-split256/anatomy", exist_ok=True)
    np.savez_compressed(f"experiments/stream-h-split256/anatomy/{name}.npz", **{k: v for k, v in D.items() if k not in ("after", "board")},
                        final=final, path=path, start=start, agree_pick=pick, agree_same=same)
    print(f"\nsaved experiments/stream-h-split256/anatomy/{name}.npz in {time.perf_counter() - began:,.0f} s")
