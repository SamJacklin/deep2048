"""Stream B, B4.3: the competing root moves played out, on matched tile streams, by one frozen player.
    uv run python experiments/streamb/rollouts.py ROOTS.npz OUT.npz CONT.npz
ROOTS is roots.py's file. Selection (seeded, SELECT_SEED): in each stage, up to NDIS roots where the networks' depth 3
moves are not all the same (every distinct move is played) and up to NCTL roots where they agree (the agreed move and
the first network's second choice are played); the stratum sizes are saved for reweighting. SOURCES=even|odd|all keeps
the roots of even or odd source seeds only.
Every chosen move is made on the real board (its reward counted once), the tile appears from a generator seeded
[root id, rep] shared by every move of that root, and the player (Main below 16384, CONT after, BOUNDARY=1, halved root
after a 32768) at DEPTH (default 1: greedy screening) carries on:
  roots before the first 32768: to the first 32768 or the end (TO32 convention); `ret` = rewards from the root on plus,
    when the 32768 is made, POST (default 262,827: what split512 seed 42 adds after the first 32768 at depth 3 from the
    benchmark's 2,313 boards). FULL=1 plays these to the end instead, `ret` then being all rewards.
  roots after the 32768: to the end, or MAXMOVES moves (0: none; truncated rows are flagged, no bootstrap).
REPS (default 8), THREADS (default 8)."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.game import bitboard as bb
from deep_2048.agents.ntuple.search import has_two_top_tiles
from experiments.streamb.core import play_on

roots_path, out, cont_path = sys.argv[1:4]
depth, reps, threads = int(os.environ.get("DEPTH", 1)), int(os.environ.get("REPS", 8)), int(os.environ.get("THREADS", 8))
ndis, nctl = int(os.environ.get("NDIS", 150)), int(os.environ.get("NCTL", 40))
post, full, maxmoves = float(os.environ.get("POST", 262827)), "FULL" in os.environ, int(os.environ.get("MAXMOVES", 0))
sources = os.environ.get("SOURCES", "all")
R = np.load(roots_path)
boards, rows, values, seeds = R["boards"], R["rows"], R["values"], R["seeds"]
stage = rows[:, 1].astype(int)
filled = np.where(np.isnan(values), -np.inf, values)
best = filled.argmax(axis=2)  # [root, net]
disagree = (best != best[:, :1]).any(axis=1)
keep = np.ones(len(boards), bool) if sources == "all" else (seeds % 2 == (0 if sources == "even" else 1))

pick = np.random.default_rng(int(os.environ.get("SELECT_SEED", 1)))
chosen, kind, strata = [], [], {}
for s in range(4):
    for dis, cap in ((True, ndis), (False, nctl)):
        pool = np.flatnonzero((stage == s) & (disagree == dis) & keep)
        take = pick.choice(pool, min(cap, len(pool)), replace=False) if len(pool) else pool
        strata[(s, dis)] = (len(pool), len(take))
        chosen += list(take); kind += [dis] * len(take)
tasks = []
for i, dis in zip(chosen, kind):
    if dis:
        actions = sorted(set(best[i]))
    else:
        order = np.argsort(-filled[i, 0])
        actions = [order[0]] + ([order[1]] if np.isfinite(filled[i, 0, order[1]]) else [])
    if len(actions) < 2:
        continue
    for a in actions:
        for r in range(reps):
            tasks.append((i, int(a), r))
print(f"{len(chosen)} roots chosen ({sum(kind)} disagreements), {len(tasks):,} continuations at depth {depth}; strata (stage, disagree): available, chosen = {strata}", flush=True)

main = NTupleNetwork.load("checkpoints/ntuple/small-three-nolate/latest.npz")[0]
cont = NTupleNetwork.load(cont_path)[0]


def run(task):
    i, a, r = task
    board = np.uint64(boards[i])
    after, reward = bb.move(board, a)
    rng = np.random.default_rng([int(i), int(seeds[i]), r, 20261214])
    start = np.uint64(bb.spawn_tile_seeded(np.uint64(after), rng))
    pre32 = stage[i] <= 1
    if (pre32 and not full and bb.max_exponent(np.uint64(after)) >= 15) or has_two_top_tiles(np.uint64(after)):
        # the forced move itself made the milestone (Stream B8.0: play_on tests only after a move of its own; no saved
        # row was affected)
        return i, a, r, reward + (post if pre32 and not full else 0.0), reward, True, 0, 1 if pre32 else 2, start
    score, last, moves, ended = play_on(main.weights, main.layout, cont.weights, cont.layout, start, 0, depth,
                                        pre32 and not full, 0 if pre32 else maxmoves, rng)
    last = np.uint64(last)
    made = bb.max_exponent(last) >= 15 if pre32 else True
    ret = reward + score + (post if pre32 and not full and made else 0.0)
    return i, a, r, ret, reward + score, made, moves, ended, last


began, results = time.perf_counter(), []
with ThreadPoolExecutor(threads) as pool:
    for k, res in enumerate(pool.map(run, tasks, chunksize=4)):
        results.append(res)
        if (k + 1) % 2000 == 0:
            print(f"  {k + 1:,} of {len(tasks):,} in {time.perf_counter() - began:,.0f} s", flush=True)
a = np.array([r[:8] for r in results], float)
np.savez(out, root=a[:, 0].astype(int), action=a[:, 1].astype(int), rep=a[:, 2].astype(int), ret=a[:, 3], rewards=a[:, 4],
         made=a[:, 5].astype(bool), moves=a[:, 6], ended=a[:, 7].astype(int), last=np.array([r[8] for r in results], np.uint64),
         chosen=np.array(chosen), kind=np.array(kind), strata=np.array([[s, d, n, t] for (s, d), (n, t) in strata.items()]),
         depth=depth, reps=reps, post=post, full=full, maxmoves=maxmoves, cont=cont_path, roots=roots_path, sources=sources)
print(f"{out}: {len(tasks):,} continuations in {time.perf_counter() - began:,.0f} s, mean moves {a[:, 6].mean():,.0f}")
