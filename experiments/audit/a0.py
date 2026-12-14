"""A0: the reference player frozen and checked. Hashes and layouts of the two checkpoints, the provenance of the cached
prefixes and benchmark files, the benchmark figures recomputed from the files, and saved games replayed. From the
repository root:
    uv run python experiments/audit/a0.py [WHOLE] [QUARTER] [POST32]      games replayed of each kind (default 20 200 100)"""
import hashlib, json, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, ".")
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.game import bitboard as bb

se = lambda v: v.std(ddof=1) / len(v) ** .5
sha = lambda path: hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()


def describe(path):
    z = np.load(path, allow_pickle=True)
    print(f"{path}\n  sha256 {sha(path)}\n  weights {len(z['weights']):,}  features {z['features']}\n  metadata {z['metadata']}")


def replay(prefix, seeds, to32):
    def play(seed):
        score, tile, board, last, state = prefix[seed]
        if board == 0:
            return score, tile, 0, last
        rng = np.random.default_rng(seed)
        if state is not None:
            rng.bit_generator.state = state
        return ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, to32, True, 1.0, 0.0, False, False, np.uint64(board), score, rng)
    with ThreadPoolExecutor() as pool:
        return np.array([g[:2] for g in pool.map(play, seeds)], float)


if __name__ == "__main__":
    whole, quarter, post = (int(v) for v in (sys.argv[1:4] + ["20", "200", "100"][len(sys.argv) - 1:]))
    print("== checkpoints")
    for path in (ref.MAIN, ref.SPLIT512):
        describe(path)
    hashes = {ref.MAIN: sha(ref.MAIN), ref.SPLIT512: sha(ref.SPLIT512)}
    print("== cached prefixes and arrivals")
    for path in (ref.PREFIX, ref.QUARTER, ref.QUARTER_B):
        saved = pickle.load(open(path, "rb"))
        facts = {k: v for k, v in saved.items() if k != "games"}
        ok = [facts.get("sha256") == hashes.get(facts.get("early")), facts.get("late_sha256") == hashes.get(facts.get("late"))]
        print(f"{path}\n  {json.dumps(facts)}\n  early checkpoint is the reference main network, unchanged: {ok[0]}; late checkpoint is the reference split512, unchanged: {ok[1]}")
    saved = pickle.load(open(ref.POST32, "rb"))
    print(f"{ref.POST32}\n  source {saved['source']}")

    print("== benchmark figures from the files")
    for arrivals, games in ((ref.QUARTER, "q4-split512-beta0-boundary-to32-d3-4000.npy"), (ref.QUARTER_B, "q4b-split512-beta0-boundary-to32-d3-4000-from300000.npy")):
        g = pickle.load(open(arrivals, "rb"))["games"]
        seeds = sorted(g)
        arrived = np.array([g[s][2] != 0 for s in seeds])
        x = np.load(ref.GAMES + games)
        made = (x[arrived, 1] >= 32768).astype(float)
        print(f"{games}: {arrived.sum():,} arrivals of {len(seeds):,}, makes the 32768 {made.mean():.1%} ± {se(made):.1%}")
    g = pickle.load(open(ref.POST32, "rb"))["games"]
    at = np.array([g[i][2] != 0 for i in sorted(g)])
    x = np.load(ref.GAMES + "post32-split512-beta0-boundary-d3-4000.npy")
    added = x[at, 0] - np.array([g[i][0] for i in sorted(g)], float)[at]
    print(f"post32-split512-beta0-boundary-d3-4000.npy: {at.sum():,} boards at the first 32768, added after it {added.mean():,.0f} ± {se(added):,.0f}")

    print("== saved games replayed with the reference configuration (main to the first 16384, split512, BOUNDARY, depth 3)")
    e, a = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]
    # Compiled once here: threads that first call a recursive jitted function together can abort on an unresolved symbol
    ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, False, True, 1.0, 0.0, False, False, np.uint64(0x1212212112122121), 0, np.random.default_rng(0))
    began = time.perf_counter()
    def play_whole(seed):
        return ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, False, True, 1.0, 0.0, False, False, np.uint64(0), 0, np.random.default_rng(seed))
    with ThreadPoolExecutor() as pool:
        played = list(pool.map(play_whole, range(whole)))
    x, boards = np.array([g[:2] for g in played], float), np.array([g[2] for g in played], np.uint64)
    saved_x = np.load(ref.GAMES + "two-three-split512-beta0-boundary-d3-2000.npy")[:whole]
    prefix = pickle.load(open(ref.PREFIX, "rb"))["games"]
    handover_same = sum(int(boards[s]) == int(prefix[s][2]) for s in range(whole))
    print(f"whole games, seeds 0 to {whole - 1}: {int((x == saved_x).all(axis=1).sum())} of {whole} score and largest tile as saved, {handover_same} of {whole} handover boards as the cached prefix, {time.perf_counter() - began:,.0f} s")

    for label, path, games, to32 in (("quarter", ref.QUARTER, "q4-split512-beta0-boundary-to32-d3-4000.npy", True), ("second quarter set", ref.QUARTER_B, "q4b-split512-beta0-boundary-to32-d3-4000-from300000.npy", True), ("after the 32768", ref.POST32, "post32-split512-beta0-boundary-d3-4000.npy", False)):
        began = time.perf_counter()
        g = pickle.load(open(path, "rb"))["games"]
        seeds = sorted(g)[: post if label == "after the 32768" else quarter]
        x = replay(g, seeds, to32)
        saved_x = np.load(ref.GAMES + games)[: len(seeds)]
        carried = sum(g[s][2] != 0 for s in seeds)
        print(f"{label}, first {len(seeds)} seeds ({carried} carried on): {int((x == saved_x).all(axis=1).sum())} of {len(seeds)} as saved, {time.perf_counter() - began:,.0f} s")
