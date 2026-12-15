"""Stream J, J1.2: decision boards for the table diagnostics, from five kinds of play, labelled by part of the game
and split by source game into a selection half (even seeds) and a confirmation half (odd seeds).
    ref-d1        the reference player (main network to the first 16384, the mature Split512 after), greedy
    ref-d3        the same at full-width depth 3, a bounded number of whole games
    split512-d1   the mature Split512 alone, greedy: Stream E's saved sample (e1-split512.npz, seeds 500,000 on)
    control-500k  Stream F's fresh control at 500,000 games, alone, greedy
    control-1M    the same at 1,000,000 games
New games use development seeds 700,000 on (no benchmark or earlier stream uses them; never the final range).
A board's part of the game, the first that applies: after the 32768; the 20 decisions before the first 32768; a
16384 with every size down to the 1024 and a 512 (chain512) or without one (full chain); a 16384 by quarter of the
way to the 32768 (the sum of its tiles); an 8192; a 2048 or 4096; smaller. Early boards are far more numerous than
late ones, so each part is sampled to the same size where it has that many (PER, per source and half) and the count
of every board played is kept beside it for weighting.
From the repository root:    uv run python experiments/stream-j/j1_data.py [THREADS]
Writes experiments/stream-j/data/j1-boards.npz and prints the sample sizes."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
from e1 import trace_game
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.game import bitboard as bb

PARTS = ("below 2048", "2048 or 4096", "8192", "16384, quarter 1", "16384, quarter 2", "16384, quarter 3", "16384, quarter 4", "full chain", "chain512",
         "20 moves before the 32768", "after the 32768")
SOURCES = ("ref-d1", "ref-d3", "split512-d1", "control-500k", "control-1M")
FIRST, PER, ROOM, BEFORE = 700_000, 4000, 250_000, 20
GAMES = {"ref-d1": 400, "ref-d3": 64, "control-500k": 300, "control-1M": 300}
CONTROL = "checkpoints/ntuple/stream-f-control-split512-seed42/games_%d.npz"


@njit
def parts_of(boards, out):
    """Each board's part of the game, as it lies in one game's sequence of decision boards."""
    first32 = len(boards)
    for i in range(len(boards)):
        if bb.max_exponent(boards[i]) >= 15:
            first32 = i
            break
    for i in range(len(boards)):
        top, total, present = bb.max_exponent(boards[i]), 0, 0
        for c in range(16):
            e = bb.get_cell(boards[i], c)
            present |= 1 << e
            total += (1 << e) if e else 0
        if top >= 15:
            out[i] = 10
        elif first32 < len(boards) and i >= first32 - BEFORE:
            out[i] = 9
        elif top == 14:
            if present & 0x3C00 == 0x3C00:
                out[i] = 8 if present & (1 << 9) else 7
            else:
                out[i] = 3 + min((total - 16384) * 4 // 16384, 3)
        else:
            out[i] = 2 if top == 13 else 1 if top >= 11 else 0


def gather(name, games, play):
    """Play the games and return (boards, seed, move, part, the game's score and largest tile) for every decision."""
    began = time.perf_counter()
    out, done = [], 0
    with ThreadPoolExecutor(THREADS) as pool:
        for seed, (boards, score, top) in zip(range(FIRST, FIRST + games), pool.map(play, range(FIRST, FIRST + games))):
            part = np.zeros(len(boards), np.int8)
            parts_of(boards, part)
            out.append((boards, np.full(len(boards), seed, np.int32), np.arange(len(boards), dtype=np.int32), part, np.full(len(boards), score, np.int64), np.full(len(boards), top, np.int32)))
            done += 1
            if done % max(games // 8, 1) == 0:
                print(f"  {name}: {done} of {games} games in {time.perf_counter() - began:,.0f} s", flush=True)
    return [np.concatenate([g[k] for g in out]) for k in range(6)]


if __name__ == "__main__":
    THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    main, split = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]

    def reference(depth):
        def play(seed):
            trace, stages = np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.int64)
            score, top, _, _, n = player.game(main.weights, main.layout, split.weights, split.layout, 0, depth, False, np.uint64(0), 0, np.random.default_rng(seed), trace, stages)
            return trace[:n].copy(), score, top
        return play

    def alone(network):
        def play(seed):
            room = (np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.uint64), np.zeros(ROOM, np.float32), np.zeros(ROOM, np.int32))
            n = trace_game(network.weights, network.layout, np.random.default_rng(seed), *room)
            return room[0][:n].copy(), int(room[3][:n].astype(np.int64).sum()), 1 << int(bb.max_exponent(room[1][n - 1]))
        return play

    kept, totals = [], np.zeros((len(SOURCES), 2, len(PARTS)), np.int64)
    for s, source in enumerate(SOURCES):
        if source == "split512-d1":
            z = np.load("experiments/stream-e/data/e1-split512.npz")
            order = np.lexsort((z["move"], z["game"]))
            boards, seed, move = z["states"][order], (z["game"][order] + int(z["first_seed"])).astype(np.int32), z["move"][order]
            # the saved sample is 300 boards a game: the parts are told from the sampled boards in their order, and the
            # 20 decisions before the 32768 can't be told apart, so this source has none
            part = np.zeros(len(boards), np.int8)
            top = np.zeros(len(boards), np.int32)
            edges = np.flatnonzero(np.diff(seed, prepend=-1, append=-1))
            for a, b in zip(edges[:-1], edges[1:]):
                p = np.zeros(b - a, np.int8)
                parts_of(boards[a:b], p)
                for i in np.flatnonzero(p == 9):
                    total = sum((1 << int(bb.get_cell(boards[a + i], c))) for c in range(16) if bb.get_cell(boards[a + i], c))
                    full = all(any(int(bb.get_cell(boards[a + i], c)) == e for c in range(16)) for e in (10, 11, 12, 13))
                    has512 = any(int(bb.get_cell(boards[a + i], c)) == 9 for c in range(16))
                    p[i] = (8 if has512 else 7) if full else 3 + min((total - 16384) * 4 // 16384, 3)
                part[a:b] = p
                top[a:b] = 1 << max(int(bb.max_exponent(x)) for x in boards[a:b][-3:])
            score = z["scores"][z["game"][order]]
        else:
            if source.startswith("ref"):
                play = reference(1 if source == "ref-d1" else 3)
            else:
                play = alone(NTupleNetwork.load(CONTROL % (500_000 if source == "control-500k" else 1_000_000))[0])
            play(0)
            boards, seed, move, part, score, top = gather(source, GAMES[source], play)
        half = (seed % 2).astype(np.int8)
        rng = np.random.default_rng(s)
        for h in range(2):
            for p in range(len(PARTS)):
                at = np.flatnonzero((half == h) & (part == p))
                totals[s, h, p] = len(at)
                at = np.sort(rng.choice(at, min(PER, len(at)), replace=False))
                kept.append((boards[at], np.full(len(at), s, np.int8), np.full(len(at), h, np.int8), np.full(len(at), p, np.int8), seed[at], move[at], score[at], top[at]))
        print(f"{source}: {len(np.unique(seed)):,} games, {len(boards):,} boards; mean score {np.mean([score[seed == g][0] for g in np.unique(seed)]):,.0f}", flush=True)
    names = ("boards", "source", "half", "part", "seed", "move", "score", "top")
    data = {n: np.concatenate([k[i] for k in kept]) for i, n in enumerate(names)}
    np.savez_compressed("experiments/stream-j/data/j1-boards.npz", **data, totals=totals, parts=np.array(PARTS), sources=np.array(SOURCES))
    print(f"\n{len(data['boards']):,} boards kept. Boards played (selection half + confirmation half) and kept, by source and part of the game:")
    print("| Part of the game | " + " | ".join(SOURCES) + " |\n|---|" + "---:|" * len(SOURCES))
    for p, label in enumerate(PARTS):
        cells = []
        for s in range(len(SOURCES)):
            n = int(((data["source"] == s) & (data["part"] == p)).sum())
            cells.append(f"{totals[s, 0, p]:,} + {totals[s, 1, p]:,}, kept {n:,}")
        print(f"| {label} | " + " | ".join(cells) + " |")
