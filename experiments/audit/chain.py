"""The last-stretch benchmark's boards. Carries the reference player's own games on from the second quarter set's
arrivals (development seeds 300,000 on: the main network to the first 16384, then Split512, depth 3) and saves each at
two stops on the way to the end of the game:
    chain      the first board, before any 32768, holding the 16384, 8192, 4096, 2048 and 1024
    chain512   the first board from there on that holds a 512 as well (the same board if it already does)
From the repository root:
    uv run python experiments/audit/chain.py [GAMES]        default every seed of the arrivals file (4,000)
Writes, in experiments/paired-games/games/:
    arrivals-chain-split512-d3-GAMES-from300000.pkl, arrivals-chain512-split512-d3-GAMES-from300000.pkl
        each game at the stop (score, largest tile, board, board, generator's state), or its result with board 0 if it
        ended first: the files dual.py, two_nets.py and bench.py carry on with FROM=
    chain-split512-d3-GAMES-from300000-reference.pkl
        every game's score, board, moves since the arrival and generator's state at each stop and at its first 32768,
        and its result
The search is dual.py's own (ref.py), a game is stopped by returning to Python for the generator's state and carried on
from there, and the scores and last boards at the first 32768 are checked against dual.py's saved games from the same
arrivals."""
import hashlib, os, pickle, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb

OVER, STOP, MADE32, TWO32 = 0, 1, 2, 3
STOPS = (("chain", 10), ("chain512", 9))
SAVED = "q4b-split512-beta0-boundary-to32-d3-4000-from300000"
DEAD_BOARD = np.uint64(0x1212212112122121)
sha = lambda path: hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
stop_file = lambda name, games: f"{ref.GAMES}arrivals-{name}-split512-d3-{games}-from300000.pkl"
reference_file = lambda games: f"{ref.GAMES}chain-split512-d3-{games}-from300000-reference.pkl"
_dual = ref.dual


@njit(nogil=True)
def leg(w0, lay0, wa, la, depth, until, to32, board0, score0, rng):
    """dual.py's game with BETA=0 and BOUNDARY from a board to its next stop: (score, board, moves, why). `until` stops
    at the first board, before any 32768, holding every tile from 2**until to the 16384 (0: no such stop); `to32` at
    the first 32768."""
    board, score, moves = np.uint64(board0), score0, 0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, late = new_transpositions(), new_transpositions()
    while True:
        top = bb.max_exponent(board)
        if until > 0 and top == 14 and bb.largest_gap(board) < until:
            return score, board, moves, STOP
        root = board
        if top >= 15:
            missing = bb.largest_gap(board)
            for i in range(16):
                if missing > 0 and bb.get_cell(board, i) > missing:
                    root -= np.uint64(1) << np.uint64(4 * i)
        if bb.max_exponent(root) >= 14:
            values = _dual(wa, la, wa, la, 0.0, 1 if top == 14 else 0, 1.0, 0.0, root, depth, late)
        else:
            values = _search(w0, lay0, root, depth, 0.0, early)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, board, moves, OVER
        board, reward = bb.move(board, best)
        score += reward
        moves += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, moves, TWO32
        if to32 and bb.max_exponent(board) >= 15:
            return score, board, moves, MADE32


def largest(board, why):
    return 1 << (bb.MAX_EXPONENT + 1) if why == TWO32 else 1 << bb.max_exponent(np.uint64(board))


def play(e, a, seed, arrival):
    """One game from its arrival to its end: a dict of (score, board, moves since the arrival, generator's state) at
    each stop it reaches and at its first 32768, with `to32` and `end` as (score, largest tile, last board, moves)."""
    score, tile, board, last, state = arrival
    game = {"arrival": (score, board, 0, state)}
    if board == 0:
        game["arrival"], game["to32"], game["end"] = None, (score, tile, last, 0), (score, tile, last, 0)
        return game
    rng, moves = np.random.default_rng(seed), 0
    rng.bit_generator.state = state
    for name, until, to32 in (*((name, until, True) for name, until in STOPS), ("first32", 0, True), ("end", 0, False)):
        score, board, n, why = leg(e.weights, e.layout, a.weights, a.layout, 3, until, to32, np.uint64(board), score, rng)
        score, board, moves = int(score), int(board), moves + n
        if why in (OVER, TWO32):
            result = score, largest(board, why), board, moves
            game.setdefault("to32", result)
            game["end"] = result
            return game
        if why == MADE32:
            game["first32"], game["to32"] = (score, board, moves, rng.bit_generator.state), (score, largest(board, why), board, moves)
        elif name != "first32":
            game[name] = score, board, moves, rng.bit_generator.state
    raise AssertionError("a game outlived its last leg")


if __name__ == "__main__":
    source = pickle.load(open(ref.QUARTER_B, "rb"))
    arrivals = source["games"]
    seeds = sorted(arrivals)[: int(sys.argv[1]) if len(sys.argv) > 1 else len(arrivals)]
    assert seeds[0] >= 300_000, "development seeds only"
    e, a = NTupleNetwork.load(ref.MAIN)[0], NTupleNetwork.load(ref.SPLIT512)[0]
    leg(e.weights, e.layout, a.weights, a.layout, 3, 0, False, DEAD_BOARD, 0, np.random.default_rng(0))
    print(f"{len(seeds):,} games from {ref.QUARTER_B}, seeds {seeds[0]:,} to {seeds[-1]:,}, {sum(arrivals[s][2] != 0 for s in seeds):,} arrivals", flush=True)

    played, began, told = [], time.perf_counter(), time.perf_counter()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for g in pool.map(lambda s: play(e, a, s, arrivals[s]), seeds):
            played.append(g)
            if time.perf_counter() - told > 120 and len(played) < len(seeds):
                told = time.perf_counter()
                at = [g for g in played if "chain" in g]
                made = np.mean([g["to32"][1] >= 32768 for g in at])
                added = np.mean([g["end"][0] - g["chain"][0] for g in at])
                print(f"  {len(played):,} of {len(seeds):,} games in {told - began:,.0f} s: {len(at):,} reach the full chain, {made:.1%} of them make the 32768, {added:,.0f} added from there to the end", flush=True)
    seconds = time.perf_counter() - began
    games = dict(zip(seeds, played))

    facts = {"early": ref.MAIN, "sha256": sha(ref.MAIN), "depth": 3, "chain": 15, "late": ref.SPLIT512, "late_sha256": sha(ref.SPLIT512),
             "from": ref.QUARTER_B, "from_sha256": sha(ref.QUARTER_B), "seeds": (seeds[0], seeds[-1]),
             "player": "experiments/search/dual.py: EARLY to the first 16384, then LATE alone (BETA=0) with BOUNDARY=1, no HANDOVER or OWN, depth 3, cutoff 0",
             "dual_sha256": sha("experiments/search/dual.py"), "generated_by": "experiments/audit/chain.py",
             "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "generated": datetime.now().isoformat(timespec="seconds"),
             "seconds": round(seconds)}
    for name, until in STOPS:
        stop = {s: (g[name][0], 16384, g[name][1], g[name][1], g[name][3]) if name in g else (g["to32"][0], g["to32"][1], 0, g["to32"][2], None) for s, g in games.items()}
        what = "the first board, before any 32768, holding every tile from 2**until to the 16384" + (" at or after the first holding them from 2**10" if until == 9 else "")
        pickle.dump({**facts, "until": until, "stop": what, "games": stop}, open(stop_file(name, len(seeds)), "wb"))
    pickle.dump({**facts, "stops": dict(STOPS), "games": games}, open(reference_file(len(seeds)), "wb"))

    n = len(seeds)
    to32 = np.array([g["to32"][:2] for g in played], float)
    last = np.array([g["to32"][2] for g in played], np.uint64)
    saved, saved_last = np.load(f"{ref.GAMES}{SAVED}.npy")[:n], np.load(f"{ref.GAMES}{SAVED}-boards.npy")[:n, 1]
    print(f"{n:,} games in {seconds:,.0f} s")
    print(f"against dual.py's saved games from the same arrivals ({SAVED}.npy): score and largest tile at the first 32768 or the end before it the same in {int((to32 == saved).all(axis=1).sum()):,} of {n:,}, last board the same in {int((last == saved_last).sum()):,} of {n:,}")
    for name, _ in STOPS:
        print(f"{name}: {sum(name in g for g in played):,} boards saved in {stop_file(name, n)}")
