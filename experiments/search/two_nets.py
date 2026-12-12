"""Seeded games by two networks: EARLY chooses the moves until the board holds a 16384, LATE from there on, with
root_down.py's halving at the search root once it holds a 32768. Same seeds as search_games.py, so it is EARLY's game
until the first 16384. From the repository root:
    uv run python experiments/search/two_nets.py EARLY.npz LATE.npz NAME DEPTH GAMES
CHAIN in the environment (default 15: from the first 16384) hands over later: LATE plays only once every tile from
2**CHAIN up to the 16384 is on the board (11 is the last stretch), on the halved root too after a 32768; EARLY searches
the same root until then. START is the first seed (default 0). AFTER=early gives every board holding a 32768 back to EARLY
(on the halved root), to compare the two networks' play after it on the same games. ADV=b scores LATE's moves as EARLY's greedy values plus b times
what LATE's search adds to LATE's own greedy values; MIX=b as (1 - b) of EARLY's greedy values plus b of LATE's searched ones.
PROB=CHECKPOINT.npz gives LATE's boards without a 32768 to a third network trained towards a goal (NTUPLE_GOAL_TILE=32768):
its search values every afterstate holding a 32768 at GOAL (default 10,000,000, the NTUPLE_GOAL_VALUE it was trained with).
POOL=n keeps the board at every n-th of LATE's decisions before the 32768 (up to 64 a game) and ends the game there:
a start pool of the search player's own boards in the 16384 stage, saved as NAME-...-pool.npy.
PREFIX=1 plays EARLY's part only and saves each game at its handover (score, board and the generator's state, or the
game's result if it ended first) as prefix-NAME-dDEPTH-GAMES-fromSTART.pkl; FROM=that file carries those games on. A
whole game and its two halves are the same game move for move, so candidates for LATE need not replay EARLY's part.
FINISHER=PATCH.npz plays LATE with a finisher's patch on it (LATE.npz is then only named; the patch names its base).
DEEP=d,c has LATE search d moves ahead in place of DEPTH once every tile from 2**c up to the 16384 is on the root
(DEEP=4,12: one more move from the 4096 on, the last quarter of the lap).
UNTIL=c stops each game at LATE's first board, before any 32768, holding every tile from 2**c up to the 16384 (UNTIL=12:
the 16384, 8192 and 4096, the start of the lap's last quarter) and saves the games there as arrivals-NAME-dDEPTH-GAMES-
fromSTART.pkl, a file FROM= carries on like a prefix. TO32=1 ends each game at its first 32768: the score to there, for
the share of boards that make it.
A progress line (the games so far, the first seeds) is printed every EVERY seconds (default 120)."""
import hashlib, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import _search, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb


@njit(nogil=True)
def game(w0, lay0, w1, lay1, w2, lay2, goal, depth, chain, after, mode, beta, every, deep, deep_chain, until, to32, board0, score0, stop, rng):
    """(score, max tile) as play_seeded returns them, then the first board holding a 16384 (0 if none), the last board
    and the boards kept for a pool (zeros where none)."""
    kept, decisions = np.zeros(64, np.uint64), 0
    board, score = np.uint64(board0), score0  # a game carried on from its handover, with rng as the first part left it
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)  # play_seeded deals a board and throws it away
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    early, late, handover = new_transpositions(), new_transpositions(), np.uint64(0)
    early1, late1 = new_transpositions(), new_transpositions()  # depth 1 searches keep their own tables
    to_goal = new_transpositions()
    to_goal.goal[0], to_goal.goal[1] = 15, goal
    while True:
        root = board
        if bb.max_exponent(board) >= 15:  # no tile of the missing size is on the board, so the same moves are legal
            missing = bb.largest_gap(board)
            for i in range(16):
                if missing > 0 and bb.get_cell(board, i) > missing:
                    root -= np.uint64(1) << np.uint64(4 * i)
        if bb.max_exponent(root) >= 14 and bb.largest_gap(root) < chain and not (after and bb.max_exponent(board) >= 15):
            if until > 0:
                if bb.max_exponent(board) == 14 and bb.largest_gap(board) < until:
                    return score, 1 << bb.max_exponent(board), board, board, kept
            elif handover == 0:
                handover = board
                if stop:
                    return score, 1 << bb.max_exponent(board), handover, board, kept
            if every > 0:
                if bb.max_exponent(board) >= 15:
                    return score, 1 << bb.max_exponent(board), handover, board, kept
                if decisions % every == 0 and decisions // every < 64:
                    kept[decisions // every] = board
                decisions += 1
            values = _search(w2, lay2, root, depth, 0.0, to_goal) if goal > 0 and bb.max_exponent(board) < 15 else _search(w1, lay1, root, deep if bb.largest_gap(root) < deep_chain else depth, 0.0, late)
            if mode == 1:
                values = _search(w0, lay0, root, 1, 0.0, early1) + beta * (values - _search(w1, lay1, root, 1, 0.0, late1))
            elif mode == 2:
                values = (1 - beta) * _search(w0, lay0, root, 1, 0.0, early1) + beta * values
        else:
            values = _search(w0, lay0, root, depth, 0.0, early)
        best = -1
        for a in range(4):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        if best < 0:
            return score, 1 << bb.max_exponent(board), handover, board, kept
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), handover, board, kept
        if to32 and bb.max_exponent(board) >= 15:
            return score, 1 << bb.max_exponent(board), handover, board, kept


name, depth, games = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
chain, start = int(os.environ.get("CHAIN", 15)), int(os.environ.get("START", 0))
after, every = os.environ.get("AFTER") == "early", int(os.environ.get("POOL", 0))
mode, beta = (1, float(os.environ["ADV"])) if "ADV" in os.environ else (2, float(os.environ["MIX"])) if "MIX" in os.environ else (0, 0.0)
deep, deep_chain = (int(v) for v in os.environ["DEEP"].split(",")) if "DEEP" in os.environ else (depth, 0)
until, to32 = int(os.environ.get("UNTIL", 0)), "TO32" in os.environ
name += (f"-deep{deep}from{deep_chain}" if deep_chain else "") + ("-to32" if to32 else "") + (f"-chain{chain}" if chain != 15 else "") + ("-afterearly" if after else "") + ("", f"-adv{beta:g}", f"-mix{beta:g}")[mode]
if "FINISHER" in os.environ:  # a finisher patch on LATE (scripts/finisher.py): LATE with its own weights in the window before a 32768
    from deep_2048.agents.ntuple.finisher import FinisherNetwork
    l = FinisherNetwork.load(os.environ["FINISHER"])  # in LATE's place and before EARLY: it holds LATE's weights twice
else:
    l = NTupleNetwork.load(sys.argv[2])[0]
e = NTupleNetwork.load(sys.argv[1])[0]
p, goal = (NTupleNetwork.load(os.environ["PROB"])[0], float(os.environ.get("GOAL", 1e7))) if "PROB" in os.environ else (l, 0.0)
name += "-prob" if goal else ""
EVERY = float(os.environ.get("EVERY", 120))  # seconds between progress lines
stop, prefix = "PREFIX" in os.environ or until > 0, pickle.load(open(os.environ["FROM"], "rb"))["games"] if "FROM" in os.environ else None


def play(seed):
    """game()'s result and the generator's state after it."""
    rng, board, score = np.random.default_rng(seed), 0, 0
    if prefix is not None:
        score, tile, board, last, state = prefix[seed]
        if board == 0:  # over before the handover
            return score, tile, 0, last, np.zeros(64, np.uint64), state
        rng.bit_generator.state = state
    return *game(e.weights, e.layout, l.weights, l.layout, p.weights, p.layout, goal, depth, chain, after, mode, beta, every, deep, deep_chain, until, to32, np.uint64(board), score, stop, rng), rng.bit_generator.state


played, began, told = [], time.perf_counter(), time.perf_counter()
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for g in pool.map(play, range(start, start + games)):  # in seed order, so the games so far are the first seeds
        played.append(g)
        if time.perf_counter() - told > EVERY and len(played) < games:
            told, x = time.perf_counter(), np.array([q[:2] for q in played], float)
            print(f"  {len(played):,} of {games:,} games in {told - began:,.0f} s: avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / len(x) ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {(x[:, 1] >= 32768).mean():.1%}", flush=True)
if stop:
    saved = {"early": sys.argv[1], "sha256": hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest(), "depth": depth, "chain": chain,
             "late": sys.argv[2], "late_sha256": hashlib.file_digest(open(sys.argv[2], "rb"), "sha256").hexdigest(), "until": until, "from": os.environ.get("FROM"),
             "games": {seed: (g[0], g[1], g[2], g[3], g[5]) for seed, g in zip(range(start, start + games), played)}}
    pickle.dump(saved, open(f"experiments/paired-games/games/{'arrivals' if until else 'prefix'}-{name}-d{depth}-{games}-from{start}.pkl", "wb"))
    print(f"{name} depth {depth}: {games:,} {'arrivals' if until else 'prefixes'}, {sum(g[2] != 0 for g in played) / games:.1%} reach {'the stopping board' if until else 'the handover'}")
    sys.exit()
x = np.array([g[:2] for g in played], float)
if every:
    kept = np.concatenate([g[4] for g in played])
    np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}-from{start}-pool.npy", kept[kept != 0])
    print(f"{(kept != 0).sum():,} pool boards")
tail = f"-from{start}" if start else ""
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}{tail}-boards.npy", np.array([g[2:4] for g in played], np.uint64))  # handover, last
np.save(f"experiments/paired-games/games/{name}-d{depth}-{games}{tail}.npy", x)
made = x[x[:, 1] >= 32768]
print(f"{name} depth {depth}: {games:,} games, avg {x[:, 0].mean():,.0f} ± {x[:, 0].std(ddof=1) / games ** .5:,.0f}, >=16384 {(x[:, 1] >= 16384).mean():.1%}, >=32768 {len(made) / games:.1%} (mean {made[:, 0].mean():,.0f}), 16384->32768 {len(made) / (x[:, 1] >= 16384).sum():.1%}, two 32768 {(x[:, 1] >= 65536).mean():.1%}")
