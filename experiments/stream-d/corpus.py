"""Stream D's roots: real boards a move was chosen from, with boards later in the same game and an unrelated board.
Two sources, development seeds 400,000 on (no benchmark uses them):
    train   Split512 alone playing greedy whole games on real boards, as it trains
    d3      the reference player (main network to the first 16384, then Split512, BOUNDARY, depth 3)
Parts of the game, by the real board: 0 no 16384 yet; 1 a 16384, before the 8192 and 4096 are both beside it; 2 from
there to the full chain; 3 the full chain 16384 to 1024, before any 32768; 4 a 32768. From the repository root:
    uv run python experiments/stream-d/corpus.py [TRAIN_GAMES] [D3_GAMES] [EACH]      default 120 60 2000
Writes experiments/stream-d/data/roots.npz: roots, source (0 train, 1 d3), part, seed, move number, the boards 1, 4, 16
and 64 moves later in the same game (0 where the game is over) and a board of the same source and part from another game."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import player, ref
from experiments.audit.roots import load
from deep_2048.agents.ntuple.search import has_two_top_tiles
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.game import bitboard as bb

FIRST_SEED, LAGS, PARTS = 400_000, (1, 4, 16, 64), ("before the 16384", "16384, first three quarters", "last quarter before the full chain", "full chain", "after the 32768")


@njit
def part_of(board):
    top, gap = bb.max_exponent(board), bb.largest_gap(board)
    if top >= 15:
        return 4
    if top < 14:
        return 0
    return 1 if gap >= 12 else 2 if gap >= 10 else 3


@njit(nogil=True)
def greedy_trace(w, lay, rng, out):
    """A greedy whole game of one network on real boards, each board a move was chosen from written to out."""
    board, n = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng), 0
    while True:
        after, _, value = _best_move(w, lay, board)
        if value == -np.inf:
            return n
        out[n] = board
        n += 1
        board = bb.spawn_tile_seeded(after, rng)
        if has_two_top_tiles(board):
            return n


if __name__ == "__main__":
    train_games, d3_games, each = (int(v) for v in (sys.argv[1:4] + ["120", "60", "2000"][len(sys.argv) - 1:]))
    e, a = load()
    greedy_trace(a.weights, a.layout, np.random.default_rng(0), np.zeros(200_000, np.uint64))

    def train(seed):
        out = np.zeros(200_000, np.uint64)
        return out[: greedy_trace(a.weights, a.layout, np.random.default_rng(seed), out)].copy()

    def d3(seed):
        out, stages = np.zeros(200_000, np.uint64), np.zeros(200_000, np.int64)
        n = player.game(e.weights, e.layout, a.weights, a.layout, 0, 3, False, np.uint64(0), 0, np.random.default_rng(seed), out, stages)[4]
        return out[:n].copy()

    rng, kept = np.random.default_rng(2026), []
    for source, (play, games) in enumerate(((train, train_games), (d3, d3_games))):
        began = time.perf_counter()
        with ThreadPoolExecutor() as pool:
            traces = list(pool.map(play, range(FIRST_SEED, FIRST_SEED + games)))
        boards = np.concatenate(traces)
        game = np.concatenate([np.full(len(t), g) for g, t in enumerate(traces)])
        move = np.concatenate([np.arange(len(t)) for t in traces])
        parts = np.array([part_of(b) for b in boards])
        print(f"source {source}: {games} games, {len(boards):,} boards in {time.perf_counter() - began:,.0f} s", flush=True)
        for part in range(5):
            at = np.flatnonzero(parts == part)
            if source == 1 and part == 0:
                continue  # the main network plays these, not Split512
            chosen = rng.choice(at, min(each, len(at)), replace=False)
            later = np.zeros((len(chosen), len(LAGS)), np.uint64)
            for k, lag in enumerate(LAGS):
                ok = (chosen + lag < len(boards)) & (game[np.minimum(chosen + lag, len(boards) - 1)] == game[chosen])
                later[ok, k] = boards[chosen[ok] + lag]
            other = np.array([rng.choice(at[game[at] != game[c]]) for c in chosen])
            kept.append((boards[chosen], np.full(len(chosen), source), np.full(len(chosen), part), FIRST_SEED + game[chosen], move[chosen], later, boards[other]))
            print(f"  {PARTS[part]}: {len(at):,} boards in {len(np.unique(game[at]))} games, {len(chosen):,} kept", flush=True)
    names = ("roots", "source", "part", "seed", "move", "later", "other")
    np.savez_compressed("experiments/stream-d/data/roots.npz", **{n: np.concatenate([k[i] for k in kept]) for i, n in enumerate(names)})
