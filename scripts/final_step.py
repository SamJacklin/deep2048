"""The last step before a 32768: does looking further ahead help there?

The 2M network's games that reach 16384 + 8192 + 4096 + 2048 + 1024 fail to add the last 1024 three times in four,
greedy or at depth 3. This harvests the boards where its greedy games first hold those five tiles (from stage 6's dev
first-16384 positions), then plays on from each under several searches with the same spawns, and reports how often each
makes the 32768. No training.

    python scripts/final_step.py        # a few minutes on the M4; writes experiments/final-step/
"""

import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).parent.parent))

from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.agents.ntuple.network import TupleLayout  # noqa: E402
from deep_2048.agents.ntuple.search import _search, new_transpositions, play_from  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

MAIN = Path(os.environ.get("MAIN", "/Users/samjacklin/Documents/deep2048"))
BASE = MAIN / "checkpoints/ntuple/decision-8x6-tc-reset/games_2000000.npz"
OUT = Path("experiments/final-step")
ENTRIES, POSITIONS = 5_000, 600
FIVE_TILES = 16384 + 8192 + 4096 + 2048 + 1024
# (name, depth, probability cutoff): exact searches, then deeper ones that stop expanding unlikely spawns
SEARCHES = (("greedy", 1, 0.0), ("depth 2", 2, 0.0), ("depth 3", 3, 0.0), ("depth 4", 4, 0.0), ("depth 6, cutoff 0.01", 6, 0.01), ("depth 8, cutoff 0.005", 8, 0.005))
POOL = ThreadPoolExecutor(max_workers=os.cpu_count())


@njit(nogil=True)
def big_tiles(board: np.uint64) -> int:
    """The sum of the board's tiles of 1024 and up."""
    total = 0
    for i in range(bb.NUM_CELLS):
        exponent = bb.get_cell(board, i)
        if exponent >= 10:
            total += 1 << exponent
    return total


@njit(nogil=True)
def final_approach(weights: np.ndarray, layout: TupleLayout, start: np.uint64, rng: np.random.Generator) -> tuple[np.uint64, int]:
    """Play greedily on from `start` and return the first board holding the five tiles and the moves it took, or (0, moves)
    if the game ends first."""
    board = np.uint64(start)
    table = new_transpositions()
    moves = 0
    while True:
        if big_tiles(board) >= FIVE_TILES:
            return board, moves
        values = _search(weights, layout, board, 1, 0.0, table)
        best = -1
        for action in range(bb.NUM_ACTIONS):
            if not np.isnan(values[action]) and (best < 0 or values[action] > values[best]):
                best = action
        if best < 0:
            return np.uint64(0), moves
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
        moves += 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    network, _ = NTupleNetwork.load(BASE)
    with open(MAIN / "experiments/late-network/positions.csv") as f:
        rows = [r for r in csv.DictReader(f) if (r["pool"], r["policy"], r["network"]) == ("dev", "greedy", "2m")][:ENTRIES]
    found = list(POOL.map(lambda r: final_approach(network.weights, network.layout, np.uint64(int(r["board"], 16)), np.random.default_rng([int(r["seed"]), 0])), rows))
    reached = [(np.uint64(board), int(r["seed"]), moves) for (board, moves), r in zip(found, rows) if board != 0]
    np.save(OUT / "dev-positions.npy", np.array([b for b, _, _ in reached], dtype=np.uint64))
    lines = [f"{len(reached):,} of {len(rows):,} greedy continuations ({len(reached) / len(rows):.1%}) reach the five tiles, after a median of {int(np.median([m for _, _, m in reached])):,} moves from the first 16384.",
             "", f"Playing on from the first {POSITIONS} of those boards, same spawns for every search:", "",
             "| Search | Makes the 32768 | vs greedy | Score added | Seconds per game |", "|---|---|---|---|---|"]  # fmt: skip
    greedy = None
    for name, depth, cutoff in SEARCHES:
        started = time.monotonic()
        games = list(POOL.map(lambda p: play_from(network.weights, network.layout, p[0], depth, cutoff, np.random.default_rng([p[1], 1])), reached[:POSITIONS]))
        scores, tiles = np.array(games).T
        made = (tiles >= 32768).astype(float)
        greedy = made if greedy is None else greedy
        difference = 100 * (made - greedy)
        versus = "" if name == "greedy" else f"{difference.mean():+.1f} ± {1.96 * difference.std(ddof=1) / np.sqrt(len(difference)):.1f} points"
        lines.append(f"| {name} | {made.mean():.1%} | {versus} | {scores.mean():,.0f} | {(time.monotonic() - started) * (os.cpu_count() or 1) / len(games):.1f} |")
        print(lines[-1], flush=True)
        np.savez(OUT / f"{name.replace(', ', '-').replace(' ', '-')}.npz", scores=scores, tiles=tiles)
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3]))


if __name__ == "__main__":
    main()
