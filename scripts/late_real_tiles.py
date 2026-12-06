"""Does the late game learn better from the real tiles? Stage 6's from-scratch arm, without the halving.

Stage 6 trained a second network for boards holding a 16384, from genuine first-16384 positions, behind the frozen 2M
network. It still read those boards with their big tiles halved, as the 2M network does. Here the second network reads
the real tiles of a 16384-stage board, and halves only boards holding a 32768 (so that stage can still borrow from the
16384 stage, as Guei's play-time downgrading does). Everything else is stage 6's scratch arm at 0.02: the same 100,000
training positions, temporal coherence, 8 threads, and the same dev positions, spawns and seeds for evaluation, so
every number pairs with stage 6's stored ones. If halving is what caps 32768 conversion, this arm should climb past
where the halved one flattened; if experience is, it should flatten at the same level or below.

    caffeinate -i python scripts/late_real_tiles.py        # trains to TARGET (default 3M continuations), evaluating every 100k
    python scripts/watch_late_real.py                      # live chart against stage 6's arms and the 2M network

The layout halves by the afterstate but picks the stage by the board moved from. So with halving from 32768 the frozen
first stage would read the move that makes the first 16384 from real-tile weights it never trained. Training and
continuations never meet that (every board in them holds a 16384). Whole games are played by the 2M network until the
board first holds a 16384 and by this network from there, which for greedy play is exactly what a stage-aware layout
would do; whole games at depth 3 would need that layout, and aren't played.
"""

import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).parent.parent))

from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.agents.ntuple.models import CheckpointMetadata  # noqa: E402
from deep_2048.agents.ntuple.network import TupleLayout, evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import play_from  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

SMOKE = bool(os.environ.get("LATE_SMOKE"))
MAIN = Path(os.environ.get("MAIN", "/Users/samjacklin/Documents/deep2048"))
BASE = MAIN / "checkpoints/ntuple/decision-8x6-tc-reset/games_2000000.npz"
STAGE6 = MAIN / "experiments/late-network"
RUN = "smoke-late-real-tiles" if SMOKE else "late-real-tiles"
OUT, CHECKPOINTS = Path("experiments") / RUN, Path("checkpoints/ntuple") / RUN
RATE = 0.02
STEP, TARGET, DEPTH3_EVERY = (500, 1_000, 1_000) if SMOKE else (100_000, int(os.environ.get("TARGET", 3_000_000)), 500_000)
# Stage 6's evaluation: 2 greedy continuations from each of 5,000 dev positions, depth 3 from the first 1,000, whole games on these seeds
POSITIONS, DEPTH3_POSITIONS, FULL_SEEDS = (40, 10, range(10_000, 10_020)) if SMOKE else (5_000, 1_000, range(10_000, 11_000))
MIN_FREE_GB = 5
POOL = ThreadPoolExecutor(max_workers=os.cpu_count())


@njit(nogil=True)
def play_whole(early: np.ndarray, early_layout: TupleLayout, late: np.ndarray, late_layout: TupleLayout, rng: np.random.Generator) -> tuple[int, int]:
    """A seeded greedy game, as search.play_seeded deals it: `early` plays until the board first holds a 16384, then
    `late` plays on from there. Returns (score, max tile)."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    score = 0
    while bb.max_exponent(board) < 14:
        best_value, best_afterstate, best_reward = -np.inf, board, 0
        for action in range(bb.NUM_ACTIONS):
            afterstate, reward = bb.move(board, action)
            if afterstate == board:
                continue
            value = reward + evaluate(early, early_layout, afterstate, board)
            if value > best_value:
                best_value, best_afterstate, best_reward = value, afterstate, reward
        if best_value == -np.inf:
            return score, 1 << bb.max_exponent(board)
        score += best_reward
        board = bb.spawn_tile_seeded(best_afterstate, rng)
    added, tile = play_from(late, late_layout, board, 1, 0.0, rng)
    return score + added, tile


def dev_positions() -> list[tuple[np.uint64, int]]:
    """Stage 6's dev first-16384 boards from the 2M network's greedy games, as (board, source game's seed)."""
    with open(STAGE6 / "positions.csv") as f:
        rows = [r for r in csv.DictReader(f) if (r["pool"], r["policy"], r["network"]) == ("dev", "greedy", "2m")]
    return [(np.uint64(int(r["board"], 16)), int(r["seed"])) for r in rows[:POSITIONS]]


def continuations(network: NTupleNetwork, positions: list[tuple[np.uint64, int]], n: int, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Play on from each position n times with stage 6's spawns: (score added, max tile), each positions x n."""
    jobs = [(board, seed, j) for board, seed in positions for j in range(n)]
    games = list(POOL.map(lambda job: play_from(network.weights, network.layout, job[0], depth, 0.0, np.random.default_rng([job[1], job[2]])), jobs))
    scores, tiles = np.array(games, dtype=np.int64).reshape(len(positions), n, 2).transpose(2, 0, 1)
    return scores, tiles


def whole_games(base: NTupleNetwork, network: NTupleNetwork) -> tuple[np.ndarray, np.ndarray]:
    games = list(POOL.map(lambda seed: play_whole(base.weights, base.layout, network.weights, network.layout, np.random.default_rng(seed)), FULL_SEEDS))
    scores, tiles = np.array(games).T
    return scores, tiles


def build_and_check(base: NTupleNetwork) -> Path:
    """Save the start (the 2M network's table, then an empty second one read from real tiles) and check the evaluation
    reproduces stage 6's stored control before anything is trained."""
    start = CHECKPOINTS / "start.npz"
    if start.exists():
        return start
    n = base.weights.size
    network = NTupleNetwork(base.tuples, np.concatenate([base.weights, np.zeros(n, np.float32)]), downgrade_tile=32768, stage_tile=16384)
    positions = dev_positions()
    scores, tiles = continuations(base, positions, 2, 1)
    full_scores, full_tiles = whole_games(base, base)
    if not SMOKE:
        control = np.load(STAGE6 / "evaluations/control.npz")
        assert np.array_equal(scores, control["greedy_greedy_2m_scores"]) and np.array_equal(tiles, control["greedy_greedy_2m_tiles"]), "continuations differ from stage 6's control"
        assert np.array_equal(full_scores, control["greedy_full_scores"]) and np.array_equal(full_tiles, control["greedy_full_tiles"]), "whole games differ from stage 6's control"
    # An untrained second table values every late afterstate at 0, read from the real tiles and never from the first table
    late_board = positions[0][0]
    assert all(evaluate(network.weights, network.layout, np.uint64(bb.move(late_board, a)[0]), late_board) == 0.0 for a in range(bb.NUM_ACTIONS))
    network.save(start, CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.0, temporal_coherence=True))
    print(f"{time.strftime('%H:%M')} start saved; the 2M network's continuations ({scores.mean():,.0f} added, {np.mean(tiles >= 32768):.1%} make 32768) and whole games "
          f"({full_scores.mean():,.0f}) match stage 6's control", flush=True)
    return start


def games_in(path: Path) -> int:
    with np.load(path) as data:
        return CheckpointMetadata.model_validate_json(str(data["metadata"])).games_played


def train_to(stop: int, start: Path) -> Path:
    latest = CHECKPOINTS / "latest.npz"
    resume = latest if latest.exists() else start
    if games_in(resume) >= stop:
        return resume
    free = shutil.disk_usage(".").free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"Only {free:.1f} GB free: stopping before training to {stop:,}")
    recipe = {"NTUPLE_NETWORK": "8x6", "NTUPLE_LEARNING_RATE": str(RATE), "NTUPLE_TEMPORAL_COHERENCE": "true", "NTUPLE_DOWNGRADE_TILE": "32768",
              "NTUPLE_STAGE_TILE": "16384", "NTUPLE_START_POOL": str(STAGE6 / "train-pool.npy"), "NTUPLE_LATE_START_FRACTION": "0", "NTUPLE_THREADS": "8",
              "NTUPLE_THREADS_AFTER": "0", "NTUPLE_CHECKPOINT_EVERY": "1000000000", "NTUPLE_LOG_EVERY": "100" if SMOKE else "1000", "PYTHONPATH": str(Path.cwd())}  # fmt: skip
    command = [sys.executable, "-u", "scripts/train_ntuple.py", "--run", RUN, "--resume", str(resume), "--games", str(stop)]
    with open(OUT / "train.log", "a") as log:
        subprocess.run(command, env=os.environ | recipe, stdout=log, stderr=subprocess.STDOUT, check=True)
    return latest


def evaluate_stop(stop: int, path: Path, base: NTupleNetwork) -> None:
    out_path = OUT / "evaluations" / f"{stop}.npz"
    if out_path.exists():
        return
    network, metadata = NTupleNetwork.load(path)
    assert np.array_equal(network.weights[: base.weights.size], base.weights), "the frozen first table has changed"
    positions = dev_positions()
    scores, tiles = continuations(network, positions, 2, 1)
    full_scores, full_tiles = whole_games(base, network)
    out = {"games": stop, "moves_played": metadata.moves_played, "scores": scores, "tiles": tiles, "full_scores": full_scores, "full_tiles": full_tiles}
    line = f"{time.strftime('%H:%M')} {stop:,}: greedy continuations add {scores.mean():,.0f}, {np.mean(tiles >= 32768):.1%} make 32768; whole greedy games {full_scores.mean():,.0f}"
    if stop % DEPTH3_EVERY == 0:
        out["depth3_scores"], out["depth3_tiles"] = continuations(network, positions[:DEPTH3_POSITIONS], 1, 3)
        line += f"; depth-3 continuations add {out['depth3_scores'].mean():,.0f}, {np.mean(out['depth3_tiles'] >= 32768):.1%} make 32768"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    print(line, flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, _ = NTupleNetwork.load(BASE)
    start = build_and_check(base)
    for stop in range(STEP, TARGET + 1, STEP):
        evaluate_stop(stop, train_to(stop, start), base)
    print(f"{time.strftime('%H:%M')} finished at {TARGET:,} continuations", flush=True)


if __name__ == "__main__":
    main()
