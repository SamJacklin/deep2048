"""Carry a network on along its own searched play in the lap's last quarter (the 11 December roadmap's B2): do values
learned on the boards the depth 3 player reaches serve its search better than values learned on greedy play's?

Every game starts from a board of POOL (boards holding the 16384, 8192 and 4096 and no 32768, as two_nets.py's UNTIL=12
saves them) with a tile stream of its own, and ends at its first 32768 or its death. Each move is chosen by a
full-width search DEPTH moves ahead with the network as it then is. The afterstates along the game learn by TD(0) with
temporal coherence, the checkpoint's sums carried on: each towards the reward of the next move chosen plus the network's
value of its afterstate, or 0 at a death. The afterstate that makes the 32768 is a target and is not itself learned,
so what follows a 32768 is worth what the checkpoint said. DEPTH 1 is the control: the same learning on greedy play.
From the repository root:
    uv run python experiments/search/follow.py CHECKPOINT POOL NAME DEPTH GAMES [RATE]
POOL is an arrivals file of two_nets.py or an .npy of boards. RATE is a weight's base rate (default 0.00125, the last
phase of scratch-stall). RATE 0 learns nothing: the share of POOL's boards the checkpoint carries to a 32768. FRESH=1
starts the sums at zero in place of the checkpoint's, so every weight begins at the full rate: the checkpoint's sums
hold 6.4M games of errors and would keep the steps on these boards a small fraction of it. FIRST=n numbers the games
from n (their boards and tile streams), to carry an earlier run's latest.npz on. THREADS
sets the threads (8). A line is printed every 500 games. The network is saved as checkpoints/ntuple/follow-NAME/
latest.npz with its sums every SAVE games (default 5,000) and at the end, and without them as games_N.npz at each
of KEEP (comma-separated game counts)."""
import json, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, evaluate, load_traces, update_coherent
from deep_2048.agents.ntuple.search import _search, new_transpositions
from deep_2048.bench import file_sha256
from deep_2048.game import bitboard as bb

SEED, REPORT_EVERY = 90_000_000, 500


@njit(nogil=True)
def play(weights, traces, layout, start, depth, rate, rng):
    """One game from `start`: (made the 32768, rewards, moves, updates, sum of errors, sum of their sizes)."""
    table = new_transpositions()
    board = np.uint64(start)
    previous_afterstate = previous_state = np.uint64(0)
    rewards = moves = updates = 0
    total = size = 0.0
    while True:
        values = _search(weights, layout, board, depth, 0.0, table)
        best = -1
        for a in range(bb.NUM_ACTIONS):
            if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
                best = a
        afterstate, reward, target = board, 0, 0.0
        if best >= 0:
            afterstate, reward = bb.move(board, best)
            target = reward + evaluate(weights, layout, afterstate, board)
        if previous_afterstate != np.uint64(0):
            error = target - evaluate(weights, layout, previous_afterstate, previous_state)
            updates += 1
            total += error
            size += abs(error)
            if rate > 0:
                update_coherent(weights, traces, layout, previous_afterstate, previous_state, rate, error)
        if best < 0:
            return 0, rewards, moves, updates, total, size
        rewards += reward
        moves += 1
        if bb.max_exponent(afterstate) >= 15:
            return 1, rewards, moves, updates, total, size
        previous_afterstate, previous_state = afterstate, board
        board = bb.spawn_tile_seeded(afterstate, rng)


def boards_of(path):
    if path.endswith(".npy"):
        boards = np.load(path).astype(np.uint64)
    else:
        boards = np.array([g[2] for g in pickle.load(open(path, "rb"))["games"].values()], np.uint64)
    return boards[boards != 0]


def main() -> None:
    checkpoint, pool_path, name, depth, n_games = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    rate = float(sys.argv[6]) if len(sys.argv) > 6 else 0.00125
    threads, save_every = int(os.environ.get("THREADS", 8)), int(os.environ.get("SAVE", 5_000))
    keep, first = {int(k) for k in os.environ.get("KEEP", "").split(",") if k}, int(os.environ.get("FIRST", 0))
    network, metadata = NTupleNetwork.load(checkpoint)
    fresh = "FRESH" in os.environ
    weights, layout, pool_boards = network.weights, network.layout, boards_of(pool_path)
    traces = CoherenceTraces.zeros(len(weights) if rate > 0 else 1) if fresh or rate == 0 else load_traces(checkpoint)
    if traces is None:
        raise SystemExit(f"{checkpoint} holds no temporal coherence sums")
    out = Path("checkpoints/ntuple") / f"follow-{name}"
    print(f"follow-{name}: {checkpoint} ({metadata.games_played:,} games), {len(pool_boards):,} boards of {pool_path}, depth {depth}, {n_games:,} games at {rate} a weight{' from fresh sums' if fresh and rate > 0 else ''}, {threads} threads", flush=True)
    history, started = [], time.time()
    with ThreadPoolExecutor(threads) as pool:
        for done in range(0, n_games, REPORT_EVERY):
            batch = min(REPORT_EVERY, n_games - done)
            rows = np.array(list(pool.map(lambda g: play(weights, traces, layout, pool_boards[g % len(pool_boards)], depth, rate, np.random.default_rng([SEED, g])), range(first + done, first + done + batch))))
            games = done + batch
            row = {"games": games, "make the 32768": float(rows[:, 0].mean()), "rewards": float(rows[:, 1].mean()), "moves": float(rows[:, 2].mean()),
                   "error an update": float(rows[:, 4].sum() / rows[:, 3].sum()), "absolute error an update": float(rows[:, 5].sum() / rows[:, 3].sum())}
            history.append(row)
            so_far = np.mean([h["make the 32768"] for h in history])
            print(f"  games {games:>7,}  make the 32768 {row['make the 32768']:6.1%} (so far {so_far:6.1%})  rewards {row['rewards']:>8,.0f}  moves {row['moves']:>6,.0f}  "
                  f"error {row['error an update']:+7.1f}  |error| {row['absolute error an update']:6.1f}  |  {games / (time.time() - started):.1f} games/s", flush=True)
            if rate > 0 and (games % save_every == 0 or games == n_games):
                network.save(out / "latest.npz", metadata, traces)
            if rate > 0 and games in keep:
                network.save(out / f"games_{games}.npz", metadata)
    summary = {"checkpoint": checkpoint, "sha256": file_sha256(checkpoint), "pool": pool_path, "boards": int(len(pool_boards)), "depth": depth, "games": n_games, "rate": rate, "fresh sums": fresh, "first game": first,
               "threads": threads, "seconds": time.time() - started, "history": history}
    Path("experiments/follow").mkdir(exist_ok=True)
    Path(f"experiments/follow/{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"follow-{name}: {n_games:,} games, {np.mean([h['make the 32768'] for h in history]):.1%} make the 32768, {time.time() - started:,.0f} s", flush=True)


if __name__ == "__main__":
    main()
