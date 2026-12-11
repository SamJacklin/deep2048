"""A late-only correction on selected weights of a frozen network (roadmap B3).

A board holding a 16384 or more is worth the base's value plus a correction for each selected weight it reads. The
corrections start at zero and are all that is trained: TD(0) with temporal coherence on whole greedy games. Boards
below 16384 read the base alone, so every arm plays the same game up to the first 16384. The arms differ only in which
of the weights measure.py compared get a correction:
- none: no corrections, the reference;
- conflict: weights whose stages' errors oppose each other with the same signs in both halves of measure.py's games,
  largest first by the smaller of the two stages' error sums;
- frequent: the most visited in the late stage;
- random: drawn evenly.
frequent and random take as many weights from the tuple tables and from the small-tile tables as conflict does.

The test is whole greedy games on seeds every arm shares, so the boards at the first 16384 are the same and the arms
are compared game by game against none: the share of 16384 boards that go on to a 32768, the score when the lap ends
(the first 32768 or the game's end) and the final score, which is read as training reads it after the 32768, not as
the player does. From the repository root:
    uv run python experiments/interference/specialise.py CHECKPOINT WEIGHTS RUN ARM [GAMES] [COUNT] [RATE] [TEST GAMES]
WEIGHTS is measure.py's NAME-weights.npz. Defaults: 100,000 training games (seeds from 70,000,000), 500,000 weights,
a rate of 0.005 a weight, 10,000 test games (seeds from 60,000,000). THREADS sets the threads (8). Results go to
experiments/interference/RUN-ARM.json, the corrections to RUN-ARM.npz and the test games to RUN-ARM-test.npy."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.bench import file_sha256
from deep_2048.game import bitboard as bb

TRAIN_SEED, TEST_SEED, LATE_EXPONENT, REPORT_EVERY = 70_000_000, 60_000_000, 14, 2_000
ARMS = ("none", "conflict", "frequent", "random")
HERE = Path("experiments/interference")


@njit(nogil=True)
def correction(layout, afterstate, state, slots, corrections, indices):
    total = 0.0
    for j in range(fill_indices(layout, afterstate, state, indices)):
        slot = slots[indices[j]]
        if slot >= 0:
            total += corrections[slot]
    return total


@njit(nogil=True)
def best_move(weights, layout, board, slots, corrections, indices):
    """train._best_move with the corrections added on late boards."""
    late = bb.max_exponent(board) >= LATE_EXPONENT
    best_afterstate, best_reward, best_value = board, 0, -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate == board:
            continue
        value = reward + evaluate(weights, layout, afterstate, board)
        if late:
            value += correction(layout, afterstate, board, slots, corrections, indices)
        if value > best_value:
            best_afterstate, best_reward, best_value = afterstate, reward, value
    return best_afterstate, best_reward, best_value


@njit(nogil=True)
def play(weights, layout, slots, corrections, errors, abs_errors, rate, rng):
    """One greedy game, learning the corrections if rate > 0. Returns (score, largest exponent, score when the lap
    ended or -1 if the game never held a 16384, late updates, sum of their errors)."""
    indices = np.empty(1024, np.int64)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    previous_afterstate = previous_state = np.uint64(0)
    previous_value = total_error = 0.0
    score = updates = 0
    lap = -1
    while True:
        afterstate, reward, value = best_move(weights, layout, board, slots, corrections, indices)
        over = value == -np.inf
        top = bb.max_exponent(board)
        if lap < 0 and top >= LATE_EXPONENT and (over or top > LATE_EXPONENT):
            lap = score
        if previous_afterstate != np.uint64(0) and bb.max_exponent(previous_state) >= LATE_EXPONENT:
            error = (0.0 if over else value) - previous_value
            updates += 1
            total_error += error
            if rate > 0:
                for j in range(fill_indices(layout, previous_afterstate, previous_state, indices)):
                    slot = slots[indices[j]]
                    if slot >= 0:
                        coherence = abs(errors[slot]) / abs_errors[slot] if abs_errors[slot] > 0 else 1.0
                        corrections[slot] += rate * coherence * error
                        errors[slot] += error
                        abs_errors[slot] += abs(error)
        if over:
            return score, top, lap, updates, total_error
        previous_afterstate, previous_state, previous_value = afterstate, board, value - reward
        score += reward
        board = bb.spawn_tile_seeded(afterstate, rng)


def select(stats, arm, count, seed=0):
    """The weights an arm corrects, and what they cover."""
    index, visits, errors, small = stats["index"], stats["visits"], stats["errors"].astype(np.float64), int(stats["small_offset"])
    early, late = errors[0, 0] + errors[0, 1], errors[1, 0] + errors[1, 1]
    stable = (np.sign(errors[0, 0]) == np.sign(errors[0, 1])) & (np.sign(errors[1, 0]) == np.sign(errors[1, 1])) & (np.sign(early) * np.sign(late) < 0)
    score = np.where(stable, np.minimum(np.abs(early), np.abs(late)), -1.0)
    conflict = np.argsort(-score, kind="stable")[:min(count, int(stable.sum()))]
    in_small = index >= small if small > 0 else np.zeros(len(index), bool)
    if arm == "none":
        chosen = conflict[:0]
    elif arm == "conflict":
        chosen = conflict
    else:
        rng, parts = np.random.default_rng(seed), []
        for family in (~in_small, in_small):
            members, wanted = np.flatnonzero(family), int(family[conflict].sum())
            parts.append(members[np.argsort(-visits[1][members].astype(np.int64), kind="stable")[:wanted]] if arm == "frequent" else rng.choice(members, wanted, replace=False))
        chosen = np.concatenate(parts)
    cover = {"weights": len(chosen), "from the small-tile tables": int(in_small[chosen].sum()), "stable and opposed among all compared": int(stable.sum()),
             "share of the compared weights' late visits": float(visits[1][chosen].sum(dtype=np.float64) / visits[1].sum(dtype=np.float64)),
             "share of the compared weights' early visits": float(visits[0][chosen].sum(dtype=np.float64) / visits[0].sum(dtype=np.float64)),
             "of them stable and opposed": float(stable[chosen].mean()) if len(chosen) else 0.0}
    return index[chosen], cover


def games(pool, weights, layout, slots, corrections, errors, abs_errors, rate, first_seed, count):
    """Play `count` seeded games on the pool; rows of (score, largest exponent, lap score, late updates, error sum)."""
    return np.array(list(pool.map(lambda seed: play(weights, layout, slots, corrections, errors, abs_errors, rate, np.random.default_rng(seed)), range(first_seed, first_seed + count))))


def describe(rows):
    arrived = rows[:, 1] >= LATE_EXPONENT
    converted = rows[:, 1] > LATE_EXPONENT
    return {"games": len(rows), "average score": float(rows[:, 0].mean()), "reach 16384": float(arrived.mean()), "reach 32768": float(converted.mean()),
            "conversion": float(converted.sum() / max(arrived.sum(), 1)), "lap score": float(rows[arrived, 2].mean()) if arrived.any() else 0.0,
            "late error an update": float(rows[:, 4].sum() / max(rows[:, 3].sum(), 1))}


def line(d):
    return f"avg score {d['average score']:>9,.0f}  ≥16384 {d['reach 16384']:6.1%}  conversion {d['conversion']:6.1%}  lap score {d['lap score']:>9,.0f}  late error {d['late error an update']:+7.2f}"


def against(rows, reference):
    """Game-by-game differences from the reference arm, over the boards both reached a 16384 from (the same boards)."""
    arrived = (rows[:, 1] >= LATE_EXPONENT) & (reference[:, 1] >= LATE_EXPONENT)
    n = int(arrived.sum())
    def paired(x):
        return {"difference": float(x.mean()), "standard error": float(x.std(ddof=1) / np.sqrt(len(x)))}
    return {"boards": n, "conversion": paired((rows[arrived, 1] > LATE_EXPONENT).astype(float) - (reference[arrived, 1] > LATE_EXPONENT).astype(float)),
            "lap score": paired((rows[arrived, 2] - reference[arrived, 2]).astype(float)), "final score": paired((rows[:, 0] - reference[:, 0]).astype(float))}


def main() -> None:
    checkpoint, stats_path, run, arm = sys.argv[1:5]
    n_games = int(sys.argv[5]) if len(sys.argv) > 5 else 100_000
    count = int(sys.argv[6]) if len(sys.argv) > 6 else 500_000
    rate = float(sys.argv[7]) if len(sys.argv) > 7 else 0.005
    n_test = int(sys.argv[8]) if len(sys.argv) > 8 else 10_000
    threads = int(os.environ.get("THREADS", "8"))
    if arm not in ARMS:
        raise SystemExit(f"ARM is one of {ARMS}, not {arm}")
    network, metadata = NTupleNetwork.load(checkpoint)
    weights, layout = network.weights, network.layout
    with np.load(stats_path) as stats:
        chosen, cover = select(stats, arm, count)
    slots = np.full(len(weights), -1, np.int32)
    slots[chosen] = np.arange(len(chosen), dtype=np.int32)
    corrections, errors, abs_errors = np.zeros(max(len(chosen), 1), np.float32), np.zeros(max(len(chosen), 1)), np.zeros(max(len(chosen), 1))
    if arm == "none":
        n_games = 0
    print(f"{run}-{arm}: {checkpoint} ({metadata.games_played:,} games), {n_games:,} training games at {rate} a weight, {threads} threads", flush=True)
    print("  " + ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v:.1%}" for k, v in cover.items()), flush=True)
    history = []
    with ThreadPoolExecutor(threads) as pool:
        started = time.time()
        for done in range(0, n_games, REPORT_EVERY):
            batch = min(REPORT_EVERY, n_games - done)
            d = describe(games(pool, weights, layout, slots, corrections, errors, abs_errors, rate, TRAIN_SEED + done, batch))
            d |= {"games": done + batch, "mean absolute correction": float(np.abs(corrections).mean()), "largest correction": float(np.abs(corrections).max())}
            history.append(d)
            print(f"  games {done + batch:>7,}  {line(d)}  |correction| {d['mean absolute correction']:8.1f} (largest {d['largest correction']:,.0f})  |  {(done + batch) / (time.time() - started):.1f} games/s", flush=True)
        started = time.time()
        rows = np.concatenate([games(pool, weights, layout, slots, corrections, errors, abs_errors, 0.0, TEST_SEED + done, min(REPORT_EVERY, n_test - done)) for done in range(0, n_test, REPORT_EVERY)])
    test = describe(rows)
    print(f"test, {n_test:,} games from seed {TEST_SEED:,} ({n_test / (time.time() - started):.1f} games/s): {line(test)}  ≥32768 {test['reach 32768']:.1%}", flush=True)
    summary = {"checkpoint": checkpoint, "sha256": file_sha256(checkpoint), "arm": arm, "training games": n_games, "rate": rate, "threads": threads, "selected": cover, "training": history, "test": test}
    reference = HERE / f"{run}-none-test.npy"
    if arm != "none" and reference.exists() and len(np.load(reference)) == len(rows):
        summary["against none"] = against(rows, np.load(reference))
        print(f"against none, over {summary['against none']['boards']:,} shared 16384 boards: " + ", ".join(
            f"{k} {v['difference']:+.2%} ± {v['standard error']:.2%}" if k == "conversion" else f"{k} {v['difference']:+,.0f} ± {v['standard error']:,.0f}"
            for k, v in summary["against none"].items() if k != "boards"), flush=True)
    np.save(HERE / f"{run}-{arm}-test.npy", rows)
    np.savez(HERE / f"{run}-{arm}.npz", index=chosen, corrections=corrections[:len(chosen)])
    (HERE / f"{run}-{arm}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {HERE / f'{run}-{arm}.json'}", flush=True)


if __name__ == "__main__":
    main()
