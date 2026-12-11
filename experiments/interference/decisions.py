"""Do the weights the two stages fight over make the network choose worse moves? (before roadmap B3)

Boards are sampled from the 16384 stage of the network's own greedy games (every STEP-th move, two or more legal
moves, about ten a game). On each, greedy play's first and second choices are each played on by greedy play to the end of the lap (the
first 32768 or the game's end), ROLLOUTS times on spawns the two moves share. A decision's tilt is how much the
conflicted weights favour the first choice: the second choice's summed late bias minus the first's, over the weights
measure.py found stable and opposed (a weight's late bias is its mean late error a visit; a negative one marks a
value held too high). If the conflict costs play, the first choice does worse against the second where the tilt is
large. The tilt is in error points a visit and the margin in score, so the two are only ranked against each other,
never compared in size. From the repository root:
    uv run python experiments/interference/decisions.py CHECKPOINT WEIGHTS NAME [POSITIONS] [ROLLOUTS]
WEIGHTS is measure.py's NAME-weights.npz. Defaults: 3,000 positions, 32 rollouts a move. Games are seeded from
80,000,000 and rollouts from 90,000,000. THREADS sets the threads (8). The table goes to
experiments/interference/NAME-decisions.json and each decision's board and row to NAME-decisions.npz."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, fill_indices
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.bench import file_sha256
from deep_2048.game import bitboard as bb

GAME_SEED, ROLLOUT_SEED, LATE_EXPONENT, STEP = 80_000_000, 90_000_000, 14, 600
COLUMNS = ("margin", "tilt", "first load", "second load", "first converts", "second converts", "first lap score", "second lap score", "empty cells")
HERE = Path("experiments/interference")


@njit(nogil=True)
def two_best(weights, layout, board):
    """Greedy play's first and second choices: (afterstates, rewards, reward + value), a value of -inf where missing."""
    afterstates, rewards, values = np.zeros(2, np.uint64), np.zeros(2, np.int64), np.full(2, -np.inf)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate == board:
            continue
        value = reward + evaluate(weights, layout, afterstate, board)
        if value > values[0]:
            afterstates[1], rewards[1], values[1] = afterstates[0], rewards[0], values[0]
            afterstates[0], rewards[0], values[0] = afterstate, reward, value
        elif value > values[1]:
            afterstates[1], rewards[1], values[1] = afterstate, reward, value
    return afterstates, rewards, values


@njit(nogil=True)
def sample(weights, layout, rng, step, offset, out):
    """One greedy game; writes each sampled 16384-stage board to `out` and returns how many. `offset` shifts which
    moves are sampled, so games don't all give the same points of the lap."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n, late_moves = 0, offset
    while True:
        afterstate, _, value = _best_move(weights, layout, board)
        if value == -np.inf or bb.max_exponent(board) > LATE_EXPONENT:
            return n
        if bb.max_exponent(board) == LATE_EXPONENT:
            late_moves += 1
            if late_moves % step == 0 and n < len(out) and two_best(weights, layout, board)[2][1] > -np.inf:
                out[n] = board
                n += 1
        board = bb.spawn_tile_seeded(afterstate, rng)


@njit(nogil=True)
def load(layout, afterstate, state, conflicted, bias, indices):
    """(share of the afterstate's reads on conflicted weights, their summed late bias)."""
    k = fill_indices(layout, afterstate, state, indices)
    hits, total = 0, 0.0
    for j in range(k):
        if conflicted[indices[j]]:
            hits += 1
            total += bias[indices[j]]
    return hits / k, total


@njit(nogil=True)
def judge(weights, layout, board, conflicted, bias, rollouts, seed):
    """One decision's row, in COLUMNS' order."""
    indices = np.empty(1024, np.int64)
    afterstates, rewards, values = two_best(weights, layout, board)
    row = np.zeros(9)
    first_load, first_bias = load(layout, afterstates[0], board, conflicted, bias, indices)
    second_load, second_bias = load(layout, afterstates[1], board, conflicted, bias, indices)
    row[0], row[1], row[2], row[3] = values[0] - values[1], second_bias - first_bias, first_load, second_load
    for m in range(2):
        for r in range(rollouts):
            np.random.seed(seed + r)  # numba's generator is a thread's own, so both moves see the same spawns
            converted, score = lap(weights, layout, afterstates[m])
            row[4 + m] += converted / rollouts
            row[6 + m] += (rewards[m] + score) / rollouts
    row[8] = bb._count_cells(bb._empty_cells(board))
    return row


@njit(nogil=True)
def lap(weights, layout, afterstate):
    """Greedy play from an afterstate to the end of the lap, on the thread's own generator: (made the 32768, score gained)."""
    board = bb.spawn_tile(afterstate)
    score = 0
    while True:
        if bb.max_exponent(board) > LATE_EXPONENT:
            return 1.0, score
        afterstate, reward, value = _best_move(weights, layout, board)
        if value == -np.inf:
            return 0.0, score
        score += reward
        board = bb.spawn_tile(afterstate)


def paired(x):
    return {"mean": float(x.mean()), "standard error": float(x.std(ddof=1) / np.sqrt(len(x)))}


def table(rows, order, label, groups=3):
    """Decisions split evenly by `order` (lowest first): how the first choice does against the second."""
    out = []
    for g, part in enumerate(np.array_split(rows[np.argsort(order, kind="stable")], groups)):
        conversion, score = part[:, 4] - part[:, 5], part[:, 6] - part[:, 7]
        out.append({"group": f"{label}: {('lowest', 'middle', 'highest')[g] if groups == 3 else g + 1}", "decisions": len(part), "margin": float(np.median(part[:, 0])), "tilt": float(np.median(part[:, 1])),
                    "load": float(part[:, 2:4].mean()), "first converts": float(part[:, 4].mean()), "second converts": float(part[:, 5].mean()), "conversion, first minus second": paired(conversion),
                    "lap score, first minus second": paired(score), "second clearly better": float((conversion < -0.15).mean())})
    return out


def show(title, blocks):
    print(f"\n{title}\n| Decisions | Count | Median margin | Median tilt | Reads on conflicted weights | First converts | Second converts | Conversion, first − second | Lap score, first − second | Second ahead by 15 points or more |\n|---|---|---|---|---|---|---|---|---|---|", flush=True)
    for b in blocks:
        c, s = b["conversion, first minus second"], b["lap score, first minus second"]
        print(f"| {b['group']} | {b['decisions']:,} | {b['margin']:,.0f} | {b['tilt']:+,.0f} | {b['load']:.1%} | {b['first converts']:.1%} | {b['second converts']:.1%} | {c['mean']:+.2%} ± {c['standard error']:.2%} | "
              f"{s['mean']:+,.0f} ± {s['standard error']:,.0f} | {b['second clearly better']:.1%} |", flush=True)


def main() -> None:
    checkpoint, stats_path, name = sys.argv[1:4]
    positions = int(sys.argv[4]) if len(sys.argv) > 4 else 3_000
    rollouts = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    threads = int(os.environ.get("THREADS", "8"))
    network, metadata = NTupleNetwork.load(checkpoint)
    weights, layout = network.weights, network.layout
    with np.load(stats_path) as stats:
        index, errors, visits = stats["index"], stats["errors"].astype(np.float64), stats["visits"]
    early, late = errors[0, 0] + errors[0, 1], errors[1, 0] + errors[1, 1]
    stable = (np.sign(errors[0, 0]) == np.sign(errors[0, 1])) & (np.sign(errors[1, 0]) == np.sign(errors[1, 1])) & (np.sign(early) * np.sign(late) < 0)
    conflicted, bias = np.zeros(len(weights), np.bool_), np.zeros(len(weights), np.float32)
    conflicted[index[stable]] = True
    bias[index[stable]] = late[stable] / visits[1][stable]
    print(f"{name}: {checkpoint} ({metadata.games_played:,} games), {int(stable.sum()):,} conflicted weights of {len(index):,} compared, {positions:,} decisions, {rollouts} rollouts a move, {threads} threads", flush=True)
    boards, buffer, game, started = [], np.zeros(4096, np.uint64), 0, time.time()
    while sum(len(b) for b in boards) < positions:
        n = sample(weights, layout, np.random.default_rng(GAME_SEED + game), STEP, game * 97 % STEP, buffer)
        boards.append(buffer[:n].copy())
        game += 1
    boards = np.concatenate(boards)[:positions]
    print(f"  {len(boards):,} boards from {game:,} games ({time.time() - started:.0f}s)", flush=True)
    rows, started = [], time.time()
    with ThreadPoolExecutor(threads) as pool:
        for done in range(0, len(boards), 250):
            rows += list(pool.map(lambda i: judge(weights, layout, boards[i], conflicted, bias, rollouts, ROLLOUT_SEED + i * rollouts), range(done, min(done + 250, len(boards)))))
            r = np.array(rows)
            print(f"  decisions {len(rows):>6,}  first converts {r[:, 4].mean():6.1%}  second converts {r[:, 5].mean():6.1%}  |  {len(rows) / (time.time() - started):.1f} decisions/s", flush=True)
    rows = np.array(rows)
    close = rows[:, 0] <= np.quantile(rows[:, 0], 1 / 3)
    tilt_share = rows[:, 1] / np.maximum(rows[:, 0], 1.0)
    summary = {"checkpoint": checkpoint, "sha256": file_sha256(checkpoint), "decisions": len(rows), "rollouts": rollouts, "games sampled": game, "conflicted weights": int(stable.sum()), "columns": COLUMNS,
               "all": table(rows, np.zeros(len(rows)), "all", 1),
               "by tilt": table(rows, rows[:, 1], "tilt"),
               "by tilt as a share of the margin": table(rows, tilt_share, "tilt ÷ margin"),
               "by reads on conflicted weights": table(rows, rows[:, 2:4].mean(axis=1), "load"),
               "closest third of decisions, by tilt": table(rows[close], rows[close, 1], "close, tilt")}
    for title in ("all", "by tilt", "by tilt as a share of the margin", "by reads on conflicted weights", "closest third of decisions, by tilt"):
        show(title, summary[title])
    np.savez(HERE / f"{name}-decisions.npz", boards=boards, rows=rows)
    (HERE / f"{name}-decisions.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {HERE / f'{name}-decisions.json'}", flush=True)


if __name__ == "__main__":
    main()
