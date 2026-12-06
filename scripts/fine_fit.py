"""Can a fine table learn what a one-move lookahead knows, and does it need the real tiles to do it? An offline fit: no
training games, the champion's weights never change.

The champion reads boards holding a 16384 with their big tiles halved, which hides how far the board really is from a
32768. Its greedy play values a move at reward + V(afterstate). A one-move lookahead instead takes the expectation over
every tile that could spawn of the best next move, and plays better. This fits a second table F, added to V on the
afterstate, to the gap between the two (backed-up value minus greedy value) over late decisions of the champion's own
greedy play, then asks on positions it hasn't seen whether greedy play with V + F picks the lookahead's moves more often
and scores more. Three fits:

- real tiles, uncentred:  F(afterstate) regressed on that move's gap
- real tiles, centred:    the same with the decision's mean taken off both sides, so only differences between moves are learned
- halved tiles, centred:  the control: F reads the downgraded board, as V does, so it can only distil the lookahead

    python scripts/fine_fit.py                       # about ten minutes on the M4; FINE_SMOKE=1 for a two-minute run
    FINE_CONTENDERS=1 python scripts/fine_fit.py     # fit only the moves that could be played, into experiments/fine-fit-contenders

The first form fits every legal move. Most of the gap's spread is then on moves the champion would never play, whose
values it never learned (a standard deviation of 24,000 against 350 between the top two moves), and the fit's leftover
error on the moves that matter scrambles them. With FINE_CONTENDERS the fit sees, of each decision, only the champion's
top two moves and the lookahead's best; choices and play are still measured over every legal move.
"""

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

from deep_2048.agents.ntuple.network import NETWORKS, NTupleNetwork, TupleLayout, evaluate, update
from deep_2048.agents.ntuple.search import _search, new_transpositions, play_from
from deep_2048.game import bitboard as bb

SMOKE = bool(os.environ.get("FINE_SMOKE"))
MAIN = Path(os.environ.get("MAIN", "/Users/samjacklin/Documents/deep2048"))
CHAMPION = MAIN / "checkpoints/ntuple/decision-8x6-tc-reset/games_2000000.npz"
CONTENDERS = bool(os.environ.get("FINE_CONTENDERS"))
OUT = Path("experiments") / (("smoke-fine-fit" if SMOKE else "fine-fit") + ("-contenders" if CONTENDERS else ""))
FIT_GAMES, HELD_GAMES, DEV_POSITIONS = (20, 5, 40) if SMOKE else (2_000, 300, 2_000)
# The step a board's 64 weights take together on its error, halved each pass so the last passes average the noise out
GAINS = (0.2, 0.1) if SMOKE else (0.2, 0.1, 0.05, 0.025)
# Errors are heavy-tailed (a move the champion would never play can be out by tens of thousands), so each is capped
CLIP = 2_000.0
MAX_ROWS = 200_000
THREADS = os.cpu_count() or 1


@njit(nogil=True)
def decisions(weights: np.ndarray, layout: TupleLayout, start: np.uint64, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Play the champion greedily on from `start`, and for every legal move of every decision return its afterstate, its
    greedy value (reward + V) and its backed-up value (reward + the expectation over spawns of the best next move), with
    each decision's number of legal moves."""
    afterstates, greedy, backed, legal = np.zeros(MAX_ROWS, np.uint64), np.zeros(MAX_ROWS, np.float32), np.zeros(MAX_ROWS, np.float32), np.zeros(MAX_ROWS, np.int64)
    table = new_transpositions()
    board = np.uint64(start)
    rows = made = 0
    while rows + bb.NUM_ACTIONS <= MAX_ROWS:
        now = _search(weights, layout, board, 1, 0.0, table)
        ahead = _search(weights, layout, board, 2, 0.0, table)
        best = -1
        for action in range(bb.NUM_ACTIONS):
            if np.isnan(now[action]):
                continue
            afterstates[rows], greedy[rows], backed[rows] = bb.move(board, action)[0], now[action], ahead[action]
            rows += 1
            legal[made] += 1
            if best < 0 or now[action] > now[best]:
                best = action
        if best < 0:
            break
        made += 1
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
    return afterstates[:rows], greedy[:rows], backed[:rows], legal[:made]


@njit
def contenders(afterstates: np.ndarray, greedy: np.ndarray, backed: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep, of each decision's moves, the champion's top two and the lookahead's best: the moves that could be played."""
    keep = np.zeros(len(afterstates), np.bool_)
    kept = np.zeros(len(starts), np.int64)
    for d in range(len(starts) - 1):
        first, second, ahead = starts[d], -1, starts[d]
        for j in range(starts[d] + 1, starts[d + 1]):
            if greedy[j] > greedy[first]:
                first, second = j, first
            elif second < 0 or greedy[j] > greedy[second]:
                second = j
            if backed[j] > backed[ahead]:
                ahead = j
        keep[first] = keep[ahead] = True
        if second >= 0:
            keep[second] = True
        kept[d + 1] = kept[d] + keep[starts[d] : starts[d + 1]].sum()
    return afterstates[keep], greedy[keep], backed[keep], kept


@njit
def fit_pass(fine: np.ndarray, layout: TupleLayout, afterstates: np.ndarray, greedy: np.ndarray, backed: np.ndarray, starts: np.ndarray, order: np.ndarray, rate: float, centred: bool) -> None:
    """One pass over the decisions in `order`: move F on each legal move's afterstate towards that move's gap (backed-up
    minus greedy value), or with `centred` towards its gap less the decision's mean gap, F's own mean taken off likewise."""
    predicted = np.zeros(bb.NUM_ACTIONS)
    for d in order:
        low, moves = starts[d], starts[d + 1] - starts[d]
        if centred and moves < 2:
            continue  # one legal move says nothing about differences between moves
        gap_mean = predicted_mean = 0.0
        for j in range(moves):
            predicted[j] = evaluate(fine, layout, afterstates[low + j], afterstates[low + j])
            if centred:
                gap_mean += (backed[low + j] - greedy[low + j]) / moves
                predicted_mean += predicted[j] / moves
        for j in range(moves):
            error = (backed[low + j] - greedy[low + j] - gap_mean) - (predicted[j] - predicted_mean)
            update(fine, layout, afterstates[low + j], afterstates[low + j], rate * min(max(error, -CLIP), CLIP))


@njit
def choices(fine: np.ndarray, layout: TupleLayout, afterstates: np.ndarray, greedy: np.ndarray, backed: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Over decisions with a choice: how often greedy play with V + F picks the lookahead's move, how much backed-up value
    it gives up when it doesn't, and how often it changes the champion's own move: (agreement, value lost, moves changed)."""
    agreed = changed = counted = 0
    lost = 0.0
    for d in range(len(starts) - 1):
        low, moves = starts[d], starts[d + 1] - starts[d]
        if moves < 2:
            continue
        ahead = now = corrected = low
        best_corrected = -np.inf
        for j in range(low, low + moves):
            value = greedy[j] + evaluate(fine, layout, afterstates[j], afterstates[j])
            if value > best_corrected:
                best_corrected, corrected = value, j
            if backed[j] > backed[ahead]:
                ahead = j
            if greedy[j] > greedy[now]:
                now = j
        counted += 1
        agreed += corrected == ahead
        changed += corrected != now
        lost += backed[ahead] - backed[corrected]
    return np.array([agreed / counted, lost / counted, changed / counted])


@njit(nogil=True)
def play_on(weights: np.ndarray, layout: TupleLayout, fine: np.ndarray, fine_layout: TupleLayout, start: np.uint64, rng: np.random.Generator) -> tuple[int, int]:
    """Greedy play on from `start` by reward + V + F, drawing spawns as search.play_from does: (score added, max tile)."""
    board = np.uint64(start)
    score = 0
    while True:
        best_value, best_afterstate, best_reward = -np.inf, board, 0
        for action in range(bb.NUM_ACTIONS):
            afterstate, reward = bb.move(board, action)
            if afterstate == board:
                continue
            value = reward + evaluate(weights, layout, afterstate, board) + evaluate(fine, fine_layout, afterstate, afterstate)
            if value > best_value:
                best_value, best_afterstate, best_reward = value, afterstate, reward
        if best_value == -np.inf:
            return score, 1 << bb.max_exponent(board)
        score += best_reward
        board = bb.spawn_tile_seeded(best_afterstate, rng)


def positions(pool: str, count: int, skip: int = 0) -> list[tuple[np.uint64, int]]:
    """Stage 6's genuine first-16384 boards from a pool of the 2M network's greedy games, as (board, source game's seed)."""
    with open(MAIN / "experiments/late-network/positions.csv") as f:
        rows = [r for r in csv.DictReader(f) if (r["pool"], r["policy"], r["network"]) == (pool, "greedy", "2m")]
    return [(np.uint64(int(r["board"], 16)), int(r["seed"])) for r in rows[skip : skip + count]]


def gather(network: NTupleNetwork, starts: list[tuple[np.uint64, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every decision of a greedy continuation from each start, joined, with where each decision's moves begin."""
    with ThreadPoolExecutor(THREADS) as pool:
        games = list(pool.map(lambda start: decisions(network.weights, network.layout, start[0], np.random.default_rng([start[1], 7])), starts))
    afterstates, greedy, backed, legal = (np.concatenate(column) for column in zip(*games))
    return afterstates, greedy, backed, np.concatenate([[0], np.cumsum(legal)])


def paired(a: np.ndarray, b: np.ndarray) -> str:
    difference = a - b
    return f"{difference.mean():+,.0f} ± {1.96 * difference.std(ddof=1) / np.sqrt(len(difference)):,.0f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    network, _ = NTupleNetwork.load(CHAMPION)
    real, halved = TupleLayout.build(NETWORKS["8x6"]), TupleLayout.build(NETWORKS["8x6"], downgrade_tile=16384)
    reads = len(real.offsets) * bb.NUM_SYMMETRIES
    started = time.monotonic()
    fit = gather(network, positions("train", FIT_GAMES))
    held = gather(network, positions("train", HELD_GAMES, skip=FIT_GAMES))
    seen = gather(network, positions("train", min(100, FIT_GAMES)))  # some of the decisions fitted on, with every legal move
    if CONTENDERS:
        fit = contenders(*fit)
    print(f"{len(fit[3]) - 1:,} decisions ({len(fit[0]):,} moves) to fit on and {len(held[3]) - 1:,} held out, in {time.monotonic() - started:.0f} s", flush=True)

    dev = positions("dev", DEV_POSITIONS)

    def play(fine: np.ndarray, layout: TupleLayout) -> tuple[np.ndarray, np.ndarray]:
        with ThreadPoolExecutor(THREADS) as pool:
            games = list(pool.map(lambda p: play_on(network.weights, network.layout, fine, layout, p[0], np.random.default_rng([p[1], 0])), dev))
        scores, tiles = np.array(games).T
        return scores, tiles

    with ThreadPoolExecutor(THREADS) as pool:
        champion = np.array(list(pool.map(lambda p: play_from(network.weights, network.layout, p[0], 1, 0.0, np.random.default_rng([p[1], 0])), dev))).T
        lookahead = np.array(list(pool.map(lambda p: play_from(network.weights, network.layout, p[0], 2, 0.0, np.random.default_rng([p[1], 0])), dev))).T
    zeros = np.zeros(real.n_weights, np.float32)
    assert np.array_equal(play(zeros, real)[0], champion[0]), "greedy play with an empty fine table isn't the champion's"
    base = choices(zeros, real, *held)
    gain = lookahead[0].mean() - champion[0].mean()
    print(f"champion adds {champion[0].mean():,.0f}, the lookahead {lookahead[0].mean():,.0f} ({paired(lookahead[0], champion[0])})", flush=True)

    results = {"decisions": int(len(fit[3]) - 1), "held_out": int(len(held[3]) - 1), "champion": champion[0].mean(), "lookahead": lookahead[0].mean(), "passes": {}}
    lines = [
        "# Offline fit of a fine table to the one-move lookahead", "",
        f"Fitted on {'the contending moves of ' if CONTENDERS else ''}{len(fit[3]) - 1:,} late decisions from {FIT_GAMES:,} greedy continuations of the champion; choices measured on {len(held[3]) - 1:,} decisions from {HELD_GAMES:,} others;",
        f"play is greedy on from {DEV_POSITIONS:,} dev first-16384 positions with shared spawns, paired with the champion ± 95%.", "",
        "| Value played by | Picks the lookahead's move | Backed-up value given up per decision | Champion's moves changed | Score added | Makes 32768 | vs champion | Share of the lookahead's gain |",
        "|---|---|---|---|---|---|---|---|",
        f"| Champion (V) | {base[0]:.1%} | {base[1]:,.0f} | — | {champion[0].mean():,.0f} | {np.mean(champion[1] >= 32768):.1%} | — | — |",
        f"| One-move lookahead (the ceiling) | 100% | 0 | {1 - base[0]:.1%} | {lookahead[0].mean():,.0f} | {np.mean(lookahead[1] >= 32768):.1%} | {paired(lookahead[0], champion[0])} | 100% |",
    ]  # fmt: skip
    rng = np.random.default_rng(0)
    for name, layout, centred in (("real tiles, uncentred", real, False), ("real tiles, centred", real, True), ("halved tiles, centred", halved, True)):
        fine = np.zeros(layout.n_weights, np.float32)
        results["passes"][name] = []
        for number, gain_per_board in enumerate(GAINS, 1):
            fit_pass(fine, layout, *fit, rng.permutation(len(fit[3]) - 1), gain_per_board / reads, centred)
            agreement, lost, changed = choices(fine, layout, *held)
            results["passes"][name].append({"agreement": agreement, "lost": lost, "changed": changed})
            print(f"{name}, pass {number}: picks the lookahead's move {agreement:.1%} (champion {base[0]:.1%}; on decisions it was fitted on {choices(fine, layout, *seen)[0]:.1%}), gives up {lost:,.0f} (champion {base[1]:,.0f}), changes {changed:.1%}", flush=True)
        scores, tiles = play(fine, layout)
        np.savez(OUT / f"{name.replace(', ', '-').replace(' ', '-')}.npz", fine=fine, scores=scores, max_tiles=tiles)
        lines += [f"| V + F: {name} | {agreement:.1%} | {lost:,.0f} | {changed:.1%} | {scores.mean():,.0f} | {np.mean(tiles >= 32768):.1%} | {paired(scores, champion[0])} | {(scores.mean() - champion[0].mean()) / gain:.0%} |"]
        print(lines[-1], flush=True)
    np.savez(OUT / "references.npz", champion=champion, lookahead=lookahead)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
