"""Stream O's tests. From the repository root: uv run pytest experiments/stream-o/test_stream_o.py
Those of the search need Split512 and panel B's control, and are skipped without them."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import probe  # noqa: E402
from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import new_transpositions  # noqa: E402
from probe import PROTOCOL, bb, player, ref  # noqa: E402

SPLIT512 = player.CHECKPOINTS["split512"][0]
needs_files = pytest.mark.skipif(not os.path.exists(SPLIT512) or not os.path.exists(ref.QUARTER_B), reason="needs Split512 and panel B")


@pytest.fixture(scope="module")
def net():
    return NTupleNetwork.load(SPLIT512)[0]


@pytest.fixture(scope="module")
def games():
    return probe.controls("B")


@njit
def plain_state(w, lay, board, depth):
    """The reference's rules written out again with no cache."""
    best = -np.inf
    for a in range(4):
        after, reward = bb.move(board, a)
        if after == board:
            continue
        if depth == 1:
            if bb.max_exponent(after) >= 15:
                halved = ref.halved_above_gap(after)
                value = evaluate(w, lay, halved, halved)
            else:
                value = evaluate(w, lay, after, board)
        else:
            value, empty = 0.0, bb.count_empty(after)
            for i in range(16):
                if bb.get_cell(after, i) == 0:
                    for exponent, chance in ((1, 0.9), (2, 0.1)):
                        value += chance / empty * plain_state(w, lay, after | np.uint64(exponent) << np.uint64(4 * i), depth - 1)
        best = max(best, reward + value)
    return best if best > -np.inf else 0.0


@needs_files
def test_depth_4_is_the_plain_search(net, games):
    """With one table kept across searches and depths, as a stale or shallower value would show."""
    entries = [e for arm in PROTOCOL["arms"] for g in list(games.values())[:40] if (e := probe.entry(g, arm))]
    boards = sorted({np.uint64(e[1]) for e in entries}, key=bb.count_empty)[:12]
    table = new_transpositions()
    for board in boards:
        for depth in (3, 4):
            values = ref.dual(net.weights, net.layout, net.weights, net.layout, 0.0, 1, 1.0, 0.0, board, depth, table)
            assert np.isclose(np.nanmax(values), plain_state(net.weights, net.layout, board, depth), rtol=1e-9)


@needs_files
def test_the_probe_stops_and_records(net, games):
    score, board, state = probe.entry(next(iter(games.values())), "quarter")
    out = {}
    for n in (3, 6):
        rng = np.random.default_rng()
        rng.bit_generator.state = state
        boards, moves, gaps = np.zeros(n, np.uint64), np.zeros((n, 2), np.int8), np.zeros((n, 2))
        out[n] = probe.deeper(net.weights, net.layout, np.uint64(board), score, rng, boards, moves, gaps), boards, moves, gaps
    (end, middle, why, made), boards, *_ = out[3]
    assert why == player.STOP and made == 3 and int(boards[0]) == board and middle == out[6][1][3]
    assert (out[6][3] >= 0).all() and (out[6][2][:3] == out[3][2]).all()


@needs_files
def test_entries_are_the_live_ones(games):
    for arm, a in PROTOCOL["arms"].items():
        live = [e for g in games.values() if (e := probe.entry(g, arm))]
        assert len(live) == a["live"]["B"]
        assert all(player.legal_moves(np.uint64(e[1])) and analyse.mass(e[1]) >= a["entry"] and max(analyse.cells(e[1])) == 14 for e in live)


def game(hit, score=100):
    return {"first32": (score,) if hit else None, "to32": (score,)}


def test_a_game_without_an_entry_counts_zero():
    games = {1: game(False), 2: game(True), 3: game(True), 4: game(False)}
    r = analyse.compare([{"seed": 1, "hit": True, "score": 140}, {"seed": 2, "hit": True, "score": 100}], games, 2.394)
    assert (r["hits"], r["k0_hits"], r["rescued"], r["lost"]) == (3, 2, 1, 0)
    assert r["all"]["mean"] == 25 and r["entered"]["mean"] == 50 and r["all"]["score_to_stop"]["mean"] == 10
    se = np.std([100, 0, 0, 0], ddof=1) / 2
    assert np.isclose(r["all"]["lower"], 25 - 2.394 * se) and np.isclose(r["all"]["detectable"], 3.2356 * se)


@pytest.mark.parametrize("lowers, chosen", [((0.1, 0.2, -1), "b"), ((0.1, -0.1, -1), None), ((-1, -1, -1), None)])
def test_only_the_strongest_arm_advances(lowers, chosen):
    results = {arm: {"all": {"mean": mean, "lower": low}} for arm, mean, low in zip("abc", (1, 2, -3), lowers)}
    assert analyse.advance(results) == chosen


def test_a_move_follows_from_the_last():
    rng = np.random.default_rng(5)
    board, score, start = np.uint64(0x1100), 0, rng.bit_generator.state
    first = board
    for _ in range(9):
        action = next(a for a in range(4) if bb.move(board, a)[0] != board)
        board, reward = bb.move(board, action)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
    end = (int(score), int(board), rng.bit_generator.state)
    assert analyse.follows((0, int(first), start), end, 9)
    assert not analyse.follows((0, int(first), start), (end[0] + 4, *end[1:]), 9) and not analyse.follows((0, int(first), start), end, 8)
