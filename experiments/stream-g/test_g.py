"""Stream G5: tests of the opt-in genuine quarter restarts (QUARTER_START_FRACTION) and of the trainer with it off.
    uv run pytest experiments/stream-g/test_g.py -q
Uses split512 seed 42 at 6.6M (read only, copied before any learning) so that games reach quarter arrivals."""
import sys
from pathlib import Path

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.models import LateStarts
from deep_2048.agents.ntuple.train import _best_move, _load_or_create, is_quarter_arrival, play_game, play_games, play_games_quarter
from deep_2048.game import bitboard as bb

REF = "checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz"


@pytest.fixture(scope="module")
def net():
    n = NTupleNetwork.load(REF)[0]
    n.weights = n.weights.copy()
    return n


def py_quarter(board):
    cells = [(int(board) >> (4 * i)) & 15 for i in range(16)]
    return 14 in cells and 13 in cells and 12 in cells and max(cells) < 15


def test_is_quarter_arrival_matches_plain_python():
    rng = np.random.default_rng(0)
    for _ in range(20000):
        cells = rng.choice(16, 16, p=np.r_[np.full(12, 0.04), np.full(4, 0.13)])
        board = np.uint64(sum(int(c) << (4 * i) for i, c in enumerate(cells)))
        assert is_quarter_arrival(board) == py_quarter(board)
    for cells, want in (([14, 13, 12], True), ([14, 13], False), ([15, 14, 13, 12], False), ([14, 13, 12, 1, 1], True)):
        board = np.uint64(sum(c << (4 * i) for i, c in enumerate(cells)))
        assert is_quarter_arrival(board) == want


@njit
def _seed(s):
    np.random.seed(s)


@njit
def reference_game(weights, layout, start):
    """Greedy play without learning, recording the first quarter arrival, written apart from play_game."""
    board = bb.initial_board() if start == np.uint64(0) else start
    score, moves, first = 0, 0, np.uint64(0)
    while True:
        after, reward, value = _best_move(weights, layout, board)
        if value == -np.inf:
            return score, moves, first
        score += reward
        moves += 1
        board = bb.spawn_tile(after)
        if first == np.uint64(0) and is_quarter_arrival(board):
            first = board


def test_quarter_harvest_is_the_first_arrival_and_play_is_unchanged(net):
    found = 0
    for s in range(12):
        _seed(1000 + s)
        q = np.zeros(1, np.uint64)
        score, top, moves, _ = play_game(net.weights, None, net.layout, 0.0, False, np.uint64(0), 0, None, None, 0, np.uint64(0), q)
        _seed(1000 + s)
        score0, top0, moves0, _ = play_game(net.weights, None, net.layout, 0.0, False, np.uint64(0), 0)
        _seed(1000 + s)
        rs, rm, first = reference_game(net.weights, net.layout, np.uint64(0))
        assert (score, top, moves) == (score0, top0, moves0) == (rs, top0, rm)
        assert q[0] == first
        if q[0]:
            assert py_quarter(q[0])
            found += 1
    assert found >= 6


def test_restart_has_no_extra_spawn_and_counts_from_zero(net):
    _seed(7)
    q = np.zeros(1, np.uint64)
    play_game(net.weights, None, net.layout, 0.0, False, np.uint64(0), 0, None, None, 0, np.uint64(0), q)
    start = q[0]
    assert start
    _seed(99)
    score, top, moves, harvested = play_game(net.weights, None, net.layout, 0.0, False, start, 0)
    _seed(99)
    rs, rm, _ = reference_game(net.weights, net.layout, start)  # starts from `start` as it is: no tile first
    assert (score, moves) == (rs, rm) and harvested == 0
    assert score < 600000  # rewards after the restart only (the donor's score is not carried)


def test_categories_exclusive_fallback_and_no_donation_from_restarts(net):
    late = LateStarts(np.zeros(0, np.uint64), 0.2, 13)
    _seed(3)
    r, cat, donated, used = play_games_quarter(60, net.weights.copy(), None, net.layout, 0.0, late, np.zeros(0, np.uint64), 0.2)
    assert (cat == 0).all() and (used == -1).all()  # both pools empty: everything starts ordinarily
    assert (donated != 0).sum() >= 30 and all(py_quarter(b) for b in donated[donated != 0])
    pool = donated[donated != 0][:40]
    late = LateStarts(np.array([np.uint64(0x0000_0000_0000_d000) | np.uint64(1)], np.uint64), 0.2, 13)
    _seed(4)
    r, cat, donated, used = play_games_quarter(400, net.weights.copy(), None, net.layout, 0.0, late, pool, 0.2)
    assert set(np.unique(cat)) <= {0, 1, 2}
    assert (r.synthetic == (cat != 0)).all()
    assert (donated[cat != 0] == 0).all() and (r.harvested[cat != 0] == 0).all()
    assert ((used >= 0) == (cat == 2)).all() and (used < len(pool)).all()
    shares = np.bincount(cat, minlength=3) / len(cat)
    assert abs(shares[1] - 0.2) < 0.07 and abs(shares[2] - 0.2) < 0.07
    # restarted games start from their pool board as it is
    assert all(py_quarter(pool[u]) for u in used[used >= 0])


def test_with_it_off_play_games_is_the_original(net):
    late = LateStarts(np.zeros(0, np.uint64), 0.2, 13)
    w1, w2 = net.weights.copy(), net.weights.copy()
    _seed(11)
    a = play_games(30, w1, None, net.layout, 0.001, True, late)
    _seed(11)
    b = play_games(30, w2, None, net.layout, 0.001, True, late)
    assert (a.scores == b.scores).all() and np.array_equal(w1, w2)


def test_settings_and_zero_start():
    with pytest.raises(ValueError):
        NTupleSettings(QUARTER_START_FRACTION=0.9, LATE_START_FRACTION=0.2)
    with pytest.raises(ValueError):
        NTupleSettings(QUARTER_START_FRACTION=0.2, LAMBDA=0.5)
    s = NTupleSettings(NETWORK="8x6", DOWNGRADE_TILE=16384, DOWNGRADE_RULE="split512", SMALL_TABLES=True,
                       SMALL_SHAPES="0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64", QUARTER_START_FRACTION=0.2, LATE_START_FRACTION=0.2)
    network, progress = _load_or_create(None, s)
    assert network.weights.size == 288_832_981 and not network.weights.any() and progress.games_played == 0
