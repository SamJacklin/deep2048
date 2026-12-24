"""Tests of Stream L's correction to frozen P7: they need the Main and P7 checkpoints and the chain512 boards, are
skipped without them, and take a few minutes. From the repository root:
    uv run pytest experiments/stream-l/test_residual.py -q"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402
import evaluate  # noqa: E402
import residual as R  # noqa: E402
import train  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate as network_value  # noqa: E402
from deep_2048.agents.ntuple.search import new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

NEEDED = [common.CHECKPOINTS[k][0] for k in ("main", "p7")] + [evaluate.CHAIN]
pytestmark = pytest.mark.skipif(not all(os.path.exists(path) for path in NEEDED), reason="needs the checkpoints and the chain512 boards")
LAST_SPAWN_ENDS_IT = sum(e << (4 * i) for i, e in enumerate([0, 3, 5, 3, 3, 5, 3, 5, 5, 3, 5, 3, 3, 5, 3, 5]))


@pytest.fixture(scope="module")
def nets():
    return common.load("main", "p7")


@pytest.fixture(scope="module")
def boards():
    return evaluate.chain_boards()[:24]


@pytest.fixture(scope="module")
def noisy():
    return common.stream(99).normal(0, 300, (R.TABLES, R.SIZE)).astype(np.float32)


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def reference(nets, board, tt):
    return common.dual(nets.p7.weights, nets.p7.layout, nets.p7.weights, nets.p7.layout, 0.0, 1, 1.0, 0.0, np.uint64(board), 3, tt)


def test_a_table_of_zeros_is_p7(nets, boards):
    zeros, tt, mine = R.new_table(), new_transpositions(), new_transpositions()
    for start in boards:
        assert R.eligible(np.uint64(start[2]))
        assert same(R.search(nets.p7.weights, nets.p7.layout, zeros, True, 1, np.uint64(start[2]), 3, mine), reference(nets, start[2], tt))
    for start in boards[:4]:
        plain, zeroed = evaluate.to32(nets, nets.p7, None, start), evaluate.to32(nets, nets.p7, zeros, start)
        assert plain["to32"] == zeroed["to32"] and zeroed["eligible"] > 0 and plain["eligible"] == 0


def test_one_search_leaves_nothing_for_the_next(nets, boards, noisy):
    zeros, tt = R.new_table(), new_transpositions()
    for start in boards[:8]:
        board = np.uint64(start[2])
        changed = R.search(nets.p7.weights, nets.p7.layout, noisy, True, 1, board, 3, tt)
        R.leaves(nets.p7.weights, nets.p7.layout, noisy, True, board, R.first_best(changed), 3, tt, np.zeros(4096, np.uint64), np.zeros(4096))
        assert not same(changed, reference(nets, board, new_transpositions()))
        assert same(R.search(nets.p7.weights, nets.p7.layout, zeros, True, 1, board, 3, tt), reference(nets, board, new_transpositions()))
        assert same(reference(nets, board, tt), reference(nets, board, new_transpositions()))


def test_the_correction_is_in_score_points(nets, boards):
    """A table that adds 80 to every afterstate raises a move's value by 80 times the chance its game is still going
    three moves on: no 32768 is that near, and a board with no legal move is worth nothing."""
    constant, zeros, tt = np.full((R.TABLES, R.SIZE), 10.0, np.float32), R.new_table(), new_transpositions()
    leaf_boards, weights, whole = np.zeros(4096, np.uint64), np.zeros(4096), 0
    for start in boards[:8]:
        board = np.uint64(start[2])
        shift = R.search(nets.p7.weights, nets.p7.layout, constant, True, 1, board, 3, tt) - R.search(nets.p7.weights, nets.p7.layout, zeros, True, 1, board, 3, tt)
        for action in np.flatnonzero(~np.isnan(shift)):
            count = R.leaves(nets.p7.weights, nets.p7.layout, constant, True, board, action, 3, tt, leaf_boards, weights)
            alive = weights[:count].sum()
            assert alive <= 1 + 1e-9 and shift[action] == pytest.approx(80.0 * alive, abs=1e-6)
            whole += alive > 1 - 1e-9
        afterstate = np.uint64(bb.move(board, R.first_best(shift))[0])
        assert R.corrected(nets.p7.weights, nets.p7.layout, constant, True, afterstate, board) == pytest.approx(network_value(nets.p7.weights, nets.p7.layout, afterstate, board) + 80.0)
    assert whole > 8


def test_a_32768_keeps_p7s_boundary_reading(nets, noisy):
    made = np.uint64(sum(e << (4 * i) for i, e in enumerate([15, 13, 12, 11, 3, 5, 9, 10, 2, 4, 6, 8, 0, 1, 2, 1])))
    halved = np.uint64(common.halved_above_gap(made))
    assert R.corrected(nets.p7.weights, nets.p7.layout, noisy, True, made, made) == network_value(nets.p7.weights, nets.p7.layout, halved, halved)
    assert not R.eligible(made)


def test_leaf_probabilities_sum_to_one_and_carry_the_gradient(nets, boards, noisy):
    tt, leaf_boards, weights = new_transpositions(), np.zeros(4096, np.uint64), np.zeros(4096)
    cells, coefficients = np.zeros(4096 * R.TABLES, np.int64), np.zeros(4096 * R.TABLES)
    for start in boards[:6]:
        board = np.uint64(start[2])
        action = R.first_best(R.search(nets.p7.weights, nets.p7.layout, noisy, True, 1, board, 3, tt))
        count = R.leaves(nets.p7.weights, nets.p7.layout, noisy, True, board, action, 3, tt, leaf_boards, weights)
        assert 0 < weights[:count].sum() <= 1 + 1e-9 and (weights[:count] > 0).all()
        value, n = train.gradient(nets.p7.weights, nets.p7.layout, noisy, board, action, tt, leaf_boards, weights, cells, coefficients)
        direction = np.bincount(cells[:n], coefficients[:n], minlength=R.WEIGHTS)
        stepped = (noisy.reshape(-1) + 0.01 * direction).astype(np.float32).reshape(R.TABLES, R.SIZE)
        after = R.search(nets.p7.weights, nets.p7.layout, stepped, True, 1, board, 3, tt)[action]
        assert after - value == pytest.approx(0.01 * float(direction @ direction), rel=0.02)


def test_td_steps_towards_the_target_and_the_end_is_worth_nothing(nets, boards):
    table, sums, sizes, stats = R.new_table(), np.zeros((R.TABLES, R.SIZE)), np.zeros((R.TABLES, R.SIZE)), np.zeros(6)
    board = np.uint64(boards[0][2])
    afterstate = np.uint64(bb.move(board, R.first_best(reference(nets, board, new_transpositions())))[0])
    before = R.corrected(nets.p7.weights, nets.p7.layout, table, True, afterstate, board)
    train._td_update(nets.p7.weights, nets.p7.layout, table, sums, sizes, train.RATE, afterstate, board, before + 1_000.0, stats)
    assert R.corrected(nets.p7.weights, nets.p7.layout, table, True, afterstate, board) - before == pytest.approx(train.RATE * 1_000.0, rel=1e-4)
    for _ in range(4_000):
        train._td_update(nets.p7.weights, nets.p7.layout, table, sums, sizes, 1.0, afterstate, board, 0.0, stats)
    assert abs(R.corrected(nets.p7.weights, nets.p7.layout, table, True, afterstate, board)) < 1.0
    dead, untouched = R.new_table(), np.zeros(6)
    train.td_continuation(nets.p7.weights, nets.p7.layout, dead, sums, sizes, train.RATE, common.DEAD_BOARD, common.stream(0), untouched)
    assert untouched[train.ENDS] == 1 and untouched[train.UPDATES] == 0 and not dead.any()


def test_replay_backs_up_the_end_and_one_move_exactly(nets, boards):
    with ThreadPoolExecutor(2) as pool:
        base, values, _ = train.replayed(nets, pool, np.array([LAST_SPAWN_ENDS_IT], np.uint64), {})
        assert values[0] == 0.0 and base[0] == network_value(nets.p7.weights, nets.p7.layout, np.uint64(LAST_SPAWN_ENDS_IT), np.uint64(LAST_SPAWN_ENDS_IT))
        board = np.uint64(boards[0][2])
        afterstate = np.uint64(bb.move(board, R.first_best(reference(nets, board, new_transpositions())))[0])
        _, values, anchor = train.replayed(nets, pool, np.array([afterstate], np.uint64), {})
    expected, total, tt, none = 0.0, 0.0, new_transpositions(), np.zeros((R.TABLES, 1), np.float32)
    for i in range(16):
        if bb.get_cell(afterstate, i) == 0:
            for exponent, probability in ((1, 0.9), (2, 0.1)):
                spawned = afterstate | np.uint64(exponent << (4 * i))
                found = R.search(nets.p7.weights, nets.p7.layout, none, False, 1, spawned, 1, tt)
                expected += probability / bb.count_empty(afterstate) * np.nanmax(found)
                total += probability / bb.count_empty(afterstate)
    assert total == pytest.approx(1.0) and values[0] == pytest.approx(expected, rel=1e-6) and anchor[0] != 0


def test_the_correction_fits_the_budget_and_p7_is_untouched(nets, boards, tmp_path, monkeypatch):
    assert R.WEIGHTS == 8 * 2**20 == 8_388_608 and R.new_table().shape == (8, 2**20) and R.new_table().dtype == np.float32
    assert nets.p7.weights.size == nets.p7.layout.n_weights == R.P7_LATE_WEIGHTS and R.P7_LATE_WEIGHTS + R.WEIGHTS <= R.SPLIT512_LATE_WEIGHTS
    before = R.table_sha(nets.p7.weights)
    monkeypatch.setattr(common, "DATA", str(tmp_path) + "/")
    train.train_a(nets, boards, [40], name="t")
    facts = R.save("u", R.load("t-40"), {})
    assert facts["weights"] == R.WEIGHTS and facts["bytes"] == 4 * R.WEIGHTS and facts["nonzero"] > 0
    assert R.table_sha(nets.p7.weights) == before
    for name in ("main", "p7"):
        assert common.sha(common.CHECKPOINTS[name][0]) == common.CHECKPOINTS[name][1]
