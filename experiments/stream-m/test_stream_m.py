"""Stream M's tests; they need the P7 checkpoint. From the repository root:
    uv run pytest experiments/stream-m/test_stream_m.py -q"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-m")
import player  # noqa: E402
import teacher  # noqa: E402
import common  # noqa: E402
import evaluate as L  # noqa: E402
import residual as R  # noqa: E402
import train as T  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(common.CHECKPOINTS["p7"][0]), reason="needs the P7 checkpoint")


@pytest.fixture(scope="module")
def nets():
    return common.load("p7")


@pytest.fixture(scope="module")
def starts():
    return L.arrivals("development")


@pytest.fixture(scope="module")
def tiny(nets, starts):
    """The graph of one greedy continuation's afterstates and runners-up."""
    states, _ = T.collected(nets, None, starts, [(starts[0], 0)], 1_200)
    with ThreadPoolExecutor(2) as pool:
        yield teacher.graph_of(nets, pool, states), pool


def by_recursion(nets, states):
    """The graph's values straight from the rules: every spawn, every move, P7 outside the set."""
    inside, known, wp, lp = {int(s) for s in states}, {}, nets.p7.weights, nets.p7.layout

    def value(after):
        if after not in known:
            total, board = 0.0, np.uint64(after)
            for i in range(16):
                if bb.get_cell(board, i) != 0:
                    continue
                for exponent, chance in ((1, 0.9), (2, 0.1)):
                    spawned, best = np.uint64(after | exponent << (4 * i)), None
                    for action in range(4):
                        moved, reward = bb.move(spawned, action)
                        moved = np.uint64(moved)
                        if moved == spawned:
                            continue
                        if bb.max_exponent(moved) >= 15:
                            worth = R.boundary_value(wp, lp, moved)
                        else:
                            worth = value(int(moved)) if int(moved) in inside else evaluate(wp, lp, moved, spawned)
                        best = reward + worth if best is None else max(best, reward + worth)
                    total += chance / bb.count_empty(board) * (best or 0.0)
            known[after] = total
        return known[after]

    for s in sorted(states.tolist(), key=lambda s: -teacher.masses(np.array([s], np.uint64))[0]):
        value(s)
    return np.array([known[int(s)] for s in states])


def test_the_exact_solver_is_the_fixed_point(nets, tiny):
    g, pool = tiny
    exact = teacher.solved(g)
    assert (g["child"] >= 0).sum() > 50
    assert teacher.backup(g, pool, exact)[1] == 0.0
    assert np.allclose(teacher.swept(g, pool, 1_000)[0], exact, rtol=0, atol=1e-9)
    assert np.allclose(by_recursion(nets, g["states"]), exact, rtol=1e-6)


def test_the_sweeps_are_ls(nets, tiny):
    """L stops early once a sweep changes nothing by a point, as this small graph allows and the real one did not."""
    (g, pool), log = tiny, {}
    base, values, _ = T.replayed(nets, pool, g["states"], log)
    assert np.array_equal(base, g["base"]) and np.array_equal(values, teacher.swept(g, pool, log["sweeps"])[0])


def test_an_edge_that_adds_no_spawn_is_refused(tiny):
    g = dict(tiny[0])
    g["child"] = g["child"].copy()
    row = np.flatnonzero(g["child"][:, 0] >= 0)[0]
    g["child"][row, 0] = np.searchsorted(g["offsets"], row, side="right") - 1
    with pytest.raises(AssertionError):
        teacher.solved(g)


def test_lookup_off_or_holding_p7s_values_is_p7(nets, starts, tiny):
    g, wp, lp = tiny[0], nets.p7.weights, nets.p7.layout
    table, seen = player.index(g["states"], g["base"]), np.zeros(2, np.int64)
    junk = player.index(g["states"], g["base"] + 1e6)
    for start in starts[:8]:
        board, tt = np.uint64(start[2]), new_transpositions()
        original = common.dual(wp, lp, wp, lp, 0.0, 1, 1.0, 0.0, board, 3, new_transpositions())
        assert np.array_equal(player.search(wp, lp, *junk, False, board, 3, tt, seen), original, equal_nan=True) and seen[0] == 0
    board = np.uint64(starts[0][2])
    original = common.dual(wp, lp, wp, lp, 0.0, 1, 1.0, 0.0, board, 3, new_transpositions())
    assert np.array_equal(player.search(wp, lp, *table, True, board, 3, new_transpositions(), seen), original, equal_nan=True) and seen[1] > 0
    assert not np.array_equal(player.search(wp, lp, *junk, True, board, 3, new_transpositions(), seen), original, equal_nan=True)


def test_the_table_finds_exactly_its_boards(tiny):
    g = tiny[0]
    keys, held = player.index(g["states"], g["base"])
    assert all(held[player.slot_of(keys, s)] == v for s, v in zip(g["states"], g["base"]))
    others = np.setdiff1d(g["states"] + np.uint64(1), g["states"])
    assert all(player.slot_of(keys, b) == -1 for b in others)


def test_an_arm_holding_p7s_values_replays_ls_saved_games(nets, starts, tiny):
    import pickle
    saved = pickle.load(open(common.DATA + "l3-screen-development-P7.pkl", "rb"))["to32"]
    table = player.index(tiny[0]["states"], tiny[0]["base"])
    for start in starts[:4]:
        mine, theirs = player.play(nets.p7, table, start), saved[start[0]]
        assert (mine["score"], mine["board"], mine["moves"], mine["hit"]) == (theirs["to32"][0], theirs["to32"][2], theirs["to32"][3], theirs["first32"] is not None)
        assert sum(c[player.CHANGED] for c in mine["counts"]) == 0
