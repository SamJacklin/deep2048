"""Tests of Stream K's player on real games: they need the three checkpoints and panel A's files, are skipped without
them, and take a few minutes. From the repository root:
    uv run pytest experiments/stream-k/test_replay.py -q"""
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import player  # noqa: E402
from experiments.audit import ref  # noqa: E402
from deep_2048.agents.ntuple.network import evaluate  # noqa: E402
from deep_2048.agents.ntuple.search import _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402
from policy import ARMS, real_mass  # noqa: E402

pytestmark = pytest.mark.skipif(not all(os.path.exists(path) for path, _ in player.CHECKPOINTS.values()) or not os.path.exists(ref.QUARTER), reason="needs the checkpoints and panel A")
GAMES = 32
PLAYED = ("to32", "first32", "thresholds", "end")


@pytest.fixture(scope="module")
def nets():
    return player.load()


@pytest.fixture(scope="module")
def starts():
    return pickle.load(open(ref.QUARTER, "rb"))["games"]


@pytest.fixture(scope="module")
def seeds(starts):
    return [s for s in sorted(starts) if starts[s][2] != 0][:GAMES]


def games(nets, starts, seeds, arm, stop="to32", shadow=False, workers=10):
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(seeds, pool.map(lambda s: player.play(nets, arm, s, starts[s], stop, shadow), seeds)))


@pytest.fixture(scope="module")
def k0(nets, starts, seeds):
    return games(nets, starts, seeds, "K0", "full")


@pytest.fixture(scope="module")
def k1(nets, starts, seeds):
    return games(nets, starts, seeds, "K1", "full", shadow=True)


def same(a, b, fields=PLAYED):
    return all(a[f] == b[f] for f in fields)


def archived(stem):
    return np.load(ref.GAMES + stem + ".npy"), np.load(ref.GAMES + stem + "-boards.npy")


@pytest.mark.parametrize("arm, stem", [("K0", "q4-split512-beta0-boundary-to32-d3-4000"), ("K5", "q4-split64-beta0-boundary-to32-d3-4000")])
def test_a_single_network_replays_its_archived_games(nets, starts, seeds, arm, stem):
    x, boards = archived(stem)
    for seed, g in games(nets, starts, seeds, arm).items():
        assert g["to32"][:3] == (x[seed, 0], x[seed, 1], int(boards[seed, 1]))


def test_split512_replays_the_archived_games_after_the_32768(nets, k0):
    """The archive gave each board at the first 32768 a new random stream (post32.py), so it is replayed from those
    streams; a game's own stream is checked against the reference's code."""
    x, boards = archived("post32-split512-beta0-boundary-d3-4000")
    at32 = pickle.load(open(ref.POST32, "rb"))["games"]
    made = [seed for seed, g in k0.items() if g["first32"]]
    assert len(made) > GAMES // 2
    for seed in made:
        g = k0[seed]
        assert (g["first32"][0], g["first32"][1]) == (at32[seed][0], at32[seed][2])
        replayed = player.extend(nets, {**g, "first32": (*g["first32"][:3], at32[seed][4]), "end": None})
        assert replayed["end"][:3] == (x[seed, 0], x[seed, 1], int(boards[seed, 1]))
    e, a = nets.main, nets.split512
    for seed in made[:6]:
        score, board, _, state = k0[seed]["first32"]
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        again = ref.game(e.weights, e.layout, a.weights, a.layout, a.weights, a.layout, 0.0, 3, False, True, 1.0, 0.0, False, False, np.uint64(board), score, rng)
        assert k0[seed]["end"][:3] == (again[0], again[1], int(again[3]))


def test_the_sham_is_k0_and_takes_the_switch(nets, starts, seeds, k0):
    sham = games(nets, starts, seeds, "K0-sham", "full")
    entered = 0
    for seed in seeds:
        assert same(sham[seed], k0[seed])
        live_entry = 32_000 in k0[seed]["thresholds"] and k0[seed]["thresholds"][32_000][4] > 0
        assert (sham[seed]["switch"]["decisions"] > 0) == live_entry and sham[seed]["switch"]["turns"] == live_entry
        assert k0[seed]["switch"]["decisions"] == 0
        entered += live_entry
    assert entered > GAMES // 2


def test_k1_is_k0_until_the_entry(seeds, k0, k1):
    parted = 0
    for seed in seeds:
        a, b = k0[seed], k1[seed]
        for mass in (31_744, 32_000):
            assert a["thresholds"].get(mass) == b["thresholds"].get(mass)
        if 32_000 not in a["thresholds"] or a["thresholds"][32_000][4] == 0:
            assert same(a, b) and b["switch"]["decisions"] == 0
        parted += not same(a, b)
    assert parted > 0


def test_k1_gives_split64_one_turn_between_the_thresholds(seeds, k1):
    for g in k1.values():
        entry, leave, switch = g["thresholds"].get(32_000), g["thresholds"].get(32_512), g["switch"]
        assert switch["turns"] <= 1
        if entry and entry[4] > 0:
            assert switch["entry"] == entry[2]
            last = leave[2] if leave else g["to32"][3]
            assert switch["decisions"] == last - entry[2]
            if leave and leave[4] > 0:
                assert switch["return"] == leave[2]


def test_a_game_carried_on_from_a_saved_stop_ends_the_same(nets, seeds, k1):
    stops = [(seed, stop) for seed in seeds for mass in (32_000, 32_512) if (stop := k1[seed]["thresholds"].get(mass)) and stop[4] > 0]
    assert len(stops) > GAMES
    with ThreadPoolExecutor(10) as pool:
        carried = list(pool.map(lambda at: player.play(nets, "K1", at[0], (at[1][0], 16384, at[1][1], at[1][1], at[1][3]), "full"), stops))
        made = [seed for seed in seeds if k1[seed]["first32"]]
        ends = list(pool.map(lambda seed: player.extend(nets, {**k1[seed], "end": None})["end"], made))
    for (seed, _), again in zip(stops, carried):
        g = k1[seed]
        assert again["end"][:3] == g["end"][:3] and again["to32"][:3] == g["to32"][:3] and (again["first32"] is None) == (g["first32"] is None)
        if g["first32"]:
            assert (again["first32"][0], again["first32"][1], again["first32"][3]) == (g["first32"][0], g["first32"][1], g["first32"][3])
    assert all(end == k1[seed]["end"] for seed, end in zip(made, ends))


def test_workers_shadow_and_order_change_nothing(nets, starts, seeds, k0, k1):
    few = seeds[:8]
    alone = games(nets, starts, few, "K1", workers=1)
    again = games(nets, starts, few, "K0", "full", workers=3)
    for seed in few:
        assert same(alone[seed], k1[seed], PLAYED[:3]) and same(again[seed], k0[seed])
        assert k1[seed]["switch"]["shadow"] and not alone[seed]["switch"]["shadow"]
        assert {k: v for k, v in alone[seed]["switch"].items() if k in ("decisions", "turns", "entry", "return")} == {k: v for k, v in k1[seed]["switch"].items() if k in ("decisions", "turns", "entry", "return")}


def test_the_shadow_names_a_board_where_the_networks_part(seeds, k1):
    found = 0
    for g in k1.values():
        first = g["switch"]["first_differ"]
        if first:
            move, board, mass, chosen, other = first
            assert 32_000 <= mass < 32_512 and mass == real_mass(np.uint64(board)) and g["switch"]["entry"] <= move
            assert player.first_best(np.array(chosen)) != player.first_best(np.array(other)) and g["switch"]["differ"] >= 1
            found += 1
        else:
            assert g["switch"]["differ"] == 0
    assert found > 0


@njit
def _plain_state(w, lay, board, depth):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _plain_afterstate(w, lay, afterstate, board, depth - 1))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _plain_afterstate(w, lay, afterstate, state, depth):
    if depth == 0:
        if bb.max_exponent(afterstate) >= 15:
            halved = ref.halved_above_gap(afterstate)
            return evaluate(w, lay, halved, halved)
        return evaluate(w, lay, afterstate, state)
    cell_probability, expected = 1.0 / bb.count_empty(afterstate), 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            expected += cell_probability * spawn_probability * _plain_state(w, lay, afterstate | (exponent << np.uint64(4 * i)), depth)
    return expected


@njit
def plain_values(w, lay, board, depth):
    """The search of a board holding a 16384 and no 32768 with no transposition table."""
    values = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            values[action] = reward + _plain_afterstate(w, lay, afterstate, board, depth - 1)
    return values


def test_the_search_is_the_same_without_its_table(nets, k0, k1):
    boards = sorted({stop[1] for played in (k0, k1) for g in played.values() for stop in g["thresholds"].values() if stop[4] > 0})[:60]
    assert len(boards) >= 40
    for network in (nets.split512, nets.split64):
        table = new_transpositions()
        for board in boards:
            cached = ref.dual(network.weights, network.layout, network.weights, network.layout, 0.0, 1, 1.0, 0.0, np.uint64(board), 3, table)
            plain = plain_values(network.weights, network.layout, np.uint64(board), 3)
            assert np.array_equal(cached, plain, equal_nan=True)


def test_whole_games_from_the_deal_replay_the_archive(nets):
    x = np.load(ref.GAMES + "two-three-split512-beta0-boundary-d3-2000.npy")
    whole = list(range(10))
    with ThreadPoolExecutor(10) as pool:
        played = list(pool.map(lambda s: (player.play(nets, "K0", s, None, "full"), player.play(nets, "K0-sham", s, None, "full")), whole))
    for seed, (g, sham) in zip(whole, played):
        assert g["end"][:2] == (x[seed, 0], x[seed, 1]) and same(g, sham)


def test_every_arm_has_a_route():
    assert set(ARMS) >= {"K0", "K0-sham", "K1", "K2", "K3", "K4", "K5"}
