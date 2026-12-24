"""Tests of Stream L's window player on real games: they need the three checkpoints and Stream K's records, are
skipped without them, and take a few minutes. From the repository root:
    uv run pytest experiments/stream-l/test_replay.py -q"""
import copy
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402
import counterfactual  # noqa: E402
import dataset  # noqa: E402
import replay  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

NEEDED = [common.CHECKPOINTS[k][0] for k in ("main", "split512", "split64")] + [dataset.K + "A-K0-full.pkl"]
pytestmark = pytest.mark.skipif(not all(os.path.exists(path) for path in NEEDED), reason="needs the checkpoints and Stream K's records")
ROOTS = (("A", 0), ("B", 0), ("A", 1))


@pytest.fixture(scope="module")
def nets():
    found = common.load("main", "split512", "split64")
    replay.warm(found)
    return found


@pytest.fixture(scope="module")
def runs():
    return counterfactual.records()


@pytest.fixture(scope="module")
def roots(nets, runs):
    """The first disagreements of a few games, restored: (panel, seed, board, score, generator state, K1's record)."""
    out = []
    for panel, skip in ROOTS:
        seeds = [s for s, g in sorted(runs[(panel, "K1")]["games"].items()) if g.get("switch") and g["switch"]["first_differ"] is not None]
        k1 = runs[(panel, "K1")]["games"][seeds[skip]]
        move = k1["switch"]["first_differ"][0]
        score, board, rng = replay.decision_state(nets, k1["thresholds"][common.ENTER], move - k1["switch"]["entry"])
        out.append((panel, seeds[skip], board, score, rng.bit_generator.state, k1))
    return out


def test_a_root_is_the_recorded_decision(nets, roots):
    for _, _, board, _, _, k1 in roots:
        move, recorded, mass, q64, q512 = k1["switch"]["first_differ"]
        mine64, mine512 = replay.both_values(nets, board)
        assert board == recorded and replay.real_mass(np.uint64(board)) == mass
        assert counterfactual.same_values(mine64, q64) and counterfactual.same_values(mine512, q512)
        assert replay.first_best(mine64) != replay.first_best(mine512)


def test_r0_and_rw_replay_the_recorded_games(nets, runs, roots):
    for panel, seed, *_ in roots[:2]:
        assert counterfactual.root(nets, runs, panel, seed, futures=0)["parity"] == {"R0": True, "RW": True}


def test_a_budget_is_spent_on_split64s_own_decisions(nets, roots):
    for _, _, board, score, saved, k1 in roots:
        q64, q512 = replay.both_values(nets, board)
        spent = {arm: replay.play(nets, board, score, common.restored(saved), budget, full=False)["y"] for arm, budget in counterfactual.ARMS.items()}
        assert (spent["R0"], spent["R1"], spent["R8"]) == (0, 1, 8) and spent["RW"] == k1["switch"]["decisions"] - (k1["switch"]["first_differ"][0] - k1["switch"]["entry"])
        for budget, values in ((1, q64), (0, q512)):
            rng, state = common.restored(saved), replay.new_state(budget)
            _, after, why = replay._leg(nets, False, 0, 1, True, board, score, rng, state, np.zeros(1, np.uint64), np.zeros(8))
            expected = bb.spawn_tile_seeded(bb.move(np.uint64(board), replay.first_best(values))[0], common.restored(saved))
            assert why == replay.MOVED and after == int(expected)


def test_arms_meet_the_same_spawns_and_leave_the_parent_alone(nets, roots):
    _, _, board, score, saved, _ = roots[0]
    before = copy.deepcopy(saved)
    first = replay.play(nets, board, score, common.restored(saved), 8, full=False)
    again = replay.play(nets, board, score, common.restored(saved), 8, full=False)
    assert saved == before and first["to32"] == again["to32"] and first["exit"][:3] == again["exit"][:3]
    draws = [common.stream(21, 0, 5, 2).random(8) for _ in counterfactual.ARMS]
    assert all((d == draws[0]).all() for d in draws)


def test_worker_count_does_not_change_a_result(nets, roots):
    def one(root):
        _, seed, board, score, _, _ = root
        return replay.play(nets, board, score, common.stream(21, 0, seed, 0), 8, full=False)["to32"]

    with ThreadPoolExecutor(1) as single, ThreadPoolExecutor(3) as several:
        assert list(single.map(one, roots)) == list(several.map(one, roots))


def test_a_dead_board_ends_at_once(nets):
    record = replay.play(nets, int(common.DEAD_BOARD), 1_234, common.stream(0))
    assert record["end"] == (1_234, 4, int(common.DEAD_BOARD), 0, "no legal move") and record["first32"] is None and record["exit"] is None and record["y"] == 0


def test_the_first_32768_stops_the_leg_after_its_spawn(nets):
    cells = [14, 14, 13, 12, 3, 5, 9, 11, 2, 4, 6, 8, 0, 1, 2, 1]
    board = sum(e << (4 * i) for i, e in enumerate(cells))
    record = replay.play(nets, board, 400_000, common.stream(1), full=False)
    score, made, moves, _ = record["first32"]
    assert record["end"] is None and record["exit"] is None and moves == 1 and bb.max_exponent(np.uint64(made)) == 15
    assert score >= 400_000 + 32_768 and record["to32"] == (score, 32_768, made, 1)
    assert bb.count_empty(np.uint64(made)) == bb.count_empty(bb.move(np.uint64(board), 2)[0]) - 1


def test_the_exit_is_the_first_board_at_or_past_the_bound(nets, runs):
    """A 4 can carry the mass from 32,510 to 32,514: the exit is the first board with M >= 32,512."""
    games, found = runs[("A", "K0")]["games"], {0: 0, 2: 0}
    for seed, game in sorted(games.items()):
        if common.LEAVE not in game.get("thresholds", {}) or common.ENTER not in game["thresholds"]:
            continue
        over = dataset.mass(game["thresholds"][common.LEAVE][1]) - common.LEAVE
        if found[over] == 2:
            continue
        found[over] += 1
        entry = game["thresholds"][common.ENTER]
        record = replay.play(nets, entry[1], entry[0], common.restored(entry[3]), full=False)
        assert record["exit"][:2] == game["thresholds"][common.LEAVE][:2] and record["exit"][2] + entry[2] == game["thresholds"][common.LEAVE][2]
        assert replay.real_mass(np.uint64(record["exit"][1])) == common.LEAVE + over
        if min(found.values()) == 2:
            break
    assert found == {0: 2, 2: 2}
