"""Stream P's tests. From the repository root: uv run pytest experiments/stream-p/test_stream_p.py"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import futures  # noqa: E402
from futures import PROTOCOL, bb, player, ref  # noqa: E402

# Loaded by path: importing futures puts Stream O's analyse.py ahead of this stream's
_spec = importlib.util.spec_from_file_location("analyse_p", HERE / "analyse.py")
analyse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyse)
SPLIT512 = player.CHECKPOINTS["split512"][0]


@pytest.fixture(scope="module")
def net():
    if not os.path.exists(SPLIT512) or not os.path.exists(ref.QUARTER_B):
        pytest.skip("needs Split512 and panel B")
    return futures.NTupleNetwork.load(SPLIT512)[0]


@pytest.fixture(scope="module")
def roots(net):
    games = [(s, g) for s, g in futures.controls("B").items() if futures.ENTRY in g["thresholds"] and g["thresholds"][futures.ENTRY][4]][:12]
    return [r for s, g in games for r in futures.roots_of(net, "B", s, g)]


def test_roots_are_drawn_decisions(roots):
    assert len(roots) == 24
    for r in roots:
        assert bb.move(np.uint64(r["board"]), r["best"])[0] != r["board"] and bb.max_exponent(np.uint64(r["board"])) == 14
        assert r["other"] == -1 or bb.move(np.uint64(r["board"]), r["other"])[0] != r["board"]


@pytest.mark.parametrize("top_cell", [False, True])
def test_a_future_is_the_reference_player(net, roots, top_cell):
    """The reference's own game function, from the same board and generator, after either move. A 16384 in the last cell
    makes the board too big for a signed integer."""
    root = next(r for r in roots if r["other"] >= 0 and (r["board"] >= 2**63) == top_cell)
    played = futures.play(net, root, "screen", 6)
    for name in ("best", "other"):
        for future in range(6):
            rng = futures.stream("B", root["seed"], root["decision"], "screen", future)
            after = np.uint64(bb.move(np.uint64(root["board"]), root[name])[0])
            board = np.uint64(bb.spawn_tile_seeded(after, rng))
            _, tile, _, _ = ref.game(net.weights, net.layout, net.weights, net.layout, net.weights, net.layout, 0.0, 3, True, True, 1.0, 0.0, False, False, board, 0, rng)
            assert (tile == 32768) == (played[name][future] == "1")


def test_no_two_streams_are_the_same():
    keys = [(p, s, d, f, n) for p in "AB" for s in (0, 1) for d in (0, 1) for f in futures.PHASES for n in range(4)]
    assert len({futures.stream(*k).bit_generator.state["state"]["state"] for k in keys}) == len(keys)


def test_the_runner_up_follows_the_tie_rule():
    values = np.array([5.0, np.nan, 7.0, 5.0])
    assert futures.second_best(values, 2) == 0 and futures.second_best(np.array([np.nan, 1.0, np.nan, np.nan]), 1) == -1


def drawn(rng, effect, games=600):
    """Boards whose moves convert at 0.7 and 0.7 + effect, put through the screen and the test."""
    rows = []
    text = lambda p, n: "".join("1" if x else "0" for x in rng.random(n) < p)
    for seed in range(games):
        for decision in range(2):
            screen = {"best": text(0.7, 32), "other": text(0.7 + effect, 32)}
            switched = futures.lead(screen) >= PROTOCOL["switch_if_net_hits_at_least"]
            rows.append({"seed": seed, "decisions": 100, "decision": decision, "best": 0, "other": 1, "margin": 5.0, "d4": 0, "screen": screen, "test": {"best": text(0.7, 256), "other": text(0.7 + effect, 256)} if switched else None})
    return rows


def test_selection_is_not_mistaken_for_a_gain():
    rows = drawn(np.random.default_rng(1), 0.0)
    analyse.check(rows)
    s = analyse.summarise(rows, 1000)
    assert s["screen_on_switched"]["mean"] > 12 and abs(s["primary"]["mean"]) < 3 * s["primary"]["se"] and s["spread"]["root"] < 5


def test_a_real_gain_is_found_and_summed():
    rows = drawn(np.random.default_rng(2), 0.1)
    s = analyse.summarise(rows, 1000)
    assert abs(s["primary"]["mean"] - 10) < 1 and s["primary"]["lower"] > 0 and 8 < s["spread"]["root"] < 12
    share = s["switched"] / s["drawn"]
    assert np.isclose(s["summed_gain"]["mean"], 600 * 100 * share * s["primary"]["mean"] / 1000)


def test_clustered_errors():
    v = [1.0, 1.0, 3.0, 3.0]
    c = analyse.clustered(v, [1, 1, 2, 2])
    assert c["mean"] == 2 and np.isclose(c["se"], np.sqrt(2 * 8) / 4)
    assert json.loads(json.dumps(c)) == c
