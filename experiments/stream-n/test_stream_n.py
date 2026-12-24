"""Stream N's checks without checkpoints. From the repository root:
    uv run pytest experiments/stream-n/test_stream_n.py"""
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402
import finish  # noqa: E402

RULE = json.loads((HERE / "decision.json").read_text())
STATE = {"state": {"state": 2**127 + 1, "inc": 2**126 + 3}, "bit_generator": "PCG64", "has_uint32": 1, "uinteger": 7}


@pytest.fixture(scope="module")
def handoffs():
    return analyse.read(HERE / "exits.jsonl.gz")


def start(seed=1, alive=True, k0_hit=False):
    return {"panel": "A", "seed": seed, "k0_hit": k0_hit, "k0_to32": 100, "k0_end": 100, "exit": {"alive": alive, "score": 100, "rng": STATE}}


def made(seed=1, board=0xF21, score=150, k0_hit=False):
    return {"seed": seed, "panel": "A", "k0_hit": k0_hit, "hit": True, "score": score, "moves": 3, "first32": [score, board, 3, STATE]}


def outcome(a, b, lower):
    """A result with the given hits on each panel and lower endpoint."""
    hits = {"A": a, "B": b, "AB": a + b}
    return {t: {"starts": RULE["starts"][t], "k0_hits": RULE["k0_hits"][t], "hits": hits[t], "pp": {"lower": lower}} for t in hits}


def test_the_handoffs_are_the_frozen_ones(handoffs):
    assert hashlib.sha256((HERE / "exits.jsonl.gz").read_bytes()).hexdigest() in RULE["candidate"]
    assert len({(h["panel"], h["seed"]) for h in handoffs}) == len(handoffs) == 5729
    kind = lambda x: "dead" if not x["alive"] else "crossing" if x["crossed"] else "fallback"
    assert Counter(kind(h["exit"]) for h in handoffs) == {"crossing": 5144, "fallback": 161, "dead": 424}
    assert {p: sum(h["k0_hit"] for h in handoffs if h["panel"] == p) for p in "AB"} == {"A": 2232, "B": 2276}


def test_the_generator_survives_json():
    rng = np.random.default_rng(3)
    rng.integers(0, 5, dtype=np.uint32)
    other = np.random.default_rng()
    other.bit_generator.state = json.loads(json.dumps(rng.bit_generator.state))
    assert rng.bit_generator.state["has_uint32"] == 1
    assert list(rng.integers(0, 9, 20)) == list(other.integers(0, 9, 20)) and rng.random() == other.random()


def test_a_hit_is_a_tile():
    assert analyse.join([start()], [made()])[0]["hit"]
    with pytest.raises(AssertionError):
        analyse.join([start()], [made(board=0xEE1)])  # tiles summing to 32768 are not the tile
    with pytest.raises(AssertionError):
        analyse.join([start()], [{**made(), "hit": False}])
    with pytest.raises(AssertionError):
        analyse.join([start(alive=False)], [made()])


def test_the_join_is_one_to_one():
    for rows in ([], [made(), made()], [made(seed=2)]):
        with pytest.raises(AssertionError):
            analyse.join([start()], rows)


def test_paired_arithmetic():
    p = analyse.paired([100, 0, 100, 100], [0, 0, 100, 0])
    half = 1.96 * np.std([100, 0, 0, 100], ddof=1) / 2
    assert p["n"] == 4 and p["mean"] == 50 and np.allclose([p["lower"], p["upper"]], [50 - half, 50 + half])


@pytest.mark.parametrize("result, passes", [((2300, 2323, 0.01), True), ((2300, 2322, 0.01), False), ((2232, 2400, 0.01), False), ((2400, 2276, 0.01), False), ((2300, 2323, 0.0), False)])
def test_the_decision_rule(result, passes):
    assert analyse.decide(outcome(*result), RULE)["passes"] is passes


def test_the_rule_refuses_another_comparison():
    other = copy.deepcopy(outcome(2300, 2323, 1))
    other["A"]["starts"] -= 1
    with pytest.raises(AssertionError):
        analyse.decide(other, RULE)


def test_untouched_games_count_zero():
    games = {p: {s: {"end": (1000 * s,)} for s in seeds} for p, seeds in (("A", (1, 2, 3, 4)), ("B", (5, 6)))}
    rows = [{"panel": "A", "seed": 1, "hit": True, "score": 10}, {"panel": "A", "seed": 2, "hit": False, "score": 500}, *({"panel": "B", "seed": s, "hit": False, "score": 1000 * s} for s in (5, 6))]
    final = analyse.finals(rows, [{"seed": 1, "end": 5000}], games)
    assert final["A"]["starts"]["difference"]["mean"] == (4000 - 1500) / 2
    assert final["A"]["all"]["difference"]["mean"] == (4000 - 1500) / 4 and final["A"]["all"]["difference"]["n"] == 4


def test_a_rerun_picks_up_whole_rows(tmp_path):
    rows, path = [start(1), start(2)], tmp_path / "out.jsonl"
    path.write_text(json.dumps(made(1)) + "\n" + json.dumps(made(2))[:20])
    assert set(finish.completed(path, rows)) == {1} and path.read_text() == json.dumps(made(1)) + "\n"
    path.write_text((json.dumps(made(1)) + "\n") * 2)
    with pytest.raises(AssertionError):
        finish.completed(path, rows)
