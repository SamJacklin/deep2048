"""Checks on the runner and on why the candidate converts less, from saved rows only and decided after the result. From the repository root:
    uv run python experiments/stream-n/explain.py
Checks each success against the game's arithmetic and its generator's stream, and every start whose exit is K0's own
saved state at mass 32,768 against the archive. Then puts the supplied four-move upper bound (bound.py) on every live
crossing of the candidate and compares it with the hits."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analyse import HERE, K, archive, join, read
from bound import f
from rebuild import cells, mass, potential


def consistent(exit, first, moves):
    """Whether a success follows from its exit in that many moves: each spawn adds 2 or 4, each merge its points, and
    each spawn draws one double and at most one 32-bit integer (none when a single cell is empty)."""
    score, board, _, state = first
    before = int(exit["board"], 16)
    fours = (mass(board) - exit["mass"] - 2 * moves) // 2
    points = potential(board) - potential(before) - 4 * fours
    rng = np.random.PCG64()
    rng.state = exit["rng"]
    rng.advance(moves)
    reached = False
    for _ in range(moves // 2 + 2):
        reached = reached or rng.state["state"] == state["state"]
        rng.advance(1)
    return 0 <= fours <= moves and score - exit["score"] == points and reached


def bound(board):
    return f(tuple(cells(board)), 4)


if __name__ == "__main__":
    games = {p: archive(K / f"{p}-K0-full.pkl", p) for p in "AB"}
    rows = join(read(HERE / "exits.jsonl.gz"), read(HERE / "data/n-conversions.jsonl"))
    hits = [r for r in rows if r["hit"]]
    assert all(consistent(r["exit"], r["first32"], r["moves"]) for r in hits)
    print(f"{len(hits):,} successes agree with their exits in points, mass and generator draws")
    crossings, same = [r for r in rows if r["exit"]["alive"] and r["exit"]["crossed"]], 0
    for r in crossings:
        g, x = games[r["panel"]][r["seed"]], r["exit"]
        k = g["thresholds"].get(32768)
        if k and (int(k[0]), int(k[1]), k[3]) == (x["score"], int(x["board"], 16), x["rng"]):
            same += 1
            assert (r["hit"], r["score"]) == (g["first32"] is not None, g["to32"][0]), r["seed"]
            if r["hit"]:
                assert (r["first32"][1], r["first32"][3], r["moves"]) == (int(g["first32"][1]), g["first32"][3], g["first32"][2] - k[2]), r["seed"]
    print(f"{same:,} candidate exits are K0's own saved state, and every one ends exactly as the archive does")
    with ProcessPoolExecutor(8) as pool:
        upper = np.array(list(pool.map(bound, [int(r["exit"]["board"], 16) for r in crossings], chunksize=32)))
    hit = np.array([r["hit"] for r in crossings])
    out = {"successes_checked": len(hits), "same_state_as_k0": same, "live_crossings": len(crossings), "upper_bound": float(upper.sum()), "hits": int(hit.sum())}
    print(f"{len(crossings):,} live crossings: upper bound {upper.sum():,.1f} ({upper.mean():.1%}), hits {hit.sum():,} ({hit.mean():.1%})")
    (HERE / "data/explain.json").write_text(json.dumps(out, indent=1) + "\n")
