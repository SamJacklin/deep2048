"""Stream P: the depth-3 search's best two moves on one board, judged over many futures. From the repository root:
    uv run python experiments/stream-p/futures.py PANEL [--pilot] [--workers N]
Three phases, in shards written whole and reused by a rerun: `roots` follows each K0 game from its saved state at mass
32,512 to its archived end and draws two of its decisions; `screen` plays 32 futures after each move; `test` plays 256
fresh ones on the boards where the runner-up led the screen by protocol.json's count. --pilot does the first shard of
each phase; the full run picks it up.

A future is a spawn stream of its own: both moves of a board get the same one, and no stream is shared by two boards,
phases or futures. K0 (Split512 at full-width depth 3, dual.py's own search) finishes each. Writes data/PANEL.jsonl, a
row a drawn decision with every future's outcome as a string of 0s and 1s."""
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stream-o"), str(HERE.parents[1])]
from probe import controls, margin, player, ref, write  # noqa: E402
from deep_2048.agents.ntuple import NTupleNetwork  # noqa: E402
from deep_2048.agents.ntuple.search import new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
ENTRY, SHARD, LIMIT = 32_512, 200, 400
PHASES = {"roots": 0, "screen": 1, "test": 2}
CODE = ("experiments/stream-p/futures.py", "experiments/stream-o/probe.py", "experiments/stream-k/player.py", "experiments/search/dual.py", "deep_2048/agents/ntuple/search.py")
_dual = ref.dual


@njit(nogil=True)
def finish(w, lay, board0, rng, table, path):
    """K0 from a board to its first 32768 or its end: (made it, last board, points, decisions), the boards it decided in `path`."""
    board, score, made = np.uint64(board0), 0, 0
    while bb.max_exponent(board) < 15:
        best = player.first_best(_dual(w, lay, w, lay, 0.0, 1, 1.0, 0.0, board, 3, table))
        if best < 0:
            return False, board, score, made
        if made < len(path):
            path[made] = board
        board, reward = bb.move(board, best)
        score += reward
        made += 1
        board = bb.spawn_tile_seeded(board, rng)
    return True, board, score, made


@njit(nogil=True)
def values_at(w, lay, board, depth, table):
    return _dual(w, lay, w, lay, 0.0, 1, 1.0, 0.0, np.uint64(board), depth, table)


def stream(panel, seed, decision, phase, future=0):
    """The generator of one future, or of a game's draw of decisions."""
    return np.random.default_rng([20261225, "AB".index(panel), seed, decision, PHASES[phase], future])


def second_best(values, best):
    """The runner-up by the reference's tie rule, -1 if the board has one legal move."""
    others = values.copy()
    others[best] = np.nan
    return int(player.first_best(others))


def roots_of(net, panel, seed, game):
    """The decisions drawn from one K0 game, which must first reach its archived end again."""
    score, board, _, state, _ = game["thresholds"][ENTRY]
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    path, table = np.zeros(LIMIT, np.uint64), new_transpositions()
    made, last, points, count = finish(net.weights, net.layout, np.uint64(board), rng, table, path)
    assert (bool(made), int(last), int(score + points)) == (game["first32"] is not None, int(game["to32"][2]), int(game["to32"][0])) and 0 < count <= LIMIT, f"seed {seed} does not replay"
    drawn = np.sort(stream(panel, seed, 0, "roots").choice(count, min(PROTOCOL["roots_per_game"], count), replace=False))
    out = []
    for decision in drawn:
        root = path[decision]
        three = values_at(net.weights, net.layout, root, 3, table)
        best = int(player.first_best(three))
        other = second_best(three, best)
        four = values_at(net.weights, net.layout, root, 4, table)
        out.append({"panel": panel, "seed": seed, "decisions": int(count), "decision": int(decision), "board": int(root), "best": best, "other": other,
                    "margin": float(margin(three, best)) if other >= 0 else None, "d4": int(player.first_best(four))})
    return out


def play(net, root, phase, count):
    """Each future's outcome after the best move and after the runner-up, as two strings, and the decisions played."""
    table, unused, out, moves = new_transpositions(), np.zeros(0, np.uint64), {}, 0
    for name in ("best", "other"):
        after, hits = np.uint64(bb.move(np.uint64(root["board"]), root[name])[0]), []
        for future in range(count):
            rng = stream(root["panel"], root["seed"], root["decision"], phase, future)
            made, _, _, n = finish(net.weights, net.layout, np.uint64(bb.spawn_tile_seeded(after, rng)), rng, table, unused)
            hits.append("1" if made else "0")
            moves += n
        out[name] = "".join(hits)
    return {**out, "moves": moves}


def lead(result):
    """How many more futures the runner-up converts."""
    return result["other"].count("1") - result["best"].count("1")


def identity(panel):
    return {"split512": player.CHECKPOINTS["split512"][1], "control": player.sha(f"experiments/stream-k/data/{panel}-K0-full.pkl"), "protocol": player.sha(HERE / "protocol.json"), "code": {p: player.sha(p) for p in CODE}}


def sharded(name, items, one, found, workers, pilot, told):
    """one(item) for every item in order, from saved shards where they were made from the same inputs."""
    at, done, began, fresh = HERE / "data/shards" / name, [], time.perf_counter(), 0
    at.mkdir(parents=True, exist_ok=True)
    for n in range(0, SHARD if pilot else len(items), SHARD):
        chunk, path = items[n : n + SHARD], at / f"{n // SHARD:04d}.pkl"
        key = hashlib.sha256(json.dumps([name, chunk, found], sort_keys=True, default=str).encode()).hexdigest()
        shard = pickle.load(open(path, "rb")) if path.exists() else None
        if shard is None or shard["key"] != key:
            with ThreadPoolExecutor(workers) as pool:
                shard = {"key": key, "results": list(pool.map(one, chunk))}
            write(path, shard)
            fresh += len(chunk)
        done += shard["results"]
        elapsed = time.perf_counter() - began
        left = (len(items) - len(done)) * elapsed / fresh / 60 if fresh else 0
        print(f"[{name}] {len(done):,} of {len(items):,} in {elapsed:,.0f} s, about {left:,.0f} min for the rest: {told(done)}", flush=True)
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices="AB")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    panel, found = args.panel, identity(args.panel)
    games = {s: g for s, g in controls(panel).items() if ENTRY in g["thresholds"] and g["thresholds"][ENTRY][4]}
    assert len(games) == PROTOCOL["live_entries"].get(panel, len(games))
    path, digest = player.CHECKPOINTS["split512"]
    assert player.sha(path) == digest, "not the pinned Split512"
    net = NTupleNetwork.load(path)[0]
    # Compiled once here: threads that first call a recursive jitted function together can abort on an unresolved symbol
    finish(net.weights, net.layout, player.DEAD_BOARD, np.random.default_rng(0), new_transpositions(), np.zeros(0, np.uint64))
    values_at(net.weights, net.layout, player.DEAD_BOARD, 3, new_transpositions())
    run = lambda phase, items, one, told: sharded(f"{panel}-{phase}", items, one, found, args.workers, args.pilot, told)
    count = lambda done: f"{sum(r['moves'] for r in done):,} decisions played"
    drawn = [r for game in run("roots", list(games), lambda s: roots_of(net, panel, s, games[s]), lambda done: f"{sum(map(len, done)):,} decisions drawn") for r in game]
    open_roots = [r for r in drawn if r["other"] >= 0]
    screened = run("screen", open_roots, lambda r: play(net, r, "screen", PROTOCOL["screen_futures"]), count)
    switched = [r for r, s in zip(open_roots, screened) if lead(s) >= PROTOCOL["switch_if_net_hits_at_least"]]
    print(f"[{panel}] {len(switched):,} of {len(screened):,} screened boards go to fresh futures", flush=True)
    tested = run("test", switched, lambda r: play(net, r, "test", PROTOCOL["test_futures"]), count)
    if args.pilot:
        raise SystemExit
    where = lambda r: (r["seed"], r["decision"])
    screens, tests = dict(zip(map(where, open_roots), screened)), dict(zip(map(where, switched), tested))
    with open(HERE / f"data/{panel}.jsonl", "w") as f:
        f.writelines(json.dumps({**r, "screen": screens.get(where(r)), "test": tests.get(where(r))}) + "\n" for r in drawn)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (HERE / f"data/{panel}-manifest.json").write_text(json.dumps({"panel": panel, "commit": commit, "workers": args.workers, "inputs": found, "output": player.sha(HERE / f"data/{panel}.jsonl")}, indent=1) + "\n")
    print(f"[{panel}] done", flush=True)
