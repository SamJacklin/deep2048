"""Stream O's probes: K0 with its next 64 decisions from a saved board searched one move deeper. From the repository root:
    uv run python experiments/stream-o/probe.py PANEL ARM [ARM ...] [--pilot] [--workers N]
PANEL is B (development) or A (confirmation), ARM one of protocol.json's arms. --pilot plays each arm's first 32 seeds;
the full run picks them up. Shards are written whole and reused by a rerun from the same inputs.

The probe is the reference search (dual.py's own) at depth 4 where K0 uses 3. Its cache keeps each value's remaining
depth, so nothing found at one depth is read at another. K0's depth-3 search also runs on each probed board, in a cache
of its own, only to record what it would have played. Stream K's player then finishes the game from the probe's last
board, score and generator state.

Writes data/PANEL-ARM.jsonl, a row a live entry, and data/PANEL-ARM-decisions.npz, a row a probed decision."""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stream-k"), str(HERE.parents[1])]
import player  # noqa: E402
from experiments.audit import ref  # noqa: E402
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
PROBE, SHARD, PILOT = PROTOCOL["probe_decisions"], 200, PROTOCOL["development"]["pilot_seeds"]
FINAL_SEEDS = range(200_000, 210_000)
SOURCES = {"A": ref.QUARTER, "B": ref.QUARTER_B}
CONTROLS = {"A": "a3171343fca61957b5bdfa9fa82c6b7a36beb88f9309a03be3a5579fa6983a42", "B": "b7ed94bf647c03bd6d272a4fa9493bb0b8da49f115e88a1eecadfebcc536454b"}
CODE = ("experiments/stream-o/probe.py", "experiments/stream-k/policy.py", "experiments/stream-k/player.py", "experiments/search/dual.py", "deep_2048/agents/ntuple/search.py")
FIELDS = {"board": np.uint64, "d3": np.int8, "d4": np.int8, "margin": np.float32, "preference": np.float32}
_dual = ref.dual


@njit
def margin(values, best):
    """How far the best move is ahead of the next, NaN with one legal move."""
    second = -np.inf
    for a in range(4):
        if a != best and not np.isnan(values[a]):
            second = max(second, values[a])
    return values[best] - second if second > -np.inf else np.nan


@njit(nogil=True)
def deeper(w, lay, board0, score0, rng, boards, moves, gaps):
    """Up to len(boards) decisions at depth 4: (score, board, why, decisions made). `moves` gets depth 3's and depth 4's
    choices, `gaps` depth 3's margin and how much depth 4 prefers its own choice to depth 3's."""
    board, score, made = np.uint64(board0), score0, 0
    table, shadow = new_transpositions(), new_transpositions()
    while made < len(boards):
        values = _dual(w, lay, w, lay, 0.0, 1, 1.0, 0.0, board, 4, table)
        best = player.first_best(values)
        if best < 0:
            return score, board, player.OVER, made
        usual = _dual(w, lay, w, lay, 0.0, 1, 1.0, 0.0, board, 3, shadow)
        other = player.first_best(usual)
        boards[made], moves[made, 0], moves[made, 1] = board, other, best
        gaps[made, 0], gaps[made, 1] = margin(usual, other), values[best] - values[other]
        board, reward = bb.move(board, best)
        score += reward
        made += 1
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, board, player.TWO32, made
        if bb.max_exponent(board) >= 15:
            return score, board, player.MADE32, made
    return score, board, player.STOP, made


def entry(game, arm):
    """A K0 game's (score, board, generator state) where an arm begins, None if it was not alive there."""
    if game["before"]:
        return None
    mass = PROTOCOL["arms"][arm]["entry"]
    if not mass:
        return game["start"]
    at = game["thresholds"].get(mass)
    return (at[0], at[1], at[3]) if at and at[4] else None


def controls(panel):
    """K0's archived games on a panel, checked against their digest, their source file and the protocol's counts."""
    path = f"experiments/stream-k/data/{panel}-K0-full.pkl"
    assert player.sha(path) == CONTROLS[panel], f"{path} is not the archived control"
    run = pickle.load(open(path, "rb"))
    assert run["inputs"][SOURCES[panel]] == player.sha(SOURCES[panel])
    assert all(run["inputs"][k] == digest for k, (_, digest) in player.CHECKPOINTS.items()), "the control used other checkpoints"
    source, games = pickle.load(open(SOURCES[panel], "rb"))["games"], run["games"]
    assert not any(s in FINAL_SEEDS for s in games)
    for s, g in games.items():
        score, _, board, _, state = source[s]
        assert g["before"] == (board == 0) and (g["before"] or g["start"] == (score, board, state)), f"seed {s} starts elsewhere"
    arrivals = {s: games[s] for s in sorted(games) if not games[s]["before"]}
    assert len(arrivals) == PROTOCOL["denominator"][panel]
    assert sum(g["first32"] is not None for g in arrivals.values()) == PROTOCOL["k0_hits"][panel]
    return arrivals


def play(nets, seed, start):
    """One probed game: its row and its decisions."""
    began = time.perf_counter()
    score, board, state = start
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = state
    boards, moves, gaps = np.zeros(PROBE, np.uint64), np.zeros((PROBE, 2), np.int8), np.zeros((PROBE, 2))
    score, board, why, made = deeper(nets.split512.weights, nets.split512.layout, np.uint64(board), score, rng, boards, moves, gaps)
    score, board, state = int(score), int(board), rng.bit_generator.state
    probed, first32, total = time.perf_counter() - began, None, made
    after = (score, board, state)
    if why == player.MADE32:
        first32 = (score, board, made, state)
    elif why == player.STOP:
        rest = player.play(nets, "K0", seed, (score, 1 << bb.max_exponent(np.uint64(board)), board, board, state), "to32")
        score, _, board, more = rest["to32"]
        total += more
        if rest["first32"]:
            first32 = (*rest["first32"][:2], total, rest["first32"][3])
    apart = np.flatnonzero(moves[:made, 0] != moves[:made, 1])
    row = {"seed": seed, "hit": first32 is not None, "score": int(score), "board": int(board), "moves": int(total), "probed": int(made), "changed": len(apart),
           "first_change": [int(apart[0]), int(boards[apart[0]])] if len(apart) else None, "after": after, "first32": first32, "seconds": [round(probed, 4), round(time.perf_counter() - began - probed, 4)]}
    decisions = {"board": boards[:made], "d3": moves[:made, 0], "d4": moves[:made, 1], "margin": gaps[:made, 0].astype(np.float32), "preference": gaps[:made, 1].astype(np.float32)}
    return row, decisions


def identity(panel):
    return {"checkpoints": {k: d for k, (_, d) in player.CHECKPOINTS.items()}, "control": CONTROLS[panel], "source": player.sha(SOURCES[panel]),
            "protocol": player.sha(HERE / "protocol.json"), "code": {p: player.sha(p) for p in CODE}}


def write(path, value):
    """The file written whole or not at all."""
    with open(f"{path}.tmp", "wb") as f:
        pickle.dump(value, f)
    os.replace(f"{path}.tmp", path)


def plain(v):
    if isinstance(v, np.integer):
        return int(v)
    raise TypeError(type(v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=SOURCES)
    parser.add_argument("arms", nargs="+", choices=PROTOCOL["arms"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    games, found = controls(args.panel), identity(args.panel)
    entries = {arm: {s: e for s, g in games.items() if (e := entry(g, arm))} for arm in args.arms}
    for arm, live in entries.items():
        assert len(live) == PROTOCOL["arms"][arm]["live"].get(args.panel, len(live)), f"{arm}: {len(live)} live entries"
        print(f"[{args.panel}-{arm}] {len(live):,} live entries of {len(games):,}", flush=True)
    nets = player.load()
    deeper(nets.split512.weights, nets.split512.layout, player.DEAD_BOARD, 0, np.random.default_rng(0), np.zeros(1, np.uint64), np.zeros((1, 2), np.int8), np.zeros((1, 2)))
    for arm, live in entries.items():
        name, seeds = f"{args.panel}-{arm}", list(live)
        chunks = [seeds[:PILOT]] + ([] if args.pilot else [seeds[i : i + SHARD] for i in range(PILOT, len(seeds), SHARD)])
        shards, done, began, fresh = HERE / "data/shards" / name, [], time.perf_counter(), 0
        shards.mkdir(parents=True, exist_ok=True)
        for n, chunk in enumerate(chunks):
            path, key = shards / f"{n:04d}.pkl", hashlib.sha256(json.dumps([name, chunk, found], sort_keys=True).encode()).hexdigest()
            shard = pickle.load(open(path, "rb")) if path.exists() else None
            if shard is None or shard["key"] != key:
                with ThreadPoolExecutor(args.workers) as pool:
                    shard = {"key": key, "games": list(pool.map(lambda s: play(nets, s, live[s]), chunk))}
                write(path, shard)
                fresh += len(chunk)
            done += shard["games"]
            rows, elapsed = [r for r, _ in done], time.perf_counter() - began
            left = (len(seeds) - len(rows)) * elapsed / fresh / 60 if fresh else 0
            decided = sum(r["probed"] for r in rows)
            print(f"[{name}] {len(rows):,} of {len(seeds):,} in {elapsed:,.0f} s, about {left:,.0f} min for the rest: hits {sum(r['hit'] for r in rows):,} against K0's {sum(games[r['seed']]['first32'] is not None for r in rows):,}; {sum(r['changed'] for r in rows) / decided:.1%} of "
                  f"{decided:,} decisions changed; {1000 * sum(r['seconds'][0] for r in rows) / decided:.1f} ms a probed decision", flush=True)
        if args.pilot:
            continue
        with open(HERE / f"data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, default=plain) + "\n" for r, _ in done)
        np.savez_compressed(HERE / f"data/{name}-decisions.npz", **{k: np.concatenate([d[k] for _, d in done]).astype(t) for k, t in FIELDS.items()})
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (HERE / f"data/{name}-manifest.json").write_text(json.dumps({"panel": args.panel, "arm": arm, "commit": commit, "workers": args.workers, "inputs": found, "outputs": {f"{name}{end}": player.sha(HERE / f"data/{name}{end}") for end in (".jsonl", "-decisions.npz")}}, indent=1) + "\n")
        print(f"[{name}] done", flush=True)
