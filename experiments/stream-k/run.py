"""Stream K's runs: an arm's games on a panel, in shards written whole and picked up again by a rerun. From the
repository root:
    uv run python experiments/stream-k/run.py PANEL ARM [to32|full] [--games N] [--seeds FILE] [--tag NAME] [--workers N] [--shadow]
PANEL is A (the 4,000 development games from seed 0 whose 3,585 quarter arrivals Split64 played to), B (the 4,000 from
seed 300,000 whose 3,626 arrivals Split512 played to) or S (whole games from the deal of each seed in --seeds). ARM is
one of policy.ARMS. `to32` (the default) stops each game at its first 32768 and keeps its state there; `full` carries
on to the end with Split512, from the `to32` run's saved states if that run exists. --seeds is a JSON list of source
seeds (K-D's sample, the screen's reservation); --tag names such a run. --shadow also searches each board the alternate
decides with Split512, to log where the two would part.

Writes experiments/stream-k/data/PANEL-ARM-STOP[-TAG].pkl: the run's facts and `games`, {seed: player.play's record}."""
import argparse
import hashlib
import json
import os
import pickle
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import player  # noqa: E402
from experiments.audit import ref  # noqa: E402
from policy import ARMS  # noqa: E402

DATA = "experiments/stream-k/data/"
PANELS = {"A": ref.QUARTER, "B": ref.QUARTER_B, "S": None}
CODE = ("experiments/stream-k/policy.py", "experiments/stream-k/player.py", "experiments/search/dual.py")
FINAL_SEEDS = range(200_000, 210_000)
SHARD = 200


def inputs(panel):
    """The digests a run depends on: the checkpoints, the code that plays and the panel's file."""
    found = {name: digest for name, (_, digest) in player.CHECKPOINTS.items()}
    found.update({path: player.sha(path) for path in CODE})
    if PANELS[panel]:
        found[PANELS[panel]] = player.sha(PANELS[panel])
    return found


def name_of(panel, arm, stop, tag):
    return f"{panel}-{arm}-{stop}" + (f"-{tag}" if tag else "")


def write(path, value):
    """The file written whole or not at all."""
    with open(path + ".tmp", "wb") as f:
        pickle.dump(value, f)
    os.replace(path + ".tmp", path)


def progress(records, stop):
    started = [r for r in records if not r["before"]]
    if not started:
        return "no game reached its start"
    hits = np.mean([r["first32"] is not None for r in started])
    gained = np.mean([r["to32"][0] - r["start"][0] if r["start"] else r["to32"][0] for r in started])
    line = f"{len(started):,} carried on, makes the 32768 {hits:.1%}, gains {gained:,.0f} to there"
    if stop == "full":
        line += f", ends at {np.mean([r['end'][0] for r in started]):,.0f}"
    return line


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("stop", nargs="?", default="to32", choices=("to32", "full"))
    parser.add_argument("--games", type=int)
    parser.add_argument("--seeds")
    parser.add_argument("--tag", default="")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--shadow", action="store_true")
    args = parser.parse_args()

    starts = pickle.load(open(PANELS[args.panel], "rb"))["games"] if PANELS[args.panel] else None
    if args.seeds:
        seeds = [int(s) for s in json.load(open(args.seeds))]
    elif starts is None:
        raise SystemExit("panel S needs --seeds")
    else:
        seeds = sorted(starts)
    seeds = seeds[: args.games] if args.games else seeds
    assert len(set(seeds)) == len(seeds), "a seed is listed twice"
    assert not any(s in FINAL_SEEDS for s in seeds), "final evaluation seeds are not for development"
    assert starts is None or all(s in starts for s in seeds), "a seed is not in the panel"

    name, found = name_of(args.panel, args.arm, args.stop, args.tag), inputs(args.panel)
    shards_at = f"{DATA}shards/{name}/"
    os.makedirs(shards_at, exist_ok=True)
    key = lambda chunk: hashlib.sha256(json.dumps([args.panel, args.arm, args.stop, args.shadow, chunk, found], sort_keys=True).encode()).hexdigest()

    earlier = None
    if args.stop == "full" and os.path.exists(DATA + name_of(args.panel, args.arm, "to32", args.tag) + ".pkl"):
        earlier = pickle.load(open(DATA + name_of(args.panel, args.arm, "to32", args.tag) + ".pkl", "rb"))
        if earlier["inputs"] != found or earlier["shadow"] != args.shadow or any(s not in earlier["games"] for s in seeds):
            earlier = None
    print(f"[{name}] {len(seeds):,} games, seeds {seeds[0]:,} to {seeds[-1]:,}, {args.workers} workers" + (", carried on from the to32 run's saved states" if earlier else ""), flush=True)

    began = time.perf_counter()
    nets = player.load()
    load_seconds = time.perf_counter() - began

    def one(seed):
        if earlier:
            return player.extend(nets, earlier["games"][seed])
        return player.play(nets, args.arm, seed, starts[seed] if starts else None, args.stop, args.shadow)

    games, began, started, reused = {}, time.perf_counter(), datetime.now().isoformat(timespec="seconds"), 0
    for at in range(0, len(seeds), SHARD):
        chunk, path = seeds[at : at + SHARD], f"{shards_at}{at // SHARD:04d}.pkl"
        shard = pickle.load(open(path, "rb")) if os.path.exists(path) else None
        if shard is None or shard["key"] != key(chunk) or sorted(shard["games"]) != sorted(chunk):
            with ThreadPoolExecutor(args.workers) as pool:
                shard = {"key": key(chunk), "games": dict(zip(chunk, pool.map(one, chunk)))}
            write(path, shard)
        else:
            reused += len(chunk)
        games.update(shard["games"])
        elapsed, left = time.perf_counter() - began, len(seeds) - len(games)
        rate = (len(games) - reused) / elapsed if len(games) > reused else 0
        print(f"[{name}] {len(games):,} of {len(seeds):,} in {elapsed:,.0f} s: {progress(list(games.values()), args.stop)}" + (f"; about {left / rate / 60:,.0f} min left" if rate and left else ""), flush=True)
    seconds = time.perf_counter() - began

    played = [g for g in games.values() if not g["before"]]
    moves = sum((g["end"] or g["to32"])[3] for g in played)
    facts = {"panel": args.panel, "arm": args.arm, "stop": args.stop, "tag": args.tag, "shadow": args.shadow, "seeds": seeds, "source": PANELS[args.panel], "inputs": found,
             "checkpoints": {k: v[0] for k, v in player.CHECKPOINTS.items()}, "route": ARMS[args.arm]._asdict(),
             "player": "main to the first 16384, then policy.expert's network at each real board until the first 32768, then Split512; dual.py's search with BOUNDARY=1, BETA=0, SHARE=1, no GOAL, OWN or HANDOVER; depth 3, cutoff 0; one transposition table a network a leg, each search's entries its own",
             "scoring": "capped: a game stops when a second 32768 appears, as the reference's do",
             "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
             "uncommitted": subprocess.run(["git", "status", "--porcelain", "--", *CODE], capture_output=True, text=True).stdout.strip(),
             "started": started, "finished": datetime.now().isoformat(timespec="seconds"), "seconds": round(seconds), "games_reused_from_shards": reused, "carried_on_from_to32": bool(earlier),
             "workers": args.workers, "machine": f"{platform.machine()} {platform.processor()}, {os.cpu_count()} cores, {platform.platform()}", "python": platform.python_version(),
             "numpy": np.__version__, "load_seconds": round(load_seconds, 1), "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
             "moves": moves, "play_seconds": round(sum(g["seconds"] for g in played), 1)}
    write(DATA + name + ".pkl", {**facts, "games": {s: games[s] for s in seeds}})
    per_second = moves / facts["play_seconds"] if facts["play_seconds"] else 0
    print(f"[{name}] done in {seconds:,.0f} s ({reused:,} games from earlier shards): {progress(list(games.values()), args.stop)}; {per_second:,.0f} decisions a second a thread, peak memory {facts['peak_rss_bytes'] / 2**30:.1f} GB", flush=True)
