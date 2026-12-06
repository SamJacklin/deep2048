"""Constant-rate TD(0) with snapshot averaging: a bounded pilot, and stage 8's closing test.

The long run's 1.5M-game network is trained 500k games further at a constant rate, the live weights choosing moves and
giving the TD targets, exactly as decision-8x6-constant was. Every 5,000 games the whole network is added to two running
sums, over (1.7M, 2M] and (1.9M, 2M], and the snapshot deleted, so averaging costs memory and no disk. The final weights
and both averages (plain means of whole snapshots, zeros included, as Guei's) are then played on seeded games and
compared, game for game, with the stored evaluations of the arms that started from the same network.

    python scripts/averaging_pilot.py arm --rate 0.0016     # train, average and evaluate one rate
    python scripts/averaging_pilot.py tidbd-tc CHECKPOINT   # evaluate a TC continuation of a TIDBD network on stage 8's dev seeds
    python scripts/averaging_pilot.py report                # the tables, also written to experiments/averaging-pilot/report.md

PILOT_SMOKE=1 runs `arm` end to end in a minute on the small network, as smoke-averaging-pilot.
"""

import argparse
import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np

from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.network import NTupleNetwork
from deep_2048.agents.ntuple.search import play_from, play_seeded
from deep_2048.agents.ntuple.train import train

SMOKE = bool(os.environ.get("PILOT_SMOKE"))
MAIN = Path(os.environ.get("PILOT_CHECKPOINTS", "/Users/samjacklin/Documents/deep2048/checkpoints/ntuple"))
CHAMPION = MAIN / "decision-8x6-tc-reset/games_2000000.npz"
if SMOKE:
    NAME, START, TOTAL, EVERY, WINDOWS, NETWORK, GAMES = "smoke-averaging-pilot", None, 3_000, 250, {"broad": 1_000, "recent": 2_000}, "2x4-2x6", 20
else:
    NAME, START, TOTAL, EVERY, NETWORK, GAMES = "averaging-pilot", MAIN / "long-8x6/games_1500000.npz", 2_000_000, 5_000, "8x6", 1_000
    # Each window is the snapshots after this many games, up to the end. The constant arm's play only levelled off by 1.7M.
    WINDOWS = {"broad": 1_700_000, "recent": 1_900_000}
OUT = Path("experiments") / NAME
DEV_SEEDS = 800_000  # stage 8's dev split
CONVERSION_POSITIONS = 2_000


def collect(directory: Path, windows: dict[str, int], sums: dict[str, np.ndarray], counts: dict[str, int], finished: Event) -> None:
    """Add every snapshot that appears in `directory` to the sum of each window it falls in, then delete it, until
    `finished` is set and none are left. Training writes a snapshot under another name and renames it, so one seen is whole."""
    while True:
        last = finished.is_set()
        for path in sorted(directory.glob("games_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
            games = int(path.stem.split("_")[1])
            with np.load(path) as data:
                weights = data["weights"]
            for name, after in windows.items():
                if games > after:
                    sums.setdefault(name, np.zeros(weights.size))
                    sums[name] += weights
                    counts[name] = counts.get(name, 0) + 1
            path.unlink()
        if last:
            return
        time.sleep(1)


def train_arm(rate: float) -> Path:
    """Train the arm and leave final.npz and one averaged network per window in its checkpoint folder, which is returned."""
    run = f"{NAME}/rate-{rate:g}"
    checkpoints = Path("checkpoints/ntuple") / run
    if all((checkpoints / f"{name}.npz").exists() for name in ("final", *WINDOWS)):
        return checkpoints
    # ponytail: the sums live in memory only, so an interrupted arm starts again (20 minutes); checkpoint them if arms get long
    shutil.rmtree(checkpoints, ignore_errors=True)
    shutil.rmtree(Path("experiments") / run, ignore_errors=True)
    settings = NTupleSettings(
        NETWORK=NETWORK, LEARNING_RATE=rate, TEMPORAL_COHERENCE=False, THREADS=8, DOWNGRADE_TILE=16384, LATE_START_FRACTION=0.2, LATE_START_TILE=8192,
        CHECKPOINT_EVERY=100_000, CHECKPOINT_DIR=str(checkpoints), OUTPUT_DIR=str(Path("experiments") / run),
    )  # fmt: skip
    first = (0 if START is None else 1_500_000) + EVERY
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    finished = Event()
    with ThreadPoolExecutor(1) as pool:
        collector = pool.submit(collect, checkpoints, WINDOWS, sums, counts, finished)
        try:
            summary = train(resume_from=START, total_games=TOTAL, snapshot_at=list(range(first, TOTAL + 1, EVERY)), settings=settings)
        finally:
            finished.set()
        collector.result()
    if summary.interrupted:
        raise SystemExit("interrupted: rerun to start this arm again")
    expected = {name: (TOTAL - after) // EVERY for name, after in WINDOWS.items()}
    assert counts == expected, f"averaged {counts} snapshots, not {expected}"
    network, metadata = NTupleNetwork.load(summary.checkpoint_path)
    for name in WINDOWS:
        NTupleNetwork(network.tuples, (sums[name] / counts[name]).astype(np.float32), **network.features).save(checkpoints / f"{name}.npz", metadata)
    summary.checkpoint_path.rename(checkpoints / "final.npz")
    return checkpoints


def play(checkpoint: Path, folder: Path, name: str, depth: int, first_seed: int = 0) -> dict[str, np.ndarray]:
    """Play GAMES seeded games from `first_seed` on, or load them if they've been played: scores and max tiles."""
    path = folder / f"{name}-depth{depth}-seeds{first_seed}.npz"
    if not path.exists():
        network, _ = NTupleNetwork.load(checkpoint)
        started = time.monotonic()
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            games = list(pool.map(lambda seed: play_seeded(network.weights, network.layout, depth, 0.0, np.random.default_rng(seed)), range(first_seed, first_seed + GAMES)))
        scores, tiles = np.array(games).T
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, scores=scores, max_tiles=tiles, seconds=time.monotonic() - started)
        print(f"  {name} depth {depth} seeds {first_seed}+: {scores.mean():,.0f} in {time.monotonic() - started:.0f} s", flush=True)
    return dict(np.load(path))


def convert(checkpoint: Path, folder: Path, name: str) -> dict[str, np.ndarray]:
    """Greedy play on from stage 6's first dev first-16384 positions, one continuation each: score added and max tiles."""
    path = folder / f"{name}-conversion.npz"
    if not path.exists():
        with open("experiments/late-network/positions.csv") as f:
            rows = [r for r in csv.DictReader(f) if (r["pool"], r["policy"], r["network"]) == ("dev", "greedy", "2m")][:CONVERSION_POSITIONS]
        network, _ = NTupleNetwork.load(checkpoint)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            games = list(pool.map(lambda r: play_from(network.weights, network.layout, np.uint64(int(r["board"], 16)), 1, 0.0, np.random.default_rng([int(r["seed"]), 0])), rows))
        scores, tiles = np.array(games).T
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, scores=scores, max_tiles=tiles)
    return dict(np.load(path))


def evaluate_arm(rate: float) -> None:
    checkpoints = train_arm(rate)
    folder = Path("experiments") / NAME / f"rate-{rate:g}" / "evaluations"
    for name in ("final", *WINDOWS):
        play(checkpoints / f"{name}.npz", folder, name, 1)
        if not SMOKE:
            convert(checkpoints / f"{name}.npz", folder, name)
    for name, blocks in (("final", 2), ("broad", 2), ("recent", 1)):
        for block in range(blocks):  # the averaged-against-final contrast at depth 3 gets 2,000 games
            play(checkpoints / f"{name}.npz", folder, name, 3, block * GAMES)


def stored(run: str, games: int, depth: int) -> dict[str, np.ndarray]:
    """A run's archived evaluation of its network at this many games, on seeds 0-999."""
    for entry in json.loads((Path("experiments") / run / "evaluations.json").read_text()):
        key = entry["key"]
        searched = int(key["label"].split("depth=")[1].split(",")[0]) if "depth=" in key["label"] else 1
        if f"({games:,} games" in key["label"] and searched == depth and (key["n_games"], key["seed_offset"]) == (1000, 0):
            return {"scores": np.array(entry["result"]["scores"]), "max_tiles": np.array(entry["result"]["max_tiles"])}
    raise KeyError(f"{run} has no depth-{depth} evaluation at {games:,} games")


def paired(a: np.ndarray, b: np.ndarray, scale: float = 1.0, unit: str = "") -> str:
    difference = (a - b) * scale
    return f"{difference.mean():+,.{0 if scale == 1 else 1}f}{unit} ± {1.96 * difference.std(ddof=1) / np.sqrt(len(difference)):,.{0 if scale == 1 else 1}f}"


def row(name: str, result: dict[str, np.ndarray], others: list[dict[str, np.ndarray] | None]) -> str:
    scores, tiles = result["scores"], result["max_tiles"]
    reached = tiles >= 16384
    cells = [name, f"{scores.mean():,.0f} ± {1.96 * scores.std(ddof=1) / np.sqrt(len(scores)):,.0f}", f"{reached.mean():.1%}", f"{np.mean(tiles >= 32768):.1%}", f"{np.mean(tiles[reached] >= 32768):.1%}"]
    for other in others:
        if other is None:
            cells += ["", ""]
        else:
            n = min(len(scores), len(other["scores"]))
            cells += [paired(scores[:n], other["scores"][:n]), paired((tiles[:n] >= 32768).astype(float), (other["max_tiles"][:n] >= 32768).astype(float), 100, "pp")]
    return "| " + " | ".join(cells) + " |"


def report() -> None:
    lines = ["# Constant-rate snapshot averaging pilot", "", "Seeds 0-999 unless a row says otherwise. Differences are paired by seed, ± 95%.", ""]
    rates = sorted(float(p.name.split("-")[1]) for p in OUT.glob("rate-*") if (p / "evaluations").exists())
    for depth in (1, 3):
        control, champion = stored("decision-8x6-control", 2_000_000, depth), stored("decision-8x6-tc-reset", 2_000_000, depth)
        lines += [f"## {'Greedy' if depth == 1 else 'Exact depth 3'}", "", "| Network | Score | ≥16384 | ≥32768 | 16384→32768 | vs TC control | 32768 | vs champion | 32768 | vs its own final weights | 32768 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [row("Start: long run, 1.5M", stored("long-8x6", 1_500_000, depth), [control, champion, None])]
        lines += [row("TC control, 2M", control, [None, champion, None]), row("Constant 0.0016, 2M (the earlier arm)", stored("decision-8x6-constant", 2_000_000, depth), [control, champion, None])]
        lines += [row("TC reset, 2M (champion)", champion, [control, None, None])]
        for rate in rates:
            folder = OUT / f"rate-{rate:g}" / "evaluations"
            # An evaluation that was never played (an arm cut short) is left out
            results = {name: dict(np.load(path)) for name in ("final", *WINDOWS) if (path := folder / f"{name}-depth{depth}-seeds0.npz").exists()}
            for name, label in (("final", "final weights"), ("broad", "average over 1.7M-2M"), ("recent", "average over 1.9M-2M")):
                if name in results:
                    lines += [row(f"Rate {rate:g}: {label}", results[name], [control, champion, None if name == "final" else results.get("final")])]
            if depth == 3 and all((folder / f"{name}-depth3-seeds{GAMES}.npz").exists() for name in ("final", "broad")):  # the second thousand games, for the contrast that's expected to be small
                both = {name: {k: np.concatenate([results[name][k], np.load(folder / f"{name}-depth3-seeds{GAMES}.npz")[k]]) for k in ("scores", "max_tiles")} for name in ("final", "broad")}
                lines += [row(f"Rate {rate:g}: final weights, seeds 0-1999", both["final"], [None, None, None]), row(f"Rate {rate:g}: average over 1.7M-2M, seeds 0-1999", both["broad"], [None, None, both["final"]])]
        lines += [""]
    lines += ["## Greedy play on from 2,000 dev first-16384 positions", "", "| Network | Score added | Makes 32768 | vs champion | 32768 |", "|---|---|---|---|---|"]
    references = OUT / "references"
    champion = convert(CHAMPION, references, "champion")
    candidates = [("Start: long run, 1.5M", convert(START, references, "start")), ("TC reset, 2M (champion)", champion)]
    candidates += [(f"Rate {rate:g}: {name}", dict(np.load(OUT / f"rate-{rate:g}" / "evaluations" / f"{name}-conversion.npz"))) for rate in rates for name in ("final", *WINDOWS)]
    for name, result in candidates:
        lines += [f"| {name} | {result['scores'].mean():,.0f} | {np.mean(result['max_tiles'] >= 32768):.1%} | {paired(result['scores'], champion['scores'])} | {paired((result['max_tiles'] >= 32768).astype(float), (champion['max_tiles'] >= 32768).astype(float), 100, 'pp')} |"]
    lines += ["", "## Training", "", "| Rate | Moves trained | Wall time | CPU time | Peak memory | Training average, last 300k games | Training games reaching 16384, last 300k |", "|---|---|---|---|---|---|---|"]
    for rate in rates:
        session = json.loads((OUT / f"rate-{rate:g}" / "manifest.json").read_text())["sessions"][-1]
        with open(OUT / f"rate-{rate:g}" / "training_history.csv") as f:
            late = [r for r in csv.DictReader(f) if int(r["games"]) > WINDOWS["broad"]]
        wall = np.sum([1000 / float(r["games_per_second"]) for r in csv.DictReader(open(OUT / f"rate-{rate:g}" / "training_history.csv"))])
        moves = session["finished_with"]["moves_played"] - session["started_with"]["moves_played"]
        lines += [f"| {rate:g} | {moves / 1e9:.2f}B | {wall / 60:.0f} min | {session['cpu_seconds'] / 60:.0f} min | {session['peak_memory_gb']:.1f} GB | {np.mean([float(r['avg_score']) for r in late]):,.0f} | {np.mean([float(r['rate_16384']) for r in late]):.1f}% |"]
    closing = Path("experiments/stage8-tidbd-to-tc/evaluations")
    if closing.exists():
        lines += ["", "## Stage 8's closing test: TC from the θ 0.1 TIDBD network at 1.55M, to 2.05M games", "", "Stage 8's dev seeds, 800,000-800,999.", "", "| Network | Depth | Score | ≥16384 | ≥32768 | 16384→32768 | vs champion | 32768 |", "|---|---|---|---|---|---|---|---|"]
        for depth in (1, 3):
            champion = dict(np.load(f"experiments/stage8-tidbd/evaluations/tc-2000000-depth{depth}-dev.npz"))
            for name, result in (("TC reset, 2M (champion)", champion), ("θ 0.1 TIDBD, 1.35M", dict(np.load(f"experiments/stage8-tidbd/evaluations/repair-theta0.1-1350000-depth{depth}-dev.npz"))),
                                 ("θ 0.1 TIDBD to 1.55M, then TC to 2.05M", dict(np.load(closing / f"tidbd-tc-depth{depth}-seeds{DEV_SEEDS}.npz")))):  # fmt: skip
                cells = row(name, result, [None if result is champion else champion]).split(" | ")
                lines += [" | ".join([cells[0], str(depth), *cells[1:]])]
    text = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("arm").add_argument("--rate", type=float, required=True)
    commands.add_parser("tidbd-tc").add_argument("checkpoint", type=Path)
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "arm":
        evaluate_arm(args.rate)
    elif args.command == "tidbd-tc":
        for depth in (1, 3):
            play(args.checkpoint, Path("experiments/stage8-tidbd-to-tc/evaluations"), "tidbd-tc", depth, DEV_SEEDS)
    else:
        report()
