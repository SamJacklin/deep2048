"""The 8 December roadmap's A1: training games that start from the boards where greedy and depth 3 disagree, learning
by play alone. Every arm starts from the finished split64 network (6.4M games, its sums kept) and trains with that
run's last settings (a fifth of the games from synthetic late starts, as before). In every arm but the control a
fifth of the games start from a pool of targets.py instead (NTUPLE_AFTERSTATE_POOL), and the rest as before:
control   the run carried on
ordinary  greedy's move at decisions that are not disagreements, matched to the large ones by tile sum and empty cells
large     both moves of the decisions depth 3 values 10,000 or more above greedy's move
mixed     three of those to one of the decisions it values 1,000 to 10,000 above
From the repository root:
    uv run python experiments/search/targeted.py ARM GAMES       trains run targeted-ARM for GAMES more games, kept as games_N.npz
    uv run python experiments/search/targeted.py report TOTAL    the arms at TOTAL games (6500000, say) against the start and each other
The games a report reads are two_nets.py's (experiments/targeted/run.sh plays them): greedy on seeds 0 to 9,999 and depth 3
carried on from the saved prefixes of seeds 0 to 999, both as the two-network player."""
import csv, json, sys
from pathlib import Path
import numpy as np

SOURCE, POOLS, ARMS = "methods-8x6-scratch-stall-small-three-split64", Path("experiments/targeted"), ("control", "ordinary", "large", "mixed")
BASE, GAMES = Path(f"checkpoints/ntuple/{SOURCE}/latest.npz"), "experiments/paired-games/games/two-three-"


def name(total: int) -> str:
    return f"{total / 1e6:g}M"


def report(total: int) -> None:
    def pm(d):
        return f"{d.mean():+,.0f} ± {d.std(ddof=1) / len(d) ** .5:,.0f}"

    def minus(a, b):
        return "" if b is None or a is b else pm(a[:, 0] - b[:, 0])
    rows = {"Start, 6.4M": (np.load(GAMES + "split64-scratch-6.4M-d1-10000.npy"), np.load(GAMES + "split64-scratch-7.3M-d3-4000.npy"), ["", "", ""])}
    for arm in ARMS:
        files = [Path(f"{GAMES}targeted-{arm}-{name(total)}-d{d}.npy") for d in ("1-10000", "3-1000")]
        if all(f.exists() for f in files):
            history = [h for h in csv.DictReader(open(f"experiments/targeted-{arm}/training_history.csv")) if int(h["games"]) <= total]
            began = json.loads(Path(f"experiments/targeted-{arm}/manifest.json").read_text())["sessions"][0]["started_with"]["moves_played"]
            trained = [f"{sum(int(h['afterstate_games']) for h in history):,}", f"{sum(int(h['afterstate_moves']) for h in history) / 1e6:,.1f}M", f"{(int(history[-1]['moves']) - began) / 1e6:,.0f}M"]
            rows[arm] = (np.load(files[0]), np.load(files[1]), trained)
    n = min(len(d) for _, d, _ in rows.values())
    rows = {arm: (g, d[:n], trained) for arm, (g, d, trained) in rows.items()}
    print(f"| Arm | Games from its pool | Their moves | All moves trained | Greedy, 10,000 seeds | >=32768 | Minus the start | Minus the control | Depth 3, {n:,} seeds | 16384->32768 | Minus the start | Minus the control |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|")
    start, control = rows["Start, 6.4M"], rows.get("control")
    for arm, (g, d, trained) in rows.items():
        other = None if arm == "Start, 6.4M" else control
        print(f"| {arm} | {' | '.join(trained)} | {g[:, 0].mean():,.0f} ± {g[:, 0].std(ddof=1) / len(g) ** .5:,.0f} | {(g[:, 1] >= 32768).mean():.1%} | {minus(g, start[0])} | {minus(g, other and other[0])} | "
              f"{d[:, 0].mean():,.0f} ± {d[:, 0].std(ddof=1) / n ** .5:,.0f} | {(d[:, 1] >= 32768).sum() / (d[:, 1] >= 16384).sum():.1%} | {minus(d, start[1])} | {minus(d, other and other[1])} |")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(int(sys.argv[2]))
        sys.exit()
    sys.path.insert(0, ".")
    from deep_2048.agents.ntuple import NTupleNetwork
    from deep_2048.agents.ntuple.config import NTupleSettings
    from deep_2048.agents.ntuple.train import train
    arm, games = sys.argv[1], int(sys.argv[2])
    assert arm in ARMS, f"ARM is one of {ARMS}"
    was = json.loads(Path(f"experiments/{SOURCE}/manifest.json").read_text())["sessions"][-1]["settings"]
    was = {k: v for k, v in was.items() if v is not None}  # unset, and the infinite margin json wrote as null
    pool = {} if arm == "control" else {"AFTERSTATE_POOL": str(POOLS / f"pool-{arm}.npy"), "AFTERSTATE_POOL_FRACTION": 0.2}
    settings = NTupleSettings(**was | pool | {"CHECKPOINT_EVERY": 10**9, "CHECKPOINT_DIR": f"checkpoints/ntuple/targeted-{arm}", "OUTPUT_DIR": f"experiments/targeted-{arm}"})
    kept = sorted(Path(settings.CHECKPOINT_DIR).glob("games_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    path = kept[-1] if kept else BASE
    total = NTupleNetwork.load(path)[1].games_played + games
    train(path, total, settings=settings).checkpoint_path.rename(Path(settings.CHECKPOINT_DIR) / f"games_{total}.npz")
