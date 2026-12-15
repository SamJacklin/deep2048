"""Stream F: the learning curves, from what the runs and their evaluations saved. For every arm and milestone:
games, environment transitions and training wall-clock (the run's own manifest, sessions summed), greedy play alone
and in the reference player (monitor.py), chain and chain512 at depth 3 (screen.py), then each arm's paired
differences from the fresh control and the historical Split512 of the same age and from the reference.
From the repository root:    uv run python experiments/stream-f/curves.py"""
import datetime, json, os, pickle, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-f")
from common import DATA, saved, se
from experiments.audit import bench, ref

ARMS = {"control": "stream-f-control-split512-seed42", "partial": "stream-f-partial-lap-2x6-seed42", "full": "stream-f-full-lap-seed42",
        "global": "stream-f-global-geometry-seed42", "historical": "methods-8x6-scratch-stall-small-three-split512"}
MILESTONES = (100_000, 300_000, 500_000, 1_000_000, 1_500_000, 2_000_000, 3_300_000, 4_600_000, 5_600_000, 6_600_000)
KINDS = ("chain", "chain512")
when = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))


def training(run):
    """games -> (transitions, wall-clock seconds, CPU seconds, peak GB) at the end of each session."""
    out, seconds, cpu, peak = {}, 0.0, 0.0, 0.0
    path = f"experiments/{run}/manifest.json"
    for s in json.load(open(path))["sessions"] if os.path.exists(path) else []:
        if not s.get("finished_at"):
            break
        seconds += (when(s["finished_at"]) - when(s["started_at"])).total_seconds()
        cpu, peak = cpu + (s["cpu_seconds"] or 0), max(peak, s["peak_memory_gb"] or 0)
        out[s["finished_with"]["games_played"]] = (s["finished_with"]["moves_played"], seconds, cpu, peak)
    return out


def conversion(kind, name):
    """The screened checkpoint's made-the-32768 flags on the benchmark's carried-on boards, or None."""
    path = saved(f"screen-{kind}", name + ".npy")
    if name == "reference":
        path = ref.GAMES + bench.KINDS[kind][2]
    if not os.path.exists(path):
        return None
    prefix = PREFIX[kind]
    seeds = sorted(prefix)[:4000]
    carried = np.array([prefix[s][2] != 0 for s in seeds])
    return (np.load(path)[: len(seeds)][carried, 1] >= 32768).astype(float)


def greedy(name):
    path = saved("monitor", name + ".npz")
    return np.load(path) if os.path.exists(path) else None


def paired(x, y, scale=1.0, digits=0):
    if x is None or y is None:
        return ""
    n = min(len(x), len(y))
    d = scale * (x[:n] - y[:n])
    return f"{d.mean():+,.{digits}f} ± {se(d):,.{digits}f}"


if __name__ == "__main__":
    PREFIX = {kind: pickle.load(open(bench.KINDS[kind][0], "rb"))["games"] for kind in KINDS}
    rows = []
    print("| Architecture | Games | Transitions | Training time | Greedy alone | 16384, 32768 | Composite greedy | Chain | Chain512 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, run in ARMS.items():
        trained = training(run)
        for g in MILESTONES:
            m = greedy(f"{arm}-{g}")
            if m is None:
                continue
            moves, seconds, _, _ = trained.get(g, (0, 0, 0, 0))
            conv = [conversion(kind, f"{arm}-{g}") for kind in KINDS]
            rows.append((arm, g, m, conv))
            tops = m["alone_top"]
            print(f"| {arm} | {g:,} | {moves / 1e9:.2f}B | {seconds / 3600:.2f} h | {m['alone'].mean():,.0f} ± {se(m['alone']):,.0f} | {100 * (tops >= 14).mean():.1f}%, {100 * (tops >= 15).mean():.1f}% | "
                  f"{m['composite'][:, 0].mean():,.0f} ± {se(m['composite'][:, 0]):,.0f} | " + " | ".join("" if c is None else f"{100 * c.mean():.1f}% ± {100 * se(c):.1f}" for c in conv) + " |")
    m = greedy("reference")
    conv = [conversion(kind, "reference") for kind in KINDS]
    print(f"| reference (6.6M) | 6,600,000 | 88.60B | 22.26 h | {m['alone'].mean():,.0f} ± {se(m['alone']):,.0f} | {100 * (m['alone_top'] >= 14).mean():.1f}%, {100 * (m['alone_top'] >= 15).mean():.1f}% | "
          f"{m['composite'][:, 0].mean():,.0f} ± {se(m['composite'][:, 0]):,.0f} | " + " | ".join(f"{100 * c.mean():.1f}% ± {100 * se(c):.1f}" for c in conv) + " |")
    print("\n| Paired, same seeds or boards | Greedy alone | Composite greedy | Chain, points | Chain512, points |\n|---|---:|---:|---:|---:|")
    by = {(arm, g): (m, conv) for arm, g, m, conv in rows}
    for arm, g, m, conv in rows:
        for other, label in (("control", f"fresh control at {g:,}"), ("historical", f"historical Split512 at {g:,}"), ("reference", "the reference")):
            if other == arm or (arm == "historical" and other == "control"):
                continue
            o, oconv = (greedy("reference"), [conversion(kind, "reference") for kind in KINDS]) if other == "reference" else by.get((other, g), (None, [None, None]))
            if o is None:
                continue
            print(f"| {arm} {g:,} less {label} | {paired(m['alone'], o['alone'])} | {paired(m['composite'][:, 0], o['composite'][:, 0])} | "
                  + " | ".join(paired(conv[k], oconv[k], 100, 2) for k in range(2)) + " |")
    print("\n| Run | Games | Transitions | Wall-clock | CPU | Peak resident memory | Moves a second |\n|---|---:|---:|---:|---:|---:|---:|")
    for arm, run in ARMS.items():
        trained = training(run)
        for g in sorted(trained):
            if g in MILESTONES:
                moves, seconds, cpu, peak = trained[g]
                print(f"| {arm} | {g:,} | {moves:,} | {seconds / 3600:.2f} h | {cpu / 3600:.1f} h | {peak:.2f} GB | {moves / seconds:,.0f} |")
