"""Chart the real-tile late network against stage 6's halved-tile arms and the 2M network, redrawing as results land.

    python scripts/watch_late_real.py            # redraws experiments/late-real-tiles/progress.png every minute
    python scripts/watch_late_real.py --show     # the same in a live window
    python scripts/watch_late_real.py --once     # save the chart and exit

Six panels, all against continuations trained: training play (score added and share making a 32768, smoothed over 50k
continuations), then at each evaluation the dev greedy conversion and score added, whole greedy games, and depth-3
conversion. Grey lines mark the 2M network alone, playing greedily and with depth-3 search from the same positions.
"""

import argparse
import csv
import os
import re
import time
from pathlib import Path

import matplotlib
import matplotlib.lines

MAIN = Path(os.environ.get("MAIN", "/Users/samjacklin/Documents/deep2048"))
STAGE6 = MAIN / "experiments/late-network/evaluations"
OUT = Path("experiments/late-real-tiles")
SMOOTH = 50  # history rows, each 1,000 continuations
# Categorical slots 1-3 of the reference palette (validated together on the light surface), then ink and grid
REAL, HALVED, COPY, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = (("Real tiles, from scratch (this run)", REAL), ("Halved tiles, from scratch (stage 6)", HALVED), ("Halved tiles, copy of the 2M network (stage 6)", COPY))


def history(path: Path) -> tuple[list[float], list[float], list[float]]:
    """A run's training history as (continuations in millions, score added, % making a 32768), smoothed."""
    if not path.exists():
        return [], [], []
    import numpy as np

    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("rate_32768") not in (None, "")]
    if len(rows) < SMOOTH:
        return [], [], []
    games = np.array([int(r["games"]) for r in rows]) / 1e6
    kernel = np.ones(SMOOTH) / SMOOTH
    return list(games[SMOOTH - 1 :]), list(np.convolve([float(r["avg_score"]) for r in rows], kernel, "valid")), list(np.convolve([float(r["rate_32768"]) for r in rows], kernel, "valid"))


def evaluations(folder: Path, pattern: str, keys: dict[str, str]) -> dict[str, list[tuple[float, float]]]:
    """Each evaluation matching `pattern` (one group: the continuations) as points per measure: (millions, value)."""
    import numpy as np

    points: dict[str, list[tuple[float, float]]] = {"conversion": [], "added": [], "whole": [], "depth3": []}
    found = sorted(((int(m.group(1)), p) for p in folder.glob("*.npz") if (m := re.fullmatch(pattern, p.stem))), key=lambda item: item[0])
    for stop, path in found:
        d = np.load(path)
        x = stop / 1e6
        points["conversion"].append((x, 100 * float(np.mean(d[keys["tiles"]] >= 32768))))
        points["added"].append((x, float(d[keys["scores"]].mean()) / 1e3))
        points["whole"].append((x, float(d[keys["whole"]].mean()) / 1e3))
        if keys["depth3"] in d:
            points["depth3"].append((x, 100 * float(np.mean(d[keys["depth3"]] >= 32768))))
    return points


def draw(figure: "matplotlib.figure.Figure") -> str:
    import numpy as np

    stage6_keys = {"tiles": "greedy_greedy_2m_tiles", "scores": "greedy_greedy_2m_scores", "whole": "greedy_full_scores", "depth3": "depth3_greedy_2m_tiles"}
    runs = {
        REAL: (history(OUT / "training_history.csv"), evaluations(OUT / "evaluations", r"(\d+)", {"tiles": "tiles", "scores": "scores", "whole": "full_scores", "depth3": "depth3_tiles"})),
        HALVED: (history(MAIN / "experiments/late-network-scratch-0.02/training_history.csv"), evaluations(STAGE6, r"late-network-scratch-0\.02-(\d+)", stage6_keys)),
        COPY: (history(MAIN / "experiments/late-network-2m-0.02/training_history.csv"), evaluations(STAGE6, r"late-network-2m-0\.02-(\d+)", stage6_keys)),
    }
    # The halved scratch arm's branch after its coherence reset at 2M carries the same arm on, so it's drawn in the same colour
    reset = (history(MAIN / "experiments/late-network-scratch-0.02-reset/training_history.csv"), evaluations(STAGE6, r"late-network-scratch-0\.02-reset-(\d+)", stage6_keys))
    control = np.load(STAGE6 / "control.npz")
    greedy = {"conversion": 100 * np.mean(control["greedy_greedy_2m_tiles"] >= 32768), "added": control["greedy_greedy_2m_scores"].mean() / 1e3, "whole": control["greedy_full_scores"].mean() / 1e3}
    searched = {"conversion": 100 * np.mean(control["depth3_greedy_2m_tiles"] >= 32768), "added": control["depth3_greedy_2m_scores"].mean() / 1e3}

    figure.clear()
    figure.set_facecolor(SURFACE)
    axes = figure.subplots(2, 3)
    panels = (
        ("Training play: score added per continuation (thousands)", "history", 1, (("2M network, greedy", greedy["added"]),)),
        ("Training play: share of continuations making a 32768 (%)", "history", 2, (("2M network, greedy", greedy["conversion"]),)),
        ("Dev positions, greedy: share making a 32768 (%)", "conversion", None, (("2M network, greedy", greedy["conversion"]), ("2M network, depth 3", searched["conversion"]))),
        ("Dev positions, greedy: score added (thousands)", "added", None, (("2M network, greedy", greedy["added"]), ("2M network, depth 3", searched["added"]))),
        ("Whole greedy games, 1,000 seeds: score (thousands)", "whole", None, (("2M network, greedy", greedy["whole"]),)),
        ("Dev positions, depth 3: share making a 32768 (%)", "depth3", None, (("2M network, depth 3", searched["conversion"]),)),
    )
    furthest = max([3.0] + [points[-1][0] for _, evals in runs.values() for points in evals.values() if points])
    for axis, (title, measure, column, references) in zip(axes.flat, panels):
        axis.set_facecolor(SURFACE)
        for label, level in references:
            axis.axhline(level, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            axis.annotate(label, (furthest, level), xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom", fontsize=8, color=MUTED)
        for colour, (past, evals) in runs.items():
            for (xs, *columns), (_, branch_evals) in ((past, (None, evals)), (reset[0], reset) if colour == HALVED else (([], [], []), (None, {}))):
                if measure == "history":
                    if xs:
                        scale = 1e3 if column == 1 else 1
                        axis.plot(xs, np.array(columns[column - 1]) / scale, color=colour, linewidth=2, zorder=3 if colour == REAL else 2)
                else:
                    points = branch_evals.get(measure, [])
                    if points:
                        axis.plot(*zip(*points), color=colour, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3 if colour == REAL else 2)
        if measure != "history" and runs[REAL][1][measure]:
            x, y = runs[REAL][1][measure][-1]
            axis.annotate(f"{y:,.1f}", (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK, fontweight="bold")
        axis.set_title(title, fontsize=10, color=INK, loc="left")
        axis.set_xlim(0, furthest * 1.06)
        axis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel("Continuations trained (millions)", fontsize=9, color=MUTED)
    axes[0, 0].axvline(2.0, color=GRID, linewidth=1)
    handles = [matplotlib.lines.Line2D([], [], color=colour, linewidth=2, marker="o", markersize=5, label=label) for label, colour in SERIES]
    handles.append(matplotlib.lines.Line2D([], [], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), label="The 2M network alone (our best), from the same positions"))
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)

    latest = runs[REAL][1]["conversion"]
    if latest:
        x, y = latest[-1]
        halved_then = dict(runs[HALVED][1]["conversion"] + reset[1]["conversion"]).get(x)
        headline = f"Real tiles at {x:.1f}M continuations: {y:.1f}% make a 32768 playing greedily" + (f" (halved tiles at the same point {halved_then:.1f}%" if halved_then is not None else " (")
        headline += f"{'; ' if halved_then is not None else ''}2M network {greedy['conversion']:.1f}%)"
    else:
        trained = runs[REAL][0][0][-1] if runs[REAL][0][0] else 0.0
        headline = f"Real tiles: {trained:.2f}M continuations trained, first evaluation at 0.1M"
    figure.suptitle(f"A late-game network on real tiles, against halved tiles\n{headline}", fontsize=12, color=INK, x=0.02, ha="left")
    figure.text(0.98, 0.965, "The halved scratch arm's coherence sums were reset at 2M", fontsize=8, color=MUTED, ha="right")
    figure.tight_layout(rect=(0, 0.07, 1, 0.94))
    return headline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="save the chart and exit")
    parser.add_argument("--show", action="store_true", help="redraw in a live window as well as the image")
    parser.add_argument("--every", type=int, default=60, help="seconds between redraws")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(16, 9.5), dpi=110)
    if args.show:
        plt.ion()
        plt.show()
    while True:
        headline = draw(figure)
        OUT.mkdir(parents=True, exist_ok=True)
        figure.savefig(OUT / "progress.png", facecolor=SURFACE)
        print(f"{time.strftime('%H:%M:%S')} {headline}", flush=True)
        if args.once:
            return
        if args.show:
            plt.pause(args.every)
        else:
            time.sleep(args.every)


if __name__ == "__main__":
    main()
