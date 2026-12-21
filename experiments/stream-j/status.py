"""Stream J's status: what the queue is doing, the running arm's training games against other arms at the same age,
and its evaluated milestones against the arms it is compared with. From the repository root:
    uv run python experiments/stream-j/status.py
"""
import csv
import os
import re
import shutil
import subprocess
import sys

import pickle

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import results  # noqa: E402
from results import ARMS, KINDS, MILESTONES, OUTCOMES, contrast, outcomes  # noqa: E402

L = "experiments/stream-j/logs"
WINDOW = 10  # rows of 1,000 training games
COMPARED = {"f3": ["control", "p1"], "p7": ["historical", "control", "p1", "f3"], "p8": ["p1", "p7", "f3", "control"]}
short = lambda arm: ARMS[arm][1].split(":")[0]


def rows(arm):
    path = f"experiments/{ARMS[arm][0]}/training_history.csv"
    if not os.path.exists(path):
        return {}
    return {int(r["games"]): r for r in csv.DictReader(open(path))}


def window(h, games):
    """Means and standard errors of score, 16384 and 32768 rates over the WINDOW rows ending at games, or None."""
    got = [h[g] for g in range(games - 1000 * (WINDOW - 1), games + 1, 1000) if g in h]
    if len(got) < WINDOW:
        return None
    out = {}
    for key in ("avg_score", "rate_16384", "rate_32768", "games_per_second"):
        x = np.array([float(r[key]) for r in got])
        out[key] = (x.mean(), x.std(ddof=1) / np.sqrt(len(x)))
    return out


def running(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def main():
    started = [l.split() for l in open(f"{L}/queue.log") if re.match(r"== \d+ \w+ [\d:]+ (smoke |\w+ \d+$)", l)]
    last = started[-1] if started else None
    clock = subprocess.run(["date", "+%H:%M on %d %b"], capture_output=True, text=True).stdout.strip()
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    batt = re.sub(r"\s*\(id=\d+\)\s*", " ", batt[1]).split("present")[0].strip(" ;") if len(batt) > 1 else "unknown"
    free = shutil.disk_usage(".").free / 2**30
    print(f"Status at {clock}. Disk {free:.0f} GiB free; battery {batt.split(None, 1)[-1]}")
    if running("bin/python3 experiments/stream-j/screen.py") and os.path.exists(f"{L}/whole-1000000.log"):
        tail = [l.strip() for l in open(f"{L}/whole-1000000.log") if l.strip()][-2:]
        print("Whole games at depth 3: " + "; ".join(tail))
    elif not (running("experiments/stream-j/queue.sh") or running("experiments/stream-j/maturity.sh")):
        print("The queue is not running.")
    if last is None:
        return
    arm, stop = (last[4], int(last[5])) if last[4] != "smoke" else (None, None)
    if arm is None:
        print(f"Smoke runs for {' '.join(last[5:])}, started {last[3]}")
        return
    h = rows(arm)
    games = max(h) if h else 0
    if running("scripts/train_ntuple.py"):
        rss = subprocess.run("ps -axo rss,command | grep '[t]rain_ntuple.py' | sort -n | tail -1", shell=True,
                             capture_output=True, text=True).stdout.split()
        w = window(h, games)
        rate = w["games_per_second"][0] if w else float("nan")
        left = (stop - games) / rate / 3600 if w else float("nan")
        print(f"{short(arm)} training to {stop:,} games (started {last[3]}): at {games:,}, {rate:.1f} games a second, "
              f"about {left:.1f} h of training left; trainer holds {int(rss[0]) / 2**20:.1f} GB" if rss else "")
    elif running("experiments/stream-j/evaluate.sh"):
        tail = [l.strip() for l in open(f"{L}/eval-{arm}.log") if l.strip()][-1]
        print(f"{short(arm)} trained to {games:,}; evaluating. Last line: {tail[:160]}")
    elif running("j1_learning.py"):
        print(f"{short(arm)} trained and evaluated to {stop:,}; measuring the learning step")

    if games >= 1000 * WINDOW:
        print(f"\nTraining games {games - 1000 * WINDOW + 1:,} to {games:,} (the trainer's own play, not paired, ± one standard error):\n")
        print("| Arm | Average score | Reaches 16384 | Reaches 32768 |")
        print("|---|---:|---:|---:|")
        now = window(h, games)
        table = {a: window(rows(a), games) for a in ARMS if a != arm}
        table = {a: w for a, w in table.items() if w}
        best = max(table, key=lambda a: table[a]["avg_score"][0]) if table else None
        shown_arms = [a for a in COMPARED.get(arm, ["control"]) if a in table]
        if best and best not in shown_arms:
            shown_arms.append(best)
        fmt = lambda w: (f"{w['avg_score'][0]:,.0f} ± {w['avg_score'][1]:,.0f} | {w['rate_16384'][0]:.1f}% | "
                         f"{w['rate_32768'][0]:.1f}%")
        print(f"| **{short(arm)} now** | {fmt(now)} |")
        for a in shown_arms:
            tag = " (best at this age)" if a == best else ""
            print(f"| {short(a)}{tag} | {fmt(table[a])} |")
        for a in shown_arms:
            d = now["avg_score"][0] - table[a]["avg_score"][0]
            s = np.hypot(now["avg_score"][1], table[a]["avg_score"][1])
            print(f"| {short(arm)} less {short(a)} | {d:+,.0f} ± {s:,.0f} | "
                  f"{now['rate_16384'][0] - table[a]['rate_16384'][0]:+.1f} points | "
                  f"{now['rate_32768'][0] - table[a]['rate_32768'][0]:+.1f} points |")

    done = [g for g in MILESTONES if os.path.exists(f"experiments/stream-j/data/monitor-{arm}-{g}.npz")]
    if done:
        g = done[-1]
        results.PREFIX = {k: pickle.load(open(results.bench.KINDS[k][0], "rb"))["games"] for k in KINDS}
        print(f"\nEvaluated at {g:,} games (paired, ± one standard error; conversion in points):\n")
        print("| | " + " | ".join(o.capitalize() for o in OUTCOMES) + " |")
        print("|---|" + "---:|" * len(OUTCOMES))
        mine = outcomes(arm, g)
        print(f"| {short(arm)} | " + " | ".join(("pending" if o not in mine else f"{mine[o].mean():,.1f}" if "conversion" in o
                                                else f"{mine[o].mean():,.0f}") for o in OUTCOMES) + " |")
        for a in COMPARED.get(arm, ["control"]):
            theirs = outcomes(a, g)
            if theirs is None:
                continue
            cells = []
            for o in OUTCOMES:
                c = contrast([(1, mine.get(o)), (-1, theirs.get(o))])
                cells.append("pending" if c is None else f"{c[0]:+.2f} ± {c[1]:.2f}" if "conversion" in o else f"{c[0]:+,.0f} ± {c[1]:,.0f}")
            print(f"| less {short(a)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
