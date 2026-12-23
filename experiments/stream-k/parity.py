"""Stream K's release checks: the runs that replay history against the archived games, row for row, and the sham
against K0. From the repository root:
    uv run python experiments/stream-k/parity.py [POST32]
Reads whichever of the runs exist in experiments/stream-k/data/ and checks

    A-K0-to32, A-K5-to32, B-K0-to32   score, largest tile and last board at the first 32768 or the end before it,
                                      against dual.py's saved games from the same arrivals
    B-K0-full                         the state at the first 32768 and the end of the game, against the reference
                                      player's own games carried on from the same arrivals (audit/chain.py)
    PANEL-K0-sham-*                   every stop, state and result against the same panel's K0
    POST32 games (default 300)        panel A's boards at the first 32768 carried on from the archive's own random
                                      streams (post32.py gave each board a new one), against the saved games

and prints how many games reach each mass, beside the archive's figures. Exits 1 if anything differs."""
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
from experiments.audit import ref  # noqa: E402
from policy import THRESHOLDS, real_mass  # noqa: E402

DATA = "experiments/stream-k/data/"
ARCHIVE = {("A", "K0"): "q4-split512-beta0-boundary-to32-d3-4000", ("A", "K5"): "q4-split64-beta0-boundary-to32-d3-4000", ("B", "K0"): "q4b-split512-beta0-boundary-to32-d3-4000-from300000"}
EXPECTED = {("A", "K0"): (3585, 3259, 3214, 2962, 2593, 2313), ("A", "K5"): (3585, 3221, 3147, 3016, 2560, 2245), ("B", "K0"): (3626, 3280, 3231, 3011, 2646, 2357)}
PLAYED = ("to32", "first32", "thresholds", "end")


def load(name):
    path = f"{DATA}{name}.pkl"
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None


def counts(games):
    """(arrivals, games reaching mass 32,000, 32,256, 32,512 and 32,768, games making the tile)."""
    played = [g for g in games.values() if not g["before"]]
    return (len(played), *(sum(t in g["thresholds"] for g in played) for t in THRESHOLDS[1:]), sum(g["first32"] is not None for g in played))


def archive_counts(x, boards, carried):
    mass = np.array([real_mass(np.uint64(b)) for b in boards[carried, 1]])
    return (int(carried.sum()), *(int((mass >= t).sum()) for t in THRESHOLDS[1:]), int((x[carried, 1] >= 32768).sum()))


def tell(what, differing, total, first=None):
    print(f"{'ok  ' if not differing else 'FAIL'} {what}: {total - differing:,} of {total:,} the same" + (f"; first that differs: {first}" if differing else ""))
    return differing


if __name__ == "__main__":
    post, failed, table = int(sys.argv[1]) if len(sys.argv) > 1 else 300, 0, []
    for (panel, arm), stem in ARCHIVE.items():
        run = load(f"{panel}-{arm}-full") or load(f"{panel}-{arm}-to32")
        if run is None:
            print(f"     {panel}-{arm}: not run yet")
            continue
        x, boards = np.load(ref.GAMES + stem + ".npy"), np.load(ref.GAMES + stem + "-boards.npy")
        seeds = run["seeds"]
        differ = [s for i, s in enumerate(seeds) if run["games"][s]["to32"][:3] != (x[i, 0], x[i, 1], int(boards[i, 1]))]
        failed += tell(f"{panel} {arm} against {stem}.npy, score, largest tile and last board", len(differ), len(seeds), differ[:1] and (differ[0], run["games"][differ[0]]["to32"], tuple(x[seeds.index(differ[0])])))
        carried = np.array([not run["games"][s]["before"] for s in seeds])
        mine, saved = counts(run["games"]), archive_counts(x, boards, carried)
        failed += mine != saved or mine != EXPECTED[panel, arm]
        table.append((f"{panel} · {arm}", mine, saved, EXPECTED[panel, arm]))

    for panel in "AB":
        for stop in ("full", "to32"):
            sham, k0 = load(f"{panel}-K0-sham-{stop}"), load(f"{panel}-K0-full") or load(f"{panel}-K0-to32")
            if sham is None or k0 is None:
                continue
            fields = [f for f in PLAYED if f != "end" or (stop == "full" and k0["stop"] == "full")]
            differ = [s for s in sham["seeds"] if any(sham["games"][s][f] != k0["games"][s][f] for f in fields)]
            failed += tell(f"{panel} K0-sham ({stop}) against K0, every stop, state and result ({', '.join(fields)})", len(differ), len(sham["seeds"]), differ[:1])
            took = [g for g in sham["games"].values() if g["switch"] and g["switch"]["decisions"]]
            live = [g for g in k0["games"].values() if 32_000 in g["thresholds"] and g["thresholds"][32_000][4] > 0]
            left = sum(g["switch"]["return"] >= 0 for g in took)
            print(f"     {panel} K0-sham took the switch in {len(took):,} games ({len(live):,} of K0's reach the entry alive), {sum(g['switch']['decisions'] for g in took) / max(len(took), 1):,.0f} decisions each, and returned in {left:,}")
            failed += len(took) != len(live) or any(g["switch"]["turns"] != 1 for g in took)
            break

    run = load("B-K0-full")
    if run is not None:
        saved = pickle.load(open(ref.CHAIN_REFERENCE, "rb"))["games"]
        differ = []
        for s in run["seeds"]:
            g, old = run["games"][s], saved[s]
            first = None if g["first32"] is None else (g["first32"][0], g["first32"][1], g["first32"][3])
            old_first = None if "first32" not in old else (old["first32"][0], old["first32"][1], old["first32"][3])
            if first != old_first or g["end"][:3] != tuple(old["end"][:3]):
                differ.append(s)
        failed += tell("B K0 against the reference's own games (chain.py), the state at the first 32768 and the end of the game", len(differ), len(run["seeds"]), differ[:1])

    run = load("A-K0-full") or load("A-K0-to32")
    if run is not None and post:
        import player
        nets = player.load()
        x, boards = np.load(ref.GAMES + "post32-split512-beta0-boundary-d3-4000.npy"), np.load(ref.GAMES + "post32-split512-beta0-boundary-d3-4000-boards.npy")
        at32 = pickle.load(open(ref.POST32, "rb"))["games"]
        made = [s for s in run["seeds"] if run["games"][s]["first32"]][:post]
        with ThreadPoolExecutor() as pool:
            ends = list(pool.map(lambda s: player.extend(nets, {**run["games"][s], "first32": (*run["games"][s]["first32"][:3], at32[s][4]), "end": None})["end"], made))
        differ = [s for s, end in zip(made, ends) if end[:3] != (x[s, 0], x[s, 1], int(boards[s, 1]))]
        failed += tell("A K0 after the 32768 from the archive's random streams, against post32-split512-beta0-boundary-d3-4000.npy", len(differ), len(made), differ[:1])

    if table:
        print("\n| Through the first 32768 or the end before it | Arrivals | M ≥ 32,000 | M ≥ 32,256 | M ≥ 32,512 | M ≥ 32,768 | Tile made |\n|---|---:|---:|---:|---:|---:|---:|")
        for name, mine, saved, expected in table:
            print(f"| {name}, this run | " + " | ".join(f"{v:,}" for v in mine) + " |")
            print(f"| {name}, archived arrays | " + " | ".join(f"{v:,}" for v in saved) + " |")
            print(f"| {name}, runbook | " + " | ".join(f"{v:,}" for v in expected) + " |")
    print("\nall checks pass" if not failed else f"\n{failed} check(s) FAILED")
    sys.exit(1 if failed else 0)
