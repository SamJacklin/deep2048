"""Stream K's crossed pilot (K-D): eight paths from the same sampled quarter arrivals, to tell preparation, the
window and the finish apart. From the repository root:
    uv run python experiments/stream-k/crossed.py PANEL sample    writes data/pilot-PANEL-seeds.json, once
    uv run python experiments/stream-k/crossed.py PANEL           reads the eight runs tagged `pilot`, prints the tables
A path Dpwf names the network preparing to M >= 32,000, the one from there to M >= 32,512 and the one finishing to the
first 32768 (5 Split512, 6 Split64); Split512 plays after the tile. Each path is run from the arrival, so paths that
share a prefix are the same game to the fork: that is checked here, and it is what makes two finishers' results on a
shared exit a comparison on identical boards.

Every contrast is formed within a source game over all the sampled games, with a large-sample 95% interval. Scores
are capped as the reference's are."""
import itertools
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import player  # noqa: E402
from analyse import DATA, load, outcomes, paired_summary, table  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402
from run import PANELS  # noqa: E402

GAMES, SEED, TAG = 500, 731, "pilot"
PATHS = ["".join(p) for p in itertools.product("56", repeat=3)]
NAME = {"5": "Split512", "6": "Split64"}
ENTRY, EXIT = 32_000, 32_512
EDGES = ((0, 1, 2, 3), (12, 13, 14, 15), (0, 4, 8, 12), (3, 7, 11, 15))


def seeds_file(panel):
    return f"{DATA}pilot-{panel}-seeds.json"


def sample(panel):
    """The pilot's games: drawn from the panel's arrivals in seed order, before any outcome is looked at."""
    path = seeds_file(panel)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists and is not redrawn")
    games = pickle.load(open(PANELS[panel], "rb"))["games"]
    arriving = sorted(s for s in games if games[s][2] != 0)
    chosen = sorted(int(s) for s in np.random.default_rng(SEED).choice(arriving, GAMES, replace=False))
    json.dump(chosen, open(path, "w"))
    print(f"{path}: {len(chosen)} of {len(arriving):,} arrivals, default_rng({SEED}), sha256 {player.sha(path)[:12]}")


def describe(board):
    """An exit board's descriptors: a 512, a 256, empty cells, legal moves, and 16384 to 2048 in order along an edge."""
    cells = [int(bb.get_cell(np.uint64(board), i)) for i in range(16)]
    chain = any([cells[i] for i in edge] in ([14, 13, 12, 11], [11, 12, 13, 14]) for edge in EDGES)
    return {"has512": 9 in cells, "has256": 8 in cells, "empties": cells.count(0), "legal": int(player.legal_moves(np.uint64(board))), "chain": chain}


def cell(summary, rate=False):
    return f"{summary['mean']:+.2f} [{summary['lower']:+.2f}, {summary['upper']:+.2f}]" if rate else f"{summary['mean']:+,.0f} [{summary['lower']:+,.0f}, {summary['upper']:+,.0f}]"


def check(runs, panel):
    """The pairing, the shared prefixes, and the two paths already played on the whole panel."""
    seeds, found = runs["555"]["seeds"], runs["555"]["inputs"]
    assert seeds == json.load(open(seeds_file(panel))), "the runs are not the sampled games"
    for path, run in runs.items():
        assert run["seeds"] == seeds and run["inputs"] == found and all(not run["games"][s]["before"] for s in seeds)
    for a, b in itertools.combinations(PATHS, 2):
        for s in seeds:
            ga, gb = runs[a]["games"][s], runs[b]["games"][s]
            assert ga["start"] == gb["start"]
            if a[0] == b[0]:
                assert ga["thresholds"].get(ENTRY) == gb["thresholds"].get(ENTRY), f"{a} and {b} part before the entry in game {s}"
            if a[:2] == b[:2]:
                assert ga["thresholds"].get(EXIT) == gb["thresholds"].get(EXIT), f"{a} and {b} part before the exit in game {s}"
    same = []
    for path, arm in (("555", "K0"), ("565", "K1")):
        if os.path.exists(f"{DATA}{panel}-{arm}-full.pkl"):
            whole = pickle.load(open(f"{DATA}{panel}-{arm}-full.pkl", "rb"))
            assert all(runs[path]["games"][s]["to32"] == whole["games"][s]["to32"] and runs[path]["games"][s]["end"] == whole["games"][s]["end"] for s in seeds), f"D{path} is not {arm}"
            same.append(f"D{path} is {arm}'s games")
    return same


if __name__ == "__main__":
    panel = sys.argv[1]
    if sys.argv[2:] == ["sample"]:
        sample(panel)
        sys.exit()
    runs = {p: load(panel, "D" + p, TAG) for p in PATHS}
    same = check(runs, panel)
    seeds, n = runs["555"]["seeds"], len(runs["555"]["seeds"])
    out = {p: outcomes(runs[p]) for p in PATHS}
    full = all(o["full"] for o in out.values())
    exits = {p: [runs[p]["games"][s]["thresholds"].get(EXIT) for s in seeds] for p in PATHS}
    for p in PATHS:
        out[p]["remaining"] = (out[p]["final"] if full else out[p]["to_stop"]) - out[p]["start"]
        out[p]["from_exit"] = np.array([f - e[0] if e and e[4] > 0 else 0 for f, e in zip(out[p]["final"] if full else out[p]["to_stop"], exits[p])], float)
    result = {"panel": panel, "games": n, "seed": SEED, "full": full, "paths": {}, "window": {}, "finisher": {}, "preparation": {}, "dependence": {}, "exits": {}}
    what = "to the end of the game" if full else "to the first 32768 or the end before it (full scores pending)"
    print(f"## Panel {panel}, crossed pilot: {n} sampled arrivals, eight paths each, scores {what}\n")
    print("Checked: paths that share a prefix are the same game to the fork" + "".join(f"; {line}" for line in same) + ".\n")

    print("Each path from the quarter arrival, of all the sampled games:\n")
    rows = []
    for p in PATHS:
        o = out[p]
        entry, live = int(o[f"live{ENTRY}"].sum()), int(o[f"live{EXIT}"].sum())
        result["paths"][p] = {"reach_entry": int(o[f"reach{ENTRY}"].sum()), "live_entry": entry, "reach_exit": int(o[f"reach{EXIT}"].sum()), "live_exit": live, "hits": int(o["hit"].sum()), "remaining": float(o["remaining"].mean())}
        rows.append([f"D{p}", " → ".join(NAME[c] for c in p), f"{entry / n:.1%}", f"{o[f'reach{EXIT}'].mean():.1%}", f"{live / n:.1%}", f"{live / entry:.1%}", f"{int(o['hit'].sum())} ({o['hit'].mean():.1%})", f"{o['remaining'].mean():,.0f}"])
    table(["Path", "Preparation → window → finish", "Alive at M ≥ 32,000", "Reach M ≥ 32,512", "Alive at M ≥ 32,512", "… of those alive at the entry", "Make the 32768", "Score gained from the arrival"], rows)

    print("The window: Split64 minus Split512 for 32,000 ≤ M < 32,512, with the preparation and the finish held fixed:\n")
    rows = []
    for prep, finish in itertools.product("56", repeat=2):
        a, b = out[prep + "6" + finish], out[prep + "5" + finish]
        r = {"live_exit": paired_summary(100 * a[f"live{EXIT}"], 100 * b[f"live{EXIT}"]), "hit": paired_summary(100 * a["hit"], 100 * b["hit"]), "remaining": paired_summary(a["remaining"], b["remaining"])}
        result["window"][prep + finish] = r
        rows.append([NAME[prep], NAME[finish], cell(r["live_exit"], True), cell(r["hit"], True), cell(r["remaining"])])
    table(["Preparation", "Finish", "Δ alive at M ≥ 32,512, pp", "Δ makes the 32768, pp", "Δ score"], rows)

    print("The finish: Split64 minus Split512 from M ≥ 32,512 to the first 32768, on identical exit boards (the same preparation and window):\n")
    rows = []
    for prep, window in itertools.product("56", repeat=2):
        a, b = out[prep + window + "6"], out[prep + window + "5"]
        alive = a[f"live{EXIT}"] == 1
        r = {"live_exits": int(alive.sum()), "hits_split512": float(b["hit"][alive].mean()), "hits_split64": float(a["hit"][alive].mean()), "from_exit_split512": float(b["from_exit"][alive].mean()), "from_exit_split64": float(a["from_exit"][alive].mean()),
             "hit_given_live": paired_summary(100 * a["hit"][alive], 100 * b["hit"][alive]), "from_exit_given_live": paired_summary(a["from_exit"][alive], b["from_exit"][alive]),
             "hit": paired_summary(100 * a["hit"], 100 * b["hit"]), "remaining": paired_summary(a["remaining"], b["remaining"])}
        result["finisher"][prep + window] = r
        rows.append([NAME[prep], NAME[window], f"{r['live_exits']}", f"{r['hits_split512']:.1%}", f"{r['hits_split64']:.1%}", cell(r["hit_given_live"], True), f"{r['from_exit_split512']:,.0f}", f"{r['from_exit_split64']:,.0f}", cell(r["from_exit_given_live"]), cell(r["remaining"])])
    table(["Preparation", "Window", "Live exits", "Split512 makes the 32768", "Split64 makes it", "Δ pp on those exits", "Split512's score from the exit", "Split64's", "Δ on those exits", "Δ score over all games"], rows)

    print("The extra survivors: exits alive under Split64's window where Split512's window (same preparation) had ended the game, and exits alive under both, by finisher:\n")
    rows = []
    for prep in "56":
        live6, live5 = out[prep + "65"][f"live{EXIT}"] == 1, out[prep + "55"][f"live{EXIT}"] == 1
        for label, keep in (("Split64's window only", live6 & ~live5), ("both windows", live6 & live5), ("Split512's window only", ~live6 & live5)):
            w = "5" if label.startswith("Split512") else "6"
            a, b = out[prep + w + "6"], out[prep + w + "5"]
            r = {"games": int(keep.sum()), "hits_split512": float(b["hit"][keep].mean()) if keep.any() else None, "hits_split64": float(a["hit"][keep].mean()) if keep.any() else None}
            result["exits"][f"{prep}:{label}"] = r
            rows.append([NAME[prep], label, NAME[w], f"{r['games']}", f"{r['hits_split512']:.1%}" if keep.any() else "—", f"{r['hits_split64']:.1%}" if keep.any() else "—"])
    table(["Preparation", "Alive at M ≥ 32,512 under", "Exit boards from", "Games", "Split512 finishes", "Split64 finishes"], rows)

    print("The preparation: Split64 minus Split512 from the arrival to M ≥ 32,000, with the window and the finish held fixed:\n")
    rows = []
    for window, finish in itertools.product("56", repeat=2):
        a, b = out["6" + window + finish], out["5" + window + finish]
        r = {"live_entry": paired_summary(100 * a[f"live{ENTRY}"], 100 * b[f"live{ENTRY}"]), "hit": paired_summary(100 * a["hit"], 100 * b["hit"]), "remaining": paired_summary(a["remaining"], b["remaining"])}
        result["preparation"][window + finish] = r
        rows.append([NAME[window], NAME[finish], cell(r["live_entry"], True), cell(r["hit"], True), cell(r["remaining"])])
    table(["Window", "Finish", "Δ alive at M ≥ 32,000, pp", "Δ makes the 32768, pp", "Δ score"], rows)

    print("Does the window's effect depend on the preparation? Its effect after Split512's preparation minus its effect after Split64's, game by game:\n")
    rows = []
    for finish in "56":
        effect = lambda prep, key: out[prep + "6" + finish][key] - out[prep + "5" + finish][key]
        r = {"hit": paired_summary(100 * effect("5", "hit"), 100 * effect("6", "hit")), "remaining": paired_summary(effect("5", "remaining"), effect("6", "remaining"))}
        result["dependence"][finish] = r
        rows.append([NAME[finish], cell(r["hit"], True), cell(r["remaining"])])
    table(["Finish", "Δ makes the 32768, pp", "Δ score"], rows)

    print("Exit boards alive at M ≥ 32,512, by the preparation and the window that made them:\n")
    rows = []
    for prep, window in itertools.product("56", repeat=2):
        boards = [describe(e[1]) for e in exits[prep + window + "5"] if e and e[4] > 0]
        d = {key: float(np.mean([b[key] for b in boards])) for key in boards[0]}
        result["exits"][prep + window] = {"boards": len(boards), **d}
        rows.append([NAME[prep], NAME[window], f"{len(boards)}", f"{d['has512']:.1%}", f"{d['has256']:.1%}", f"{d['empties']:.2f}", f"{d['legal']:.2f}", f"{d['chain']:.1%}"])
    table(["Preparation", "Window", "Boards", "Hold a 512", "Hold a 256", "Empty cells", "Legal moves", "16384 to 2048 in order on an edge"], rows)

    path = f"{DATA}pilot-{panel}.json"
    json.dump(result, open(path, "w"), indent=1, default=float)
    print(f"written to {path}")
