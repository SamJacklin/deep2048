"""Stream M's screen: both teachers from Stream L's saved arrivals to the first 32768 or the end, paired by seed with
L's saved results; no control is played again. From the repository root, after teacher.py:
    uv run python experiments/stream-m/screen.py            the 512 development arrivals, and the second block for a
                                                            teacher that qualifies
    uv run python experiments/stream-m/screen.py --report   the tables again from data/outcomes-*.json"""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "experiments/stream-m")
import player  # noqa: E402
import teacher  # noqa: E402
import common  # noqa: E402
import evaluate as L  # noqa: E402
import residual as R  # noqa: E402

DATA = teacher.DATA
ARMS = {"M48": "m48", "Mexact": "mexact"}
CONTROLS = {"development": {"P7": 356, "Split512": 354, "B-10000": 342}, "second": {"P7": 403, "Split512": 403}}
ARRIVALS = {"development": 512, "second": 540}
PAIRS = (("Mexact", "P7"), ("M48", "B-10000"), ("M48", "P7"), ("Mexact", "M48"), ("Mexact", "Split512"))
NET_HITS = 11


def inputs(block):
    """The block's arrivals in L's order and each control's {seed: (hit, score)}, checked against L's records."""
    natural = pickle.load(open(common.DATA + f"natural-{block}.pkl", "rb"))
    assert natural["gate_mass"] == common.GATE_MASS and all(tuple(natural["checkpoints"][k]) == common.CHECKPOINTS[k] for k in ("main", "p7"))
    starts, controls = L.arrivals(block), {}
    assert len(starts) == ARRIVALS[block] and all(R.eligible(np.uint64(s[2])) for s in starts)
    for name, hits in CONTROLS[block].items():
        saved = pickle.load(open(common.DATA + f"l3-screen-{block}-{name}.pkl", "rb"))
        assert (saved["arm"], saved["block"]) == (name, block) and list(saved["to32"]) == [s[0] for s in starts], f"{name}: not L's arrivals"
        rows = {seed: (r["first32"] is not None, r["to32"][0]) for seed, r in saved["to32"].items()}
        assert sum(h for h, _ in rows.values()) == hits and all(rows[s[0]][1] >= s[1] for s in starts)
        controls[name] = rows
    return starts, controls


def run(p7, g, name, starts, block):
    began, out = time.perf_counter(), {}
    table = player.index(g["states"], g[ARMS[name]])
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for start, record in zip(starts, pool.map(lambda s: player.play(p7, table, s), starts)):
            out[start[0]] = record
            if len(out) % 128 == 0 or len(out) == len(starts):
                print(f"[{block} {name}] {len(out)} of {len(starts)} in {time.perf_counter() - began:,.0f} s: {sum(r['hit'] for r in out.values())} make the 32768, mean score there or at the end {np.mean([r['score'] for r in out.values()]):,.0f}", flush=True)
    first = [int(R.first_best(player.search(p7.weights, p7.layout, *table, on, np.uint64(s[2]), 3, player.new_transpositions(), np.zeros(2, np.int64)))) for on in (True, False) for s in starts]
    changed = int((np.array(first[: len(starts)]) != np.array(first[len(starts) :])).sum())
    json.dump({"arm": name, "block": block, "seconds": round(time.perf_counter() - began), "first_action_changed_at_starts": changed, "games": out}, open(DATA + f"outcomes-{block}-{name}.json", "w"))


def report(block):
    """Every arm's own figures, its coverage by mass, and the paired differences; returns them."""
    _, controls = inputs(block)
    arms, out = dict(controls), {"arms": {}, "coverage": {}, "pairs": {}}
    for name in ARMS:
        path = DATA + f"outcomes-{block}-{name}.json"
        if not os.path.exists(path):
            continue
        saved = json.load(open(path))
        arms[name] = {int(s): (r["hit"], r["score"]) for s, r in saved["games"].items()}
        counts = np.array([r["counts"] for r in saved["games"].values()]).sum(0)
        total = counts.sum(0)
        out["coverage"][name] = {"leaves": int(total[player.LEAVES]), "found": int(total[player.FOUND]), "leaf_coverage": total[player.FOUND] / total[player.LEAVES], "searches": int(total[player.SEARCHES]), "searches_with_a_hit": total[player.TOUCHED] / total[player.SEARCHES],
                                 "decisions_changed": total[player.CHANGED] / total[player.SEARCHES], "first_action_changed_at_starts": saved["first_action_changed_at_starts"], "seconds": saved["seconds"],
                                 "by_mass": [{"from": common.GATE_MASS + 256 * b, "searches": int(c[player.SEARCHES]), "leaf_coverage": c[player.FOUND] / max(c[player.LEAVES], 1), "decisions_changed": c[player.CHANGED] / max(c[player.SEARCHES], 1)} for b, c in enumerate(counts)]}
    print(f"\n{block}: {ARRIVALS[block]} arrivals\n{'arm':<10}{'hits':>6}{'conversion':>12}{'score to stop':>15}")
    for name, rows in arms.items():
        hit, score = np.array(list(rows.values()), float).T
        out["arms"][name] = {"hits": int(hit.sum()), "conversion": hit.mean(), "score_to_stop": score.mean()}
        print(f"{name:<10}{int(hit.sum()):>6}{hit.mean():>12.1%}{score.mean():>15,.0f}")
    print(f"\n{'pair':<20}{'net hits':>9}{'won/lost':>10}{'conversion, pp [95% CI]':>28}{'score to stop [95% CI]':>32}")
    pairs = PAIRS if block == "development" else [(n, c) for n in ARMS for c in controls]
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        x, y = (np.array([arms[k][s] for s in controls["P7"]], float) for k in (a, b))
        hit, score = L.paired(100 * x[:, 0], 100 * y[:, 0]), L.paired(x[:, 1], y[:, 1])
        won, lost = int((x[:, 0] > y[:, 0]).sum()), int((x[:, 0] < y[:, 0]).sum())
        out["pairs"][f"{a} - {b}"] = {"net_hits": won - lost, "won": won, "lost": lost, "conversion_pp": hit, "score_to_stop": score}
        print(f"{a + ' - ' + b:<20}{won - lost:>+9}{f'{won}/{lost}':>10}{'{mean:+.2f} [{low:+.2f}, {high:+.2f}]'.format(**hit):>28}{'{mean:+,.0f} [{low:+,.0f}, {high:+,.0f}]'.format(**score):>32}")
    for name, c in out["coverage"].items():
        print(f"{name}: {c['found']:,} of {c['leaves']:,} leaves found ({c['leaf_coverage']:.1%}), {c['searches_with_a_hit']:.1%} of {c['searches']:,} searches touch the table, {c['decisions_changed']:.1%} of decisions differ from P7's; "
              f"first action differs at {c['first_action_changed_at_starts']} starts; {c['seconds']} s\n   by mass: " + ", ".join(f"{b['from']:,}+ {b['leaf_coverage']:.1%} found/{b['decisions_changed']:.1%} changed" for b in c["by_mass"]))
    return out


def qualifier(out):
    """The teacher to repeat on the second block: 11 net conversions over P7 with a positive score difference, the
    most conversions, Mexact on a tie."""
    p7 = out["arms"]["P7"]
    fit = [n for n in ("Mexact", "M48") if out["arms"][n]["hits"] - p7["hits"] >= NET_HITS and out["arms"][n]["score_to_stop"] > p7["score_to_stop"]]
    return max(fit, key=lambda n: out["arms"][n]["hits"]) if fit else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        starts, _ = inputs("development")
        p7, g = common.load("p7").p7, teacher.load()
        assert not np.array_equal(g["m48"], g["mexact"]), "the teachers are identical: play one"
        for name in ARMS:
            run(p7, g, name, starts, "development")
    result = {"development": report("development")}
    result["repeated_on_second_block"] = chosen = qualifier(result["development"])
    print(f"\nqualifies for the second block: {chosen}")
    if chosen:
        if not args.report:
            run(p7, g, chosen, inputs("second")[0], "second")
        result["second"] = report("second")
    json.dump(result, open(DATA + "screen.json", "w"), indent=1, default=float)
