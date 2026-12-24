"""Stream L's counterfactuals (L2, and L1's online replay). From the repository root:
    uv run python experiments/stream-l/counterfactual.py sample              the pilot's 128 roots, drawn once
    uv run python experiments/stream-l/counterfactual.py gate                the margin gate online on 64 games
    uv run python experiments/stream-l/counterfactual.py run pilot [--roots N] [--workers N]
    uv run python experiments/stream-l/counterfactual.py analyse pilot
A root is a game's first disagreement: the real state just before Split64's first move that Split512 would not
have made. `run` restores each root from Stream K's saved window entry, checks it against the record, replays the
game's own future under Split512 (R0) and under Split64 to the exit (RW) against Stream K's results, then plays
eight new futures under four arms from the same state:
    R0  Split512's move, Split512 throughout          R8  Split64 for at most eight real moves, then Split512
    R1  Split64's move, then Split512                 RW  Split64 to M >= 32,512, then Split512
A future's spawns are one stream keyed by the panel, the source seed and the future's index, the same for the four
arms. Futures 0 and 1 are played to the end of the game; the others stop at the first 32768."""
import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
import dataset  # noqa: E402
import features  # noqa: E402
import replay  # noqa: E402

DATA = common.DATA
ARMS = {"R0": 0, "R1": 1, "R8": 8, "RW": replay.FOREVER}
ROOTS, FUTURES, FULL = 64, 8, 2
BANDS = ((-np.inf, -100.0), (-100.0, 0.0), (0.0, 100.0), (100.0, np.inf))


def records():
    return {(p, a): dataset.load(f"{p}-{a}-full.pkl") for p in "AB" for a in ("K0", "K1")}


def sample():
    """The pilot's roots: each panel's disagreement seeds in a fixed random order, taken in turn, a canonical board
    once. Reads no outcome."""
    path = DATA + "l2-roots.json"
    if os.path.exists(path):
        raise SystemExit(f"{path} exists and is not redrawn")
    d = dict(np.load(DATA + "decisions.npz"))
    taken, roots = set(), []
    for panel in "AB":
        rows = np.flatnonzero(d["panel"] == panel)
        order, mine = common.stream(20, common.PANEL_INDEX[panel]).permutation(rows[np.argsort(d["seed"][rows])]), []
        for row in order:
            board = features.canonical(d["board"][row])[0]
            if tuple(board) not in taken and len(mine) < ROOTS:
                taken.add(tuple(board))
                mine.append({"panel": panel, "seed": int(d["seed"][row]), "position": len(mine)})
        roots += mine
    json.dump(roots, open(path, "w"))
    print(f"{path}: {len(roots)} roots, {ROOTS} a panel, sha256 {common.sha(path)[:12]}")


def same_values(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def shifted(record, by):
    """A carried-on game's stops with moves counted from the arrival, as Stream K counts them."""
    return {"to32": (*record["to32"][:3], record["to32"][3] + by), "first32": record["first32"] and (*record["first32"][:2], record["first32"][2] + by, record["first32"][3]),
            "end": record["end"] and (*record["end"][:3], record["end"][3] + by, record["end"][4])}


def root(nets, runs, panel, seed, futures=FUTURES):
    """One root: restored and checked, its own future replayed against Stream K, then the new futures."""
    began = time.perf_counter()
    k0, k1 = runs[(panel, "K0")]["games"][seed], runs[(panel, "K1")]["games"][seed]
    move, board, mass, q64, q512 = k1["switch"]["first_differ"]
    entry = k1["thresholds"][common.ENTER]
    assert entry[2] == k1["switch"]["entry"], f"{panel} {seed}: the window's entry is not where Split64's turn starts"
    score, found, rng = replay.decision_state(nets, entry, move - entry[2])
    saved = rng.bit_generator.state
    mine64, mine512 = replay.both_values(nets, found)
    assert found == board and replay.real_mass(np.uint64(found)) == mass and same_values(mine64, q64) and same_values(mine512, q512), f"{panel} {seed}: the restored decision is not the recorded one"
    out = {"panel": panel, "seed": seed, "move": move, "board": board, "score": score, "state": saved, "parity": {}, "futures": {}}
    for arm, control in (("R0", k0), ("RW", k1)):
        mine = shifted(replay.play(nets, board, score, common.restored(saved), ARMS[arm]), move)
        out["parity"][arm] = mine["to32"] == control["to32"] and mine["first32"] == control["first32"] and mine["end"] == control["end"]
    for future in range(futures):
        out["futures"][future] = {arm: replay.play(nets, board, score, common.stream(21, common.PANEL_INDEX[panel], seed, future), budget, full=future < FULL) for arm, budget in ARMS.items()}
    out["seconds"] = time.perf_counter() - began
    return out


def gate_games(d, o):
    """L1's online replay: a panel's first games by seed that the margin rule sends to Split64 (12), leaves with
    Split512 (12) and that have no disagreement (8)."""
    rule = {(str(p), int(s)): bool(features.value_features(a, b)["m64"] > features.value_features(a, b)["m512"]) for p, s, a, b in zip(d["panel"], d["seed"], d["q64"], d["q512"])}
    games = []
    for panel in "AB":
        seeds = sorted(int(s) for p, s in zip(o["panel"], o["seed"]) if p == panel)
        games += [(panel, s) for s in seeds if rule.get((panel, s)) is True][:12] + [(panel, s) for s in seeds if rule.get((panel, s)) is False][:12] + [(panel, s) for s in seeds if (panel, s) not in rule][:8]
    return games, rule


def gate(workers):
    """The margin gate played online from the arrival must be the historical path it chooses, stop for stop."""
    d, o = dict(np.load(DATA + "decisions.npz")), dict(np.load(DATA + "outcomes.npz"))
    games, rule = gate_games(d, o)
    runs, nets = records(), common.load("main", "split512", "split64")
    replay.warm(nets)

    def one(game):
        panel, seed = game
        k0, k1 = runs[(panel, "K0")]["games"][seed], runs[(panel, "K1")]["games"][seed]
        score, board, saved = k0["start"]
        mine = replay.play(nets, board, score, common.restored(saved), gate=True)
        chosen = k1 if mine["gate"]["choice"] == 1 else k0
        equal = all(mine[key] == chosen[key] for key in ("to32", "first32", "end"))
        first = k1["switch"]["first_differ"]
        if first is None:
            return equal and mine["gate"]["choice"] == -1 and all(mine[key] == k1[key] for key in ("to32", "first32", "end")), -1
        seen = mine["gate"]["first"] == first[0] and mine["gate"]["board"] == first[1] and same_values(mine["gate"]["q64"], first[3]) and same_values(mine["gate"]["q512"], first[4])
        return equal and seen and (mine["gate"]["choice"] == 1) == rule[(panel, seed)], mine["gate"]["choice"]

    began = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, games))
    summary = {"games": len(games), "equal": sum(r[0] for r in results), "to_split64": sum(r[1] == 1 for r in results), "to_split512": sum(r[1] == 0 for r in results), "no_disagreement": sum(r[1] == -1 for r in results),
               "seconds": round(time.perf_counter() - began), "list": [list(g) for g in games]}
    json.dump(summary, open(DATA + "l1-gate-replay.json", "w"), indent=1)
    print(f"the margin gate online equals the historical path it chooses in {summary['equal']} of {summary['games']} games ({summary['to_split64']} to Split64, {summary['to_split512']} to Split512, {summary['no_disagreement']} with no disagreement); {summary['seconds']} s")
    if summary["equal"] != summary["games"]:
        raise SystemExit("the online gate differs from the record")


def run(name, count, workers):
    roots = json.load(open(DATA + f"l2-roots{'' if name == 'pilot' else '-' + name}.json"))
    if count:
        roots = [r for r in roots if r["position"] < count // 2]
    runs, nets = records(), common.load("main", "split512", "split64")
    replay.warm(nets)
    items, began = [(r["panel"], r["seed"]) for r in sorted(roots, key=lambda r: (r["position"], r["panel"]))], time.perf_counter()  # the smoke's roots are the first shard

    def tell(done):
        ok = sum(all(r["parity"].values()) for r in done.values())
        print(f"[l2-{name}] {len(done)} of {len(items)} roots in {time.perf_counter() - began:,.0f} s: {ok} replay their own future exactly", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        results = common.sharded(f"l2-{name}", items, ("l2", name, FUTURES, FULL, sorted(ARMS.items()), dataset.FILES, common.CHECKPOINTS), lambda item: root(nets, runs, *item), pool, size=16, tell=tell)
    assert all(all(r["parity"].values()) for r in results.values()), "a root's own future does not replay Stream K's result"
    seconds = time.perf_counter() - began
    common.write(DATA + f"l2-{name}.pkl", {"name": name, "roots": [list(i) for i in items], "arms": ARMS, "futures": FUTURES, "to_the_end": FULL, "seconds": round(seconds), "workers": workers,
                                           "branch_seconds": round(sum(r["seconds"] for r in results.values())), "results": results})
    print(f"[l2-{name}] done: {len(items)} roots, {len(items) * FUTURES * len(ARMS):,} branches, {seconds:,.0f} s on {workers} threads")


def summary(values):
    values = np.asarray(values, float)
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
    return {"n": len(values), "mean": float(values.mean()), "se": float(se), "lower": float(values.mean() - 1.96 * se), "upper": float(values.mean() + 1.96 * se)}


def per_root(result):
    """A root's outcomes by arm, averaged over its futures: makes the 32768, alive at the exit, score gained to the
    first 32768 or the end before it, and the score gained to the end of the game on the futures played out."""
    out = {}
    for arm in ARMS:
        branches = [result["futures"][f][arm] for f in sorted(result["futures"])]
        full = [b for b in branches if b["end"] is not None and (b["first32"] is None or b["end"][3] > b["first32"][2])]
        whole = [result["futures"][f][arm] for f in range(FULL)]
        out[arm] = {"hit": 100.0 * np.mean([b["first32"] is not None for b in branches]), "exit": 100.0 * np.mean([b["exit"] is not None and b["exit"][4] > 0 for b in branches]),
                    "to_stop": np.mean([b["to32"][0] - result["score"] for b in branches]), "final": np.mean([b["end"][0] - result["score"] for b in whole]), "hit_whole": 100.0 * np.mean([b["first32"] is not None for b in whole]),
                    "y": np.mean([b["y"] for b in branches]), "by_future": [(b["first32"] is not None, b["to32"][0] - result["score"]) for b in branches]}
    return out


def analyse(name):
    data = pickle.load(open(DATA + f"l2-{name}.pkl", "rb"))
    d = dict(np.load(DATA + "decisions.npz"))
    o = dict(np.load(DATA + "outcomes.npz"))
    row = {(str(p), int(s)): i for i, (p, s) in enumerate(zip(d["panel"], d["seed"]))}
    arrival = {(str(p), int(s)): i for i, (p, s) in enumerate(zip(o["panel"], o["seed"]))}
    predictions = dict(np.load(DATA + "l1_predictions.npz")) if os.path.exists(DATA + "l1_predictions.npz") else {}
    roots = [tuple(r) for r in data["roots"]]
    stats = {r: per_root(data["results"][r]) for r in roots}
    margin = {r: features.value_features(d["q64"][row[r]], d["q512"][row[r]]) for r in roots}
    out = {"name": name, "roots": len(roots), "futures": data["futures"], "seconds": data["seconds"], "contrasts": {}, "arms": {}, "gates": {}, "bands": {}, "sampled_best": {}, "original": {}}
    panels = {"A": [r for r in roots if r[0] == "A"], "B": [r for r in roots if r[0] == "B"], "pooled": roots}
    print(f"## L2 {name}: {len(roots)} roots, {data['futures']} new futures each, four arms; {data['seconds']:,} s on {data['workers']} threads\n")
    print("Each arm, averaged over a root's futures and then over roots:\n\n| Panel | Arm | Split64's moves | Makes the 32768 | Alive at M ≥ 32,512 | Score gained to the first 32768 or the end | Score gained to the end (2 futures) |\n|---|---|---:|---:|---:|---:|---:|")
    for p, mine in panels.items():
        for arm in ARMS:
            a = {key: float(np.mean([stats[r][arm][key] for r in mine])) for key in ("y", "hit", "exit", "to_stop", "final")}
            out["arms"][f"{p}/{arm}"] = a
            print(f"| {p} | {arm} | {a['y']:.1f} | {a['hit']:.1f}% | {a['exit']:.1f}% | {a['to_stop']:,.0f} | {a['final']:,.0f} |")
    print("\nPaired contrasts, a root's futures averaged first; mean [95% interval over roots]:\n\n| Panel | Contrast | Makes the 32768, pp | Alive at M ≥ 32,512, pp | Score to the first 32768 or the end | Score to the end (2 futures) |\n|---|---|---:|---:|---:|---:|")
    fmt = lambda s, rate=False: f"{s['mean']:+.2f} [{s['lower']:+.2f}, {s['upper']:+.2f}]" if rate else f"{s['mean']:+,.0f} [{s['lower']:+,.0f}, {s['upper']:+,.0f}]"
    for p, mine in panels.items():
        for a, b in (("R1", "R0"), ("R8", "R0"), ("RW", "R0"), ("R8", "R1"), ("RW", "R8")):
            c = {key: summary([stats[r][a][key] - stats[r][b][key] for r in mine]) for key in ("hit", "exit", "to_stop", "final")}
            out["contrasts"][f"{p}/{a}-{b}"] = c
            print(f"| {p} | {a} − {b} | {fmt(c['hit'], True)} | {fmt(c['exit'], True)} | {fmt(c['to_stop'])} | {fmt(c['final'])} |")

    choices = {"margin rule": {r: margin[r]["m64"] > margin[r]["m512"] for r in roots}}
    for family in ("ridge", "boosting"):
        if family in predictions:
            choices[f"{family}, out of fold"] = {r: bool(predictions[family][row[r]] > 0) for r in roots}
    print("\nA gate's choice at the root, scored on the new futures as (uses Split64) × (RW − R0), over all the sampled roots:\n\n| Panel | Gate | Roots sent to Split64 | Makes the 32768, pp | Score to the first 32768 or the end | Score to the end (2 futures) |\n|---|---|---:|---:|---:|---:|")
    for p, mine in panels.items():
        for gate_name, use in choices.items():
            g = {key: summary([use[r] * (stats[r]["RW"][key] - stats[r]["R0"][key]) for r in mine]) for key in ("hit", "to_stop", "final")}
            out["gates"][f"{p}/{gate_name}"] = {"selected": int(sum(use[r] for r in mine)), **g}
            print(f"| {p} | {gate_name} | {sum(use[r] for r in mine)} of {len(mine)} | {fmt(g['hit'], True)} | {fmt(g['to_stop'])} | {fmt(g['final'])} |")
    print("\nRW − R0 by the margin band fixed in the plan (m64 − m512), pooled:\n\n| Band | Roots | Makes the 32768, pp | Score to the first 32768 or the end |\n|---|---:|---:|---:|")
    for low, high in BANDS:
        mine = [r for r in roots if low < margin[r]["m64"] - margin[r]["m512"] <= high]
        if len(mine) > 1:
            b = {key: summary([stats[r]["RW"][key] - stats[r]["R0"][key] for r in mine]) for key in ("hit", "to_stop")}
            out["bands"][f"({low:g}, {high:g}]"] = b
            print(f"| ({low:g}, {high:g}] | {len(mine)} | {fmt(b['hit'], True)} | {fmt(b['to_stop'])} |")

    half = data["futures"] // 2
    print("\nThe better arm named on half a root's futures and scored on the other half (each half in turn), against R0 on the scoring half:\n\n| Named among | Roots where another arm is named | Makes the 32768, pp | Score to the first 32768 or the end |\n|---|---:|---:|---:|")
    for label, candidates in (("R0, R1", ("R0", "R1")), ("R0, RW", ("R0", "RW")), ("R0, R1, R8, RW", tuple(ARMS))):
        gains, hits, switched = [], [], 0
        for r in roots:
            for name_on, score_on in ((range(half), range(half, 2 * half)), (range(half, 2 * half), range(half))):
                value = lambda arm, part, k: np.mean([stats[r][arm]["by_future"][f][k] for f in part])
                named = max(candidates, key=lambda arm: (value(arm, name_on, 1), -candidates.index(arm)))
                switched += named != "R0"
                gains.append(value(named, score_on, 1) - value("R0", score_on, 1))
                hits.append(100.0 * (value(named, score_on, 0) - value("R0", score_on, 0)))
        per = lambda xs: [np.mean(xs[i : i + 2]) for i in range(0, len(xs), 2)]
        s = {"hit": summary(per(hits)), "to_stop": summary(per(gains)), "named_other_share": switched / (2 * len(roots))}
        out["sampled_best"][label] = s
        print(f"| {label} | {s['named_other_share']:.0%} | {fmt(s['hit'], True)} | {fmt(s['to_stop'])} |")

    original = np.array([float(o["k1_hit"][arrival[r]]) - float(o["k0_hit"][arrival[r]]) for r in roots])
    fresh = np.array([(stats[r]["RW"]["hit"] - stats[r]["R0"]["hit"]) / 100.0 for r in roots])
    out["original"] = {"original_mean_pp": float(100 * original.mean()), "new_mean_pp": float(100 * fresh.mean()), "correlation": float(np.corrcoef(original, fresh)[0, 1]),
                       "new_where_k1_alone_hit": float(100 * fresh[original > 0].mean()), "new_where_k0_alone_hit": float(100 * fresh[original < 0].mean()), "new_where_same": float(100 * fresh[original == 0].mean()),
                       "roots": {"k1_alone": int((original > 0).sum()), "k0_alone": int((original < 0).sum()), "same": int((original == 0).sum())}}
    q = out["original"]
    print(f"\nThe game's own future against the new ones (RW − R0 in making the 32768): {q['original_mean_pp']:+.1f} points on the original future, {q['new_mean_pp']:+.1f} on the new; correlation over roots {q['correlation']:+.2f}. "
          f"Where K1 alone made the tile originally ({q['roots']['k1_alone']} roots) the new futures give {q['new_where_k1_alone_hit']:+.1f} points; where K0 alone did ({q['roots']['k0_alone']}), {q['new_where_k0_alone_hit']:+.1f}; where both or neither ({q['roots']['same']}), {q['new_where_same']:+.1f}.")
    json.dump(out, open(DATA + f"l2-{name}.json", "w"), indent=1, default=float)
    print(f"\nwritten to {DATA}l2-{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("sample", "gate", "run", "analyse"))
    parser.add_argument("name", nargs="?", default="pilot")
    parser.add_argument("--roots", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.what == "sample":
        sample()
    elif args.what == "gate":
        gate(args.workers)
    elif args.what == "run":
        run(args.name, args.roots, args.workers)
    else:
        analyse(args.name)
