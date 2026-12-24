"""Stream N's analysis, recomputed from the saved rows alone. From the repository root:
    uv run python experiments/stream-n/analyse.py
Joins data/n-conversions.jsonl to the handoffs and to Stream K's archived K0 games by panel and seed, applies
decision.json, reports final scores where data/n-final.jsonl exists, and writes data/summary.json."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rebuild import canonical, cells, load as archive, mass  # noqa: E402

K = HERE.parent / "stream-k" / "data"
PANELS = {"A": ("A",), "B": ("B",), "AB": ("A", "B")}
FINAL_SEEDS = range(200_000, 210_000)


def read(path):
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as f:
        return [json.loads(line) for line in f]


def paired(candidate, control):
    """The mean per-seed difference with 1.96 sample standard errors either side."""
    d = np.asarray(candidate, float) - np.asarray(control, float)
    half = 1.96 * d.std(ddof=1) / np.sqrt(d.size)
    return {"n": int(d.size), "mean": float(d.mean()), "lower": float(d.mean() - half), "upper": float(d.mean() + half)}


def conversion(rows):
    """Hits, discordant pairs and the paired change in points on each panel and over both."""
    out = {}
    for tag, panels in PANELS.items():
        group = [r for r in rows if r["panel"] in panels]
        c, k = (np.array([r[key] for r in group], int) for key in ("hit", "k0_hit"))
        out[tag] = {"starts": len(group), "hits": int(c.sum()), "k0_hits": int(k.sum()), "rate": float(c.mean()), "k0_rate": float(k.mean()), "wins": int((c > k).sum()),
                    "losses": int((c < k).sum()), "net": int(c.sum() - k.sum()), "pp": paired(100 * c, 100 * k), "score_to_stop": paired([r["score"] for r in group], [r["k0_to32"] for r in group])}
    return out


def decide(result, rule):
    """The frozen rule: each condition and whether all hold."""
    for tag in PANELS:
        assert result[tag]["starts"] == rule["starts"][tag] and result[tag]["k0_hits"] == rule["k0_hits"][tag], f"{tag}: not the frozen comparison"
    checks = {"enough hits": result["AB"]["hits"] >= rule["minimum_hits_AB"],
              "both panels improve": all(result[p]["hits"] > rule["k0_hits"][p] for p in "AB"),
              "interval above zero": result["AB"]["pp"]["lower"] > rule["ci95_lower_AB_must_exceed"]}
    return {**checks, "passes": all(checks.values())}


def check_handoffs(handoffs, games):
    """Each handoff against its archived K0 game: the selection, the generator's stream, the control's hit and scores."""
    selected = {(p, s) for p in "AB" for s, g in games[p].items() if 32512 in g["thresholds"] and g["thresholds"][32512][4]
                and (a := canonical(g["thresholds"][32512][1])[0])[:4] == "edcb" and a[5:8] == "79a"}
    assert selected == {(h["panel"], h["seed"]) for h in handoffs} and len(selected) == len(handoffs), "not every eligible start"
    for h in handoffs:
        g, x = games[h["panel"]][h["seed"]], h["exit"]
        score, board, _, state, _ = g["thresholds"][32512]
        assert h["seed"] not in FINAL_SEEDS
        assert h["k0_hit"] == (g["first32"] is not None) and h["k0_to32"] == g["to32"][0] and h["k0_end"] == g["end"][0]
        assert x["score"] >= score and x["mass"] >= mass(board) and x["rng"]["state"]["inc"] == state["state"]["inc"]


def join(handoffs, rows):
    """The handoffs with their outcomes, one to one, each hit checked against the board's own tiles."""
    by_seed = {r["seed"]: r for r in rows}
    assert len(by_seed) == len(rows) == len(handoffs) and set(by_seed) == {h["seed"] for h in handoffs}, "not one row a start"
    out = []
    for h in handoffs:
        r = by_seed[h["seed"]]
        assert (r["panel"], r["k0_hit"]) == (h["panel"], h["k0_hit"]) and r["score"] >= h["exit"]["score"]
        first = r.get("first32")
        assert r["hit"] == (first is not None)
        if first:
            score, board, moves, state = first
            tiles = cells(board)
            assert max(tiles) == 15 and tiles.count(15) == 1 and (score, moves) == (r["score"], r["moves"])
            assert state["state"]["inc"] == h["exit"]["rng"]["state"]["inc"] and h["exit"]["alive"]
        out.append({**h, **r})
    return out


def finals(rows, ended, games):
    """Paired final scores over the chosen starts and over every source game, untouched games counting exactly zero."""
    by_seed = {r["seed"]: r for r in ended}
    assert len(by_seed) == len(ended) and set(by_seed) == {r["seed"] for r in rows if r["hit"]}, "not one ending a success"
    final = {(r["panel"], r["seed"]): by_seed[r["seed"]]["end"] if r["hit"] else r["score"] for r in rows}
    out = {}
    for tag, panels in PANELS.items():
        everyone = [(p, s, g["end"][0]) for p in panels for s, g in games[p].items()]
        chosen = [(p, s, k) for p, s, k in everyone if (p, s) in final]
        out[tag] = {}
        for name, group in (("starts", chosen), ("all", everyone)):
            c, k = [final.get((p, s), k) for p, s, k in group], [k for _, _, k in group]
            out[tag][name] = {"candidate": float(np.mean(c)), "k0": float(np.mean(k)), "difference": paired(c, k)}
    return out


def interval(d, form):
    return f"{d['mean']:{form}} [{d['lower']:{form}}, {d['upper']:{form}}]"


if __name__ == "__main__":
    handoffs, games = read(HERE / "exits.jsonl.gz"), {p: archive(K / f"{p}-K0-full.pkl", p) for p in "AB"}
    check_handoffs(handoffs, games)
    print(f"{len(handoffs):,} handoffs agree with the archived K0 games: selection, hits, scores and generator streams")
    if not (HERE / "data/n-conversions.jsonl").exists():
        raise SystemExit("no conversions yet")
    rows, rule = join(handoffs, read(HERE / "data/n-conversions.jsonl")), json.loads((HERE / "decision.json").read_text())
    result = conversion(rows)
    summary = {"conversion": result, "decision": decide(result, rule), "by_exit": {}}
    print("\n| Panel | Starts | K0 hits | Candidate hits | Wins / losses | Net | Conversion, pp [95% CI] | Score to stop [95% CI] |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, r in result.items():
        print(f"| {tag} | {r['starts']:,} | {r['k0_hits']:,} ({r['k0_rate']:.1%}) | {r['hits']:,} ({r['rate']:.1%}) | {r['wins']} / {r['losses']} | {r['net']:+} | {interval(r['pp'], '+.2f')} | {interval(r['score_to_stop'], '+,.0f')} |")
    print("\n| Exit | Starts | Candidate hits | K0 hits on the same seeds |\n|---|---:|---:|---:|")
    kinds = {"live crossing": lambda x: x["alive"] and x["crossed"], "earlier live fallback": lambda x: x["alive"] and not x["crossed"], "dead": lambda x: not x["alive"]}
    for name, kind in kinds.items():
        group = [r for r in rows if kind(r["exit"])]
        summary["by_exit"][name] = {"starts": len(group), "hits": sum(r["hit"] for r in group), "k0_hits": sum(r["k0_hit"] for r in group)}
        print("| {} | {starts:,} | {hits:,} | {k0_hits:,} |".format(name, **summary["by_exit"][name]))
    print("\nDecision:", summary["decision"])
    if (HERE / "data/n-final.jsonl").exists():
        summary["final"] = finals(rows, read(HERE / "data/n-final.jsonl"), games)
        print("\n| Panel | Games | K0 final | Candidate final | Difference [95% CI] |\n|---|---|---:|---:|---:|")
        for tag, both in summary["final"].items():
            for name, f in both.items():
                print(f"| {tag} | {name} ({f['difference']['n']:,}) | {f['k0']:,.0f} | {f['candidate']:,.0f} | {interval(f['difference'], '+,.0f')} |")
    (HERE / "data/summary.json").write_text(json.dumps(summary, indent=1) + "\n")
