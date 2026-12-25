"""Stream P's analysis from the saved rows alone. From the repository root:
    uv run python experiments/stream-p/analyse.py PANEL
Differences are the runner-up minus the depth-3 search's best move, in points of conversion. Intervals are 1.96
standard errors either side, clustered by source game. Writes data/summary-PANEL.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MARGINS = (0, 100, 1000, 10_000, np.inf)


def bits(text):
    return np.frombuffer(text.encode(), np.uint8) - 48.0


def difference(result, futures=slice(None)):
    return 100 * float((bits(result["other"])[futures] - bits(result["best"])[futures]).mean())


def clustered(values, seeds):
    """The mean over boards with a standard error that lets a game's boards move together."""
    v, (_, group) = np.asarray(values, float), np.unique(seeds, return_inverse=True)
    if len(v) < 2 or group.max() == 0:
        return None
    sums, g = np.bincount(group, v - v.mean()), group.max() + 1
    se = np.sqrt(g / (g - 1) * (sums**2).sum()) / len(v)
    return {"boards": len(v), "games": int(g), "mean": float(v.mean()), "se": float(se), "lower": float(v.mean() - 1.96 * se), "upper": float(v.mean() + 1.96 * se)}


def check(rows):
    """Two drawn decisions a live game, every future played, and only the boards the rule names tested."""
    assert len({(r["seed"], r["decision"]) for r in rows}) == len(rows)
    for r in rows:
        assert 0 <= r["decision"] < r["decisions"] and (r["screen"] is None) == (r["other"] < 0) and r["best"] != r["other"]
        if r["screen"]:
            assert len(r["screen"]["best"]) == len(r["screen"]["other"]) == PROTOCOL["screen_futures"]
            net = r["screen"]["other"].count("1") - r["screen"]["best"].count("1")
            assert (r["test"] is not None) == (net >= PROTOCOL["switch_if_net_hits_at_least"])
        if r["test"]:
            assert len(r["test"]["best"]) == len(r["test"]["other"]) == PROTOCOL["test_futures"]


def summed(rows, arrivals):
    """The first-order gain of switching wherever the screen would, over every 16384 arrival of the panel."""
    games = {}
    for r in rows:
        games.setdefault(r["seed"], []).append((r["decisions"], difference(r["test"]) if r["test"] else 0.0))
    gains = np.zeros(arrivals)
    gains[: len(games)] = [g[0][0] * np.mean([d for _, d in g]) for g in games.values()]
    se = gains.std(ddof=1) / np.sqrt(arrivals)
    return {"arrivals": arrivals, "mean": float(gains.mean()), "se": float(se), "lower": float(gains.mean() - 1.96 * se), "upper": float(gains.mean() + 1.96 * se)}


def spread(rows):
    """The mean square of the true differences, from halves of the screen whose noise is independent, and its root."""
    half = PROTOCOL["screen_futures"] // 2
    m = clustered([difference(r["screen"], slice(half)) * difference(r["screen"], slice(half, None)) for r in rows], [r["seed"] for r in rows])
    return {**m, "root": float(np.sqrt(max(m["mean"], 0))), "root_upper": float(np.sqrt(max(m["upper"], 0)))}


def summarise(rows, arrivals):
    open_rows, tested = [r for r in rows if r["screen"]], [r for r in rows if r["test"]]
    over = lambda group, key: clustered([difference(r[key]) for r in group], [r["seed"] for r in group])
    out = {"drawn": len(rows), "games": len({r["seed"] for r in rows}), "decisions_a_game": float(np.mean([r["decisions"] for r in {r["seed"]: r for r in rows}.values()])), "open": len(open_rows), "switched": len(tested),
           "primary": over(tested, "test"), "screen_on_switched": over(tested, "screen"), "summed_gain": summed(rows, arrivals), "spread": spread(open_rows), "screen_all": over(open_rows, "screen"),
           "d4_prefers_other": over([r for r in open_rows if r["d4"] == r["other"]], "screen"), "d4_prefers_other_tested": over([r for r in tested if r["d4"] == r["other"]], "test"),
           "best_rate": 100 * float(np.mean([bits(r["screen"]["best"]).mean() for r in open_rows])), "discordance": float(np.mean([(bits(r["screen"]["best"]) != bits(r["screen"]["other"])).mean() for r in open_rows])),
           "test_differences": [float(q) for q in np.percentile([difference(r["test"]) for r in tested], (5, 25, 50, 75, 95))], "by_margin": []}
    for low, high in zip(MARGINS, MARGINS[1:]):
        inside = lambda group: [r for r in group if low <= r["margin"] < high]
        out["by_margin"].append({"from": low, "to": None if high == np.inf else high, "screen": over(inside(open_rows), "screen"), "test": over(inside(tested), "test")})
    return out


def shown(d):
    return f"{d['mean']:+.2f} [{d['lower']:+.2f}, {d['upper']:+.2f}]" + (f" over {d['boards']:,}" if "boards" in d else "") if d else "too few"


if __name__ == "__main__":
    panel = sys.argv[1]
    rows = [json.loads(line) for line in open(HERE / f"data/{panel}.jsonl")]
    check(rows)
    s = summarise(rows, PROTOCOL["arrivals"][panel])
    print(f"Panel {panel}: {s['drawn']:,} decisions drawn from {s['games']:,} games of {s['decisions_a_game']:.0f} decisions; {s['open']:,} with a runner-up; {s['switched']:,} switched by the screen")
    print(f"Primary, fresh futures on the switched boards: {shown(s['primary'])}; the screen itself said {shown(s['screen_on_switched'])}")
    print(f"Summed gain over {s['summed_gain']['arrivals']:,} arrivals: {shown(s['summed_gain'])}, against 4.91 needed")
    print(f"Every board, screen: {shown(s['screen_all'])}; best move converts {s['best_rate']:.1f}%; the two moves end differently in {s['discordance']:.1%} of futures")
    print(f"Root mean square true difference {s['spread']['root']:.2f} points, at most {s['spread']['root_upper']:.2f}")
    print(f"Where depth 4 prefers the runner-up, screen: {shown(s['d4_prefers_other'])}; switched ones on fresh futures: {shown(s['d4_prefers_other_tested'])}")
    print("Quartiles and tails of the tested differences (5, 25, 50, 75, 95%):", [round(q, 1) for q in s["test_differences"]])
    for m in s["by_margin"]:
        print(f"  margin {m['from']:,} to {m['to'] or 'more'}: screen {shown(m['screen'])}; test {shown(m['test'])}")
    s["above_zero"] = s["primary"]["lower"] > 0
    print("Primary above zero:", s["above_zero"])
    (HERE / f"data/summary-{panel}.json").write_text(json.dumps(s, indent=1) + "\n")
