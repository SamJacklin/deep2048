"""Stream O's analysis, recomputed from the saved rows and decisions. From the repository root:
    uv run python experiments/stream-o/analyse.py PANEL ARM [ARM ...]
Checks each game against its own arithmetic, draws and decisions, pairs it with K0's archived result, applies
protocol.json and writes data/summary-PANEL.json. Differences are probe minus K0 on each source seed."""
import json
import sys

import numpy as np
from numba import njit

from probe import HERE, PROBE, PROTOCOL, bb, controls, entry, player

BINS = (0, 1, 10, 100, 1000, np.inf)


def paired(difference, multiplier):
    d = np.asarray(difference, float)
    se = d.std(ddof=1) / np.sqrt(d.size)
    return {"n": int(d.size), "mean": float(d.mean()), "se": float(se), "lower": float(d.mean() - multiplier * se), "upper": float(d.mean() + multiplier * se)}


def cells(board):
    return [(int(board) >> 4 * i) & 15 for i in range(16)]


def mass(board):
    return sum(1 << e for e in cells(board) if e)


def potential(board):
    return sum((e - 1) << e for e in cells(board) if e)


def follows(start, end, moves):
    """Whether (score, board, state) `end` can be `start` after that many moves: a spawn adds 2 or 4, a merge its points,
    and a spawn draws one double and at most one 32-bit integer."""
    fours = (mass(end[1]) - mass(start[1]) - 2 * moves) // 2
    rng = np.random.PCG64()
    rng.state = start[2]
    rng.advance(moves)
    states = set()
    for _ in range(moves // 2 + 2):
        states.add(rng.state["state"]["state"])
        rng.advance(1)
    return 0 <= fours <= moves and end[0] - start[0] == potential(end[1]) - potential(start[1]) - 4 * fours and end[2]["state"]["state"] in states


@njit
def replayed(boards, moves, rng):
    """The board after the last decision if each recorded board leads to the next by the recorded move and draw, else 0."""
    for i in range(len(boards)):
        board = bb.spawn_tile_seeded(bb.move(boards[i], moves[i])[0], rng)
        if i + 1 < len(boards) and board != boards[i + 1]:
            return np.uint64(0)
    return board


def check(rows, live, decisions, games):
    """Every game: one row a live entry, its probe replayed draw for draw, its ending consistent with it."""
    assert [r["seed"] for r in rows] == list(live), "not one row a live entry"
    at, unchanged = 0, 0
    for r in rows:
        s, start = r["seed"], live[r["seed"]]
        d = {k: v[at : at + r["probed"]] for k, v in decisions.items()}
        at += r["probed"]
        rng = np.random.default_rng()
        rng.bit_generator.state = start[2]
        assert 0 < r["probed"] <= PROBE and int(d["board"][0]) == start[1]
        assert int(replayed(d["board"], d["d4"], rng)) == r["after"][1] and rng.bit_generator.state == r["after"][2], f"seed {s}: the probe does not replay"
        assert follows(start, r["after"], r["probed"]), f"seed {s}: the probe's score"
        assert (d["d3"] != d["d4"]).sum() == r["changed"]
        assert r["hit"] == (r["first32"] is not None) == (max(cells(r["board"])) == 15), f"seed {s}: a hit is a tile"
        if r["hit"]:
            score, board, moves, state = r["first32"]
            assert (score, board, moves) == (r["score"], r["board"], r["moves"]) and cells(board).count(15) == 1 and follows(start, (score, board, state), moves), f"seed {s}: the tile"
        else:
            assert not player.legal_moves(np.uint64(r["board"])), f"seed {s}: a miss still has a move"
        if not r["changed"]:
            unchanged += 1
            g = games[s]
            assert (r["hit"], r["score"], r["board"]) == (g["first32"] is not None, g["to32"][0], int(g["to32"][2])), f"seed {s}: same moves, another ending"
    assert at == len(decisions["board"])
    return unchanged


def compare(rows, games, multiplier):
    """The paired change over the whole panel and over the live entries, in points, with discordance and score to the stop."""
    by_seed = {r["seed"]: r for r in rows}
    k = {s: g["first32"] is not None for s, g in games.items()}
    hit = {s: by_seed[s]["hit"] if s in by_seed else k[s] for s in games}
    out = {"hits": sum(hit.values()), "k0_hits": sum(k.values()), "entries": len(rows), "entry_hits": sum(r["hit"] for r in rows), "entry_k0_hits": sum(k[s] for s in by_seed),
           "rescued": sum(hit[s] and not k[s] for s in games), "lost": sum(k[s] and not hit[s] for s in games)}
    for name, seeds in (("all", games), ("entered", by_seed)):
        out[name] = paired([100 * (int(hit[s]) - int(k[s])) for s in seeds], multiplier)
        out[name]["detectable"] = (multiplier + 0.8416) * out[name]["se"]
        out[name]["score_to_stop"] = paired([by_seed[s]["score"] - games[s]["to32"][0] if s in by_seed else 0 for s in seeds], multiplier)
    return out


def describe(rows, decisions, games):
    """What the deeper search did differently on the same boards."""
    changed = decisions["d3"] != decisions["d4"]
    margins, choice = decisions["margin"], ~np.isnan(decisions["margin"])
    empty = np.array([bb.count_empty(b) for b in decisions["board"]])
    out = {"decisions": len(changed), "changed": int(changed.sum()), "games_changed": sum(r["changed"] > 0 for r in rows),
           "first_change_quartiles": [float(q) for q in np.percentile([r["first_change"][0] for r in rows if r["first_change"]], (25, 50, 75))],
           "d3_moves": np.bincount(decisions["d3"], minlength=4).tolist(), "d4_moves": np.bincount(decisions["d4"], minlength=4).tolist(),
           "median_margin_changed": float(np.median(margins[changed])), "median_margin_kept": float(np.median(margins[~changed & choice])), "median_preference_changed": float(np.median(decisions["preference"][changed])),
           "by_margin": [], "by_empty": [], "died_in_probe": sum(r["probed"] == r["moves"] and not r["hit"] for r in rows), "made_in_probe": sum(r["probed"] == r["moves"] and r["hit"] for r in rows),
           "probe_seconds": sum(r["seconds"][0] for r in rows), "finish_seconds": sum(r["seconds"][1] for r in rows), "moves": sum(r["moves"] for r in rows)}
    for low, high in zip(BINS, BINS[1:]):
        among = choice & (margins >= low) & (margins < high)
        out["by_margin"].append({"from": low, "to": None if high == np.inf else high, "decisions": int(among.sum()), "changed": int((changed & among).sum())})
    for low, high in ((0, 2), (3, 4), (5, 6), (7, 15)):
        among = (empty >= low) & (empty <= high)
        out["by_empty"].append({"from": low, "to": high, "decisions": int(among.sum()), "changed": int((changed & among).sum())})
    return out


def advance(results):
    """The one arm to confirm on panel A: the largest positive change over the panel, if its adjusted lower end is above zero."""
    best = max(results, key=lambda arm: results[arm]["all"]["mean"])
    return best if results[best]["all"]["lower"] > 0 else None


def interval(d, form):
    return f"{d['mean']:{form}} [{d['lower']:{form}}, {d['upper']:{form}}]"


if __name__ == "__main__":
    panel, arms = sys.argv[1], sys.argv[2:]
    multiplier = PROTOCOL["development" if panel == "B" else "confirmation"]["se_multiplier"]
    games, results, details = controls(panel), {}, {}
    for arm in arms:
        rows = [json.loads(line) for line in open(HERE / f"data/{panel}-{arm}.jsonl")]
        with np.load(HERE / f"data/{panel}-{arm}-decisions.npz") as f:
            decisions = {k: f[k] for k in f.files}
        live = {s: e for s, g in games.items() if (e := entry(g, arm))}
        same = check(rows, live, decisions, games)
        print(f"{panel}-{arm}: {len(rows):,} games check out; {same} never left depth 3's moves and end as the archive does", flush=True)
        results[arm], details[arm] = compare(rows, games, multiplier), {"unchanged_games": same, **describe(rows, decisions, games)}
    print(f"\n| Arm | Live entries | K0 hits | Probe hits | Rescued / lost | Change over {len(games):,}, points | Change over entries, points | Detectable over all | Score to stop, all |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, r in results.items():
        print(f"| {arm} | {r['entries']:,} | {r['k0_hits']:,} | {r['hits']:,} | {r['rescued']} / {r['lost']} | {interval(r['all'], '+.2f')} | {interval(r['entered'], '+.2f')} | {r['all']['detectable']:.2f} | {interval(r['all']['score_to_stop'], '+,.0f')} |")
    for arm, d in details.items():
        print(f"\n{arm}: " + json.dumps(d))
    chosen = advance(results) if panel == "B" and set(arms) == set(PROTOCOL["arms"]) else None
    print("\nTo confirm on panel A:", chosen) if panel == "B" else print("\nReplicates:", results[arms[0]]["all"]["lower"] > 0)
    (HERE / f"data/summary-{panel}.json").write_text(json.dumps({"panel": panel, "se_multiplier": multiplier, "results": results, "details": details, "to_confirm": chosen}, indent=1) + "\n")
