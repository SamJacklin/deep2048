"""Stream J, J1.3 to J1.5: the tables of j1_tables.py's and j1_depth3.py's measurements, by table and stage of the
game. A stage's figure is the mean over its boards as the game meets them: each part of the game's sample weighted by
how many boards of that part were played. From the repository root:
    uv run python experiments/stream-j/j1_report.py
Writes experiments/stream-j/data/j1-summary.json."""
import json, sys
import numpy as np

DATA = "experiments/stream-j/data/"
STAGES = {"below 8192": (0, 1), "8192": (2,), "16384 before the chain": (3, 4, 5, 6), "full chain to the 32768": (7, 8, 9), "after the 32768": (10,)}
T = 13


def pooled(x, weights, parts):
    """Rows of x (one per part of the game) summed with the parts' weights: x holds sums over the sampled boards."""
    return sum(weights[p] * x[p] for p in parts)


if __name__ == "__main__":
    r = np.load(DATA + "j1-tables.npz")
    names, sets, sources, parts = [str(n) for n in r["names"]], [str(s) for s in r["sets"]], [str(s) for s in r["sources"]], [str(p) for p in r["parts"]]
    S, P = len(sources), len(parts)
    shape = lambda k: r[k].reshape((S, 2, P) + r[k].shape[1:])
    n, totals = shape("acc_n"), r["totals"]
    # a sampled board of a part stands for this many played boards
    weight = np.where(n[..., 0] > 0, totals / np.maximum(n[..., 0], 1), 0.0)
    summary = {"tables": names, "sets": sets, "stages": list(STAGES), "sources": sources, "views": {}}

    def view(source, half):
        s, w = sources.index(source), weight[sources.index(source), half]
        get = lambda k: shape(k)[s, half]
        out = {}
        for stage, ps in STAGES.items():
            ps = [p for p in ps if n[s, half, p, 0] > 0]
            if not ps:
                continue
            boards, decisions, pairs = pooled(n[s, half, :, 0], w, ps), pooled(n[s, half, :, 2], w, ps), pooled(n[s, half, :, 1], w, ps)
            act = pooled(get("act_hist"), w, ps)  # T x 9
            mult = pooled(get("mult_hist"), w, ps)
            reads = (act * np.arange(9)).sum(1)
            distinct = mult.sum(1)
            value, pair, top, leave, act2, overlap = (pooled(get(k), w, ps) for k in ("value", "pair", "top", "leave", "act2", "overlap"))
            cc, dd = pooled(get("corr_c"), w, ps), pooled(get("corr_d"), w, ps)
            mean_d = top[:T, 0] / decisions
            cov = dd / decisions - np.outer(mean_d, mean_d)
            sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            rare, n128 = pooled(get("rare"), w, ps), pooled(get("n128"), w, ps)
            out[stage] = {
                "boards_played": float(boards), "sampled": int(sum(n[s, half, p, 0] for p in ps)),
                "active": (1 - act[:, 0] / boards).tolist(), "placements": (reads / boards).tolist(), "distinct": (distinct / boards).tolist(),
                "repeat_reads": np.where(reads > 0, 1 - distinct / np.maximum(reads, 1), 0).tolist(),
                "value": (value[:T, 0] / boards).tolist(), "value_size": (value[:T, 1] / boards).tolist(), "value_all": float(value[T, 0] / boards),
                "pair_size": (pair[:T] / pairs).tolist(), "pair_all": float(pair[T] / pairs),
                "margin": float(top[T, 0] / decisions), "margin_rewards": float(top[T, 1] / decisions), "margin_part": mean_d.tolist(), "margin_size": (top[:T, 1] / decisions).tolist(),
                "flips": (leave[:, 0] / decisions).tolist(), "regret": (leave[:, 1] / decisions).tolist(),
                "both_moves": (act2[:, 2] / decisions).tolist(), "one_move": (act2[:, 1] / decisions).tolist(),
                "shared_reads": np.where(overlap[:, 1] > 0, overlap[:, 0] / np.maximum(overlap[:, 1], 1), 0).tolist(),
                "margin_correlation": (cov / np.outer(sd, sd)).tolist(),
                "rare": np.where(rare[:, 3:4] > 0, rare[:, :3] / np.maximum(rare[:, 3:4], 1), 0).tolist(),
                "eight_reads_with_128": [float(n128[k] / max(reads[8 + k], 1)) for k in range(2)],
            }
        return out

    for source in sources:
        for half in range(2):
            summary["views"][f"{source}, {'selection' if half == 0 else 'confirmation'} half"] = view(source, half)

    def table(title, key, fmt, source="ref-d1", rows=names, pick=lambda v: v, note=""):
        v0, v1 = summary["views"][f"{source}, selection half"], summary["views"][f"{source}, confirmation half"]
        stages = [s for s in STAGES if s in v0]
        print(f"\n{title} ({source}; selection half, then confirmation half){note}\n")
        print("| Table | " + " | ".join(stages) + " |\n|---|" + "---:|" * len(stages))
        for t, name in enumerate(rows):
            print(f"| {name} | " + " | ".join(f"{fmt(pick(v0[s][key])[t])}, {fmt(pick(v1[s][key])[t])}" for s in stages) + " |")

    pc, num = lambda x: f"{100 * x:.1f}%", lambda x: f"{x:,.0f}"
    for source in ("ref-d1", "split512-d1", "control-1M"):
        v = summary["views"][f"{source}, selection half"]
        print(f"\n## {source}\n\nBoards the games played and boards sampled, by stage: " + "; ".join(f"{s} {v[s]['boards_played']:,.0f} and {v[s]['sampled']:,}" for s in v))
        table("Share of chosen afterstates on which the table is read at all", "active", pc, source)
        table("Active symmetric placements a board (of 8)", "placements", lambda x: f"{x:.2f}", source)
        table("Share of the table's reads that repeat a weight already read for the same board", "repeat_reads", pc, source)
        table("Mean size of what the table adds to the chosen afterstate's value", "value_size", num, source)
        table("Mean size of what the table adds to the difference between two legal moves", "pair_size", num, source)
        table("Mean of what the table adds to the best move's lead over the second (the lead itself: "
              + ", ".join(f"{s} {v[s]['margin']:,.0f}" for s in v) + ")", "margin_part", lambda x: f"{x:+,.0f}", source)
        table("Mean size of the same", "margin_size", num, source)
        table("Best move changes when the table is left out", "flips", pc, source, rows=names + sets)
        table("What the full network thinks the changed choices lose, a decision", "regret", num, source, rows=names + sets)
        table("Share of the table's reads on the best move that the second-best move reads too", "shared_reads", pc, source)
        if source != "control-1M":
            table("Reads on a weight with no coherence history since the 3.3M reset", "rare", lambda x: f"{100 * x:.3f}%", source, pick=lambda m: [row[0] for row in m],
                  note=". Later stages only: the mature Split512's sums")
            table("Reads on a weight whose summed error sizes are under 10 typical errors (of 313, its mean absolute TD error)", "rare", lambda x: f"{100 * x:.2f}%", source, pick=lambda m: [row[1] for row in m])
        print("\nEight-cell reads holding a 128 (selection half): " + "; ".join(f"{s}: E8-A {pc(v[s]['eight_reads_with_128'][0])}, E8-B {pc(v[s]['eight_reads_with_128'][1])}" for s in v))
        print("\nCorrelation between tables of what each adds to the best move's lead, small-tile tables (selection half):")
        for s in v:
            c = np.array(v[s]["margin_correlation"])
            print(f"    {s}: " + ", ".join(f"{names[a]}/{names[b]} {c[a, b]:+.2f}" for a in range(8, T) for b in range(a + 1, T))
                  + f"; six-cell tables with one another {np.mean([c[a, b] for a in range(8) for b in range(a + 1, 8)]):+.2f} on average; six-cell with small-tile {np.mean(c[:8, 8:]):+.2f}")
    d = r["distinct"]
    print("\nDistinct weights read over each source's sample of chosen afterstates, against its reads (a weight read by both networks of the reference player counted once):\n")
    print("| Table | " + " | ".join(sources) + " |\n|---|" + "---:|" * S)
    for t in range(T):
        print(f"| {names[t]} | " + " | ".join(f"{d[s, t, 1]:,} of {d[s, t, 0]:,} ({100 * d[s, t, 1] / max(d[s, t, 0], 1):.1f}%)" for s in range(S)) + " |")

    try:
        q = np.load(DATA + "j1-depth3.npz")
    except FileNotFoundError:
        q = None
    if q is not None:
        sets3 = [str(x) for x in q["sets"]]
        acc, top, leave, greedy = q["acc_n"].reshape(2, P), q["top"].reshape(2, P, T + 2, 2), q["leave"].reshape(2, P, -1, 2), q["greedy"].reshape(2, P, 2)
        w3 = np.where(acc > 0, totals[sources.index("ref-d3")] / np.maximum(acc, 1), 0.0)
        print("\n## ref-d3 at depth 3\n\nA bounded sample: boards with two legal moves, selection half then confirmation half, by stage: ", end="")
        depth3 = {}
        for stage, ps in STAGES.items():
            depth3[stage] = []
            for h in range(2):
                dec = pooled(acc[h], w3[h], ps)
                tp, lv, gr = pooled(top[h], w3[h], ps), pooled(leave[h], w3[h], ps), pooled(greedy[h], w3[h], ps)
                depth3[stage].append({"sampled": int(sum(acc[h, p] for p in ps)), "margin": float(tp[T, 0] / dec), "margin_rewards": float(tp[T, 1] / dec), "margin_part": (tp[:T, 0] / dec).tolist(),
                                      "margin_size": (tp[:T, 1] / dec).tolist(), "margin_128": [float(tp[T + 1, 0] / dec), float(tp[T + 1, 1] / dec)], "flips": (lv[:, 0] / dec).tolist(),
                                      "regret": (lv[:, 1] / dec).tolist(), "greedy_differs": float(gr[0] / dec), "greedy_loses": float(gr[1] / dec)})
        print("; ".join(f"{s} {v[0]['sampled']:,} and {v[1]['sampled']:,}" for s, v in depth3.items()))
        print("The searched best move's lead over the second, the rewards' share of it, how often the greedy move differs and what the search thinks it loses:\n")
        print("| Stage | Lead | Of which rewards on the way | Greedy move differs | Greedy move loses |\n|---|---:|---:|---:|---:|")
        for s, v in depth3.items():
            print(f"| {s} | {v[0]['margin']:,.0f}, {v[1]['margin']:,.0f} | {v[0]['margin_rewards']:+,.0f}, {v[1]['margin_rewards']:+,.0f} | {pc(v[0]['greedy_differs'])}, {pc(v[1]['greedy_differs'])} | "
                  f"{v[0]['greedy_loses']:,.0f}, {v[1]['greedy_loses']:,.0f} |")
        for title, key, fmt, rows in (("Mean of what the table adds at the horizon to the searched best move's lead", "margin_part", lambda x: f"{x:+,.0f}", names),
                                      ("Mean size of the same", "margin_size", num, names),
                                      ("Searched move changes when the table is left out of every horizon value", "flips", pc, names + sets3),
                                      ("What the full search thinks the changed choices lose, a decision", "regret", num, names + sets3)):
            print(f"\n{title} (ref-d3 at depth 3; selection half, then confirmation half)\n")
            print("| Table | " + " | ".join(depth3) + " |\n|---|" + "---:|" * len(depth3))
            for t, name in enumerate(rows):
                print(f"| {name} | " + " | ".join(f"{fmt(v[0][key][t])}, {fmt(v[1][key][t])}" for v in depth3.values()) + " |")
        summary["depth3"] = depth3
    json.dump(summary, open(DATA + "j1-summary.json", "w"))
