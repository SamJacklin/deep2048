"""Stream J: the arms' results, from what the runs and their evaluations saved. For every arm and milestone: games,
environment transitions, training time and memory (the run's own manifest, sessions summed), greedy play alone and in
the reference player (monitor.py, 4,000 games on the same seeds), chain and chain512 conversion at depth 3 (screen.py,
the same boards). Then, game for game or board for board:
    control     each arm less the control (R0, the original 13 tables) of the same age
    background  each factorial arm less R1 (the factorial's background) of the same age: what the added table is worth
    factorial   geometry, tile-limit and length effects and their interactions on the cells that have trained, within
                the eight-cell arms, within the arms to 64, and over all eight when all eight exist
A contrast's standard error is taken over the per-game (or per-board) values of the contrast itself, so the pairing
is kept. The arms differ in training too (one seed each), which no standard error here measures.
From the repository root:    uv run python experiments/stream-j/results.py [figures]
Writes experiments/stream-j/data/results.csv, contrasts.csv and results.json, and with `figures` the learning
curves, score against transitions and score against memory in experiments/stream-j/figures/."""
import csv, datetime, json, math, os, pickle, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, saved, se
from experiments.audit import bench

# arm: (run, what it is, weights, the factorial cell it fills as (geometry, largest tile, cells))
ARMS = {
    "control": ("stream-f-control-split512-seed42", "R0 / F5: the original 13 tables", 288_832_981, ("A", 64, 9)),
    "historical": ("methods-8x6-scratch-stall-small-three-split512", "Original Split512 run: the 13 tables, the same recipe and seed", 288_832_981, None),
    "r1": ("stream-j-r1-two-nines-seed42", "R1: N9-C removed", 248_479_374, None),
    "r2": ("stream-j-r2-no-outer-eight-seed42", "R2: outer eight removed", 272_055_765, None),
    "r3": ("stream-j-r3-no-central-eight-seed42", "R3: central eight removed", 272_055_765, None),
    "r4": ("stream-j-r4-no-eights-seed42", "R4: both eights removed", 255_278_549, None),
    "r5": ("stream-j-r5-outer-eight-two-nines-seed42", "R5: N9-C and the central eight removed", 231_702_158, None),
    "f1": ("stream-j-f1-a8-64-seed42", "F1: R1 + A8 to 64", 254_244_175, ("A", 64, 8)),
    "f2": ("stream-j-f2-b8-64-seed42", "F2: R1 + B8 to 64", 254_244_175, ("B", 64, 8)),
    "f3": ("stream-j-f3-a8-128-seed42", "F3: R1 + A8 to 128", 265_256_590, ("A", 128, 8)),
    "f4": ("stream-j-f4-b8-128-seed42", "F4: R1 + B8 to 128", 265_256_590, ("B", 128, 8)),
    "f6": ("stream-j-f6-b9-64-seed42", "F6: R1 + B9 to 64", 288_832_981, ("B", 64, 9)),
    "f7": ("stream-j-f7-a9-128-seed42", "F7: R1 + A9 to 128", 382_697_102, ("A", 128, 9)),
    "f8": ("stream-j-f8-b9-128-seed42", "F8: R1 + B9 to 128", 382_697_102, ("B", 128, 9)),
    "p1": ("stream-j-p1-two-eights-128-seed42", "P1: R1 + A8 and B8 to 128", 282_033_806, None),
    "p3": ("stream-j-p3-compact-a8-128-seed42", "P3: R1 with the central eight replaced by A8 to 128", 248_479_374, None),
    "p7": ("stream-j-p7-r5-two-eights-128-seed42", "P7: R5 + A8 and B8 to 128", 265_256_590, None),
    "p8": ("stream-j-p8-r5-three-eights-128-seed42", "P8: P7 + 0-1-2-3-4-5-8-9 to 128", 282_033_806, None),
}
MILESTONES = (100_000, 300_000, 500_000, 1_000_000, 1_500_000, 2_000_000, 3_300_000, 4_400_000, 4_600_000, 5_200_000,
              5_400_000, 5_600_000, 6_100_000, 6_400_000, 6_600_000)
KINDS = ("chain", "chain512")
OUTCOMES = ("greedy alone", "greedy in the reference player", "chain conversion", "chain512 conversion")
when = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
pvalue = lambda z: math.erfc(abs(z) / math.sqrt(2))


def training(run):
    """games -> (transitions, wall-clock seconds, CPU seconds, peak GB) at the end of each finished session."""
    out, seconds, cpu, peak = {}, 0.0, 0.0, 0.0
    path = f"experiments/{run}/manifest.json"
    for s in json.load(open(path))["sessions"] if os.path.exists(path) else []:
        if not s.get("finished_at"):
            break
        seconds += (when(s["finished_at"]) - when(s["started_at"])).total_seconds()
        cpu, peak = cpu + (s["cpu_seconds"] or 0), max(peak, s["peak_memory_gb"] or 0)
        out[s["finished_with"]["games_played"]] = (s["finished_with"]["moves_played"], seconds, cpu, peak)
    return out


def history(run):
    """(games, transitions, average score of the last 1,000 training games) as the trainer logged them."""
    path = f"experiments/{run}/training_history.csv"
    if not os.path.exists(path):
        return np.zeros((0, 3))
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[int(r["games"])] = (int(r["games"]), int(r["moves"]), float(r["avg_score"]))
    return np.array([rows[g] for g in sorted(rows)], float)


def outcomes(arm, games):
    """The arm's per-game and per-board outcomes at a milestone, or None where it has not been evaluated."""
    name = f"{arm}-{games}"
    try:
        m = np.load(saved("monitor", name + ".npz"))
    except FileNotFoundError:
        return None
    out = {"greedy alone": m["alone"], "greedy in the reference player": m["composite"][:, 0], "top": m["alone_top"], "composite top": m["composite"][:, 1]}
    for kind in KINDS:
        try:
            x = np.load(saved(f"screen-{kind}", name + ".npy"))
        except FileNotFoundError:
            continue
        seeds = sorted(PREFIX[kind])[: len(x)]
        carried = np.array([PREFIX[kind][s][2] != 0 for s in seeds])
        out[f"{kind} conversion"] = 100 * (x[carried, 1] >= 32768).astype(float)
    return out


def contrast(terms):
    """(mean, standard error, n) of a weighted sum of paired outcome vectors, or None when one is missing."""
    if any(x is None for _, x in terms):
        return None
    n = min(len(x) for _, x in terms)
    d = sum(c * x[:n] for c, x in terms)
    return float(d.mean()), float(se(d)), n


def shown(c, digits):
    return "" if c is None else f"{c[0]:+,.{digits}f} ± {c[1]:,.{digits}f}"


def factorial(at, cells, outcome):
    """Effects on one outcome over the factorial cells that exist: (design, effect, mean, se, n)."""
    x = lambda g, l, n: at[cells[g, l, n]].get(outcome) if (g, l, n) in cells else None
    rows = []
    place = lambda g=None, l=None, n=None: ", ".join(w for w in (g and f"geometry {g}", n and f"{'eight' if n == 8 else 'nine'} cells", l and f"to {l}") if w)

    for l in (64, 128):
        for n in (8, 9):
            rows.append(("one factor changed", f"geometry, B less A: {place(l=l, n=n)}", contrast([(1, x("B", l, n)), (-1, x("A", l, n))])))
    for g in "AB":
        for n in (8, 9):
            rows.append(("one factor changed", f"tile limit, 128 less 64: {place(g=g, n=n)}", contrast([(1, x(g, 128, n)), (-1, x(g, 64, n))])))
    for g in "AB":
        for l in (64, 128):
            rows.append(("one factor changed", f"length, 9 less 8 cells: {place(g=g, l=l)}", contrast([(1, x(g, l, 9)), (-1, x(g, l, 8))])))

    def two_by_two(design, a, b, c, d, first, second):
        # cells a, b (second factor low; first factor low, high) and c, d (second factor high)
        rows.append((design, f"{first}, averaged", contrast([(.5, b), (-.5, a), (.5, d), (-.5, c)])))
        rows.append((design, f"{second}, averaged", contrast([(.5, c), (.5, d), (-.5, a), (-.5, b)])))
        rows.append((design, f"interaction: the {first.split(',')[0]} difference at the higher {second.split(',')[0]} less at the lower", contrast([(1, d), (-1, c), (-1, b), (1, a)])))

    two_by_two("eight cells: geometry by tile limit", x("A", 64, 8), x("B", 64, 8), x("A", 128, 8), x("B", 128, 8), "geometry, B less A", "tile limit, 128 less 64")
    two_by_two("to 64: geometry by length", x("A", 64, 8), x("B", 64, 8), x("A", 64, 9), x("B", 64, 9), "geometry, B less A", "length, 9 less 8 cells")
    two_by_two("nine cells: geometry by tile limit", x("A", 64, 9), x("B", 64, 9), x("A", 128, 9), x("B", 128, 9), "geometry, B less A", "tile limit, 128 less 64")
    two_by_two("to 128: geometry by length", x("A", 128, 8), x("B", 128, 8), x("A", 128, 9), x("B", 128, 9), "geometry, B less A", "length, 9 less 8 cells")
    two_by_two("geometry A: tile limit by length", x("A", 64, 8), x("A", 128, 8), x("A", 64, 9), x("A", 128, 9), "tile limit, 128 less 64", "length, 9 less 8 cells")
    two_by_two("geometry B: tile limit by length", x("B", 64, 8), x("B", 128, 8), x("B", 64, 9), x("B", 128, 9), "tile limit, 128 less 64", "length, 9 less 8 cells")
    every = [(g, l, n) for g in "AB" for l in (64, 128) for n in (8, 9)]
    sign = lambda cell, which: [1 if cell[0] == "B" else -1, 1 if cell[1] == 128 else -1, 1 if cell[2] == 9 else -1][which]
    for label, which in (("geometry, B less A", (0,)), ("tile limit, 128 less 64", (1,)), ("length, 9 less 8 cells", (2,)), ("geometry by tile limit", (0, 1)),
                         ("geometry by length", (0, 2)), ("tile limit by length", (1, 2)), ("geometry by tile limit by length", (0, 1, 2))):
        rows.append(("all eight cells", label, contrast([(np.prod([sign(c, w) for w in which]) / 4, x(*c)) for c in every])))
    return [(design, effect, *c) for design, effect, c in rows if c is not None]


if __name__ == "__main__":
    PREFIX = {kind: pickle.load(open(bench.KINDS[kind][0], "rb"))["games"] for kind in KINDS}
    trained = {arm: training(spec[0]) for arm, spec in ARMS.items()}
    at = {(arm, g): o for arm in ARMS for g in MILESTONES if (o := outcomes(arm, g)) is not None}
    digits = {"greedy alone": 0, "greedy in the reference player": 0, "chain conversion": 2, "chain512 conversion": 2}
    records = []

    print("Every arm and milestone evaluated (± one standard error; conversion is the share of benchmark boards carried on to the 32768 at depth 3 in the reference player)\n")
    print("| Arm | Weights | Games | Transitions | Training time | Peak memory | Greedy alone | 16384, 32768 alone | Greedy in the reference player | Chain | Chain512 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (arm, g), o in at.items():
        moves, seconds, _, peak = trained[arm].get(g, (0, 0, 0, 0))
        tops = o["top"]
        cell = lambda k, d: f"{o[k].mean():,.{d}f}{'%' if d else ''} ± {se(o[k]):,.{d}f}" if k in o else ""
        print(f"| {ARMS[arm][1]} | {ARMS[arm][2]:,} | {g:,} | {moves / 1e9:.2f}B | {seconds / 3600:.2f} h | {peak:.1f} GB | {cell('greedy alone', 0)} | {100 * (tops >= 14).mean():.1f}%, {100 * (tops >= 15).mean():.1f}% | "
              f"{cell('greedy in the reference player', 0)} | {cell('chain conversion', 1)} | {cell('chain512 conversion', 1)} |")
        record = {"arm": arm, "what": ARMS[arm][1], "weights": ARMS[arm][2], "games": g, "transitions": moves, "training_hours": round(seconds / 3600, 3), "peak_memory_gb": round(peak, 2),
                  "alone_16384": round(100 * float((tops >= 14).mean()), 2), "alone_32768": round(100 * float((tops >= 15).mean()), 2)}
        for k in OUTCOMES:
            record[k], record[k + ", se"] = (round(float(o[k].mean()), 3), round(float(se(o[k])), 3)) if k in o else ("", "")
        for other, label in (("control", "less control"), ("r1", "less R1")):
            for k in OUTCOMES:
                c = contrast([(1, o.get(k)), (-1, at.get((other, g), {}).get(k))]) if other != arm else None
                record[f"{k}, {label}"], record[f"{k}, {label}, se"] = (round(c[0], 3), round(c[1], 3)) if c else ("", "")
        records.append(record)

    for other, title in (("control", "Each arm less the control (R0) of the same age, game for game and board for board"),
                         ("r1", "Each factorial arm and allocation candidate less R1, their background, of the same age: what the added table is worth")):
        print(f"\n{title}\n\n| Arm | Games | Greedy alone | 95% interval | Greedy in the reference player | 95% interval | Chain, points | Chain512, points |\n|---|---:|---:|---:|---:|---:|---:|---:|")
        for (arm, g), o in at.items():
            if arm == other or (other, g) not in at or (other == "r1" and ARMS[arm][3] is None and not arm.startswith("p")):
                continue
            c = {k: contrast([(1, o.get(k)), (-1, at[other, g].get(k))]) for k in OUTCOMES}
            interval = lambda k: f"{c[k][0] - 1.96 * c[k][1]:+,.0f} to {c[k][0] + 1.96 * c[k][1]:+,.0f}" if c[k] else ""
            print(f"| {ARMS[arm][1]} | {g:,} | {shown(c['greedy alone'], 0)} | {interval('greedy alone')} | {shown(c['greedy in the reference player'], 0)} | {interval('greedy in the reference player')} | "
                  f"{shown(c['chain conversion'], 2)} | {shown(c['chain512 conversion'], 2)} |")

    print("\nYardstick: the control less the original Split512 run of the same age. The two share architecture, recipe and seed and differ only in how eight unlocked threads interleaved, "
          "so this is the least two trainings of one architecture differ by.\n\n| Games | Greedy alone | Greedy in the reference player | Chain, points | Chain512, points |\n|---:|---:|---:|---:|---:|")
    repeats = []
    for g in MILESTONES:
        if (o := outcomes("historical", g)) is None or ("control", g) not in at:
            continue
        c = {k: contrast([(1, at["control", g].get(k)), (-1, o.get(k))]) for k in OUTCOMES}
        repeats.append({"games": g, **{k: [round(v, 3) for v in c[k][:2]] for k in OUTCOMES if c[k]}})
        print(f"| {g:,} | " + " | ".join(shown(c[k], 2 if "conversion" in k else 0) for k in OUTCOMES) + " |")

    contrasts = []
    for g in MILESTONES:
        cells = {ARMS[arm][3]: (arm, g) for arm in ARMS if ARMS[arm][3] and (arm, g) in at}
        found = {k: factorial(at, cells, k) for k in OUTCOMES}
        if not any(found.values()):
            continue
        tests = max(len(v) for v in found.values())
        print(f"\nFactorial effects at {g:,} games on the cells trained ({', '.join(sorted(ARMS[a][1].split(':')[0] for a, _ in cells.values()))}). "
              f"A star marks an effect beyond 1.96 standard errors; two stars one that also clears the Bonferroni threshold for the {tests} effects of its column.\n")
        print("| Design | Effect | " + " | ".join(OUTCOMES) + " |\n|---|---|---:|---:|---:|---:|")
        keys = list(dict.fromkeys((d, e) for v in found.values() for d, e, *_ in v))
        for d, e in keys:
            cellsout = []
            for k in OUTCOMES:
                hit = [r for r in found[k] if r[0] == d and r[1] == e]
                if not hit:
                    cellsout.append("")
                    continue
                _, _, mean, err, n = hit[0]
                z = mean / err if err else 0.0
                p = pvalue(z)
                cellsout.append(f"{mean:+,.{digits[k]}f} ± {err:,.{digits[k]}f}" + ("**" if p * len(found[k]) < 0.05 else "*" if p < 0.05 else ""))
                contrasts.append({"games": g, "design": d, "effect": e, "outcome": k, "mean": round(mean, 4), "se": round(err, 4), "n": n, "z": round(z, 3), "p": float(f"{p:.4g}"),
                                  "p_bonferroni": float(f"{min(1.0, p * len(found[k])):.4g}")})
            print(f"| {d} | {e} | " + " | ".join(cellsout) + " |")

    removal = []

    def kept_or_removed(title, first, second, both, first_only, second_only, neither):
        """What each of two tables is worth with and without the other, over the four arms that keep or remove them."""
        print(f"\n{title}, game for game and board for board\n\n| Games | Effect | " + " | ".join(OUTCOMES) + " |\n|---:|---|---:|---:|---:|---:|")
        for g in MILESTONES:
            if not all((a, g) in at for a in (both, first_only, second_only, neither)):
                continue
            b, f, s2, n = (at[a, g] for a in (both, first_only, second_only, neither))
            for effect, terms in ((f"{first} kept, with {second}", ((1, b), (-1, s2))), (f"{first} kept, without {second}", ((1, f), (-1, n))),
                                  (f"{first} kept, averaged", ((.5, b), (-.5, s2), (.5, f), (-.5, n))),
                                  (f"{second} kept, with {first}", ((1, b), (-1, f))), (f"{second} kept, without {first}", ((1, s2), (-1, n))),
                                  (f"{second} kept, averaged", ((.5, b), (-.5, f), (.5, s2), (-.5, n))),
                                  (f"interaction: what {first} adds with {second} less without", ((1, b), (-1, s2), (-1, f), (1, n)))):
                c = {k: contrast([(w, x.get(k)) for w, x in terms]) for k in OUTCOMES}
                removal.append({"design": title, "games": g, "effect": effect, **{k: [round(v, 3) for v in c[k][:2]] for k in OUTCOMES if c[k]}})
                print(f"| {g:,} | {effect} | " + " | ".join(shown(c[k], 2 if "conversion" in k else 0) for k in OUTCOMES) + " |")

    kept_or_removed("The two eight-cell tables, kept or removed (the control has both, R3 the outer only, R2 the central only, R4 neither)",
                    "the outer eight", "the central eight", "control", "r3", "r2", "r4")
    kept_or_removed("N9-C and the central eight, kept or removed (the control has both, R3 N9-C only, R1 the central eight only, R5 neither)",
                    "N9-C", "the central eight", "control", "r3", "r1", "r5")

    print("\nR5, P3, P1, P7 and P8 against their neighbours of the same age (P3 is R5 with A8 to 128 added; P7 is P3 with B8 to 128 added; P8 is P7 with a third eight to 128)\n\n| Games | Difference | " + " | ".join(OUTCOMES) + " |\n|---:|---|---:|---:|---:|---:|")
    neighbours = []
    for g in MILESTONES:
        for a, b, label in (("r5", "control", "R5 less the control"), ("r5", "r1", "R5 less R1: the central eight removed from R1"), ("r5", "r3", "R5 less R3: N9-C removed from R3"),
                            ("p3", "r5", "P3 less R5: what the replacement eight adds"), ("p3", "r1", "P3 less R1: the replacement eight in place of the central eight"),
                            ("p3", "f3", "P3 less F3: the central eight removed from F3"), ("p3", "control", "P3 less the control"), ("p1", "control", "P1 less the control"), ("p1", "f3", "P1 less F3: the second eight to 128"), ("p1", "f4", "P1 less F4: the second eight to 128"),
                            ("f3", "control", "F3 less the control"), ("p7", "f3", "P7 less F3, the same weights: B8 to 128 in place of the central eight"),
                            ("p7", "control", "P7 less the control"), ("p7", "r5", "P7 less R5: the two eights to 128"), ("p7", "p3", "P7 less P3: B8 to 128"),
                            ("p8", "p1", "P8 less P1, the same weights: the third eight in place of the central eight"), ("p8", "p7", "P8 less P7: the third eight to 128"), ("p7", "p1", "P7 less P1: B8 to 128 and A8 to 128 without the central eight and N9-C"), ("p7", "historical", "P7 less the original Split512 run"),
                            ("p8", "control", "P8 less the control"), ("p8", "f3", "P8 less F3")):
            if (a, g) not in at or (b, g) not in at:
                continue
            c = {k: contrast([(1, at[a, g].get(k)), (-1, at[b, g].get(k))]) for k in OUTCOMES}
            neighbours.append({"games": g, "difference": label, **{k: [round(v, 3) for v in c[k][:2]] for k in OUTCOMES if c[k]}})
            print(f"| {g:,} | {label} | " + " | ".join(shown(c[k], 2 if "conversion" in k else 0) for k in OUTCOMES) + " |")

    print("\nTraining resources by session end\n\n| Arm | Games | Transitions | Wall-clock | CPU | Peak resident memory | Transitions a second | Games a second |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        for g in sorted(trained[arm]):
            if g in MILESTONES:
                moves, seconds, cpu, peak = trained[arm][g]
                print(f"| {ARMS[arm][1]} | {g:,} | {moves:,} | {seconds / 3600:.2f} h | {cpu / 3600:.1f} h | {peak:.2f} GB | {moves / seconds:,.0f} | {g / seconds:,.1f} |")

    learning = []
    for name in ["control-1M"] + [f"{arm}-{g}" for arm in ARMS for g in MILESTONES]:
        path = f"{DATA}j1-learning-{name}.json"
        if not os.path.exists(path):
            continue
        j = json.load(open(path))
        own, reads, boards = np.array(j["own"]), np.array(j["reads"], float), np.array(j["boards"], float)
        small = [t for t, n in enumerate(j["tables"]) if not n.startswith("S6-")]
        six = [t for t in range(len(j["tables"])) if t not in small]
        written, weights, coherence = np.array(j["written"], float), np.array(j["weights"], float), np.array([c[0] for c in j["coherence"]])
        learning.append({"name": name, "games": j["games_played"], "rate": j["rate"], "tables": len(j["tables"]),
                         "reads_a_board": [round(float(reads[s].sum() / max(boards[s], 1)), 2) for s in range(4)], "step": [round(float(own[s].sum()), 4) for s in range(4)],
                         "small_share_of_step": [round(float(own[s, small].sum() / own[s].sum()), 4) for s in range(4)],
                         "coherence_six": round(float((coherence[six] * written[six]).sum() / written[six].sum()), 4),
                         "coherence_small": round(float((coherence[small] * written[small]).sum() / max(written[small].sum(), 1)), 4) if small else None,
                         "written_small": round(float(written[small].sum() / max(weights[small].sum(), 1)), 4) if small else None,
                         "mean_abs_td_error": [round(e[3], 1) for e in j["errors"]]})
    if learning:
        print("\nLearning-step check (J7.1): the checkpoint's own greedy play, by stage (below 8192, 8192, 16384, after the 32768). The step is the sum over a board's weights of "
              "multiplicity squared times coherence: the rate times it is the share of an error that one update moves the board's own value by.\n")
        print("| Checkpoint | Tables | Reads a board | Step | Small-tile tables' share of the step | Mean coherence: six-cell, small-tile | Small-tile weights written | Mean size of a TD error |\n|---|---:|---|---|---|---:|---:|---|")
        for r in learning:
            four = lambda v, f: ", ".join(f.format(x) for x in v)
            print(f"| {r['name']} | {r['tables']} | {four(r['reads_a_board'], '{:.1f}')} | {four(r['step'], '{:.3f}')} | {four([100 * x for x in r['small_share_of_step']], '{:.0f}%')} | "
                  f"{r['coherence_six']:.3f}, {r['coherence_small'] if r['coherence_small'] is not None else float('nan'):.3f} | {100 * (r['written_small'] or 0):.1f}% | {four(r['mean_abs_td_error'], '{:.0f}')} |")

    if records:
        with open(DATA + "results.csv", "w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(records[0]))
            out.writeheader(); out.writerows(records)
    if contrasts:
        with open(DATA + "contrasts.csv", "w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(contrasts[0]))
            out.writeheader(); out.writerows(contrasts)
    json.dump({"arms": {a: {"run": s[0], "what": s[1], "weights": s[2], "cell": s[3]} for a, s in ARMS.items()}, "results": records, "control_less_original_run": repeats, "tables_kept_or_removed": removal, "candidates_and_neighbours": neighbours, "contrasts": contrasts, "learning": learning}, open(DATA + "results.json", "w"), indent=1)

    if "figures" in sys.argv[1:]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import figures as F
        style = {"control": (F.INK, "-", "o"), "r1": (F.BLUE, "-", "o"), "r2": (F.ORANGE, "-", "o"), "r3": (F.AQUA, "-", "o"), "r4": (F.YELLOW, "-", "o"),
                 "r5": (F.SOFT, (0, (4, 2)), "o"), "p1": (F.BLUE, "-", "s"), "p3": (F.ORANGE, "-", "s"), "f3": (F.AQUA, (0, (4, 2)), "o"),
                 "p7": (F.ORANGE, (0, (4, 2)), "s"), "p8": (F.BLUE, (0, (4, 2)), "s")}
        for arm, spec in ARMS.items():
            if arm.startswith("f"):
                style[arm] = (F.BLUE if spec[3][0] == "A" else F.ORANGE, "-" if spec[3][1] == 64 else (0, (4, 2)), "o" if spec[3][2] == 8 else "s")
        groups = [("Removal arms", ["control", "r1", "r2", "r3", "r4", "r5"]), ("Factorial arms (colour: geometry; dashes: to 128; squares: nine cells)", ["r1", "f1", "f2", "f3", "f4", "control", "f6", "f7", "f8"]),
                  ("Allocation candidates and their neighbours", ["control", "r5", "f3", "p1", "p3", "p7", "p8"])]
        base_style = {**style, "f3": (F.AQUA, "-", "o")}
        short = lambda arm, factorial=False: "F5" if arm == "control" and factorial else "R0" if arm == "control" else ARMS[arm][1].split(":")[0]
        factorial_style = {"r1": ("#9a9a9a", "-", "o"), "control": (F.BLUE, "-", "s")}
        curves = {arm: history(ARMS[arm][0]) for arm in ARMS}

        def rolling(h, window=20):
            if len(h) < window:
                return h[:0], h[:0, 2]
            k = np.ones(window) / window
            return h[window - 1:], np.convolve(h[:, 2], k, mode="valid")

        # learning curves: the trainer's own games, and each arm less the control at the same games
        fig, axes = plt.subplots(2, 3, figsize=(17.4, 8.6), sharex=True, gridspec_kw={"wspace": 0.17, "hspace": 0.2, "left": 0.05, "right": 0.955, "top": 0.89, "bottom": 0.09})
        limit = max((len(curves[a]) for a in ARMS if a != "control"), default=0) * 1000
        base_h, base_y = rolling(curves["control"])
        for c, (title, arms) in enumerate(groups):
            ends = []
            for arm in arms:
                colour, dash, marker = factorial_style.get(arm, style[arm]) if c == 1 else base_style[arm]
                h, y = rolling(curves[arm])
                keep = h[:, 0] <= max(limit, 100_000)
                if not keep.sum():
                    continue
                axes[0, c].plot(h[keep, 0] / 1e3, y[keep] / 1e3, color=colour, linestyle=dash, linewidth=1.6, marker=marker, markevery=[int(keep.sum()) - 1], markersize=5, label=short(arm, c == 1))
                n = min(int(keep.sum()), len(base_y))
                if arm != "control":
                    axes[1, c].plot(h[:n, 0] / 1e3, (y[:n] - base_y[:n]) / 1e3, color=colour, linestyle=dash, linewidth=1.6, marker=marker, markevery=[n - 1], markersize=5)
                    ends.append((float((y[:n] - base_y[:n])[-1]) / 1e3, h[n - 1, 0] / 1e3, short(arm, c == 1)))
            ends.sort()
            # end labels are set at least a line apart, in order, so that close curves stay named
            low, high = axes[1, c].get_ylim()
            gap, placed = (high - low) * 0.045, []
            for v, xx, label in ends:
                placed.append(max(v, placed[-1] + gap) if placed else v)
            shift = max(0.0, placed[-1] - (high - gap / 2)) if placed else 0.0
            for (v, xx, label), y_at in zip(ends, placed):
                axes[1, c].annotate(label, (xx, v), xytext=(xx + 14, y_at - shift), textcoords="data", fontsize=8, va="center", color=F.INK, annotation_clip=False,
                                    arrowprops={"arrowstyle": "-", "color": F.GRID, "linewidth": 0.8})
            axes[1, c].axhline(0, color=F.INK, linewidth=0.8)
            axes[0, c].set_title(title, fontsize=10, pad=8); axes[0, c].legend(fontsize=8, ncol=3, loc="lower right", handlelength=2.6)
            for r in range(2):
                F.clean(axes[r, c], "y"); axes[r, c].tick_params(labelsize=8)
            axes[1, c].set_xlabel("training games (thousands)", fontsize=8.6)
        axes[0, 0].set_ylabel("average score of training games (thousands)", fontsize=8.6); axes[1, 0].set_ylabel("the same, less the control's at the same games (thousands)", fontsize=8.6)
        F.finish(fig, "learning-curves", "Learning curves: every arm from zero on the Split512 recipe, seed 42",
                 "The trainer's own games, a rolling mean over 20,000 games; a fifth of them start from later boards, so the level is not a greedy evaluation's. One training seed an arm: "
                 "differences between arms include that seed's luck.")

        # score against transitions and against memory, from the evaluations
        fig, axes = plt.subplots(2, 3, figsize=(17.4, 8.6), sharex=True, gridspec_kw={"wspace": 0.17, "hspace": 0.16, "left": 0.05, "right": 0.985, "top": 0.89, "bottom": 0.09})
        for c, (title, arms) in enumerate(groups):
            for r, k in enumerate(("greedy alone", "greedy in the reference player")):
                ax = axes[r, c]
                for arm in arms:
                    colour, dash, marker = factorial_style.get(arm, style[arm]) if c == 1 else base_style[arm]
                    pts = [(trained[arm][g][0] / 1e9, at[arm, g][k].mean() / 1e3, se(at[arm, g][k]) / 1e3) for g in MILESTONES if (arm, g) in at and g in trained[arm]]
                    if pts:
                        p = np.array(pts)
                        ax.errorbar(p[:, 0], p[:, 1], yerr=p[:, 2], color=colour, linestyle=dash, linewidth=1.6, marker=marker, markersize=5, capsize=2, label=short(arm, c == 1))
                F.clean(ax, "y"); ax.tick_params(labelsize=8)
                if r == 0:
                    ax.set_title(title, fontsize=10, pad=8); ax.legend(fontsize=8, ncol=3, loc="lower right", handlelength=2.6)
                else:
                    ax.set_xlabel("environment transitions in training (billions)", fontsize=8.6)
        axes[0, 0].set_ylabel("greedy score alone (thousands)", fontsize=8.6); axes[1, 0].set_ylabel("greedy score in the reference player (thousands)", fontsize=8.6)
        F.finish(fig, "score-vs-transitions", "Score against training transitions: 4,000 greedy games at each milestone",
                 "Bars are one standard error over the 4,000 evaluation games (seeds 600,000 on, the same for every arm). In the reference player the main network plays to the first 16384 and the arm after it.")

        counts = {g: sum((arm, g) in at for arm in ARMS) for g in MILESTONES}
        latest = max((g for g in MILESTONES if counts[g] >= 2), key=lambda g: (counts[g], g), default=None)
        if latest:
            shown_arms = [arm for arm in ARMS if (arm, latest) in at]
            # arms of equal weight count are set a little apart so that their bars do not hide each other
            nudge, span = {}, (max(ARMS[a][2] for a in shown_arms) - min(ARMS[a][2] for a in shown_arms)) / 1e6
            for arm in shown_arms:
                same = [a for a in shown_arms if ARMS[a][2] == ARMS[arm][2]]
                nudge[arm] = (same.index(arm) - (len(same) - 1) / 2) * 0.04 * span
            panels = [("greedy alone", "Greedy alone (thousands)", 1e3), ("greedy in the reference player", "Greedy in the reference player (thousands)", 1e3), ("chain conversion", "Chain boards carried to the 32768 (%)", 1)]
            fig, axes = plt.subplots(1, 3, figsize=(18.4, 6.2), gridspec_kw={"wspace": 0.16, "left": 0.04, "right": 0.985, "top": 0.82, "bottom": 0.15})
            for ax, (k, title, unit) in zip(axes, panels):
                pts = {arm: (ARMS[arm][2] / 1e6 + nudge[arm], at[arm, latest][k].mean() / unit, se(at[arm, latest][k]) / unit) for arm in shown_arms if k in at[arm, latest]}
                tall = max(v[1] for v in pts.values()) - min(v[1] for v in pts.values())
                for arm, (x, y, e) in pts.items():
                    colour = F.INK if arm == "control" else F.BLUE if arm.startswith("r") else F.AQUA if arm.startswith("p") else F.ORANGE
                    ax.errorbar(x, y, yerr=e, color=colour, marker="o", markersize=7, capsize=2, linewidth=1.2, markeredgecolor="white", markeredgewidth=1.2,
                                label={"c": "control", "r": "removal arm", "f": "factorial arm", "p": "allocation candidate", "h": "original Split512 run"}[arm[0]])
                    # the label goes on the side with fewer other points close by
                    near = lambda lo, hi: sum(1 for a, (x2, y2, _) in pts.items() if a != arm and lo < x2 - x <= hi and abs(y2 - y) < 0.07 * tall)
                    left = near(-0.09 * span, 0) < near(0, 0.09 * span)
                    ax.annotate(short(arm), (x, y), xytext=(-7 if left else 7, -3), textcoords="offset points", fontsize=8.4, color=F.INK, ha="right" if left else "left")
                F.clean(ax, "y"); ax.tick_params(labelsize=8); ax.set_xlabel("weights (millions)", fontsize=8.6)
                ax.set_title(title, fontsize=10, pad=8)
            handles, labels = axes[0].get_legend_handles_labels()
            keep = {l: h for h, l in zip(handles, labels)}
            fig.legend(keep.values(), keep.keys(), loc="upper left", bbox_to_anchor=(0.035, 0.94), ncol=4, fontsize=8.6, handletextpad=0.3, columnspacing=1.6)
            F.finish(fig, "score-vs-memory", f"Score against memory at {latest:,} training games",
                     "Bars are one standard error over the same 4,000 games or chain boards for every arm. A weight is four bytes to play and eight to train. "
                     "Arms of equal weight count are drawn a little apart.")
