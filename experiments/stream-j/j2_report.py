"""Stream J, J2: the rankings and interactions in j2_coverage.py's measurements. A stage's figure weights each part
of the game by how many boards of it the reference player's greedy games played. `Late` is the plain mean of the four
stages from the 8192 on, so the short last stretch counts as much as the long middle.
    existing    the five existing shapes at each limit
    rankings    for each size and limit, the shapes that add most pairs of working-region cells to a collection
    limits      whether a ranking at one limit holds at another: rank correlation, shared leaders, largest movers
    length      whether the best eight-cell shapes are the ones inside the best nine-cell shapes
    families    means by family and limit
    stability   the selection half's ranking against the confirmation half's and against other players' boards
From the repository root:    uv run python experiments/stream-j/j2_report.py
Writes experiments/stream-j/data/j2-rankings.csv (every shape and limit) and j2-summary.json."""
import csv, json, sys
import numpy as np

DATA = "experiments/stream-j/data/"
LIMITS = (32, 64, 128)
LATE = (1, 2, 3, 4)


def ranks(x):
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def diagram(cells):
    return ["".join(" #" if 4 * r + c in cells else " ." for c in range(4)) for r in range(4)]


def show(shapes, picks, labels):
    """Diagrams of several shapes side by side."""
    rows = [diagram(shapes[i]["cells"]) for i in picks]
    print("    " + "   ".join(f"{l:<10}" for l in labels))
    for r in range(4):
        print("    " + "   ".join(f"{row[r]:<10}" for row in rows))


if __name__ == "__main__":
    spec = json.load(open(DATA + "j2-shapes.json"))
    shapes = spec["shapes"]
    z = np.load(DATA + "j2-coverage.npz")
    m, patterns, totals = z["metrics"], z["patterns"], z["totals"]
    collections, stages, groups = [str(c) for c in z["collections"]], [str(s) for s in z["stages"]], [str(g) for g in z["source_groups"]]
    stage_parts = ((0, 1), (2,), (3, 4, 5, 6), (7, 8, 9), (10,))
    played = {0: totals[0], 1: totals[2], 2: totals[3], 3: totals[4]}  # the parts' weights for each group of sources

    def staged(group, half):
        """metrics by [shape, limit, stage, metric] for one group of sources and half."""
        f = played[group][half].astype(float)
        return np.stack([sum(f[p] * m[:, :, group, half, p] for p in ps) / max(sum(f[p] for p in ps), 1) for ps in stage_parts], axis=2)

    ref = [staged(0, 0), staged(0, 1)]
    late = lambda x, metric: x[:, :, LATE, metric].mean(2)  # [shape, limit]
    natural_f = totals[0, 0].astype(float) / totals[0, 0].sum()
    natural = lambda metric: sum(natural_f[p] * m[:, :, 0, 0, p, metric] for p in range(11))
    size = np.array([s["size"] for s in shapes])
    name = lambda i: shapes[i]["existing"] or "-".join(map(str, shapes[i]["cells"]))
    gain = lambda c: 7 + 4 * collections.index(c)
    told = lambda c: 8 + 4 * collections.index(c)
    FIVE, NONE = "the five existing", "none"
    summary = {"limits": LIMITS, "stages": stages, "collections": collections}

    print("## The five existing shapes at each limit (reference player, selection half)\n")
    print("| Shape | Limit | Weights | " + " | ".join(f"Active: {s}" for s in stages) + " | " + " | ".join(f"Pairs held: {s}" for s in stages) + " |\n|---|---:|---:|" + "---:|" * 10)
    for i, s in enumerate(shapes):
        if s["existing"]:
            for l in range(3):
                own = " (as built)" if (s["size"], LIMITS[l]) in ((8, 128), (9, 64)) else ""
                print(f"| {s['existing']} | {LIMITS[l]}{own} | {(l + 6) ** s['size']:,} | " + " | ".join(f"{100 * ref[0][i, l, k, 0]:.1f}%" for k in range(5)) + " | "
                      + " | ".join(f"{100 * ref[0][i, l, k, 3]:.1f}%" for k in range(5)) + " |")

    with open(DATA + "j2-rankings.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["cells", "size", "family", "existing", "limit", "weights", "half"] + [f"active: {s}" for s in stages] + [f"pairs held: {s}" for s in stages] + [f"moves told apart: {s}" for s in stages]
                     + [f"pairs added to {c}: {s}" for c in collections for s in stages] + [f"moves told apart beyond {c}: {s}" for c in collections for s in stages]
                     + [f"distinct indices per 1,000 reads: {s}" for s in stages] + [f"confirmation reads on a selection index: {s}" for s in stages])
        for i, s in enumerate(shapes):
            for l in range(3):
                for h in range(2):
                    x = ref[h][i, l]
                    p = patterns[i, l]
                    out.writerow(["-".join(map(str, s["cells"])), s["size"], s["family"], s["existing"] or "", LIMITS[l], (l + 6) ** s["size"], ("selection", "confirmation")[h]]
                                 + [round(float(x[k, 0]), 5) for k in range(5)] + [round(float(x[k, 3]), 5) for k in range(5)] + [round(float(x[k, 4]), 5) for k in range(5)]
                                 + [round(float(x[k, gain(c)]), 5) for c in collections for k in range(5)] + [round(float(x[k, told(c)]), 5) for c in collections for k in range(5)]
                                 + [round(float(1000 * p[k, 1] / max(p[k, 0], 1)), 2) for k in range(5)] + [round(float(p[k, 3] / max(p[k, 2], 1)), 4) for k in range(5)])

    print("\n## Rankings: pairs of working-region cells added to the five existing tables, late stages (reference player, selection half)\n")
    score = late(ref[0], gain(FIVE))
    summary["leaders"] = {}
    for n in (8, 9):
        at = np.flatnonzero(size == n)
        for l in range(3):
            top = at[np.argsort(-score[at, l], kind="stable")[:6]]
            summary["leaders"][f"{n} cells to {LIMITS[l]}"] = [{"cells": shapes[i]["cells"], "family": shapes[i]["family"], "score": float(score[i, l])} for i in top]
            print(f"{n} cells, largest tile {LIMITS[l]} ({(l + 6) ** n:,} weights):\n")
            print("| Shape | Family | Late | " + " | ".join(stages) + " | Active, late | Moves told apart beyond the five, late | Confirmation reads on a selection index, 16384 before the chain |\n|---|---|---:|" + "---:|" * 8)
            for i in top:
                x = ref[0][i, l]
                print(f"| {name(i)} | {shapes[i]['family']} | {100 * score[i, l]:.2f}% | " + " | ".join(f"{100 * x[k, gain(FIVE)]:.2f}%" for k in range(5))
                      + f" | {100 * x[LATE, 0].mean():.1f}% | {100 * x[LATE, told(FIVE)].mean():.2f}% | {100 * patterns[i, l, 2, 3] / max(patterns[i, l, 2, 2], 1):.1f}% |")
            show(shapes, top, [name(i)[:10] for i in top])
            print()

    print("## Does a ranking at one limit hold at another? (reference player, selection half)\n")
    print("| Cells | Measure | Stage | 32 against 64 | 64 against 128 | 32 against 128 | Leaders shared, 32 and 64 | 64 and 128 | 32 and 128 |\n|---|---|---|---:|---:|---:|---:|---:|---:|")
    measures = {"active": lambda x: x[..., 0], "pairs held": lambda x: x[..., 3], "pairs added to the five": lambda x: x[..., gain(FIVE)], "moves told apart beyond the five": lambda x: x[..., told(FIVE)],
                "pairs added to none": lambda x: x[..., gain(NONE)]}
    summary["limit_rank_correlation"] = {}
    for n in (8, 9):
        at = np.flatnonzero(size == n)
        for label, pick in measures.items():
            for stage_label, stage_pick in [("late", lambda x: x[:, :, LATE].mean(2))] + [(stages[k], (lambda k: lambda x: x[:, :, k])(k)) for k in range(5)]:
                x = stage_pick(pick(ref[0]))[at]
                if label not in ("pairs added to the five", "active") and stage_label != "late":
                    continue
                pairs = ((0, 1), (1, 2), (0, 2))
                rho = [spearman(x[:, a], x[:, b]) for a, b in pairs]
                shared = [len(set(np.argsort(-x[:, a], kind="stable")[:10]) & set(np.argsort(-x[:, b], kind="stable")[:10])) for a, b in pairs]
                summary["limit_rank_correlation"][f"{n} cells, {label}, {stage_label}"] = rho
                print(f"| {n} | {label} | {stage_label} | {rho[0]:+.2f} | {rho[1]:+.2f} | {rho[2]:+.2f} | {shared[0]} of 10 | {shared[1]} of 10 | {shared[2]} of 10 |")
    print("\nLargest movers between 64 and 128, by rank of late pairs added to the five existing (rank 1 is best):\n")
    for n in (8, 9):
        at = np.flatnonzero(size == n)
        r = np.stack([ranks(score[at, l]) for l in range(3)], axis=1) + 1
        movers = np.argsort(-(np.abs(r[:, 1] - r[:, 2])), kind="stable")[:5]
        print(f"{n} cells (of {len(at)}): " + "; ".join(f"{name(at[i])} ({shapes[at[i]]['family']}) rank {int(r[i, 0])} at 32, {int(r[i, 1])} at 64, {int(r[i, 2])} at 128" for i in movers))
        best = [int(np.argmin(r[:, l])) for l in range(3)]
        print(f"    the leader at each limit: " + "; ".join(f"{LIMITS[l]}: {name(at[best[l]])} (rank {int(r[best[l], 0])}, {int(r[best[l], 1])}, {int(r[best[l], 2])} at 32, 64, 128)" for l in range(3)))

    print("\n## Length: the best eight-cell shapes and the nine-cell shapes that contain them (late pairs added to the five existing; reference player, selection half)\n")
    eight, nine = np.flatnonzero(size == 8), np.flatnonzero(size == 9)
    images = lambda cells: {frozenset(s[c] for c in cells) for s in spec["symmetries"]}
    nine_sets = [images(shapes[j]["cells"]) for j in nine]
    inside = np.array([[any(frozenset(shapes[i]["cells"]) <= big for big in nine_sets[b]) for b in range(len(nine))] for i in eight])
    summary["length"] = {}
    for l in range(3):
        best_extension = np.array([score[nine[inside[a]], l].max() for a in range(len(eight))])
        rho = spearman(score[eight, l], best_extension)
        top8, top9 = eight[int(np.argmax(score[eight, l]))], nine[int(np.argmax(score[nine, l]))]
        contained = bool(inside[list(eight).index(top8), list(nine).index(top9)])
        rank_of_top8_in_top9 = min(int(ranks(score[eight, l])[a]) + 1 for a in range(len(eight)) if inside[a, list(nine).index(top9)])
        summary["length"][str(LIMITS[l])] = {"rank_correlation": rho, "best_nine_contains_best_eight": contained, "best_rank_of_an_eight_inside_the_best_nine": rank_of_top8_in_top9}
        print(f"limit {LIMITS[l]}: rank correlation between an eight-cell shape's score and its best nine-cell extension's {rho:+.2f}; the best nine ({name(top9)}) "
              f"{'contains' if contained else 'does not contain'} the best eight ({name(top8)}); the best-ranked eight inside the best nine is rank {rank_of_top8_in_top9} of {len(eight)}")

    print("\n## Families: mean late pairs added to the five existing, by family and limit (reference player, selection half)\n")
    print("| Cells | Family | Shapes | 32 | 64 | 128 | Best at 64 | Best at 128 |\n|---|---|---:|---:|---:|---:|---|---|")
    for n in (8, 9):
        for fam in sorted({s["family"] for s in shapes if s["size"] == n}):
            at = np.array([i for i, s in enumerate(shapes) if s["size"] == n and s["family"] == fam])
            b64, b128 = at[int(np.argmax(score[at, 1]))], at[int(np.argmax(score[at, 2]))]
            print(f"| {n} | {fam} | {len(at)} | " + " | ".join(f"{100 * score[at, l].mean():.2f}%" for l in range(3)) + f" | {name(b64)} {100 * score[b64, 1]:.2f}% | {name(b128)} {100 * score[b128, 2]:.2f}% |")

    print("\n## Complementarity: the leader for each collection, by size and limit (late pairs added; reference player, selection half)\n")
    print("| Collection | " + " | ".join(f"{n} cells to {t}" for n in (8, 9) for t in LIMITS) + " |\n|---|" + "---|" * 6)
    summary["leaders_by_collection"] = {}
    for c in collections:
        sc = late(ref[0], gain(c))
        cells = []
        for n in (8, 9):
            at = np.flatnonzero(size == n)
            for l in range(3):
                i = at[int(np.argmax(sc[at, l]))]
                cells.append(f"{name(i)} {100 * sc[i, l]:.2f}%")
                summary["leaders_by_collection"][f"{c}: {n} cells to {LIMITS[l]}"] = {"cells": shapes[i]["cells"], "score": float(sc[i, l])}
        print(f"| {c} | " + " | ".join(cells) + " |")

    print("\n## What each existing table adds to the other four (late; reference player, selection half then confirmation half)\n")
    print("| Table | Pairs added to the other four | Moves told apart beyond the other four | Boards where it is the only small-tile table read |\n|---|---:|---:|---:|")
    for i, s in enumerate(shapes):
        if s["existing"]:
            l = 2 if s["size"] == 8 else 1
            c = "less " + s["existing"]
            print(f"| {s['existing']} | " + ", ".join(f"{100 * late(ref[h], gain(c))[i, l]:.2f}%" for h in range(2)) + " | " + ", ".join(f"{100 * late(ref[h], told(c))[i, l]:.2f}%" for h in range(2))
                  + " | " + ", ".join(f"{100 * late(ref[h], 5 + 4 * collections.index(c))[i, l]:.2f}%" for h in range(2)) + " |")

    print("\n## Stability of the ranking (late pairs added to the five existing)\n")
    print("| Cells | Limit | Selection against confirmation half | Reference player against Split512 alone | Against the control at 1M | Against natural weighting of the parts |\n|---|---:|---:|---:|---:|---:|")
    other = {g: late(staged(g, 0), gain(FIVE)) for g in (1, 3)}
    nat = natural(gain(FIVE))
    for n in (8, 9):
        at = np.flatnonzero(size == n)
        for l in range(3):
            print(f"| {n} | {LIMITS[l]} | {spearman(score[at, l], late(ref[1], gain(FIVE))[at, l]):+.3f} | {spearman(score[at, l], other[1][at, l]):+.3f} | {spearman(score[at, l], other[3][at, l]):+.3f} | {spearman(score[at, l], nat[at, l]):+.3f} |")
    json.dump(summary, open(DATA + "j2-summary.json", "w"))
