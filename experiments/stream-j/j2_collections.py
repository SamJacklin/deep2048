"""Stream J, J2.4 for J6: collections of small-tile tables built one table at a time from the coverage measure, on
the reference player's boards (j1_data.py's, as the small-tile tables read them). From a starting collection, each
step adds the connected shape and tile limit that adds most late cell pairs to what the collection already holds
(pairs of working-region cells, those holding 128 or less, that an active placement holds together; late is the
plain mean over the four stages from the 8192 on). The pick is made on the selection half of the games and read
again on the confirmation half.
    P1  the two eights and the two strip-and-a-cell nines, plus two eight-cell tables to 128
    P2  the three nines, plus one nine-cell table to 64
    P3  one eight and the three nines, plus one eight-cell table to 128 (each eight replaced in turn)
    P4  the five existing, plus one eight-cell table to 128
    P5  the five existing, plus one nine-cell table to 64
    P6  from no small-tile table, any size and limit, by pairs added per million weights, to the present 154.6M
Coverage screens candidates; it does not show that any of them plays better.
From the repository root:    uv run python experiments/stream-j/j2_collections.py
Writes experiments/stream-j/data/j2-collections.json."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from j2_coverage import DATA, EXISTING, LIMITS, STAGES, Reader, differing, eligible, merged, pair_masks

PRESENT = 2 * 8 ** 8 + 3 * 7 ** 9
weights_of = lambda size, limit: (limit + 1) ** size
label = lambda cells, limit: "-".join(map(str, cells)) + f"@{1 << limit}"


def diagram(cells):
    return ["".join(" #" if 4 * r + c in cells else " ." for c in range(4)) for r in range(4)]


if __name__ == "__main__":
    spec = json.load(open(DATA + "j2-shapes.json"))
    symmetries, shapes = spec["symmetries"], spec["shapes"]
    z, d = np.load(DATA + "j1-boards.npz"), np.load(DATA + "j1-decisions.npz")
    keep = (d["best"] != 0) & (z["source"] <= 1)
    best, second = d["best"][keep], d["second"][keep]
    half, part = z["half"][keep].astype(np.int64), z["part"][keep].astype(np.int64)
    rows = len(best)
    m, n, differ = np.zeros((rows, 3), np.uint16), np.zeros((rows, 3), np.uint16), np.zeros(rows, np.uint16)
    eligible(best, m); eligible(second, n); differing(best, second, differ)
    decided = second != 0
    low, high = pair_masks()
    region_low, region_high = low[m[:, 2]], high[m[:, 2]]
    region_pairs = np.maximum(np.bitwise_count(region_low) + np.bitwise_count(region_high), 1).astype(float)
    placements = lambda cells: [sum(1 << s[c] for c in cells) for s in symmetries]
    reader = lambda cells, limit: Reader(placements(cells), m[:, limit - 5], n[:, limit - 5], differ, low, high)

    # a row's weight in a stage's figure: its part's share of the stage's boards as the greedy reference player played them
    played = z["totals"][0].astype(float)
    stage_of_part = np.zeros(11, np.int64)
    for k, parts in enumerate(STAGES.values()):
        stage_of_part[list(parts)] = k
    stage = stage_of_part[part]
    w = np.zeros((2, 5, rows))
    w_decided = np.zeros((2, 5, rows))
    for h in range(2):
        for k, parts in enumerate(STAGES.values()):
            total = sum(played[h, p] for p in parts)
            for p in parts:
                at = (half == h) & (part == p)
                w[h, k, at] = played[h, p] / total / max(at.sum(), 1)
                both = at & decided
                w_decided[h, k, both] = played[h, p] / total / max(both.sum(), 1)
    late = lambda x, h, by=w: float(sum(by[h, k] @ x for k in (1, 2, 3, 4)) / 4)
    held = lambda r: (np.bitwise_count(r.low & region_low) + np.bitwise_count(r.high & region_high)) / region_pairs
    gain = lambda r, col: (np.bitwise_count(r.low & ~col.low & region_low) + np.bitwise_count(r.high & ~col.high & region_high)) / region_pairs

    def describe(col):
        return {"pairs held, late": [late(held(col), h) for h in range(2)], "pairs held by stage": [[float(w[0, k] @ held(col)) for k in range(5)]],
                "moves told apart, late": [late((col.apart & decided).astype(float), h, w_decided) for h in range(2)]}

    def build(name, start, steps, allowed, per_weight=False, budget=None):
        """Greedy additions to `start` (a list of (cells, exponent limit)) from the shapes and limits `allowed` admits."""
        members = list(start)
        col = merged([reader(c, l) for c, l in members], rows)
        used = sum(weights_of(len(c), l) for c, l in members)
        print(f"\n{name}\nstart: {', '.join(label(c, l) for c, l in members) or 'no small-tile table'}: {used:,} small-tile weights, "
              f"{100 * late(held(col), 0):.2f}% of late cell pairs held (confirmation half {100 * late(held(col), 1):.2f}%), "
              f"{100 * late((col.apart & decided).astype(float), 0, w_decided):.2f}% of late decisions' two best moves told apart")
        print("| Step | Table added | Family | Weights | Late pairs added (selection, confirmation) | Per million weights | Pairs held after | Moves told apart after | Small-tile weights after | Next best |\n|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        record = {"start": [label(c, l) for c, l in members], "start_weights": used, "start_described": describe(col), "steps": []}
        for step in range(steps):
            scored = []
            for s, shape in enumerate(shapes):
                for limit in LIMITS:
                    cells = tuple(shape["cells"])
                    size = weights_of(len(cells), limit)
                    if not allowed(len(cells), limit) or (cells, limit) in members or (budget and used + size > budget):
                        continue
                    r = reader(cells, limit)
                    g = gain(r, col)
                    scored.append((late(g, 0) / (size / 1e6 if per_weight else 1), late(g, 0), late(g, 1), s, limit))
            if not scored:
                break
            scored.sort(reverse=True)
            _, g0, g1, s, limit = scored[0]
            cells = tuple(shapes[s]["cells"])
            members.append((cells, limit))
            col = merged([col, reader(cells, limit)], rows)
            used += weights_of(len(cells), limit)
            nexts = "; ".join(f"{label(tuple(shapes[t]['cells']), l)} {100 * a:.2f}%" for _, a, _, t, l in scored[1:4])
            print(f"| {step + 1} | {label(cells, limit)} | {shapes[s]['family']} | {weights_of(len(cells), limit):,} | {100 * g0:.2f}%, {100 * g1:.2f}% | {100 * g0 / (weights_of(len(cells), limit) / 1e6):.3f}% | "
                  f"{100 * late(held(col), 0):.2f}% | {100 * late((col.apart & decided).astype(float), 0, w_decided):.2f}% | {used:,} | {nexts} |", flush=True)
            record["steps"].append({"table": label(cells, limit), "cells": list(cells), "limit": 1 << limit, "family": shapes[s]["family"], "weights": weights_of(len(cells), limit),
                                    "pairs_added": [g0, g1], "described": describe(col), "small_tile_weights": used,
                                    "next": [{"table": label(tuple(shapes[t]["cells"]), l), "pairs_added": a} for _, a, _, t, l in scored[1:6]]})
        for row in zip(*[diagram(c) for c, _ in members[len(start):]]):
            print("    " + "    ".join(row))
        return record

    began = time.perf_counter()
    E = {name: (tuple(cells), limit) for name, (cells, limit) in EXISTING.items()}
    five = [E[k] for k in ("E8-A", "E8-B", "N9-A", "N9-B", "N9-C")]
    col = merged([reader(c, l) for c, l in five], rows)
    print(f"{rows:,} boards of the reference player. The five existing tables: {PRESENT:,} weights, {100 * late(held(col), 0):.2f}% of late cell pairs held "
          f"(confirmation half {100 * late(held(col), 1):.2f}%), {100 * late((col.apart & decided).astype(float), 0, w_decided):.2f}% of late decisions' two best moves told apart")
    eight128, nine64 = (lambda size, limit: size == 8 and limit == 7), (lambda size, limit: size == 9 and limit == 6)
    out = {"present": {"weights": PRESENT, **describe(col)}}
    out["P1"] = build("P1: N9-C replaced by two eight-cell tables to 128 (8x6 + 4x8 + 2x9, 282,033,806 weights)", [E["E8-A"], E["E8-B"], E["N9-A"], E["N9-B"]], 2, eight128)
    out["P2"] = build("P2: both eights replaced by one nine-cell table to 64 (8x6 + 4x9, 295,632,156 weights)", [E["N9-A"], E["N9-B"], E["N9-C"]], 1, nine64)
    out["P3, E8-B replaced"] = build("P3: the central eight's geometry replaced (8x6 + 2x8 + 3x9, 288,832,981 weights)", [E["E8-A"], E["N9-A"], E["N9-B"], E["N9-C"]], 1, eight128)
    out["P3, E8-A replaced"] = build("P3: the outer eight's geometry replaced (8x6 + 2x8 + 3x9, 288,832,981 weights)", [E["E8-B"], E["N9-A"], E["N9-B"], E["N9-C"]], 1, eight128)
    out["P4"] = build("P4: one eight-cell table to 128 added (8x6 + 3x8 + 3x9, 305,610,197 weights)", five, 1, eight128)
    out["P5"] = build("P5: one nine-cell table to 64 added (8x6 + 2x8 + 4x9, 329,186,588 weights)", five, 1, nine64)
    out["P6, by pairs"] = build("P6: from no small-tile table, any size and limit, by pairs added, within the present small-tile weights", [], 8, lambda size, limit: True, budget=PRESENT)
    out["P6, by pairs per weight"] = build("P6: from no small-tile table, any size and limit, by pairs added per million weights, within the present small-tile weights", [], 10,
                                           lambda size, limit: True, per_weight=True, budget=PRESENT)
    json.dump(out, open(DATA + "j2-collections.json", "w"), indent=1)
    print(f"\n{time.perf_counter() - began:,.0f} s")
