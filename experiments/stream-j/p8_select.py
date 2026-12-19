"""Stream J, P8's third eight-cell table: chosen by the coverage measure before P8 trains. P7 is R5 (the outer eight,
N9-A, N9-B) plus geometry A's and B's eights to 128. Every connected eight-cell shape read to 128 is scored by the
late cell pairs it adds to P7's collection (pairs of working-region cells, those holding 128 or less, that an active
placement holds together; late is the plain mean over the four stages from the 8192 on), on the selection half of the
reference player's boards, and read again on the confirmation half. A shape whose placements are those of a table
already in P7, or of the central eight (E8-B), is left out: with E8-B, P8 would be P1.
Coverage screens a candidate; it does not show that it plays better (in J5 it ranked the tile limit correctly and
the shapes wrongly).
From the repository root:    uv run python experiments/stream-j/p8_select.py
Writes experiments/stream-j/data/p8-select.json."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from j2_coverage import DATA, EXISTING, STAGES, Reader, differing, eligible, merged, pair_masks

A8, B8 = (0, 1, 2, 4, 5, 6, 9, 10), (0, 1, 5, 6, 7, 9, 10, 11)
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

    played = z["totals"][0].astype(float)
    stage_of_part = np.zeros(11, np.int64)
    for k, parts in enumerate(STAGES.values()):
        stage_of_part[list(parts)] = k
    w, w_decided = np.zeros((2, 5, rows)), np.zeros((2, 5, rows))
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
    apart = lambda col, h: late((col.apart & decided).astype(float), h, w_decided)

    p7 = [EXISTING["E8-A"], EXISTING["N9-A"], EXISTING["N9-B"], (A8, 7), (B8, 7)]
    col = merged([reader(c, l) for c, l in p7], rows)
    excluded = {frozenset(placements(c)): name for name, (c, l) in [("E8-A", EXISTING["E8-A"]), ("E8-B", EXISTING["E8-B"]), ("A8", (A8, 7)), ("B8", (B8, 7))]}
    print(f"{rows:,} boards of the reference player. P7's small-tile tables ({', '.join(label(c, l) for c, l in p7)}) hold {100 * late(held(col), 0):.2f}% of late cell pairs "
          f"(confirmation half {100 * late(held(col), 1):.2f}%) and tell apart {100 * apart(col, 0):.2f}% of late decisions' two best moves\n")
    scored = []
    for shape in shapes:
        cells = tuple(shape["cells"])
        if len(cells) != 8:
            continue
        r = reader(cells, 7)
        g = gain(r, col)
        after = merged([col, r], rows)
        scored.append({"table": label(cells, 7), "cells": list(cells), "family": shape["family"], "excluded": excluded.get(frozenset(placements(cells))),
                       "pairs_added": [late(g, 0), late(g, 1)], "pairs_held_after": [late(held(after), 0), late(held(after), 1)], "moves_told_apart_after": apart(after, 0)})
    scored.sort(key=lambda x: -x["pairs_added"][0])
    print("| Rank | Eight-cell shape to 128 | Family | Late pairs added: selection, confirmation | Pairs held after | Moves told apart after | Note |\n|---:|---|---|---:|---:|---:|---|")
    for k, x in enumerate(scored[:12] + [x for x in scored[12:] if x["excluded"]]):
        rank = scored.index(x) + 1
        print(f"| {rank} | {x['table']} | {x['family']} | {100 * x['pairs_added'][0]:.2f}%, {100 * x['pairs_added'][1]:.2f}% | {100 * x['pairs_held_after'][0]:.2f}% | "
              f"{100 * x['moves_told_apart_after']:.2f}% | {'left out: the same table as ' + x['excluded'] if x['excluded'] else ''} |")
    chosen = next(x for x in scored if not x["excluded"])
    confirmed = sorted((x for x in scored if not x["excluded"]), key=lambda x: -x["pairs_added"][1])[0]
    print(f"\nchosen: {chosen['table']} ({chosen['family']}), adding {100 * chosen['pairs_added'][0]:.2f}% of late cell pairs on the selection half and "
          f"{100 * chosen['pairs_added'][1]:.2f}% on the confirmation half; the confirmation half's own first choice is {confirmed['table']}")
    for row in zip(*[diagram(c) for c in (A8, B8, tuple(chosen["cells"]))]):
        print("    " + "    ".join(row))
    print("    A8           B8           chosen")
    json.dump({"p7": [label(c, l) for c, l in p7], "ranking": scored, "chosen": chosen, "confirmation_first": confirmed["table"]}, open(DATA + "p8-select.json", "w"), indent=1)
