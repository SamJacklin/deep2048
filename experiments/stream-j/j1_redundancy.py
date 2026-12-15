"""Stream J, J1.4: how the eight-cell and nine-cell tables overlap in what they are read for, placement by placement,
on the chosen afterstates of j1_data.py's boards as the small-tile tables read them (the reference player's boards,
selection half, with the confirmation half beside it).

A placement is one of a table's eight symmetric images. The outer eight-cell table's placement k lies inside
placement k of both strip-and-a-cell nine-cell tables (N9-A and N9-B), so those are compared placement for placement:
    E8-A active with N9-A (or N9-B) active on the same cells, and without it, and why not: a 128 among the eight
    shared cells, a tile above 64 in the ninth cell, or both
The central eight-cell table lies inside no nine-cell table, so it is compared board by board, as the families are:
    boards where an eight-cell table is read and no nine-cell one, the reverse, both, neither
    boards where each table is the only small-tile table read
    active eight-cell placements that hold a 128, which a limit of 64 would not read
From the repository root:    uv run python experiments/stream-j/j1_redundancy.py
Writes experiments/stream-j/data/j1-redundancy.json."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from j2_coverage import DATA, EXISTING, eligible

if __name__ == "__main__":
    symmetries = json.load(open(DATA + "j2-shapes.json"))["symmetries"]
    z, d = np.load(DATA + "j1-boards.npz"), np.load(DATA + "j1-decisions.npz")
    parts = [str(p) for p in z["parts"]]
    keep = (d["best"] != 0) & (z["source"] <= 1)
    best, half, part = d["best"][keep], z["half"][keep], z["part"][keep].astype(np.int64)
    m = np.zeros((len(best), 3), np.uint16)
    eligible(best, m)
    m64, m128 = m[:, 1], m[:, 2]
    mask = lambda cells, s: sum(1 << s[c] for c in cells)
    on = {}  # table -> (8, rows) active placements
    for name, (cells, limit) in EXISTING.items():
        on[name] = np.array([(m[:, limit - 5] & mask(cells, s)) == mask(cells, s) for s in symmetries])
    strip_small = np.array([(m64 & mask(range(8), s)) == mask(range(8), s) for s in symmetries])  # the eight shared cells hold nothing above 64
    ninth = {"N9-A": np.array([(m64 >> s[8]) & 1 == 1 for s in symmetries]), "N9-B": np.array([(m64 >> s[9]) & 1 == 1 for s in symmetries])}
    any_of = {name: a.any(0) for name, a in on.items()}
    eight, nine = any_of["E8-A"] | any_of["E8-B"], any_of["N9-A"] | any_of["N9-B"] | any_of["N9-C"]
    result = {"parts": parts, "halves": {}}
    for h, label in enumerate(("selection half", "confirmation half")):
        rows = []
        print(f"\n### {label}: the reference player's boards (greedy and depth 3)\n")
        print("Outer eight-cell table (E8-A), placement for placement with the nine-cell tables that contain it. Shares are of E8-A's active placements.\n")
        print("| Part of the game | Boards | E8-A placements active a board | Holding a 128 | N9-A active too | N9-A not: a 128 in the eight | N9-A not: ninth cell above 64 | N9-A not: both | N9-B active too | N9-B not: a 128 in the eight | N9-B not: ninth cell above 64 | N9-B not: both | Neither nine active |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p, name in enumerate(parts):
            at = (half == h) & (part == p)
            if not at.any():
                continue
            e = on["E8-A"][:, at]
            n_e = max(int(e.sum()), 1)
            small = strip_small[:, at]
            row = {"part": name, "boards": int(at.sum()), "e8a_placements": float(e.sum() / at.sum()), "e8a_128": float((e & ~small).sum() / n_e)}
            cells = [f"{row['boards']:,}", f"{row['e8a_placements']:.2f}", f"{100 * row['e8a_128']:.1f}%"]
            for nine_name in ("N9-A", "N9-B"):
                ok = ninth[nine_name][:, at]
                both_on = (e & on[nine_name][:, at]).sum() / n_e
                only128, only9, both = (e & ~small & ok).sum() / n_e, (e & small & ~ok).sum() / n_e, (e & ~small & ~ok).sum() / n_e
                row[nine_name] = [float(both_on), float(only128), float(only9), float(both)]
                cells += [f"{100 * x:.1f}%" for x in (both_on, only128, only9, both)]
            row["neither_nine"] = float((e & ~on["N9-A"][:, at] & ~on["N9-B"][:, at]).sum() / n_e)
            cells.append(f"{100 * row['neither_nine']:.1f}%")
            rows.append(row)
            print(f"| {name} | " + " | ".join(cells) + " |")
        print("\nBoard by board: which families are read, and how often each table is the only small-tile table read.\n")
        print("| Part of the game | Eight and nine both | Eight only | Nine only | Neither | E8-A any | E8-B any | E8-B placements holding a 128 | N9-A any | N9-B any | N9-C any | Only E8-A | Only E8-B | E8-B and no nine | Only N9-A | Only N9-B | Only N9-C | N9-C and no eight |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p, name in enumerate(parts):
            at = (half == h) & (part == p)
            if not at.any():
                continue
            n = at.sum()
            share = lambda x: float(x[at].sum() / n)
            only = lambda t: share(any_of[t] & ~np.any([any_of[u] for u in any_of if u != t], axis=0))
            eb = on["E8-B"][:, at]
            central_small = np.array([(m64[at] & mask(range(4, 12), s)) == mask(range(4, 12), s) for s in symmetries])
            row = next(r for r in rows if r["part"] == name)
            row |= {"both": share(eight & nine), "eight_only": share(eight & ~nine), "nine_only": share(nine & ~eight), "neither": share(~eight & ~nine),
                    "any": {t: share(any_of[t]) for t in any_of}, "only": {t: only(t) for t in any_of}, "e8b_no_nine": share(any_of["E8-B"] & ~nine),
                    "n9c_no_eight": share(any_of["N9-C"] & ~eight), "e8b_128": float((eb & ~central_small).sum() / max(int(eb.sum()), 1))}
            pc = lambda x: f"{100 * x:.1f}%"
            print(f"| {name} | {pc(row['both'])} | {pc(row['eight_only'])} | {pc(row['nine_only'])} | {pc(row['neither'])} | {pc(row['any']['E8-A'])} | {pc(row['any']['E8-B'])} | {pc(row['e8b_128'])} | "
                  f"{pc(row['any']['N9-A'])} | {pc(row['any']['N9-B'])} | {pc(row['any']['N9-C'])} | {pc(row['only']['E8-A'])} | {pc(row['only']['E8-B'])} | {pc(row['e8b_no_nine'])} | {pc(row['only']['N9-A'])} | "
                  f"{pc(row['only']['N9-B'])} | {pc(row['only']['N9-C'])} | {pc(row['n9c_no_eight'])} |")
        result["halves"][label] = rows
    json.dump(result, open(DATA + "j1-redundancy.json", "w"))
