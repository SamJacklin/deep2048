"""Stream J, J5.2: the factorial's two geometries, chosen by rules fixed before any factorial arm trains, from
j2_coverage.py's measurements on the reference player's boards (selection half; the confirmation half is printed
beside it and must agree).

The background is the current architecture less N9-C (REMOVED below, chosen in J1), so a shape's score at a limit is
the late-stage share of pairs of working-region cells it adds to that background's small-tile tables (E8-A, E8-B,
N9-A, N9-B): the collection `less N9-C`.
    Geometry A  nine cells: the removed table's own shape. Eight cells: the connected eight-cell subset of that
                exact shape with the highest mean score over the limits 64 and 128.
    Geometry B  an eight-cell shape and a nine-cell shape that contains it, neither an existing table's shape nor a
                subset of geometry A's nine cells: the pair with the highest mean, over the four factorial cells (8 or
                9 cells, to 64 or 128), of its score as a share of the best score any shape of that size reaches at
                that limit. Each cell counts the same, so no one limit picks the geometry.
From the repository root:    uv run python experiments/stream-j/j5_select.py
Writes experiments/stream-j/choices.sh, which arms.sh reads."""
import json, sys
import numpy as np
sys.path.insert(0, "experiments/stream-j")
from j2_report import DATA, LATE, diagram

REMOVED = "N9-C"
EXISTING = {"E8-A": (0, 1, 2, 3, 4, 5, 6, 7), "E8-B": (4, 5, 6, 7, 8, 9, 10, 11), "N9-A": (0, 1, 2, 3, 4, 5, 6, 7, 8), "N9-B": (0, 1, 2, 3, 4, 5, 6, 7, 9), "N9-C": (0, 1, 2, 4, 5, 6, 8, 9, 10)}

if __name__ == "__main__":
    spec = json.load(open(DATA + "j2-shapes.json"))
    shapes, symmetries = spec["shapes"], spec["symmetries"]
    z = np.load(DATA + "j2-coverage.npz")
    m, totals, collections = z["metrics"], z["totals"], [str(c) for c in z["collections"]]
    metric = 7 + 4 * collections.index("less " + REMOVED)
    stage_parts = ((0, 1), (2,), (3, 4, 5, 6), (7, 8, 9), (10,))

    def score(half):
        f = totals[0][half].astype(float)
        staged = np.stack([sum(f[p] * m[:, :, 0, half, p, metric] for p in ps) / sum(f[p] for p in ps) for ps in stage_parts], axis=2)
        return staged[:, :, LATE].mean(2)  # [shape, limit 32/64/128]

    s0, s1 = score(0), score(1)
    size = np.array([s["size"] for s in shapes])
    images = lambda cells: [frozenset(sym[c] for c in cells) for sym in symmetries]
    name = lambda i: "-".join(map(str, shapes[i]["cells"]))
    square = frozenset(EXISTING[REMOVED])

    def placed_in(i, big):
        """The shape's image that lies inside the cells `big`, as sorted cells, or None."""
        fits = [sorted(img) for img in images(shapes[i]["cells"]) if img <= big]
        return min(fits) if fits else None

    print(f"Background: 8x6 + E8-A + E8-B + N9-A + N9-B (the current architecture less {REMOVED}). Scores are late pairs added to it, selection half then confirmation half.\n")
    print(f"Geometry A, nine cells: {REMOVED} {'-'.join(map(str, EXISTING[REMOVED]))}. Its connected eight-cell subsets:\n")
    print("| Eight cells (inside the square) | Cell left out | To 64 | To 128 | Mean of the two |\n|---|---:|---:|---:|---:|")
    subs = [(i, placed_in(i, square)) for i in np.flatnonzero(size == 8) if placed_in(i, square)]
    rows = sorted(subs, key=lambda r: -(s0[r[0], 1] + s0[r[0], 2]))
    for i, cells in rows:
        print(f"| {'-'.join(map(str, cells))} | {(set(square) - set(cells)).pop()} | {100 * s0[i, 1]:.2f}%, {100 * s1[i, 1]:.2f}% | {100 * s0[i, 2]:.2f}%, {100 * s1[i, 2]:.2f}% | "
              f"{50 * (s0[i, 1] + s0[i, 2]):.2f}%, {50 * (s1[i, 1] + s1[i, 2]):.2f}% |")
    a8 = rows[0][1]
    assert max(subs, key=lambda r: s1[r[0], 1] + s1[r[0], 2])[1] == a8, "the confirmation half picks another subset"

    existing = {frozenset(c) for cells in EXISTING.values() for c in images(cells)}
    allowed = lambda i: not any(img in existing or img <= square for img in images(shapes[i]["cells"]))
    eight, nine = [i for i in np.flatnonzero(size == 8) if allowed(i)], [i for i in np.flatnonzero(size == 9) if allowed(i)]
    best = {(n, l): max(s[i, l] for i in np.flatnonzero(size == n)) for n in (8, 9) for l in (1, 2) for s in (s0,)}
    best1 = {(n, l): max(s1[i, l] for i in np.flatnonzero(size == n)) for n in (8, 9) for l in (1, 2)}
    pairs = []
    for i in eight:
        small = frozenset(shapes[i]["cells"])
        for j in nine:
            fits = [sorted(img) for img in images(shapes[j]["cells"]) if small <= img]
            if fits:
                rel = lambda s, b: np.mean([s[i, 1] / b[8, 1], s[i, 2] / b[8, 2], s[j, 1] / b[9, 1], s[j, 2] / b[9, 2]])
                pairs.append((rel(s0, best), rel(s1, best1), i, j, min(fits)))
    pairs.sort(key=lambda p: -p[0])
    print(f"\nGeometry B: {len(pairs):,} nested pairs of {len(eight)} eight-cell and {len(nine)} nine-cell shapes allowed. The leaders:\n")
    print("| Eight cells | Family | Nine cells | Family | Mean share of the best score, four cells | 8 to 64 | 8 to 128 | 9 to 64 | 9 to 128 |\n|---|---|---|---|---:|---:|---:|---:|---:|")
    for rel0, rel1, i, j, cells9 in pairs[:8]:
        both = lambda k, l: f"{100 * s0[k, l]:.2f}%, {100 * s1[k, l]:.2f}%"
        print(f"| {name(i)} | {shapes[i]['family']} | {'-'.join(map(str, cells9))} | {shapes[j]['family']} | {100 * rel0:.1f}%, {100 * rel1:.1f}% | {both(i, 1)} | {both(i, 2)} | {both(j, 1)} | {both(j, 2)} |")
    _, _, i, j, b9 = pairs[0]
    b8 = shapes[i]["cells"]
    assert max(pairs, key=lambda p: p[1])[2:4] == (i, j), "the confirmation half picks another pair"
    print(f"\nChosen. A: eight cells {'-'.join(map(str, a8))}, nine cells {'-'.join(map(str, EXISTING[REMOVED]))}. B: eight cells {'-'.join(map(str, b8))} ({shapes[i]['family']}), "
          f"nine cells {'-'.join(map(str, b9))} ({shapes[j]['family']}). The confirmation half picks the same subset and the same pair.\n")
    labels = ("A, 8 cells", "A, 9 cells", "B, 8 cells", "B, 9 cells")
    grids = [diagram(c) for c in (a8, EXISTING[REMOVED], b8, b9)]
    print("    " + "   ".join(f"{l:<10}" for l in labels))
    for r in range(4):
        print("    " + "   ".join(f"{g[r]:<10}" for g in grids))
    kept = [n for n in ("N9-A", "N9-B", "N9-C") if n != REMOVED]
    with open("experiments/stream-j/choices.sh", "w") as f:
        f.write(f"# Stream J's choices, written by j5_select.py from the J1 and J2 measurements before any factorial arm trained.\n# The nine-cell table removed for R1 and the factorial's background: {REMOVED}\n")
        f.write("BACKGROUND=" + ",".join("-".join(map(str, EXISTING[n])) + "@64" for n in kept) + "\n")
        f.write(f"A8={'-'.join(map(str, a8))}; A9={'-'.join(map(str, EXISTING[REMOVED]))}\nB8={'-'.join(map(str, b8))}; B9={'-'.join(map(str, b9))}\n")
