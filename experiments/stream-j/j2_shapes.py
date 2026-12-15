"""Stream J, J2.1: every orthogonally connected set of 8 or 9 cells of the 4x4 board, one of each class under the
board's eight rotations and reflections (a shape moved to another place is another shape unless a symmetry takes one
to the other). Found by growing shapes cell by cell, and again by testing all 12,870 and 11,440 subsets with a flood
fill and numpy's own rotations: the two must agree. Each shape is given a family for reading the rankings by.
From the repository root:    uv run python experiments/stream-j/j2_shapes.py
Writes experiments/stream-j/data/j2-shapes.json."""
import itertools, json, sys
import numpy as np

NEIGHBOURS = [[n for n in (c - 4, c + 4, c - 1 if c % 4 else -1, c + 1 if c % 4 < 3 else -1) if 0 <= n < 16] for c in range(16)]
# the eight symmetries as maps of cells: (row, column) turned and flipped
SYMMETRIES = [[4 * r + c for r, c in (f(q // 4, q % 4) for q in range(16))] for f in (
    lambda r, c: (r, c), lambda r, c: (c, 3 - r), lambda r, c: (3 - r, 3 - c), lambda r, c: (3 - c, r),
    lambda r, c: (r, 3 - c), lambda r, c: (3 - r, c), lambda r, c: (c, r), lambda r, c: (3 - c, 3 - r))]
EXISTING = {(0, 1, 2, 3, 4, 5, 6, 7): "E8-A", (4, 5, 6, 7, 8, 9, 10, 11): "E8-B", (0, 1, 2, 3, 4, 5, 6, 7, 8): "N9-A", (0, 1, 2, 3, 4, 5, 6, 7, 9): "N9-B", (0, 1, 2, 4, 5, 6, 8, 9, 10): "N9-C"}


def mask(cells):
    return sum(1 << c for c in cells)


def cells_of(m):
    return tuple(c for c in range(16) if m >> c & 1)


def images(m):
    """The eight symmetric images of a set of cells, as masks."""
    return [mask(s[c] for c in cells_of(m)) for s in SYMMETRIES]


def canonical(m):
    return min(images(m))


def grown(size):
    """Connected sets of `size` cells, by adding a neighbouring cell to every smaller one."""
    level = {1 << c for c in range(16)}
    for _ in range(size - 1):
        level = {m | 1 << n for m in level for c in cells_of(m) for n in NEIGHBOURS[c] if not m >> n & 1}
    return level


def slow(size):
    """The same by brute force: every subset, a flood fill, and numpy's rotations and transpose for the class."""
    classes = set()
    count = 0
    for cells in itertools.combinations(range(16), size):
        grid = np.zeros((4, 4), bool)
        grid.reshape(16)[list(cells)] = True
        seen, stack = {cells[0]}, [cells[0]]
        while stack:
            q = stack.pop()
            r, c = divmod(q, 4)
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= rr < 4 and 0 <= cc < 4 and grid[rr, cc] and 4 * rr + cc not in seen:
                    seen.add(4 * rr + cc)
                    stack.append(4 * rr + cc)
        if len(seen) == size:
            count += 1
            classes.add(min(int((np.rot90(g, k).reshape(16) * (1 << np.arange(16))).sum()) for g in (grid, grid.T) for k in range(4)))
    return count, classes


def family(m):
    """A name for the shape's kind, the first that fits."""
    cells = cells_of(m)
    grid = np.zeros((4, 4), bool)
    grid.reshape(16)[list(cells)] = True
    rows, cols = np.flatnonzero(grid.any(1)), np.flatnonzero(grid.any(0))
    box = grid[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    h, w = box.shape
    n = len(cells)
    if n == 8 and {h, w} == {2, 4}:
        return "strip"
    if (h, w) == (3, 3):
        return "square" if n == 9 else "square less a cell"
    if n == 9 and any(sub.all() for g in (box, box.T) for sub in ([g[i: i + 2] for i in range(g.shape[0] - 1)] if g.shape[1] == 4 else [])):
        return "strip and a cell"
    for g in (box, box[::-1], box[:, ::-1], box[::-1, ::-1]):
        # a rectangle less a rectangular corner
        for i in range(1, h):
            for j in range(1, w):
                notched = np.ones((h, w), bool)
                notched[:i, :j] = False
                if (g == notched).all():
                    return "L"
    for g in (box, box[:, ::-1], box.T, box.T[:, ::-1]):
        # each row one run of cells, both ends moving the same way down the rows, and not all the same
        ends = [(np.flatnonzero(r)[0], np.flatnonzero(r)[-1]) for r in g]
        if all(r[a: b + 1].all() and r.sum() == b - a + 1 for r, (a, b) in zip(g, ends)) and all(x[0] <= y[0] and x[1] <= y[1] for x, y in zip(ends, ends[1:])) and ends[0] != ends[-1]:
            band = all(abs(r - c) <= 1 for r, c in (divmod(q, 4) for q in cells)) or all(abs(r + c - 3) <= 1 for r, c in (divmod(q, 4) for q in cells))
            return "diagonal band" if band else "staircase"
    return "other"


if __name__ == "__main__":
    shapes = []
    for size in (8, 9):
        fast = grown(size)
        classes = {canonical(m) for m in fast}
        count, reference = slow(size)
        assert count == len(fast) and reference == classes, (count, len(fast), len(reference), len(classes))
        # a class is named by the image whose cells come first in reading order, as the existing tables are written
        named = sorted(min(cells_of(i) for i in images(m)) for m in classes)
        kinds = {}
        for cells in named:
            m = mask(cells)
            distinct = len(set(images(m)))
            kind = family(m)
            kinds[kind] = kinds.get(kind, 0) + 1
            shapes.append({"cells": list(cells), "size": size, "family": kind, "placements": distinct, "existing": EXISTING.get(cells) or next((EXISTING[cells_of(i)] for i in images(m) if cells_of(i) in EXISTING), None)})
        print(f"{size} cells: {len(fast):,} connected sets of {len(list(itertools.combinations(range(16), size))):,} subsets, {len(classes):,} classes under the eight symmetries; "
              f"the brute-force count and classes agree. By family: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
        print(f"    distinct placements a class: " + ", ".join(f"{d} for {sum(1 for s in shapes if s['size'] == size and s['placements'] == d)}" for d in (8, 4, 2, 1) if any(s['size'] == size and s['placements'] == d for s in shapes)))
    found = {s["existing"] for s in shapes if s["existing"]}
    assert found == set(EXISTING.values()), found
    print("the five existing small-tile shapes are among them: " + ", ".join(f"{s['existing']} {'-'.join(map(str, s['cells']))} ({s['family']})" for s in shapes if s["existing"]))
    json.dump({"symmetries": SYMMETRIES, "shapes": shapes}, open("experiments/stream-j/data/j2-shapes.json", "w"))
