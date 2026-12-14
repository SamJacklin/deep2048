"""Stream E, E3: compact whole-board features of a real board, in four families. Every one is a count, a distance or
a size, so the board's eight symmetries give the same numbers (checked by `uv run python experiments/stream-e/geometry.py`),
and none carries a tuned weight. A large tile is a 512 or more; a working cell is empty or holds less than 512."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb

LARGE = 9
FAMILIES = {
    "occupancy": ("large cells", "working cells", "empty cells", "largest working region", "working regions", "working cells outside the largest region",
                  "large regions", "largest tile in a corner", "large tiles on the edge", "empty cells beside a large tile"),
    "merges": ("adjacent equal pairs", "adjacent equal small pairs", "adjacent equal large pairs", "equal pairs in line across empty cells",
               "equal pairs in line with tiles between", "sizes held twice or more", "large sizes held twice or more", "legal moves",
               "working regions holding an adjacent equal pair"),
    "chain": ("links of the chain adjacent from the top", "sizes of the chain present to 512", "largest missing size below the top", "distance from the largest to the next size",
              "distance from the next size to the one after", "large tiles' bounding box less their number", "monotone rows and columns", "roughness between neighbours",
              "largest missing size from the top"),
    "inventory": tuple(f"tiles of {1 << e}" for e in range(1, 16)) + ("small-tile mass", "share of the lap done", "working cells x share of the lap done",
                                                                     "largest working region x share of the lap done", "empty cells x share of the lap done"),
}
NAMES = tuple(n for names in FAMILIES.values() for n in names)
SLICES, _k = {}, 0
for _family, _names in FAMILIES.items():
    SLICES[_family] = slice(_k, _k + len(_names))
    _k += len(_names)


@njit
def _regions(mask):
    """(number of 4-connected regions of the set cells, size of the largest, label of each cell or -1)."""
    label, count, largest = np.full(16, -1, np.int64), 0, 0
    stack = np.zeros(16, np.int64)
    for start in range(16):
        if not mask[start] or label[start] >= 0:
            continue
        size, top = 0, 0
        stack[0], label[start] = start, count
        while top >= 0:
            c = stack[top]
            top -= 1
            size += 1
            r, col = c // 4, c % 4
            for d in range(4):
                rr, cc = r + (d == 0) - (d == 1), col + (d == 2) - (d == 3)
                if 0 <= rr < 4 and 0 <= cc < 4 and mask[4 * rr + cc] and label[4 * rr + cc] < 0:
                    label[4 * rr + cc] = count
                    top += 1
                    stack[top] = 4 * rr + cc
        count += 1
        largest = max(largest, size)
    return count, largest, label


@njit
def _nearest(e, x, y):
    """The smallest distance in moves between a tile of 2**x and one of 2**y, 6 if either is missing."""
    best = 6
    for i in range(16):
        for j in range(16):
            if e[i] == x and e[j] == y:
                best = min(best, abs(i // 4 - j // 4) + abs(i % 4 - j % 4))
    return best


@njit
def features(board, out):
    """Write the board's features into out, in NAMES' order."""
    e = np.zeros(16, np.int64)
    for i in range(16):
        e[i] = bb.get_cell(board, i)
    top = e.max()
    large, working, empty = e >= LARGE, e < LARGE, e == 0
    k = 0
    # occupancy
    regions, largest, label = _regions(working)
    large_regions, _, _ = _regions(large)
    corner = top > 0 and (e[0] == top or e[3] == top or e[12] == top or e[15] == top)
    on_edge, beside = 0, 0
    for i in range(16):
        r, c = i // 4, i % 4
        if large[i] and (r == 0 or r == 3 or c == 0 or c == 3):
            on_edge += 1
        if empty[i]:
            near = False
            for d in range(4):
                rr, cc = r + (d == 0) - (d == 1), c + (d == 2) - (d == 3)
                if 0 <= rr < 4 and 0 <= cc < 4 and large[4 * rr + cc]:
                    near = True
            beside += near
    for v in (large.sum(), working.sum(), empty.sum(), largest, regions, working.sum() - largest, large_regions, int(corner), on_edge, beside):
        out[k] = v
        k += 1
    # merges
    pairs, small_pairs, large_pairs, open_pairs, blocked_pairs, rough = 0, 0, 0, 0, 0, 0
    region_has_pair = np.zeros(16, np.bool_)
    for i in range(16):
        r, c = i // 4, i % 4
        for d in range(2):
            rr, cc = r + (d == 0), c + (d == 1)
            if rr < 4 and cc < 4:
                j = 4 * rr + cc
                if e[i] > 0 and e[j] > 0:
                    rough += abs(e[i] - e[j])
                    if e[i] == e[j]:
                        pairs += 1
                        if e[i] < LARGE:
                            small_pairs += 1
                            region_has_pair[label[i]] = True
                        else:
                            large_pairs += 1
            if e[i] == 0:
                continue
            # every equal tile further along the line, past the neighbour
            between = int(rr < 4 and cc < 4 and e[4 * rr + cc] > 0)
            for step in range(2, 4):
                rr, cc = r + step * (d == 0), c + step * (d == 1)
                if rr >= 4 or cc >= 4:
                    break
                j = 4 * rr + cc
                if e[j] == e[i]:
                    if between == 0:
                        open_pairs += 1
                    else:
                        blocked_pairs += 1
                between += e[j] > 0
    counts = np.zeros(16, np.int64)
    for i in range(16):
        counts[e[i]] += 1
    twice, large_twice = 0, 0
    for x in range(1, 16):
        twice += counts[x] >= 2
        large_twice += counts[x] >= 2 and x >= LARGE
    legal = 0
    for a in range(4):
        legal += bb.move(board, a)[0] != board
    for v in (pairs, small_pairs, large_pairs, open_pairs, blocked_pairs, twice, large_twice, legal, region_has_pair.sum()):
        out[k] = v
        k += 1
    # chain
    links, present = 0, 0
    for x in range(top, LARGE, -1):
        if counts[x] == 0 or counts[x - 1] == 0:
            break
        near = False
        for i in range(16):
            if e[i] != x:
                continue
            r, c = i // 4, i % 4
            for d in range(4):
                rr, cc = r + (d == 0) - (d == 1), c + (d == 2) - (d == 3)
                if 0 <= rr < 4 and 0 <= cc < 4 and e[4 * rr + cc] == x - 1:
                    near = True
        if not near:
            break
        links += 1
    for x in range(top - 1, LARGE - 1, -1):
        if counts[x] == 0:
            break
        present += 1
    missing = 0
    for x in range(top - 1, 0, -1):
        if counts[x] == 0:
            missing = x
            break
    d1 = _nearest(e, top, top - 1) if top > 1 else 6
    d2 = _nearest(e, top - 1, top - 2) if top > 2 else 6
    r0, r1, c0, c1 = 4, -1, 4, -1
    for i in range(16):
        if large[i]:
            r0, r1, c0, c1 = min(r0, i // 4), max(r1, i // 4), min(c0, i % 4), max(c1, i % 4)
    box = (r1 - r0 + 1) * (c1 - c0 + 1) - large.sum() if r1 >= 0 else 0
    monotone = 0
    for line in range(4):
        for d in range(2):
            up, down = True, True
            for s in range(3):
                a = e[4 * line + s] if d == 0 else e[4 * s + line]
                b = e[4 * line + s + 1] if d == 0 else e[4 * (s + 1) + line]
                up = up and a <= b
                down = down and a >= b
            monotone += up or down
    for v in (links, present, missing, d1, d2, box, monotone, rough, top - missing if missing > 0 else 0):
        out[k] = v
        k += 1
    # inventory
    mass, below = 0, 0
    for i in range(16):
        if 0 < e[i] < LARGE:
            mass += 1 << e[i]
        if 0 < e[i] < top:
            below += 1 << e[i]
    for x in range(1, 16):
        out[k] = counts[x]
        k += 1
    done = below / (1 << top) if top > 0 else 0.0
    for v in (float(mass), done, working.sum() * done, largest * done, empty.sum() * done):
        out[k] = v
        k += 1
    return k


@njit
def all_features(boards):
    out = np.zeros((len(boards), len(NAMES)))
    for i in range(len(boards)):
        features(boards[i], out[i])
    return out


if __name__ == "__main__":
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    boards = z["afters"][:: len(z["afters"]) // 20_000]
    base, worst = all_features(boards), 0.0
    for s in range(8):
        turned = np.array([bb.symmetries(b)[s] for b in boards], np.uint64)
        worst = max(worst, np.abs(all_features(turned) - base).max())
    print(f"{len(NAMES)} features in {len(FAMILIES)} families on {len(boards):,} afterstates: largest difference between a board and any of its eight symmetries {worst:g}")
    for family, part in SLICES.items():
        print(f"  {family}: " + "; ".join(f"{n} {base[:, part][:, j].mean():.2f}" for j, n in enumerate(FAMILIES[family])))
