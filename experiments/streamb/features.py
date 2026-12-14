"""Stream B, B6: cheap global features of a board, for diagnostics only (never read by a player).
Cell (row, col) is bit 4 * (4 * row + col), exponents 0 (empty) to 15. All features are of one board; for a root's two
competing moves the analysis uses the difference between their afterstates' features.
Families (the B6 list): tile inventory, missing-tile exponent, chain completeness and adjacency, large-tile occupancy
(corner, edge), working area (connected regions of empty or small cells), fragmentation and isolated small regions,
merge connectivity, monotonicity."""
import numpy as np

SMALL = 9  # a cell is part of the working area if empty or below 512


def grid(board):
    b = int(board)
    return np.array([(b >> (4 * i)) & 15 for i in range(16)]).reshape(4, 4)


def _regions(mask):
    seen, sizes = np.zeros((4, 4), bool), []
    for r in range(4):
        for c in range(4):
            if mask[r, c] and not seen[r, c]:
                stack, n = [(r, c)], 0
                seen[r, c] = True
                while stack:
                    y, x = stack.pop(); n += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        v, u = y + dy, x + dx
                        if 0 <= v < 4 and 0 <= u < 4 and mask[v, u] and not seen[v, u]:
                            seen[v, u] = True; stack.append((v, u))
                sizes.append(n)
    return sizes


NAMES = ["empty", "top", "missing", "chain_len", "chain_adjacent", "top_corner", "top_edge", "large_count", "large_on_edge",
         "work_regions", "work_largest", "work_isolated", "small_regions", "merges", "merges_small", "mono_rows", "mono_cols",
         "inv_small", "inv_mid", "inv_large", "mass_frac"]


def features(board):
    g = grid(board)
    flat = g.ravel()
    top = int(flat.max())
    present = set(int(e) for e in flat if e)
    missing = 0
    for e in range(top - 1, 0, -1):
        if e not in present:
            missing = e
            break
    # the descending chain from the largest tile: how many of top-1, top-2, ... are present in a row
    chain = 0
    while top - 1 - chain in present and top - 1 - chain > 0:
        chain += 1
    # chain adjacency: the chain's tiles (one cell each, the first found) next to the following one in the grid
    pos = {}
    for i, e in enumerate(flat):
        if e and e not in pos:
            pos[int(e)] = divmod(i, 4)
    adjacent = 0
    for k in range(chain):
        a, b = pos.get(top - k), pos.get(top - k - 1)
        if a and b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
            adjacent += 1
    tr, tc = pos.get(top, (0, 0))
    corner = int(tr in (0, 3) and tc in (0, 3))
    edge = int(tr in (0, 3) or tc in (0, 3))
    large = flat >= 10
    on_edge = sum(1 for i in np.flatnonzero(large) if i // 4 in (0, 3) or i % 4 in (0, 3))
    work = (g == 0) | (g < SMALL)
    wr = _regions(work)
    small = (g > 0) & (g < SMALL)
    sr = _regions(small)
    merges = merges_small = 0
    for r in range(4):
        for c in range(4):
            for dy, dx in ((0, 1), (1, 0)):
                v, u = r + dy, c + dx
                if v < 4 and u < 4 and g[r, c] and g[r, c] == g[v, u]:
                    merges += 1
                    merges_small += int(g[r, c] < SMALL)
    def mono(lines):
        s = 0
        for line in lines:
            nz = [x for x in line if x]
            d = np.diff(nz) if len(nz) > 1 else np.array([0])
            s += max(int((d >= 0).all()), int((d <= 0).all()))
        return s
    mass = sum(1 << int(e) for e in flat if e)
    lap = mass - (1 << top) if top >= 14 else mass
    return np.array([int((flat == 0).sum()), top, missing, chain, adjacent, corner, edge, int(large.sum()), on_edge,
                     len(wr), max(wr) if wr else 0, sum(1 for s in wr if s == 1), len(sr), merges, merges_small,
                     mono(g), mono(g.T), int(((flat > 0) & (flat < 6)).sum()), int(((flat >= 6) & (flat < 10)).sum()),
                     int(large.sum()), lap / 16384], float)
