"""Stream J, J2.2 to J2.4: what every connected 8- and 9-cell shape (j2_shapes.py) would be read for at a largest tile
of 32, 64 and 128, on the chosen afterstates of j1_data.py's boards as the small-tile tables read them, with no table
allocated. A placement (one of a shape's eight symmetric images) is active on a board when all its cells hold nothing
above the limit: its cells lie inside the board's 16-bit mask of eligible cells for that limit.

For each shape and limit, by source, half and part of the game:
    active        the share of boards on which any placement is active, and the mean number active (of 8)
    region        the share of the working region (cells holding 128 or less) inside an active placement, and the share
                  of pairs of working-region cells that some active placement holds together
    moves         the share of decisions whose two best moves the table could tell apart: a placement active on both
                  afterstates with different contents, or active on one only
    marginal      each of those over a collection of small-tile tables: boards where no table of the collection is
                  active, cells and pairs no active placement of the collection holds, decisions none of its tables
                  could tell apart. Collections: the five existing tables; those less E8-A, less E8-B, less both, less
                  N9-A, less N9-B, less N9-C; the two eight-cell tables alone; none.
    patterns      (reference player's boards, by stage) distinct indices among the selection half's reads, and the
                  share of the confirmation half's reads that land on an index the selection half read
Checked against a slow reading of the boards cell by cell for a sample of shapes.
From the repository root:    uv run python experiments/stream-j/j2_coverage.py
Writes experiments/stream-j/data/j2-coverage.npz."""
import json, sys, time
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb

DATA = "experiments/stream-j/data/"
LIMITS = (5, 6, 7)
EXISTING = {"E8-A": ((0, 1, 2, 3, 4, 5, 6, 7), 7), "E8-B": ((4, 5, 6, 7, 8, 9, 10, 11), 7), "N9-A": ((0, 1, 2, 3, 4, 5, 6, 7, 8), 6), "N9-B": ((0, 1, 2, 3, 4, 5, 6, 7, 9), 6),
            "N9-C": ((0, 1, 2, 4, 5, 6, 8, 9, 10), 6)}
COLLECTIONS = {"the five existing": ("E8-A", "E8-B", "N9-A", "N9-B", "N9-C"), "less E8-A": ("E8-B", "N9-A", "N9-B", "N9-C"), "less E8-B": ("E8-A", "N9-A", "N9-B", "N9-C"),
               "less both eights": ("N9-A", "N9-B", "N9-C"), "less N9-A": ("E8-A", "E8-B", "N9-B", "N9-C"), "less N9-B": ("E8-A", "E8-B", "N9-A", "N9-C"),
               "less N9-C": ("E8-A", "E8-B", "N9-A", "N9-B"), "the two eights alone": ("E8-A", "E8-B"), "none": ()}
SOURCE_GROUPS = ("reference player", "Split512 alone", "control at 500k", "control at 1M")
GROUP_OF_SOURCE = (0, 0, 1, 2, 3)
STAGES = {"below 8192": (0, 1), "8192": (2,), "16384 before the chain": (3, 4, 5, 6), "full chain to the 32768": (7, 8, 9), "after the 32768": (10,)}
PAIRS = [(i, j) for i in range(16) for j in range(i + 1, 16)]


@njit
def eligible(boards, out):
    """out[i, l]: the cells of board i holding nothing above 32, 64, 128, as 16 bits."""
    for i in range(len(boards)):
        for c in range(16):
            e = bb.get_cell(boards[i], c)
            for l in range(3):
                if e <= 5 + l:
                    out[i, l] |= 1 << c


@njit
def differing(first, second, out):
    for i in range(len(first)):
        for c in range(16):
            if bb.get_cell(first[i], c) != bb.get_cell(second[i], c):
                out[i] |= 1 << c


@njit
def indices(boards, cells, limit, out):
    """out[i, k]: the index placement k reads on board i (base limit + 1 from its first cell), -1 where inactive."""
    for i in range(len(boards)):
        for k in range(cells.shape[0]):
            index = 0
            for c in cells[k]:
                e = np.int64(bb.get_cell(boards[i], c))
                if e > limit:
                    index = -1
                    break
                index = index * (limit + 1) + e
            out[i, k] = index


def pair_masks():
    """For every set of cells as 16 bits: the pairs of its cells, as 120 bits in two words."""
    low, high = np.zeros(65536, np.uint64), np.zeros(65536, np.uint64)
    m = np.arange(65536)
    for b, (i, j) in enumerate(PAIRS):
        both = ((m >> i) & 1) & ((m >> j) & 1) == 1
        (low if b < 64 else high)[both] |= np.uint64(1) << np.uint64(b % 64)
    return low, high


class Reader:
    """A table's reading of the sample: which rows it is active on, the cells and pairs its active placements hold."""

    def __init__(self, placements, m, n, differ, low, high):
        on = [(m & p) == p for p in placements]
        self.count = np.sum(on, axis=0)
        self.active = self.count > 0
        self.cells = np.zeros(len(m), np.uint16)
        self.low, self.high = np.zeros(len(m), np.uint64), np.zeros(len(m), np.uint64)
        self.apart = np.zeros(len(m), bool)
        for p, a in zip(placements, on):
            self.cells[a] |= np.uint16(p)
            self.low[a] |= low[p]
            self.high[a] |= high[p]
            b = (n & p) == p
            self.apart |= (a & b & ((differ & p) != 0)) | (a ^ b)


def merged(readers, rows):
    out = Reader([], np.zeros(rows, np.uint16), np.zeros(rows, np.uint16), np.zeros(rows, np.uint16), None, None)
    for r in readers:
        out.active |= r.active
        out.cells |= r.cells
        out.low |= r.low
        out.high |= r.high
        out.apart |= r.apart
    return out


def slow_active(board, cells, limit, symmetries):
    """Active placements of a shape on a board, cell by cell."""
    return sum(all(int(bb.get_cell(board, s[c])) <= limit for c in cells) for s in symmetries)


if __name__ == "__main__":
    spec = json.load(open(DATA + "j2-shapes.json"))
    symmetries, shapes = spec["symmetries"], spec["shapes"]
    z, d = np.load(DATA + "j1-boards.npz"), np.load(DATA + "j1-decisions.npz")
    keep = d["best"] != 0
    best, second = d["best"][keep], d["second"][keep]
    source, half, part = z["source"][keep], z["half"][keep].astype(np.int64), z["part"][keep].astype(np.int64)
    group = np.array(GROUP_OF_SOURCE)[source]
    cell = (group * 2 + half) * 11 + part
    n_cells = len(SOURCE_GROUPS) * 2 * 11
    rows = len(best)
    m, n, differ = np.zeros((rows, 3), np.uint16), np.zeros((rows, 3), np.uint16), np.zeros(rows, np.uint16)
    eligible(best, m)
    eligible(second, n)
    differing(best, second, differ)
    decided = second != 0
    low, high = pair_masks()
    region = m[:, 2]
    region_cells = np.maximum(np.bitwise_count(region), 1).astype(float)
    region_low, region_high = low[region], high[region]
    region_pairs = np.maximum(np.bitwise_count(region_low) + np.bitwise_count(region_high), 1).astype(float)
    placements = lambda cells: [sum(1 << s[c] for c in cells) for s in symmetries]
    existing = {name: Reader(placements(cells), m[:, limit - 5], n[:, limit - 5], differ, low, high) for name, (cells, limit) in EXISTING.items()}
    collections = [merged([existing[name] for name in members], rows) for members in COLLECTIONS.values()]
    counts = np.bincount(cell, minlength=n_cells).astype(float)
    decisions = np.bincount(cell, weights=decided, minlength=n_cells)
    mean = lambda x, over=counts: np.bincount(cell, weights=x, minlength=n_cells) / np.maximum(over, 1)
    n_metrics = 5 + 4 * len(COLLECTIONS)
    out = np.zeros((len(shapes), 3, n_cells, n_metrics))
    stage_of_part = np.zeros(11, np.int64)
    for k, parts in enumerate(STAGES.values()):
        stage_of_part[list(parts)] = k
    reference = group == 0
    stage = stage_of_part[part]
    patterns = np.zeros((len(shapes), 3, len(STAGES), 4))
    rng = np.random.default_rng(0)
    checked = 0
    began = time.perf_counter()
    for s, shape in enumerate(shapes):
        cells = shape["cells"]
        images = np.array([[sym[c] for c in cells] for sym in symmetries], np.int64)
        index = np.zeros((rows, 8), np.int64)
        for l, limit in enumerate(LIMITS):
            r = Reader(placements(cells), m[:, l], n[:, l], differ, low, high)
            if s % 40 == 0:
                for i in rng.integers(rows, size=200):
                    assert r.count[i] == slow_active(best[i], cells, limit, symmetries)
                    checked += 1
            o = out[s, l]
            o[:, 0], o[:, 1] = mean(r.active), mean(r.count)
            o[:, 2] = mean(np.bitwise_count(r.cells & region) / region_cells)
            o[:, 3] = mean((np.bitwise_count(r.low & region_low) + np.bitwise_count(r.high & region_high)) / region_pairs)
            o[:, 4] = mean(r.apart & decided, decisions)
            for c, col in enumerate(collections):
                o[:, 5 + 4 * c] = mean(r.active & ~col.active)
                o[:, 6 + 4 * c] = mean(np.bitwise_count(r.cells & ~col.cells & region) / region_cells)
                o[:, 7 + 4 * c] = mean((np.bitwise_count(r.low & ~col.low & region_low) + np.bitwise_count(r.high & ~col.high & region_high)) / region_pairs)
                o[:, 8 + 4 * c] = mean(r.apart & ~col.apart & decided, decisions)
            indices(best, images, limit, index)
            for k in range(len(STAGES)):
                first = index[reference & (stage == k) & (half == 0)]
                again = index[reference & (stage == k) & (half == 1)]
                first, again = first[first >= 0], again[again >= 0]
                seen = np.unique(first)
                patterns[s, l, k] = len(first), len(seen), len(again), np.isin(again, seen).sum() if len(seen) else 0
        if s % 50 == 49:
            print(f"  {s + 1} of {len(shapes)} shapes in {time.perf_counter() - began:,.0f} s", flush=True)
    np.savez_compressed(DATA + "j2-coverage.npz", metrics=out.reshape(len(shapes), 3, len(SOURCE_GROUPS), 2, 11, n_metrics), patterns=patterns, counts=counts.reshape(len(SOURCE_GROUPS), 2, 11),
                        decisions=decisions.reshape(len(SOURCE_GROUPS), 2, 11), collections=np.array(list(COLLECTIONS)), source_groups=np.array(SOURCE_GROUPS), stages=np.array(list(STAGES)),
                        parts=z["parts"], totals=z["totals"])
    print(f"{len(shapes)} shapes at 3 limits on {rows:,} boards ({int(decided.sum()):,} with two legal moves) in {time.perf_counter() - began:,.0f} s; {checked:,} activity counts checked against the slow reading, all equal")
