"""Stream J, J1.3: which board the small-tile tables read, measured on j1_data.py's boards of the reference player.
    inside the network   the six-cell tables read the board downgraded by the network's rule; the small-tile tables
                         read the board the evaluator was given. Checked by reading that board cell by cell (a reader
                         written apart from the network's) and comparing the indices; and how often the reads would
                         differ had the tables read the downgraded board instead
    outside the network  after a 32768 the reference player hands the network the board halved above its gap, so there
                         the small-tile tables read halved tiles: how often that changes a cell they could read
From the repository root:    uv run python experiments/stream-j/j1_reading.py"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import DATA, tables
from experiments.audit import player, ref
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import weight_indices
from deep_2048.game import bitboard as bb


def reads(board, shapes, symmetries):
    """Each small-tile table's indices on a board, cell by cell: strips 3 bits a cell from the first, shapes in base limit + 1."""
    cells = [int(bb.get_cell(board, c)) for c in range(16)]
    out = []
    for t, (shape, limit, start, strip) in enumerate(shapes):
        for s in symmetries:
            values = [cells[s[c]] for c in shape]
            if max(values) <= limit:
                out.append(start + (sum(v << (3 * k) for k, v in enumerate(values)) if strip else sum(v * (limit + 1) ** (len(values) - 1 - k) for k, v in enumerate(values))))
    return sorted(out)


if __name__ == "__main__":
    symmetries = json.load(open(DATA + "j2-shapes.json"))["symmetries"]
    z, d = np.load(DATA + "j1-boards.npz"), np.load(DATA + "j1-decisions.npz")
    split = NTupleNetwork.load(ref.SPLIT512)[0]
    names, cells, limits, starts, sizes = tables(split.layout)
    shapes = [(cells[t], limits[t], int(starts[t]), t < 10) for t in range(8, 13)]
    rule = bb.DOWNGRADE_RULES.index("split512")
    rng = np.random.default_rng(0)
    late = np.flatnonzero((z["source"] <= 1) & (z["part"] >= 3) & (d["best"] != 0))
    sample = rng.choice(late, 3000, replace=False)
    same = differ_if_downgraded = downgraded_boards = 0
    for i in sample:
        board = np.uint64(d["best"][i])
        mine = reads(board, shapes, symmetries)
        theirs = sorted(int(x) for x in weight_indices(split.layout, board, board) if x >= starts[8])
        same += mine == theirs
        down = np.uint64(bb.downgrade(board, 14, False, rule))
        downgraded_boards += down != board
        differ_if_downgraded += reads(down, shapes, symmetries) != mine
    print(f"inside the network: on {len(sample):,} chosen afterstates holding a 16384 or more (as the reference player passes them in), the small-tile indices read cell by cell from the board passed in "
          f"equal the network's on {same:,}. Split512's rule changes {downgraded_boards:,} of those boards for the six-cell tables; read from that downgraded board instead, the small-tile indices would differ on "
          f"{differ_if_downgraded:,} (the rule leaves every tile below 512 alone, so the two readings cannot differ).")
    assert same == len(sample)

    after = np.flatnonzero((z["source"] <= 1) & (z["part"] == 10))
    boards = z["boards"][after]
    n = len(boards)
    changed = small_changed = eight_gain = nine_gain = 0
    gaps = np.zeros(16, np.int64)
    for b in boards:
        root = np.uint64(player.halved_above_gap(np.uint64(b)))
        gap = int(bb.largest_gap(np.uint64(b)))
        gaps[gap] += 1
        real, read = [int(bb.get_cell(np.uint64(b), c)) for c in range(16)], [int(bb.get_cell(root, c)) for c in range(16)]
        changed += real != read
        small_changed += any(r != q and q <= 7 for r, q in zip(real, read))
        eight_gain += any(r == 8 and q == 7 for r, q in zip(real, read))
        nine_gain += any(r == 7 and q == 6 for r, q in zip(real, read))
    print(f"outside the network: of {n:,} decision boards holding a 32768 (reference player, greedy and depth 3), the player's halving changes {changed:,} ({100 * changed / n:.1f}%); it changes a cell the "
          f"small-tile tables can read (one that reads as 128 or less) on {small_changed:,} ({100 * small_changed / n:.1f}%): a real 256 read as a 128 on {eight_gain:,} ({100 * eight_gain / n:.1f}%), "
          f"a real 128 read as a 64 on {nine_gain:,} ({100 * nine_gain / n:.1f}%).")
    print("    the largest missing tile below the board's largest (the gap the halving starts above): " + ", ".join(f"{1 << g}: {100 * gaps[g] / n:.1f}%" for g in range(1, 16) if gaps[g]) + (f"; none: {100 * gaps[0] / n:.1f}%" if gaps[0] else ""))
