"""Stream L's features of a first disagreement: only what the gate holds when it acts (the real board, both
networks' move values, the moves since the window's entry). Three sets, each adding to the one before:
    1  the two value vectors: each network's preference for its own move, top-two gaps, spreads, rank agreement
    2  the board: mass, moves since the entry, empty cells, rank counts, where the large tiles sit, chains, merges
    3  the two moves' afterstates before any spawn: reward, empty cells, merges, what the move disturbs
Every feature is read off the board turned to its canonical orientation (the largest exponent vector, row by row,
of its eight rotations and reflections) with the moves turned the same way, so a turned or mirrored position has
the same features. Nothing here reads an outcome, a seed, a panel or a generator state."""
import sys

import numpy as np

sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb  # noqa: E402

GRID = np.arange(16).reshape(4, 4)
# new cell j holds old cell SYMMETRIES[t][j]
SYMMETRIES = [np.rot90(g, k).ravel() for g in (GRID, GRID.T) for k in range(4)]
PAIRS = [(r * 4 + c, r * 4 + c + 1) for r in range(4) for c in range(3)] + [(r * 4 + c, r * 4 + c + 4) for r in range(3) for c in range(4)]
NEIGHBOURS = {i: [b if a == i else a for a, b in PAIRS if i in (a, b)] for i in range(16)}
CORNERS, EDGE_LINES = (0, 3, 12, 15), ((0, 1, 2, 3), (12, 13, 14, 15), (0, 4, 8, 12), (3, 7, 11, 15))
ON_EDGE = [i for i in range(16) if i // 4 in (0, 3) or i % 4 in (0, 3)]
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2}


def unpack(board):
    return [int((int(board) >> (4 * i)) & 15) for i in range(16)]


def pack(cells):
    return sum(int(e) << (4 * i) for i, e in enumerate(cells))


def turn(cells, t):
    return [cells[i] for i in SYMMETRIES[t]]


def _action_maps():
    """For each symmetry, the move that does to the turned board what each move does to the board."""
    rng, maps = np.random.default_rng(0), []
    boards = [[int(e) for e in rng.integers(0, 6, 16)] for _ in range(40)]
    for t in range(8):
        found = []
        for a in range(4):
            fits = [b for b in range(4) if all(unpack(bb.move(np.uint64(pack(turn(c, t))), b)[0]) == turn(unpack(bb.move(np.uint64(pack(c)), a)[0]), t) for c in boards)]
            assert len(fits) == 1, "a symmetry's move is not determined"
            found.append(fits[0])
        maps.append(found)
    return maps


ACTIONS = _action_maps()


def canonical(board):
    """(cells, symmetry): the board's largest exponent vector over its eight symmetries, and the first symmetry giving it."""
    cells = unpack(board)
    turned = [turn(cells, t) for t in range(8)]
    best = max(range(8), key=lambda t: (turned[t], -t))
    return turned[best], best


def first_best(values):
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


def _ranks(values):
    """Each legal move's place in a vector's order, 0 the best, ties to the earlier move as the player breaks them."""
    order = sorted((a for a in range(4) if not np.isnan(values[a])), key=lambda a: (-values[a], a))
    return {a: i for i, a in enumerate(order)}


def value_features(q64, q512):
    f, legal = {}, [a for a in range(4) if not np.isnan(q64[a])]
    i64, i512 = first_best(q64), first_best(q512)
    r64, r512 = _ranks(q64), _ranks(q512)
    f["m64"], f["m512"] = q64[i64] - q64[i512], q512[i512] - q512[i64]
    f["m_diff"] = f["m64"] - f["m512"]
    f["legal"] = len(legal)
    for name, q, mine, other, ranks in (("64", q64, i64, i512, r64), ("512", q512, i512, i64, r512)):
        ordered = sorted((q[a] for a in legal), reverse=True)
        f[f"gap{name}"] = ordered[0] - ordered[1]
        f[f"gap3_{name}"] = ordered[0] - ordered[2] if len(ordered) > 2 else ordered[0] - ordered[1]
        f[f"spread{name}"] = ordered[0] - ordered[-1]
        f[f"other_rank{name}"] = ranks[other]
        f[f"m_over_spread{name}"] = f[f"m{name}"] / max(f[f"spread{name}"], 1.0)
        f[f"log_m{name}"], f[f"log_gap{name}"], f[f"log_spread{name}"] = np.log1p(f[f"m{name}"]), np.log1p(f[f"gap{name}"]), np.log1p(f[f"spread{name}"])
    f["rank_agreement"] = sum(r64[a] == r512[a] for a in legal) / len(legal)
    f["rank_distance"] = sum(abs(r64[a] - r512[a]) for a in legal)
    f["log_ratio"] = f["log_m64"] - f["log_m512"]
    return f


def _merges(cells):
    return sum(cells[a] != 0 and cells[a] == cells[b] for a, b in PAIRS)


def _roughness(cells):
    return sum(abs(cells[a] - cells[b]) for a, b in PAIRS if cells[a] and cells[b])


def _chain(cells):
    """How far the tiles step down by one rank through neighbouring cells from the largest."""
    at, length = max(range(16), key=lambda i: cells[i]), 1
    while True:
        step = [j for j in NEIGHBOURS[at] if cells[j] == cells[at] - 1 and cells[j] > 0]
        if not step:
            return length
        at, length = step[0], length + 1


def _edge_chain(cells):
    return int(any([cells[i] for i in line] in ([14, 13, 12, 11], [11, 12, 13, 14]) for line in EDGE_LINES))


def _shape(cells):
    """A board's shape descriptors, used for the board itself and for each move's afterstate."""
    top = max(range(16), key=lambda i: cells[i])
    return {"empty": cells.count(0), "merges": _merges(cells), "rough": _roughness(cells), "chain": _chain(cells), "edge_chain": _edge_chain(cells), "top_corner": int(top in CORNERS),
            "big_corners": sum(cells[i] >= 11 for i in CORNERS), "big_on_edge": sum(cells[i] >= 9 for i in ON_EDGE), "small_on_edge": sum(0 < cells[i] <= 3 for i in ON_EDGE)}


def board_features(cells, mass, elapsed):
    f = {"mass": mass - 32_000, "elapsed": elapsed, **_shape(cells)}
    for e in range(1, 11):
        f[f"count{e}"] = cells.count(e)
    where = {e: cells.index(e) for e in range(8, 15) if e in cells}
    for e in range(8, 15):
        f[f"has{e}"], f[f"edge{e}"], f[f"corner{e}"] = int(e in where), int(where.get(e, -1) in ON_EDGE), int(where.get(e, -1) in CORNERS)
    f["breaks"] = sum(e in where and e - 1 in where and where[e - 1] not in NEIGHBOURS[where[e]] for e in range(9, 15))
    for i in range(16):
        f[f"cell{i}"] = cells[i]
    return f


def move_features(cells, a64, a512):
    """The two moves' afterstates on the canonical board, each and their difference (Split64's minus Split512's)."""
    f, board = {}, np.uint64(pack(cells))
    shapes = {}
    for name, action in (("64", a64), ("512", a512)):
        after, reward = bb.move(board, action)
        after = unpack(after)
        moved = sum(cells[i] >= 11 and after[i] != cells[i] for i in range(16))
        shapes[name] = {"reward": float(reward), **_shape(after), "moved_big": moved, "moved_top": int(after[cells.index(max(cells))] != max(cells))}
        for key, value in shapes[name].items():
            f[f"{key}_{name}"] = value
    for key in shapes["64"]:
        f[f"{key}_d"] = shapes["64"][key] - shapes["512"][key]
    f["opposite"] = int(OPPOSITE[a64] == a512)
    for a in range(4):
        f[f"move64_{a}"], f[f"move512_{a}"] = int(a64 == a), int(a512 == a)
    return f


def row_features(board, q64, q512, mass, elapsed):
    """One decision's features by set, and its canonical board (the group it is kept together by)."""
    cells, t = canonical(board)
    turned64, turned512 = np.full(4, np.nan), np.full(4, np.nan)
    for a in range(4):
        turned64[ACTIONS[t][a]], turned512[ACTIONS[t][a]] = q64[a], q512[a]
    values = value_features(q64, q512)
    return values, board_features(cells, mass, elapsed), move_features(cells, first_best(turned64), first_best(turned512)), pack(cells)


def extract(decisions):
    """(X, names, sets, groups) for the decision rows: the feature matrix, the columns' names, the columns of each
    cumulative feature set and each row's canonical board."""
    rows = [row_features(decisions["board"][i], decisions["q64"][i], decisions["q512"][i], int(decisions["mass"][i]), int(decisions["move"][i] - decisions["entry_move"][i])) for i in range(len(decisions["board"]))]
    names = [list(rows[0][k]) for k in range(3)]
    X = np.array([[r[k][n] for k in range(3) for n in names[k]] for r in rows], float)
    edges = np.cumsum([len(n) for n in names])
    return X, [n for group in names for n in group], {s + 1: np.arange(edges[s]) for s in range(3)}, np.array([r[3] for r in rows], np.uint64)
