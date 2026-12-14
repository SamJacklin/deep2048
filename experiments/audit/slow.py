"""A slow reference of the reference player's search, in plain Python on 4x4 lists of exponents (0 empty, 1 a 2, ...,
15 a 32768), written from the rules and not from the optimised code: the game's moves, the n-tuple evaluator with its
downgrade rule and small-tile tables, and the three-decision search with the player's root halving after a 32768, its
choice of network and its reading of a 32768 at the horizon. a2.py compares it with the optimised search.

Cell (r, c) of a grid is cell 4r + c of the bitboard. Moves: 0 up (towards r = 0), 1 down, 2 left (towards c = 0), 3 right."""
import itertools
import json
import numpy as np

SPAWNS = ((1, 0.9), (2, 0.1))
CAP = 15  # the bitboard holds nothing above a 32768, so two of them do not merge


def to_grid(board):
    return [[(int(board) >> (4 * (4 * r + c))) & 15 for c in range(4)] for r in range(4)]


def pack(grid):
    return sum(grid[r][c] << (4 * (4 * r + c)) for r in range(4) for c in range(4))


def slide(row):
    """A row slid towards its first cell: (new row, reward, [(exponent made) for each merge])."""
    tiles, out, reward, merges, i = [e for e in row if e], [], 0, [], 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < CAP:
            out.append(tiles[i] + 1)
            reward += 1 << (tiles[i] + 1)
            merges.append(tiles[i] + 1)
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (4 - len(out)), reward, merges


def move(grid, action):
    """(new grid, reward, merges). The grid comes back equal if the move is not legal."""
    columns = action < 2
    lines = [[grid[r][c] for r in range(4)] for c in range(4)] if columns else [row[:] for row in grid]
    reverse = action in (1, 3)
    reward, merges, moved = 0, [], []
    for line in lines:
        new, gained, made = slide(line[::-1] if reverse else line)
        moved.append(new[::-1] if reverse else new)
        reward += gained
        merges += made
    out = [[moved[c][r] for c in range(4)] for r in range(4)] if columns else moved
    return out, reward, merges


def spawns(grid):
    """Every board a spawn can make, with its chance: a cell chosen evenly among the empty ones, a 2 at 0.9 or a 4 at 0.1."""
    empty = [(r, c) for r in range(4) for c in range(4) if grid[r][c] == 0]
    for (r, c), (exponent, chance) in itertools.product(empty, SPAWNS):
        new = [row[:] for row in grid]
        new[r][c] = exponent
        yield chance / len(empty), new


def largest_gap(grid):
    """The largest exponent missing below the largest tile, 0 if none is."""
    present = {e for row in grid for e in row}
    return next((e for e in range(max(present) - 1, 0, -1) if e not in present), 0)


def halved_above_gap(grid):
    gap = largest_gap(grid)
    return [[e - 1 if gap and e > gap else e for e in row] for row in grid]


def symmetries(grid):
    out, g = [], [row[:] for row in grid]
    for _ in range(4):
        g = [list(row) for row in zip(*g[::-1])]
        out += [g, [row[::-1] for row in g]]
    return out


def potential(grid):
    """The score a board's tiles stand for: tile * (log2(tile) - 1) summed. A merge adds its reward, a spawned 4 adds 4."""
    return sum((1 << e) * (e - 1) for row in grid for e in row if e)


class SlowNetwork:
    """A checkpoint's weights read as the network reads them: 6-cell tuples on the downgraded board, then two 8-cell
    strips (the top two rows, the middle two; read when no cell is above 128) and the 9-cell shapes (read when no cell
    is above their limit) on the board as given, each summed over the board's 8 symmetries."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.weights, self.tuples = z["weights"], [tuple(t) for t in json.loads(str(z["tuples"]))]
        features = json.loads(str(z["features"]))
        assert features["downgrade_tile"] == 16384 and features["small_tables"] and features["stage_tile"] is None and not features["scale_feature"]
        self.rule = features.get("downgrade_rule", "gap")
        assert self.rule in ("gap", "split512")
        self.shapes = [(tuple(cells), tile.bit_length() - 1) for cells, tile in features["small_shapes"]]
        self.small = len(self.tuples) * 16 ** 6
        self.shape_offsets = [self.small + 2 * 2 ** 24 + sum((limit + 1) ** len(cells) for cells, limit in self.shapes[:t]) for t in range(len(self.shapes))]
        assert self.shape_offsets[-1] + (self.shapes[-1][1] + 1) ** len(self.shapes[-1][0]) == len(self.weights)

    def downgraded(self, grid):
        """The board the tuples read. Boards without a 16384 are read as they are. With one: under `gap`, tiles above
        the largest missing size are halved once; under `split512`, the 512 reads as symbol 15, larger tiles are halved
        and smaller ones left alone."""
        if max(e for row in grid for e in row) < 14:
            return grid
        if self.rule == "gap":
            return halved_above_gap(grid)
        return [[e if e <= 8 else 15 if e == 9 else e - 1 for e in row] for row in grid]

    def parts(self, grid):
        """(tuples' sum, strips' sum, shapes' sum, strips read, shapes read)"""
        w = self.weights
        tuples = strips = shapes = 0.0
        strips_read = shapes_read = 0
        for g in symmetries(self.downgraded(grid)):
            cells = [e for row in g for e in row]
            for t, cs in enumerate(self.tuples):
                tuples += float(w[t * 16 ** 6 + sum(cells[c] << (4 * k) for k, c in enumerate(cs))])
        for g in symmetries(grid):
            cells = [e for row in g for e in row]
            for table, strip in enumerate((cells[0:8], cells[4:12])):
                if max(strip) <= 7:
                    strips += float(w[self.small + table * 2 ** 24 + sum(e << (3 * k) for k, e in enumerate(strip))])
                    strips_read += 1
            for t, (cs, limit) in enumerate(self.shapes):
                es = [cells[c] for c in cs]
                if max(es) <= limit:
                    index = 0
                    for e in es:
                        index = index * (limit + 1) + e
                    shapes += float(w[self.shape_offsets[t] + index])
                    shapes_read += 1
        return tuples, strips, shapes, strips_read, shapes_read

    def evaluate(self, grid):
        return sum(self.parts(grid)[:3])


def has_move(grid):
    return any(move(grid, a)[0] != grid for a in range(4))


def terminal_after_spawn(grid):
    """Every spawn leaves no move, by the bitboard's rules save that two 32768s side by side count as a move."""
    def alive(g):
        return has_move(g) or any(g[r][c] == CAP and ((c < 3 and g[r][c + 1] == CAP) or (r < 3 and g[r + 1][c] == CAP)) for r in range(4) for c in range(4))
    made = list(spawns(grid))
    return bool(made) and not any(alive(g) for _, g in made)


def values(real, main, late, decisions=3, terminal=False):
    """The reference player's value of each move from a real board, None for a move that changes nothing.

    After a 32768 the board searched is the real one halved above its largest missing tile, and the whole tree is that
    board's. The second network searches a board holding a 16384 (after the halving), the first network any other. While
    the real board's largest tile is the 16384, an afterstate at the horizon holding a 32768 is valued halved above its
    own largest missing tile. With `terminal`, an afterstate at the horizon after which every spawn ends the game is 0."""
    top = max(e for row in real for e in row)
    root = halved_above_gap(real) if top >= 15 else real
    is_late = max(e for row in root for e in row) >= 14
    network, boundary = (late if is_late else main), is_late and top == 14
    seen = {}

    def leaf(after):
        key = pack(after)
        if key not in seen:
            if terminal and terminal_after_spawn(after):
                seen[key] = 0.0
            else:
                seen[key] = network.evaluate(halved_above_gap(after) if boundary and max(e for row in after for e in row) >= 15 else after)
        return seen[key]

    def afterstate_value(after, left):
        if left == 0:
            return leaf(after)
        return sum(chance * state_value(board, left) for chance, board in spawns(after))

    def state_value(board, left):
        best = None
        for action in range(4):
            after, reward, _ = move(board, action)
            if after != board:
                value = reward + afterstate_value(after, left - 1)
                best = value if best is None or value > best else best
        return 0.0 if best is None else best

    out = []
    for action in range(4):
        after, reward, _ = move(root, action)
        out.append(reward + afterstate_value(after, decisions - 1) if after != root else None)
    return out
