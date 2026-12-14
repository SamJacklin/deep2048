"""The reference player (dual.py with BOUNDARY, BETA=0, one network after the first 16384) written again with
corrections that can be switched on by `flags`, for the audit's candidates. With flags 0 it is the reference move for
move (a2.py and test_audit.py check that). Every candidate keeps three player decisions in the search.

TERMINAL  an afterstate at the horizon after which every tile that can spawn ends the game is worth 0, not the
          network's value (A1).
REAL      after a 32768 the tree is the real board's, not the halved board's: the same moves and spawns until a tile
          the size of the root's gap is made, and from there no merge the real board cannot make. Rewards are on the
          root's halved scale (see moved) and a leaf is read halved above the root's gap, as the reference reads it (A3's B).
FRESH     with REAL, a leaf is read halved above its own gap, as the player will read that board when it is real (A3's C).
REAL_REWARDS  with REAL, rewards are the real ones (A3's D with FRESH: the earlier OWN).
ALIAS     a board the second network reads with every size from the 16384 down to the 1024 (or to the 2048) and no
          512 is read with the same tuple weights as a board a lap earlier, and is valued above what its moves lead to:
          making the 512 takes 53,619 off the value on average (5,616 with the chain to the 2048) in the network's own
          greedy games. A leaf of that kind is lowered by that much (A4's diagnostic)."""
import sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.agents.ntuple.search import _HASH_MULTIPLIER, _SPAWN_EXPONENTS, _SPAWN_PROBABILITIES, _TABLE_BITS, has_two_top_tiles, new_transpositions
from deep_2048.game import bitboard as bb

TERMINAL, REAL, FRESH, REAL_REWARDS, ALIAS = 1, 2, 4, 8, 16
ALIAS_FULL, ALIAS_TO_2048 = 53_619.0, 5_616.0


@njit
def has_top_pair(board):
    """Whether two 32768s sit side by side: a merge the real game allows and the bitboard, capped at 32768, does not."""
    for i in range(16):
        if bb.get_cell(board, i) == bb.MAX_EXPONENT:
            if (i % 4 < 3 and bb.get_cell(board, i + 1) == bb.MAX_EXPONENT) or (i < 12 and bb.get_cell(board, i + 4) == bb.MAX_EXPONENT):
                return True
    return False


@njit
def dead(board):
    """Whether no move is legal on the board in the real game: the bitboard's own test, with the capped merge allowed."""
    return bb.is_game_over(board) and not has_top_pair(board)


@njit
def spawn_deaths(afterstate):
    """(deaths, spawns): how many of the tiles that can spawn on the afterstate leave no legal move, of how many.
    With two or more empty cells none can, since one stays empty."""
    empty = bb.count_empty(afterstate)
    if empty != 1:
        return 0, 2 * empty
    deaths = 0
    for i in range(16):
        if bb.get_cell(afterstate, i) == 0:
            for exponent in _SPAWN_EXPONENTS:
                deaths += dead(afterstate | (exponent << np.uint64(4 * i)))
    return deaths, 2


@njit
def guaranteed_terminal(afterstate):
    """Whether every tile that can spawn on the afterstate ends the game. False for a board with no empty cell, which
    is no afterstate of a legal move."""
    deaths, spawns = spawn_deaths(afterstate)
    return spawns > 0 and deaths == spawns


@njit(inline="always")
def halved_above_gap(board):
    missing, halved = bb.largest_gap(board), board
    for i in range(16):
        if missing > 0 and bb.get_cell(board, i) > missing:
            halved -= np.uint64(1) << np.uint64(4 * i)
    return halved


@njit
def prepare(board):
    """(the board searched, whether the second network searches it, whether a 32768 at the horizon is read halved) for
    a real board, as the reference game() sets them."""
    root = halved_above_gap(board) if bb.max_exponent(board) >= 15 else board
    late = bb.max_exponent(root) >= 14
    return root, late, late and bb.max_exponent(board) == 14


@njit
def alias_premium(board):
    """What ALIAS takes off a board as the second network reads it."""
    if bb.max_exponent(board) != 14:
        return 0.0
    present = 0
    for i in range(16):
        present |= 1 << bb.get_cell(board, i)
    if present & (1 << 9) or present & 0x3800 != 0x3800:
        return 0.0
    return ALIAS_FULL if present & (1 << 10) else ALIAS_TO_2048


@njit
def leaf(w, lay, boundary, flags, afterstate, state):
    """An afterstate's value at the horizon."""
    if flags & TERMINAL and guaranteed_terminal(afterstate):
        return 0.0
    if boundary and bb.max_exponent(afterstate) >= 15:
        halved = halved_above_gap(afterstate)
        return evaluate(w, lay, halved, halved) - (alias_premium(halved) if flags & ALIAS else 0.0)
    return evaluate(w, lay, afterstate, state) - (alias_premium(afterstate) if flags & ALIAS else 0.0)


@njit
def _state(w, lay, boundary, flags, board, depth, table):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(board, action)
        if afterstate != board:
            best = max(best, reward + _afterstate(w, lay, boundary, flags, afterstate, board, depth - 1, table))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _afterstate(w, lay, boundary, flags, afterstate, state, depth, table):
    if depth == 0:
        return leaf(w, lay, boundary, flags, afterstate, state)
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    search = table.current[0]
    if table.searches[slot] == search and table.boards[slot] == afterstate and table.depths[slot] == depth:
        return table.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _state(w, lay, boundary, flags, spawned, depth, table)
    table.boards[slot], table.depths[slot], table.values[slot], table.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def values(w, lay, boundary, flags, root, depth, table):
    """Each move's value from the board searched, NaN for a move that changes nothing."""
    table.current[0] += 1
    out = np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        afterstate, reward = bb.move(root, action)
        if afterstate != root:
            out[action] = reward + _afterstate(w, lay, boundary, flags, afterstate, root, depth - 1, table)
    return out


@njit
def _cell(action, line, k):
    if action == 0:
        return 4 * k + line
    if action == 1:
        return 4 * (3 - k) + line
    if action == 2:
        return 4 * line + k
    return 4 * line + 3 - k


@njit
def moved(board, action, gap):
    """A move by sliding cell by cell: (afterstate, real reward, reward on the halved scale of a root whose gap is
    2**gap, merges making 2**gap, merges making 2**(gap + 1)).

    On the halved scale a merge that makes 2**m counts 2**m while m <= gap + 1 (its two tiles are at or below the gap,
    which the halved board shows at full size) and 2**(m - 1) above. m == gap + 1, two real 2**gap tiles merging, has
    no scale that fits: the halved board shows its result at half size. It is counted so its rarity can be checked."""
    cells = np.empty(16, np.int64)
    for i in range(16):
        cells[i] = bb.get_cell(board, i)
    real = scaled = fills = crossings = 0
    tiles, out = np.zeros(4, np.int64), np.zeros(4, np.int64)
    for line in range(4):
        n = 0
        for k in range(4):
            e = cells[_cell(action, line, k)]
            if e:
                tiles[n] = e
                n += 1
        out[:] = 0
        m = i = 0
        while i < n:
            if i + 1 < n and tiles[i] == tiles[i + 1] and tiles[i] < bb.MAX_EXPONENT:
                made = tiles[i] + 1
                out[m] = made
                real += 1 << made
                scaled += (1 << (made - 1)) if made >= gap + 2 else (1 << made)
                fills += made == gap
                crossings += made == gap + 1
                i += 2
            else:
                out[m] = tiles[i]
                i += 1
            m += 1
        for k in range(4):
            cells[_cell(action, line, k)] = out[k]
    after = np.uint64(0)
    for i in range(16):
        after |= np.uint64(cells[i]) << np.uint64(4 * i)
    return after, real, scaled, fills, crossings


@njit
def could_part(board):
    """Whether the real tree from a board with a gap could differ from the halved one within three moves, by a test that
    never says no wrongly. They differ only once a tile the size of the gap is on the board, or where two equal tiles
    above the gap merge and leave a larger gap (a leaf FRESH reads otherwise). A tile the size of the gap needs the
    tiles one to three sizes below it to sum to its size, or, with the gap at the 32 or below, a spawned tile's help."""
    gap = bb.largest_gap(board)
    if gap <= 5:
        return gap > 0
    total = above = 0
    for i in range(16):
        e = bb.get_cell(board, i)
        if gap - 3 <= e < gap:
            total += 1 << e
        if e > gap:
            if above & (1 << e):
                return True
            above |= 1 << e
    return total >= 1 << gap


@njit
def _real_state(w, lay, gap, flags, board, depth, table):
    best = -np.inf
    for action in range(bb.NUM_ACTIONS):
        after, real, scaled, _, _ = moved(board, action, gap)
        if after != board:
            best = max(best, (real if flags & REAL_REWARDS else scaled) + _real_afterstate(w, lay, gap, flags, after, depth - 1, table))
    return best if best > -np.inf else 0.0


@njit(inline="always")
def _real_afterstate(w, lay, gap, flags, afterstate, depth, table):
    if depth == 0:
        if flags & TERMINAL and guaranteed_terminal(afterstate):
            return 0.0
        read = halved_above_gap(afterstate) if flags & FRESH else bb.shift_above(afterstate, gap, -1)
        return evaluate(w, lay, read, read)
    slot = (afterstate * _HASH_MULTIPLIER + np.uint64(depth)) >> np.uint64(64 - _TABLE_BITS)
    search = table.current[0]
    if table.searches[slot] == search and table.boards[slot] == afterstate and table.depths[slot] == depth:
        return table.values[slot]
    cell_probability = 1.0 / bb.count_empty(afterstate)
    expected = 0.0
    for i in range(bb.NUM_CELLS):
        if bb.get_cell(afterstate, i) != 0:
            continue
        for exponent, spawn_probability in zip(_SPAWN_EXPONENTS, _SPAWN_PROBABILITIES):
            spawned = afterstate | (exponent << np.uint64(4 * i))
            expected += cell_probability * spawn_probability * _real_state(w, lay, gap, flags, spawned, depth, table)
    table.boards[slot], table.depths[slot], table.values[slot], table.searches[slot] = afterstate, depth, expected, search
    return expected


@njit
def real_values(w, lay, flags, board, depth, table):
    """Each move's value from a real board holding a 32768 with a gap, by the real tree."""
    table.current[0] += 1
    gap, out = bb.largest_gap(board), np.full(bb.NUM_ACTIONS, np.nan)
    for action in range(bb.NUM_ACTIONS):
        after, real, scaled, _, _ = moved(board, action, gap)
        if after != board:
            out[action] = (real if flags & REAL_REWARDS else scaled) + _real_afterstate(w, lay, gap, flags, after, depth - 1, table)
    return out


@njit
def decide(w0, lay0, wa, la, flags, depth, board, table):
    """The move values the player reads for a real board: the first network before the first 16384, the second after."""
    if flags & REAL and bb.max_exponent(board) >= 15 and (could_part(board) or (flags & REAL_REWARDS and bb.largest_gap(board) > 0)):
        return real_values(wa, la, flags, board, depth, table)
    root, late, boundary = prepare(board)
    if late:
        return values(wa, la, boundary, flags, root, depth, table)
    return values(w0, lay0, False, flags & ~ALIAS, root, depth, table)


@njit
def first_best(move_values):
    """The first of the best moves, -1 if none is legal: the reference's tie rule."""
    best = -1
    for a in range(4):
        if not np.isnan(move_values[a]) and (best < 0 or move_values[a] > move_values[best]):
            best = a
    return best


@njit(nogil=True)
def game(w0, lay0, wa, la, flags, depth, to32, board0, score0, rng, trace, stages):
    """(score, largest tile, first board holding a 16384 or 0, last board, decisions recorded). Every board a move was
    chosen from goes to `trace` while it has room, with its part of the game in `stages`: 0 before the first 16384,
    1 from it to the first board holding the 16384, 8192 and 4096, 2 from there to the first 32768, 3 after it."""
    board, score = np.uint64(board0), score0
    if board == 0:
        bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
        board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, handover, stage, recorded = new_transpositions(), np.uint64(0), 0, 0
    while True:
        top = bb.max_exponent(board)
        if top >= 15:
            stage = 3
        elif top == 14:
            if handover == 0:
                handover = board
            stage = 2 if stage == 2 or bb.largest_gap(board) < 12 else 1
        if recorded < len(trace):
            trace[recorded], stages[recorded] = board, stage
            recorded += 1
        best = first_best(decide(w0, lay0, wa, la, flags, depth, board, table))
        if best < 0:
            return score, 1 << bb.max_exponent(board), handover, board, recorded
        board, reward = bb.move(board, best)
        score += reward
        board = bb.spawn_tile_seeded(board, rng)
        if has_two_top_tiles(board):
            return score, 1 << (bb.MAX_EXPONENT + 1), handover, board, recorded
        if to32 and bb.max_exponent(board) >= 15:
            return score, 1 << bb.max_exponent(board), handover, board, recorded
