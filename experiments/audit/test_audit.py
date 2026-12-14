"""Tests of the audit's experimental player that need no checkpoint. From the repository root:
    uv run pytest experiments/audit/test_audit.py -q"""
import itertools, sys
import numpy as np
import pytest
sys.path.insert(0, ".")
from experiments.audit import player
from deep_2048.game import bitboard as bb


def has_move(grid):
    """Whether the real game allows a move: an empty cell, or two equal tiles side by side (two 32768s included)."""
    for r, c in itertools.product(range(4), range(4)):
        if grid[r][c] == 0:
            return True
        if c < 3 and grid[r][c] == grid[r][c + 1]:
            return True
        if r < 3 and grid[r][c] == grid[r + 1][c]:
            return True
    return False


def terminal_after_spawn(grid):
    """The transparent reference: every 2 or 4 on every empty cell leaves no move. Raises for a board with no empty cell."""
    empties = [(r, c) for r, c in itertools.product(range(4), range(4)) if grid[r][c] == 0]
    if not empties:
        raise ValueError("an afterstate has an empty cell")
    for (r, c), exponent in itertools.product(empties, (1, 2)):
        spawned = [row[:] for row in grid]
        spawned[r][c] = exponent
        if has_move(spawned):
            return False
    return True


def pack(grid):
    return np.uint64(sum(grid[r][c] << (4 * (4 * r + c)) for r, c in itertools.product(range(4), range(4))))


def symmetries(grid):
    out, g = [], [row[:] for row in grid]
    for _ in range(4):
        g = [list(row) for row in zip(*g[::-1])]
        out += [g, [row[::-1] for row in g]]
    return out


# exponents: one empty cell at the top left, whose neighbours decide which spawn can merge
BOTH = [[0, 3, 5, 3], [3, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]        # neighbours 8 and 8: neither a 2 nor a 4 merges
ONLY_TWO = [[0, 2, 5, 3], [3, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]    # a 4 merges with the 4 beside it; a 2 does not
ONLY_FOUR = [[0, 1, 5, 3], [3, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]   # a 2 merges with the 2 beside it; a 4 does not
NEITHER = [[0, 1, 5, 3], [2, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]     # a 2 merges right, a 4 merges down
LARGE = [[0, 15, 14, 13], [15, 12, 11, 10], [9, 8, 7, 6], [5, 4, 3, 13]]  # large tiles, no pair, neighbours 32768 and 32768
CAPPED = [[0, 3, 5, 3], [3, 5, 3, 5], [5, 3, 15, 15], [3, 5, 3, 5]]    # no merge but two 32768s side by side


@pytest.mark.parametrize("grid, deaths", [(BOTH, 2), (ONLY_TWO, 1), (ONLY_FOUR, 1), (NEITHER, 0), (LARGE, 2), (CAPPED, 0)])
def test_spawn_deaths_agree_with_the_reference_in_every_symmetry(grid, deaths):
    for g in symmetries(grid):
        board = pack(g)
        assert bb.count_empty(board) == 1
        assert player.spawn_deaths(board) == (deaths, 2)
        assert player.guaranteed_terminal(board) == terminal_after_spawn(g) == (deaths == 2)


def test_the_two_single_spawn_cases_die_on_the_right_tile():
    for grid, dying in ((ONLY_TWO, 1), (ONLY_FOUR, 2)):
        for exponent in (1, 2):
            spawned = [row[:] for row in grid]
            spawned[0][0] = exponent
            assert player.dead(pack(spawned)) == (exponent == dying) == (not has_move(spawned))


def test_two_or_more_empty_cells_are_never_terminal():
    grid = [row[:] for row in BOTH]
    grid[3][3] = 0
    assert player.spawn_deaths(pack(grid)) == (0, 4) and not player.guaranteed_terminal(pack(grid)) and not terminal_after_spawn(grid)


def test_a_full_board_is_not_an_afterstate():
    grid = [row[:] for row in BOTH]
    grid[0][0] = 4
    assert player.spawn_deaths(pack(grid)) == (0, 0) and not player.guaranteed_terminal(pack(grid))
    with pytest.raises(ValueError):
        terminal_after_spawn(grid)


def test_the_capped_pair_is_a_move_not_a_death():
    full = [row[:] for row in CAPPED]
    full[0][0] = 1
    board = pack(full)
    assert bb.is_game_over(board) and player.has_top_pair(board) and not player.dead(board) and has_move(full)


def test_random_one_empty_boards_agree_with_the_reference():
    rng = np.random.default_rng(0)
    seen = {True: 0, False: 0}
    for low in (1, 3):  # with 2s and 4s among the tiles, then without: a spawn can merge only in the first
        for _ in range(10_000):
            grid = rng.integers(low, 14, (4, 4)).tolist()
            r, c = rng.integers(0, 4, 2)
            grid[r][c] = 0
            verdict = terminal_after_spawn(grid)
            assert player.guaranteed_terminal(pack(grid)) == verdict
            seen[verdict] += 1
    assert min(seen.values()) > 500


def test_the_slow_reference_moves_as_the_bitboard_does():
    from experiments.audit import slow
    rng = np.random.default_rng(1)
    legal = 0
    for _ in range(4_000):
        grid = rng.choice([0, 0, 1, 2, 3, 3, 4, 9, 13, 14, 15], (4, 4)).tolist()
        board = np.uint64(slow.pack(grid))
        assert slow.to_grid(board) == grid
        for action in range(4):
            after, reward = bb.move(board, action)
            slow_after, slow_reward, merges = slow.move(grid, action)
            assert slow.pack(slow_after) == int(after) and slow_reward == reward == sum(1 << e for e in merges)
            assert slow.potential(slow_after) - slow.potential(grid) == reward
            legal += int(after != board)
        assert slow.largest_gap(grid) == bb.largest_gap(board)
        assert {slow.pack(g) for g in slow.symmetries(grid)} == {int(s) for s in bb.symmetries(board)}
        assert slow.terminal_after_spawn(grid) == bool(player.guaranteed_terminal(board)) if bb.count_empty(board) else True
        chances = [chance for chance, _ in slow.spawns(grid)]
        assert not chances or abs(sum(chances) - 1) < 1e-12
    assert legal > 8_000


def test_a_spawned_four_adds_four_to_the_potential_and_a_two_nothing():
    from experiments.audit import slow
    grid = [[0, 3, 5, 3], [3, 5, 3, 5], [5, 3, 5, 3], [3, 5, 3, 5]]
    gains = sorted(slow.potential(g) - slow.potential(grid) for _, g in slow.spawns(grid))
    assert gains == [0, 4]


def test_the_cell_by_cell_move_is_the_bitboards_and_scales_rewards_by_the_gap():
    from experiments.audit import shadow, slow
    rng = np.random.default_rng(2)
    for _ in range(3_000):
        grid = rng.choice([0, 0, 1, 2, 3, 3, 4, 9, 10, 13, 14, 15], (4, 4)).tolist()
        board, gap = np.uint64(slow.pack(grid)), int(rng.integers(1, 14))
        for action in range(4):
            after, reward = bb.move(board, action)
            mine, real, scaled, fills, crossings = shadow.moved(board, action, gap)
            merges = slow.move(grid, action)[2]
            assert mine == after and real == reward
            assert scaled == sum(1 << (m - 1) if m >= gap + 2 else 1 << m for m in merges)
            assert fills == merges.count(gap) and crossings == merges.count(gap + 1)


def test_the_synthetic_counterexample_merges_on_the_halved_board_and_not_on_the_real_one():
    from experiments.audit import shadow, slow
    # the largest missing tile is the 4096: the 8192 reads as a 4096 on the halved board
    real = [[15, 14, 13, 1], [10, 9, 8, 7], [6, 5, 4, 3], [11, 11, 13, 0]]
    assert slow.largest_gap(real) == 12
    halved = slow.halved_above_gap(real)
    assert halved[3] == [11, 11, 12, 0] and halved[0] == [14, 13, 12, 1]
    real_after, real_reward, _ = slow.move(real, 2)
    halved_after, halved_reward, _ = slow.move(halved, 2)
    assert real_after[3] == [12, 13, 0, 0] and halved_after[3] == [12, 12, 0, 0] and real_reward == halved_reward == 4096
    board = np.uint64(slow.pack(real))
    after, _, scaled, fills, _ = shadow.moved(board, 2, 12)
    assert fills == 1 and scaled == 4096 and bb.shift_above(after, 12, -1) == np.uint64(slow.pack(halved_after))
    # the next move left merges the two 4096s of the halved board; the real board's 4096 and 8192 stay apart,
    # and with no other row free to slide, that move is legal on the halved board and not on the real one
    assert slow.move(halved_after, 2)[2] == [13] and slow.move(real_after, 2)[0] == real_after


def test_the_halved_scale_rewards_are_the_halved_boards_potential_gained_except_where_two_gap_tiles_merge():
    from experiments.audit import slow
    rng = np.random.default_rng(3)
    halved = lambda board, gap: slow.potential(slow.to_grid(bb.shift_above(np.uint64(board), gap, -1)))
    crossed = 0
    for _ in range(3_000):
        grid = rng.choice([0, 0, 1, 2, 3, 3, 4, 9, 10, 10, 13, 14, 15], (4, 4)).tolist()
        board, gap = np.uint64(slow.pack(grid)), int(rng.choice([2, 3, 5, 9, 11, 12]))
        for action in range(4):
            after, _, scaled, _, crossings = player.moved(board, action, gap)
            assert scaled - (halved(after, gap) - halved(board, gap)) == crossings * (gap + 1) * (1 << gap)
            crossed += crossings
    assert crossed > 100


def test_where_the_test_says_the_trees_cannot_part_no_move_within_three_parts_them():
    from experiments.audit import shadow, slow
    rng = np.random.default_rng(4)
    said_no = parted = 0
    for _ in range(600):
        gap = int(rng.integers(1, 14))
        above = [e for e in range(gap + 1, 16)]
        if rng.random() < .15 and gap < 13:
            above.append(int(rng.integers(gap + 1, 15)))
        below = rng.choice([0, 0, 0, 1, 1, 2, 2, 3] + [e for e in range(max(gap - 4, 1), gap)] * 2, 16 - len(above)).tolist() if gap > 1 else [0] * (16 - len(above))
        cells = above + below
        rng.shuffle(cells)
        board = np.uint64(slow.pack([cells[i:i + 4] for i in (0, 4, 8, 12)]))
        if bb.largest_gap(board) != gap:
            continue
        if not player.could_part(board):
            said_no += 1
            assert shadow.partings(board, gap, 3) == 0
        else:
            parted += shadow.partings(board, gap, 3) > 0
    assert said_no > 100 and parted > 100


@pytest.mark.parametrize("tiles, premium", [
    ([14, 13, 12, 11, 10, 8, 8], player.ALIAS_FULL), ([14, 13, 12, 11, 8, 8], player.ALIAS_TO_2048), ([14, 13, 12, 11, 10, 9], 0.0),
    ([14, 13, 12, 10, 8], 0.0), ([15, 14, 13, 12, 11, 10], 0.0), ([13, 12, 11, 10], 0.0)])
def test_the_alias_premium_is_for_the_chain_below_a_16384_with_no_512(tiles, premium):
    board = np.uint64(sum(e << (4 * i) for i, e in enumerate(tiles)))
    assert player.alias_premium(board) == premium
