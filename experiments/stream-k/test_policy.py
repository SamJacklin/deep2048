"""Tests of Stream K's routing rule that need no checkpoint. From the repository root:
    uv run pytest experiments/stream-k/test_policy.py -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
from deep_2048.game import bitboard as bb  # noqa: E402
import player  # noqa: E402
from policy import ARMS, THRESHOLDS, X, Y, choose_expert, expert, real_mass  # noqa: E402

CHAIN = (16384, 8192, 4096, 2048, 1024)  # mass 31,744
WINDOWED = ("K0-sham", "K1", "K2", "K3", "K4")


def board(*tiles):
    """A board holding these tile faces, in cell order."""
    assert len(tiles) <= 16
    return np.uint64(sum((tile.bit_length() - 1) << (4 * i) for i, tile in enumerate(tiles)))


def with_mass(mass):
    """A board with a 16384 as its largest tile and this mass: the chain to the 1024 and the rest in distinct smaller tiles."""
    rest = mass - sum(CHAIN)
    assert 0 <= rest < 1024 and rest % 2 == 0
    made = board(*CHAIN, *(1 << bit for bit in range(1, 10) if rest >> bit & 1))
    assert real_mass(made) == mass and bb.max_exponent(made) == 14
    return made


def test_mass_is_the_sum_of_real_faces():
    assert real_mass(np.uint64(0)) == 0
    assert real_mass(board(2)) == 2
    assert real_mass(board(2, 4, 4, 32768, 16384)) == 49162
    assert real_mass(board(*[32768] * 16)) == 16 * 32768


def test_k1_at_the_window_edges():
    masses = (31_998, 32_000, 32_002, 32_510, 32_512, 32_514)
    assert [choose_expert(with_mass(m), "K1") for m in masses] == ["split512", "split64", "split64", "split64", "split512", "split512"]


def test_a_four_that_skips_the_entry_mass_still_enters():
    before = with_mass(31_998)
    after = before | (np.uint64(2) << np.uint64(4 * 15))
    assert bb.get_cell(before, 15) == 0 and real_mass(after) == 32_002
    assert choose_expert(before, "K1") == "split512" and choose_expert(after, "K1") == "split64"
    before = with_mass(32_510)
    after = before | (np.uint64(2) << np.uint64(4 * 15))
    assert real_mass(after) == 32_514 and choose_expert(before, "K1") == "split64" and choose_expert(after, "K1") == "split512"


@pytest.mark.parametrize("arm, enter, leave", [("K1", 32_000, 32_512), ("K2", 32_256, 32_512), ("K3", 31_744, 32_512), ("K4", 32_000, 32_768), ("K0-sham", 32_000, 32_512)])
def test_each_window_is_half_open(arm, enter, leave):
    inside = ARMS[arm].alternate
    for mass in range(31_744, 32_766, 2):
        assert choose_expert(with_mass(mass), arm) == (inside if enter <= mass < leave else "split512"), (arm, mass)


def test_single_expert_arms_ignore_mass():
    for mass in range(31_744, 32_766, 2):
        assert choose_expert(with_mass(mass), "K0") == "split512" and choose_expert(with_mass(mass), "K5") == "split64"


def test_the_sham_routes_as_k1_with_split512_in_both_slots():
    assert ARMS["K0-sham"][:3] == ARMS["K1"][:3] and ARMS["K0-sham"].alternate == "split512" and ARMS["K1"].alternate == "split64"
    for mass in range(31_744, 32_766, 2):
        b = with_mass(mass)
        assert expert(b, *ARMS["K0-sham"][:2], *ARMS["K0-sham"].route) == expert(b, *ARMS["K1"][:2], *ARMS["K1"].route)
        assert choose_expert(b, "K0-sham") == "split512"


def test_the_main_network_plays_before_the_first_16384_in_every_arm():
    opening = board(8192, 8192, 8192, 4096, 2048, 1024, 256)
    assert real_mass(opening) == 32_000 and bb.max_exponent(opening) == 13
    assert all(choose_expert(opening, arm) == "main" for arm in ARMS)
    assert all(choose_expert(board(2, 2), arm) == "main" for arm in ARMS)


def test_split512_plays_after_the_first_32768_in_every_arm():
    for late in (board(32768, 2), board(32768, 16384, 8192, 4096, 2048, 1024, 256), board(32768, 32768, 4)):
        assert all(choose_expert(late, arm) == "split512" for arm in ARMS)


def test_mass_at_32768_without_the_tile_is_not_the_tile():
    full = board(16384, 8192, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 2)
    assert real_mass(full) == 32_768 and bb.max_exponent(full) == 14
    assert [choose_expert(full, arm) for arm in ("K0", "K0-sham", "K1", "K2", "K3", "K4", "K5")] == ["split512"] * 6 + ["split64"]
    assert choose_expert(with_mass(32_766), "K4") == "split64"


def test_crossed_paths_name_their_three_networks():
    for name, arm in ARMS.items():
        if name.startswith("D"):
            want = ["split64" if c == "6" else "split512" for c in name[1:]]
            assert [choose_expert(with_mass(m), name) for m in (31_998, 32_256, 32_600)] == want
    assert ARMS["D555"].route == ARMS["K0"].route and ARMS["D565"].route == ARMS["K1"].route and ARMS["D666"].route == ARMS["K5"].route


def test_a_windowed_arm_gives_the_alternate_one_turn():
    for arm in WINDOWED:
        slots = [expert(with_mass(m), *ARMS[arm][:2], *ARMS[arm].route) for m in range(31_744, 32_766, 2)]
        assert sum(slot == Y and (i == 0 or slots[i - 1] != Y) for i, slot in enumerate(slots)) == 1 and X in slots


def test_a_move_keeps_the_mass_and_a_spawn_adds_two_or_four():
    rng, checked = np.random.default_rng(1), 0
    for _ in range(2_000):
        b = np.uint64(0)
        for i in range(16):
            b |= np.uint64(rng.integers(0, 12)) << np.uint64(4 * i)
        for action in range(4):
            after = np.uint64(bb.move(b, action)[0])
            assert real_mass(after) == real_mass(b)
            if after != b:
                spawned = np.uint64(bb.spawn_tile_seeded(after, rng))
                assert real_mass(spawned) - real_mass(after) in (2, 4)
                checked += 1
    assert checked > 1_000


def test_a_full_board_with_a_merge_is_alive():
    alive = board(2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 16384, 16384, 4, 2)
    dead = board(2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 16384, 8192, 4, 2)
    assert bb.count_empty(alive) == 0 and player.legal_moves(alive) == 2
    assert bb.count_empty(dead) == 0 and player.legal_moves(dead) == 0
    assert real_mass(alive) >= 32_768 and bb.max_exponent(alive) == 14


def test_thresholds_are_the_plans():
    assert THRESHOLDS == (31_744, 32_000, 32_256, 32_512, 32_768)
    assert all(b - a == 256 for a, b in zip(THRESHOLDS, THRESHOLDS[1:]))
