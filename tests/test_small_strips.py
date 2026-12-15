"""Choosing which of the two strip tables a network has (small_strips), against a reference written from the
description alone: grids turned and flipped with numpy, each table's cells read one by one."""
from pathlib import Path

import numpy as np
import pytest

from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import NETWORKS, CoherenceTraces, NTupleNetwork, TupleLayout, parse_shapes, update, update_coherent, weight_indices
from deep_2048.game import bitboard as bb

PAIR = ((0, 1),)
SPLIT = {"downgrade_tile": 16384, "downgrade_rule": "split512", "small_tables": True}
NINES = "0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64,0-1-2-4-5-6-8-9-10@64"
TOP, MIDDLE = tuple(range(8)), tuple(range(4, 12))
SHAPES = parse_shapes("0-1-2-4-5-6@16,1-2-5-6-9@64,0-4-8-12@128")


def boards(n: int, seed: int = 0) -> list[np.uint64]:
    """Boards of mostly small tiles, so every table is read on some and skipped on others."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        exponents = rng.choice(12, size=16, p=[0.2, 0.14, 0.13, 0.12, 0.1, 0.09, 0.08, 0.06, 0.03, 0.02, 0.02, 0.01])
        out.append(np.uint64(bb.from_array(np.where(exponents > 0, 1 << exponents, 0).reshape(4, 4))))
    return out


def reference_reads(board: np.uint64, strips: str, shapes: tuple[tuple[tuple[int, ...], int], ...]) -> list[int]:
    """Every small-tile weight the board reads, counted from the start of the small-tile tables: the strips the network
    has (3 bits a cell, the first cell lowest), then each shape (base its largest exponent + 1, the first cell highest)."""
    grid = np.array([[int(bb.get_cell(board, 4 * r + c)) for c in range(4)] for r in range(4)])
    tables = [cells for name, cells in (("top", TOP), ("middle", MIDDLE)) if strips in ("both", name)]
    starts = [k * 8**8 for k in range(len(tables))]
    at = len(tables) * 8**8
    reads = []
    for turned in [np.rot90(g, k) for g in (grid, grid.T) for k in range(4)]:
        flat = turned.reshape(16)
        for start, cells in zip(starts, tables):
            if all(flat[c] <= 7 for c in cells):
                reads.append(start + sum(int(flat[c]) << (3 * k) for k, c in enumerate(cells)))
        offset = at
        for cells, tile in shapes:
            limit = tile.bit_length() - 1
            if all(flat[c] <= limit for c in cells):
                index = 0
                for c in cells:
                    index = index * (limit + 1) + int(flat[c])
                reads.append(offset + index)
            offset += (limit + 1) ** len(cells)
    return reads


def test_weight_counts_follow_the_strips_and_shapes() -> None:
    def count(strips: str, shapes: str) -> int:
        return TupleLayout.build(NETWORKS["8x6"], **SPLIT, small_shapes=parse_shapes(shapes), small_strips=strips).n_weights

    two_nines = "0-1-2-3-4-5-6-7-8@64,0-1-2-3-4-5-6-7-9@64"
    assert count("both", NINES) == 288_832_981
    assert count("top", NINES) == count("middle", NINES) == 272_055_765
    assert count("none", NINES) == 255_278_549
    assert count("both", two_nines) == 248_479_374
    assert count("both", two_nines + ",0-1-2-4-5-6-8-9@64") == 254_244_175
    assert count("both", two_nines + ",0-1-2-4-5-6-8-9@128") == 265_256_590
    assert count("both", two_nines + ",0-1-2-4-5-6-8-9-10@128") == 382_697_102
    assert count("both", two_nines + ",0-1-2-4-5-6-8-9@128,1-2-5-6-9-10-13-14@128") == 282_033_806
    assert count("none", NINES + ",1-2-3-5-6-7-9-10-11@64") == 295_632_156
    assert count("both", NINES + ",0-1-2-4-5-6-8-9@128") == 305_610_197
    assert count("both", NINES + ",1-2-3-5-6-7-9-10-11@64") == 329_186_588
    assert count("both", two_nines + ",0-1-2-4-5-6-8-9@32") == 248_479_374 + 6**8
    # the shapes' tables follow the strips a network has
    for strips, n in (("both", 2), ("top", 1), ("middle", 1), ("none", 0)):
        sharing = TupleLayout.build(NETWORKS["8x6"], **SPLIT, small_shapes=parse_shapes(NINES), small_strips=strips).sharing
        assert sharing.small_offset == 8 * 16**6 and list(sharing.shape_offsets) == [n * 8**8 + k * 7**9 for k in range(3)]


@pytest.mark.parametrize("strips", ["both", "top", "middle", "none"])
def test_reads_match_the_reference(strips: str) -> None:
    network = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips=strips)
    start = network.layout.sharing.small_offset
    read_any = 0
    for board in boards(400):
        indices = weight_indices(network.layout, board, board)
        small = sorted(int(i) - start for i in indices[indices >= start])
        assert small == sorted(reference_reads(board, strips, SHAPES))
        read_any += bool(small)
    assert read_any > 100


@pytest.mark.parametrize("strips", ["top", "middle", "none"])
def test_updates_move_each_weight_once_per_read(strips: str) -> None:
    network = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips=strips)
    start, n = network.layout.sharing.small_offset, network.weights.size
    weights, coherent, traces = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), CoherenceTraces.zeros(n)
    for board in boards(40, seed=1):
        reads = np.array(reference_reads(board, strips, SHAPES), dtype=np.int64) + start
        places, counts = np.unique(reads, return_counts=True)
        update(weights, network.layout, board, board, 0.5)
        update_coherent(coherent, traces, network.layout, board, board, 0.5, 1.0)
        assert weights[places] == pytest.approx(0.5 * counts)
        # a fresh weight read twice moves at the full rate both times: its sums agree after the first read
        assert coherent[places] == pytest.approx(0.5 * counts) and traces.abs_errors[places] == pytest.approx(counts)
        assert np.count_nonzero(weights[start:]) == len(places) == np.count_nonzero(traces.abs_errors[start:])
        for array in (weights, coherent, traces.errors, traces.abs_errors):
            array[weight_indices(network.layout, board, board)] = 0


@pytest.mark.parametrize(("strips", "cells"), [("top", TOP), ("middle", MIDDLE)])
def test_a_strip_table_learns_as_the_same_cells_given_as_a_shape(strips: str, cells: tuple[int, ...]) -> None:
    strip = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips=strips)
    shape = NTupleNetwork(PAIR, **SPLIT, small_shapes=((cells, 128),) + SHAPES, small_strips="none")
    assert strip.weights.size == shape.weights.size
    traces = [CoherenceTraces.zeros(strip.weights.size), CoherenceTraces.zeros(shape.weights.size)]
    rng = np.random.default_rng(2)
    played = boards(300, seed=3)
    for _ in range(3):
        for board in played:
            error = float(rng.normal(scale=100.0))
            for network, sums in zip((strip, shape), traces):
                update_coherent(network.weights, sums, network.layout, board, board, 0.1, error)
    assert np.array_equal(np.sort(strip.weights), np.sort(shape.weights))
    assert np.array_equal(np.sort(traces[0].abs_errors), np.sort(traces[1].abs_errors))
    for board in played + boards(100, seed=4):
        assert strip.value(board) == pytest.approx(shape.value(board), rel=1e-9, abs=1e-6)


def test_both_strips_read_as_before_and_one_strip_is_its_half() -> None:
    both = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES)
    top = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips="top")
    middle = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips="middle")
    start, block = both.layout.sharing.small_offset, 8**8
    for board in boards(200, seed=5):
        small = lambda n: sorted(int(i) - start for i in (x for x in weight_indices(n.layout, board, board) if x >= start))
        reads = small(both)
        assert small(top) == sorted(i for i in reads if i < block) + sorted(i - block for i in reads if i >= 2 * block)
        assert small(middle) == sorted(i - block for i in reads if i >= block)


def test_the_choice_is_saved_and_checked(tmp_path: Path) -> None:
    network = NTupleNetwork(PAIR, **SPLIT, small_shapes=SHAPES, small_strips="middle")
    board = boards(1, seed=6)[0]
    update(network.weights, network.layout, board, board, 1.5)
    network.save(tmp_path / "n.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.1, temporal_coherence=False, optimizer="td"))
    loaded, _ = NTupleNetwork.load(tmp_path / "n.npz")
    (tmp_path / "n.npz").unlink()
    assert loaded.small_strips == "middle" and loaded.features == network.features and loaded.value(board) == network.value(board)
    assert loaded.features["small_strips"] == "middle" and "small_strips" not in NTupleNetwork(PAIR, **SPLIT).features
    for bad in ({"small_strips": "outer"}, {"small_strips": "none"}, {"small_strips": "top", "small_tables": False}):
        with pytest.raises(ValueError, match="small_"):
            NTupleNetwork(PAIR, **{"downgrade_tile": 16384, "small_tables": True} | bad)
