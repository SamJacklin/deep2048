import json
from pathlib import Path

import numpy as np
import pytest

from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import AREA_WEIGHTS, NETWORKS, SCALE_WEIGHTS, SMALL_TABLES, TUPLES, CoherenceTraces, NTupleNetwork, TupleLayout
from deep_2048.agents.ntuple.network import NINTH_WEIGHTS, SMALL_BLOCKS, area_index, load_traces, network_name, parse_shapes, small_index, update, update_coherent, weight_indices
from deep_2048.game import bitboard as bb

from tests.helpers import SMALL_TUPLES, random_boards, symmetry_grids


def random_network(seed: int) -> NTupleNetwork:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    network.weights[:] = np.random.default_rng(seed).normal(size=network.weights.shape)
    return network


def reference_indices(network: NTupleNetwork, board: np.ndarray) -> list[int]:
    """List the weights the network reads for a board, in read order, the slow, obvious way."""
    exponents = np.where(board == 0, 0, np.log2(np.maximum(board, 1))).astype(int).reshape(-1)
    indices = []
    offset = 0
    for cells in network.tuples:
        for symmetry in symmetry_grids():
            transformed = exponents[symmetry.reshape(-1)]
            indices.append(offset + sum(int(transformed[c]) << (4 * k) for k, c in enumerate(cells)))
        offset += 16 ** len(cells)
    return indices


def reference_value(network: NTupleNetwork, board: np.ndarray) -> float:
    return sum(float(network.weights[i]) for i in reference_indices(network, board))


def test_full_network_size() -> None:
    network = NTupleNetwork()
    assert network.tuples == TUPLES
    assert network.weights.size == 2 * 16**4 + 2 * 16**6
    assert network.n_features == 32


def test_named_networks_read_the_reference_weights() -> None:
    for name, tuples in NETWORKS.items():
        network = NTupleNetwork(tuples=tuples)
        assert network_name(network.tuples) == name
        for board in random_boards(20, seed=10):
            network.update(bb.from_array(board), 1.0)
            indices = reference_indices(network, board)
            touched = np.flatnonzero(network.weights)
            np.testing.assert_array_equal(touched, np.unique(indices))
            np.testing.assert_array_equal(network.weights[touched], np.bincount(indices)[touched])
            network.weights[touched] = 0
    assert network_name(SMALL_TUPLES) is None


def test_symmetries_match_numpy_rotations() -> None:
    grids = symmetry_grids()
    assert len({g.tobytes() for g in grids}) == 8
    for board in random_boards(500, seed=8):
        symmetric_boards = bb.symmetries(bb.from_array(board))
        for symmetric_board, grid in zip(symmetric_boards, grids):
            expected = board.reshape(-1)[grid.reshape(-1)].reshape(4, 4)
            np.testing.assert_array_equal(bb.to_array(np.uint64(symmetric_board)), expected)


def test_value_matches_reference() -> None:
    network = random_network(0)
    for board in random_boards(500, seed=1):
        assert np.isclose(network.value(bb.from_array(board)), reference_value(network, board))


def test_value_is_symmetric() -> None:
    network = random_network(2)
    for board in random_boards(200, seed=3):
        expected = network.value(bb.from_array(board))
        for symmetry in symmetry_grids():
            transformed = board.reshape(-1)[symmetry.reshape(-1)].reshape(4, 4)
            assert np.isclose(network.value(bb.from_array(transformed)), expected)


def test_update() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    board = bb.from_array(random_boards(1, seed=4)[0])

    network.update(board, 1.0)
    # A weight read by several pairs gets +1 from each, so the value is a sum of squared hit counts
    hit = network.weights[network.weights != 0]
    assert hit.sum() == network.n_features
    assert network.value(board) == float((hit**2).sum())


def test_coherent_update_matches_reference() -> None:
    network = random_network(5)
    traces = CoherenceTraces.zeros(network.weights.size)
    weights, errors, abs_errors = network.weights.astype(np.float64), np.zeros(network.weights.size), np.zeros(network.weights.size)
    rng = np.random.default_rng(6)

    for board in random_boards(100, seed=6):
        error = float(rng.normal())
        update_coherent(network.weights, traces, network.layout, bb.from_array(board), bb.from_array(board), 0.1, error)
        for i in reference_indices(network, board):
            coherence = abs(errors[i]) / abs_errors[i] if abs_errors[i] > 0 else 1.0
            weights[i] += 0.1 * coherence * error
            errors[i] += error
            abs_errors[i] += abs(error)

    np.testing.assert_allclose(network.weights, weights, atol=1e-4)
    np.testing.assert_allclose(traces.errors, errors, atol=1e-4)
    np.testing.assert_allclose(traces.abs_errors, abs_errors, atol=1e-4)


def test_save_and_load_round_trip(tmp_path) -> None:
    network = random_network(7)
    path = tmp_path / "net.npz"
    metadata = CheckpointMetadata(games_played=12, moves_played=3_456, learning_rate=0.01)
    network.save(path, metadata)

    loaded, loaded_metadata = NTupleNetwork.load(path)
    assert loaded.tuples == SMALL_TUPLES
    np.testing.assert_array_equal(loaded.weights, network.weights)
    assert loaded_metadata == metadata
    assert load_traces(path) is None
    assert not (tmp_path / "net.npz.tmp").exists()


def test_scale_sharing_features_match_reference() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES, downgrade_tile=1024, scale_feature=True)
    network.weights[:] = np.random.default_rng(11).normal(size=network.weights.shape)
    scale_offset = network.weights.size - SCALE_WEIGHTS
    checked = 0
    for board in random_boards(500, seed=12):
        packed = bb.from_array(board)
        read = bb.to_array(np.uint64(bb.downgrade(packed, 10)))
        checked += not np.array_equal(read, board)
        expected = reference_value(network, read) + float(network.weights[scale_offset + bb.large_tile_counts(packed)])
        assert np.isclose(network.value(packed), expected)
    assert checked > 100


def test_scale_term_when_downgraded_only_reads_downgraded_boards() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES, downgrade_tile=1024, scale_feature=True, scale_when_downgraded=True)
    network.weights[:] = np.random.default_rng(14).normal(size=network.weights.shape)
    scale_offset = network.weights.size - SCALE_WEIGHTS
    downgraded = 0
    for board in random_boards(500, seed=15):
        packed = bb.from_array(board)
        read = bb.to_array(np.uint64(bb.downgrade(packed, 10)))
        expected = reference_value(network, read)
        if not np.array_equal(read, board):
            expected += float(network.weights[scale_offset + bb.large_tile_counts(packed)])
            downgraded += 1
        assert np.isclose(network.value(packed), expected)
    assert 100 < downgraded < 500


def test_scale_sharing_features_survive_save_and_load(tmp_path) -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES, downgrade_tile=1024, scale_feature=True, scale_when_downgraded=True)
    network.save(tmp_path / "net.npz", CheckpointMetadata(games_played=1, moves_played=1, learning_rate=0.01))
    loaded, _ = NTupleNetwork.load(tmp_path / "net.npz")
    assert loaded.features == network.features
    assert loaded.layout.sharing == network.layout.sharing
    assert loaded.layout.sharing is not None and loaded.layout.sharing.downgrade_exponent == 10


def test_checkpoints_from_before_scale_sharing_still_load(tmp_path) -> None:
    network = random_network(13)
    metadata = CheckpointMetadata(games_played=1, moves_played=1, learning_rate=0.01)
    np.savez(tmp_path / "old.npz", weights=network.weights, tuples=json.dumps(network.tuples), metadata=metadata.model_dump_json())
    loaded, _ = NTupleNetwork.load(tmp_path / "old.npz")
    assert loaded.downgrade_tile is None and not loaded.scale_feature
    np.testing.assert_array_equal(loaded.weights, network.weights)


def test_save_and_load_coherence_traces(tmp_path) -> None:
    network = random_network(8)
    traces = CoherenceTraces(*np.random.default_rng(9).normal(size=(2, network.weights.size)).astype(np.float32))
    path = tmp_path / "net.npz"
    network.save(path, CheckpointMetadata(games_played=1, moves_played=1, learning_rate=0.01, temporal_coherence=True), traces)

    loaded = load_traces(path)
    assert loaded is not None
    np.testing.assert_array_equal(loaded.errors, traces.errors)
    np.testing.assert_array_equal(loaded.abs_errors, traces.abs_errors)


def test_coherence_sums_decay_before_each_update() -> None:
    from deep_2048.agents.ntuple.network import _update_coherent_weight

    def sums(decay: float, errors: list[float]) -> tuple[float, float]:
        weights = np.zeros(1, dtype=np.float32)
        traces = CoherenceTraces(np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32), decay)
        for error in errors:
            _update_coherent_weight(weights, traces, 0, 0.1, error)
        return float(traces.errors[0]), float(traces.abs_errors[0])

    assert sums(1.0, [1.0, -1.0]) == (0.0, 2.0)  # no decay: the errors cancel for good
    assert sums(0.5, [1.0, -1.0]) == (-0.5, 1.5)
    assert sums(0.5, [1.0, 1.0, 1.0]) == (1.75, 1.75)


def test_coherence_sums_keep_registering_small_errors_once_large() -> None:
    from deep_2048.agents.ntuple.network import _update_coherent_weight

    weights = np.zeros(1, dtype=np.float32)
    traces = CoherenceTraces.from_arrays(np.zeros(1), np.full(1, 3e11))  # as large as the long run's biggest sum
    assert traces.abs_errors.dtype == np.float64
    _update_coherent_weight(weights, traces, 0, 0.0, 111.0)  # the long run's median error size
    assert traces.abs_errors[0] == 3e11 + 111.0
    assert np.float32(3e11) + np.float32(111.0) == np.float32(3e11)  # what float32 sums lost


def test_the_12x6_network_adds_four_shapes_no_symmetry_of_the_8x6_covers() -> None:
    def images(cells: tuple[int, ...]) -> set[frozenset[int]]:
        points, found = [divmod(cell, 4) for cell in cells], set()
        for _ in range(4):
            points = [(column, 3 - row) for row, column in points]  # a quarter turn
            found |= {frozenset(4 * r + c for r, c in points), frozenset(4 * r + 3 - c for r, c in points)}
        return found

    assert len(NETWORKS["12x6"]) == 12
    assert len({min(images(cells), key=sorted) for cells in NETWORKS["12x6"]}) == 12


def test_small_tile_tables_read_the_top_and_middle_rows_of_each_symmetry_that_qualifies() -> None:
    layout = TupleLayout.build(SMALL_TUPLES, small_tables=True)
    plain = TupleLayout.build(SMALL_TUPLES)
    assert layout.sharing.small_offset == plain.n_weights and layout.n_weights == plain.n_weights + SMALL_TABLES * AREA_WEIGHTS
    state = np.uint64(0)

    def small(rows: list[list[int]]) -> list[int]:
        packed = np.uint64(bb.from_array(np.array(rows)))
        indices = list(weight_indices(layout, packed, state))
        assert indices[: len(indices) - len([i for i in indices if i >= plain.n_weights])] == list(weight_indices(plain, packed, state))
        return [i - plain.n_weights for i in indices if i >= plain.n_weights]

    # nothing above 128 anywhere: both tables for all 8 symmetries
    read = small([[2, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]])
    assert len(read) == 16 and sum(i < AREA_WEIGHTS for i in read) == 8
    # the identity's top two rows, 3 bits a cell from cell 0, and its middle two rows in the second table
    assert read[0] == sum(e << (3 * c) for c, e in enumerate([1, 2, 3, 4, 5, 6, 7, 1]))
    assert read[1] == AREA_WEIGHTS + sum(e << (3 * c) for c, e in enumerate([5, 6, 7, 1, 2, 3, 0, 0]))
    # a 256 in a corner: the two edge strips away from it (2 symmetries each), and every middle strip, which no corner is in
    read = small([[256, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]])
    assert sum(i < AREA_WEIGHTS for i in read) == 4 and sum(i >= AREA_WEIGHTS for i in read) == 8
    # large tiles along the top row: the bottom strip (2 symmetries) and the horizontal middle strip (4)
    read = small([[4096, 2048, 1024, 512], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]])
    assert sum(i < AREA_WEIGHTS for i in read) == 2 and sum(i >= AREA_WEIGHTS for i in read) == 4
    # large tiles in every strip: nothing is read
    assert small([[4096, 0, 0, 0], [0, 512, 0, 0], [0, 0, 512, 0], [0, 0, 0, 256]]) == []


def test_small_tile_tables_add_to_the_value_learn_and_round_trip(tmp_path: Path) -> None:
    network = NTupleNetwork(SMALL_TUPLES, downgrade_tile=1024, small_tables=True)
    rng = np.random.default_rng(0)
    network.weights[:] = rng.normal(size=network.weights.shape).astype(np.float32)
    boards = [np.uint64(bb.from_array(b)) for b in random_boards(30, seed=1)]
    for packed in boards:
        indices = weight_indices(network.layout, packed, packed)
        assert network.value(packed) == pytest.approx(float(network.weights[indices].astype(np.float64).sum()), rel=1e-4, abs=1e-4)
    # an update moves every weight read, small-tile ones included, under both rules
    packed = np.uint64(bb.from_array(np.array([[2048, 1024, 4, 2], [8, 4, 2, 0], [2, 0, 0, 0], [0] * 4])))
    indices = weight_indices(network.layout, packed, packed)
    assert (indices >= network.layout.sharing.small_offset).sum() > 0
    before = network.weights[indices].copy()
    update(network.weights, network.layout, packed, packed, 0.5)
    counts = np.array([(indices == i).sum() for i in indices])
    assert network.weights[indices] == pytest.approx(before + 0.5 * counts, abs=1e-4)
    traces = CoherenceTraces.zeros(network.weights.size)
    before = network.weights[indices].copy()
    update_coherent(network.weights, traces, network.layout, packed, packed, 0.1, 2.0)
    assert (network.weights[indices] != before).all() and (traces.abs_errors[indices] > 0).all()
    network.save(tmp_path / "n.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.1, temporal_coherence=False, optimizer="td"))
    loaded, _ = NTupleNetwork.load(tmp_path / "n.npz")
    (tmp_path / "n.npz").unlink()  # hundreds of MB, which pytest would otherwise keep for three runs
    assert loaded.small_tables and loaded.value(packed) == network.value(packed)
    assert "small_tables" not in NTupleNetwork(SMALL_TUPLES).features


def test_small_index_reads_a_strip_with_one_or_two_large_tiles_by_where_they_sit() -> None:
    rng = np.random.default_rng(0)
    seen: dict[int, tuple] = {}
    keys: dict[tuple, int] = {}
    for _ in range(40_000):
        cells = rng.integers(0, 8, size=8)
        large = rng.choice(8, size=int(rng.integers(0, 4)), replace=False)
        cells[large] = rng.integers(8, 11, size=len(large))  # 256, 512 or 1024, so pairs are often equal
        half = np.uint64(sum(int(e) << (4 * c) for c, e in enumerate(cells)))
        where = tuple(sorted(int(c) for c in large))
        index = small_index(half, 2)
        assert small_index(half, 0) == area_index(half) == (index if not where else -1)
        assert small_index(half, 1) == (index if len(where) < 2 else -1)
        if len(where) > 2:
            assert index == -1
            continue
        # each count of large tiles has its own part of the table
        low = 0 if not where else SMALL_BLOCKS[len(where) - 1]
        assert low <= index < SMALL_BLOCKS[len(where)]
        # the index says where the large tiles sit, whether two are equal, and every small cell: nothing more or less
        key = (where, len(where) == 2 and cells[where[0]] == cells[where[1]], tuple(int(e) for c, e in enumerate(cells) if c not in where))
        assert seen.setdefault(index, key) == key and keys.setdefault(key, index) == index
    assert len({k[0] for k in keys if len(k[0]) == 2}) == 28 and any(k[1] for k in keys) and not all(k[1] for k in keys if len(k[0]) == 2)


def test_small_tile_tables_with_large_tiles_add_to_the_value_learn_and_round_trip(tmp_path: Path) -> None:
    plain = TupleLayout.build(SMALL_TUPLES, small_tables=True)
    network = NTupleNetwork(SMALL_TUPLES, downgrade_tile=1024, small_tables=True, small_overflow=2)
    assert network.layout.n_weights == plain.n_weights + SMALL_TABLES * (SMALL_BLOCKS[2] - AREA_WEIGHTS)
    rng = np.random.default_rng(0)
    network.weights[:] = rng.normal(size=network.weights.shape).astype(np.float32)
    more = 0
    for packed in [np.uint64(bb.from_array(b)) for b in random_boards(60, seed=2)]:
        indices = weight_indices(network.layout, packed, packed)
        more += len(indices) - len(weight_indices(plain, packed, packed))
        assert network.value(packed) == pytest.approx(float(network.weights[indices].astype(np.float64).sum()), rel=1e-4, abs=1e-4)
    assert more > 0  # strips the exact tables can't read
    # large tiles down the left column: every strip but the left one is read. The top, bottom and middle rows hold two
    # large tiles each (2, 2 and 4 symmetries); the right and middle columns hold none (2 and 4)
    packed = np.uint64(bb.from_array(np.array([[4096, 4, 8, 2], [2048, 8, 2, 0], [1024, 2, 0, 0], [512, 0, 0, 0]])))
    indices = weight_indices(network.layout, packed, packed)
    small = indices[indices >= network.layout.sharing.small_offset] - network.layout.sharing.small_offset
    assert len(small) == 14 and (small % SMALL_BLOCKS[2] >= SMALL_BLOCKS[1]).sum() == 8 and (small % SMALL_BLOCKS[2] < AREA_WEIGHTS).sum() == 6
    before = network.weights[indices].copy()
    update(network.weights, network.layout, packed, packed, 0.5)
    counts = np.array([(indices == i).sum() for i in indices])
    assert network.weights[indices] == pytest.approx(before + 0.5 * counts, abs=1e-4)
    traces = CoherenceTraces.zeros(network.weights.size)
    before = network.weights[indices].copy()
    update_coherent(network.weights, traces, network.layout, packed, packed, 0.1, 2.0)
    assert (network.weights[indices] != before).all() and (traces.abs_errors[indices] > 0).all()
    network.save(tmp_path / "n.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.1, temporal_coherence=False, optimizer="td"))
    loaded, _ = NTupleNetwork.load(tmp_path / "n.npz")
    (tmp_path / "n.npz").unlink()  # hundreds of MB, which pytest would otherwise keep for three runs
    assert loaded.small_overflow == 2 and loaded.value(packed) == network.value(packed)
    assert "small_overflow" not in NTupleNetwork(SMALL_TUPLES, small_tables=True).features
    with pytest.raises(ValueError, match="small_overflow"):
        NTupleNetwork(SMALL_TUPLES, small_overflow=1)


def test_small_tile_table_options_read_what_they_say_and_learn(tmp_path: Path) -> None:
    plain = NTupleNetwork(SMALL_TUPLES, small_tables=True)
    base = plain.layout.sharing.small_offset

    def small(network: NTupleNetwork, grid: list[list[int]]) -> np.ndarray:
        packed = np.uint64(bb.from_array(np.array(grid)))
        indices = weight_indices(network.layout, packed, packed)
        network.weights[indices] = np.arange(1, len(indices) + 1)  # distinct reads would sum to this
        if len(set(indices)) == len(indices):
            assert network.value(packed) == pytest.approx(len(indices) * (len(indices) + 1) / 2)
        network.weights[indices] = 0
        return indices[indices >= base] - base

    corner = [[256, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]]
    # exact up to 256: every strip is read, in base 9 from cell 0, where the plain tables read only 12
    wider = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_limit_tile=256)
    read = small(wider, corner)
    assert wider.layout.n_weights == plain.layout.n_weights + SMALL_TABLES * (9**8 - AREA_WEIGHTS)
    assert len(small(plain, corner)) == 12 and len(read) == 16 and (read < SMALL_TABLES * 9**8).all()
    assert read[0] == sum(e * 9 ** (7 - c) for c, e in enumerate([8, 2, 3, 4, 5, 6, 7, 1]))
    assert len(small(wider, [[512, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]])) == 12

    # chain contexts: the same strips, in the copy for the chain's smallest tile (here 512, the third; the last if fewer)
    chain = [[1024, 512, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]]
    for contexts, copy in ((4, 2), (2, 1)):
        network = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_contexts=contexts)
        assert network.layout.n_weights == plain.layout.n_weights + SMALL_TABLES * (contexts - 1) * AREA_WEIGHTS
        expected = [(i // AREA_WEIGHTS * contexts + copy) * AREA_WEIGHTS + i % AREA_WEIGHTS for i in small(plain, chain)]
        assert list(small(network, chain)) == expected
        # a chain running down to a small tile reads the first copy
        low = [[64, 32, 2, 4], [0, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]]
        assert list(small(network, low)) == [i // AREA_WEIGHTS * contexts * AREA_WEIGHTS + i % AREA_WEIGHTS for i in small(plain, low)]

    # the 9-cell table: one more read for each symmetry whose top two rows and next cell hold nothing above 128
    ninth = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_ninth=True)
    assert ninth.layout.n_weights == plain.layout.n_weights + NINTH_WEIGHTS
    read = small(ninth, [[2, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]])
    assert len(read) == 24 and read[2] == SMALL_TABLES * AREA_WEIGHTS + (2 << 24) + read[0]
    read = small(ninth, corner)  # the two edge strips away from the 256, twice each: their ninth cells are in the next row in
    assert len(read) == 12 + 4 and (read >= SMALL_TABLES * AREA_WEIGHTS).sum() == 4
    # large tiles in both ninth cells of the top strip: its 8-cell reads stay (2, and the upright middle strip 4), no 9-cell read
    assert len(small(ninth, [[2, 4, 8, 16], [32, 64, 128, 2], [512, 8, 0, 256], [0, 2, 4, 128]])) == 6

    # the entries for strips with large tiles learn at their own share of the rate
    slow = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_overflow=2, small_overflow_rate=0.25)
    packed = np.uint64(bb.from_array(np.array([[4096, 4, 8, 2], [2048, 8, 2, 0], [1024, 2, 0, 0], [512, 0, 0, 0]])))
    indices = weight_indices(slow.layout, packed, packed)
    large = (indices >= base) & ((indices - base) % SMALL_BLOCKS[2] >= AREA_WEIGHTS)
    counts = np.array([(indices == i).sum() for i in indices])  # the small tuples read some weights more than once
    assert large.sum() == 8
    update(slow.weights, slow.layout, packed, packed, 1.0)
    assert slow.weights[indices] == pytest.approx(counts * np.where(large, 0.25, 1.0))
    update_coherent(slow.weights, CoherenceTraces.zeros(slow.weights.size), slow.layout, packed, packed, 0.5, 2.0)
    assert slow.weights[indices] == pytest.approx(counts * np.where(large, 0.5, 2.0))

    wider.save(tmp_path / "n.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.1, temporal_coherence=False, optimizer="td"))
    assert NTupleNetwork.load(tmp_path / "n.npz")[0].features == wider.features and "small_limit_tile" not in plain.features
    (tmp_path / "n.npz").unlink()  # hundreds of MB, which pytest would otherwise keep for three runs
    for options in ({"small_limit_tile": 1024}, {"small_ninth": True, "small_overflow": 1}, {"small_overflow_rate": 0.5}, {"small_contexts": 2, "small_tables": False}):
        with pytest.raises(ValueError, match="small_"):
            NTupleNetwork(SMALL_TUPLES, **{"small_tables": True} | options)


def test_small_tile_shapes_read_any_cells_up_to_their_own_tile(tmp_path: Path) -> None:
    plain = NTupleNetwork(SMALL_TUPLES, small_tables=True)
    ninth = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_ninth=True)
    shapes = parse_shapes("0-1-2-3-4-5-6-7-8@128,0-1-4-5@8")
    assert shapes == (((0, 1, 2, 3, 4, 5, 6, 7, 8), 128), ((0, 1, 4, 5), 8))
    network = NTupleNetwork(SMALL_TUPLES, small_tables=True, small_shapes=shapes)
    assert network.layout.n_weights == plain.layout.n_weights + 8**9 + 4**4
    first = plain.layout.n_weights  # the first shape's table follows the strips'
    rng = np.random.default_rng(0)
    for grid in ([[2, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]], [[256, 4, 8, 16], [32, 64, 128, 2], [4, 8, 0, 0], [0, 2, 4, 128]],
                 [[2, 4, 8, 16], [32, 64, 128, 2], [512, 8, 0, 256], [0, 2, 4, 128]], [[4, 2, 0, 0], [8, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]):
        packed = np.uint64(bb.from_array(np.array(grid)))
        indices = weight_indices(network.layout, packed, packed)
        nine = indices[(indices >= first) & (indices < first + 8**9)]
        # the 9-cell shape is read exactly when the 9-cell table is
        assert len(nine) == len(weight_indices(ninth.layout, packed, packed)) - len(weight_indices(plain.layout, packed, packed))
        network.weights[indices] = rng.normal(size=len(indices)).astype(np.float32)
        counts = np.array([(indices == i).sum() for i in indices])
        assert network.value(packed) == pytest.approx(float(network.weights[indices].astype(np.float64).sum()), abs=1e-4)
        before = network.weights[indices].copy()
        update(network.weights, network.layout, packed, packed, 0.5)
        assert network.weights[indices] == pytest.approx(before + 0.5 * counts, abs=1e-4)
        update_coherent(network.weights, CoherenceTraces.zeros(network.weights.size), network.layout, packed, packed, 0.5, 2.0)
        assert network.weights[indices] == pytest.approx(before + 1.5 * counts, abs=1e-4)
    # the identity's reads, each in base (its largest exponent + 1) from its first cell
    packed = np.uint64(bb.from_array(np.array([[4, 2, 0, 0], [8, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])))
    indices = list(weight_indices(network.layout, packed, packed))
    assert first + sum(e * 8 ** (8 - c) for c, e in enumerate([2, 1, 0, 0, 3, 1, 0, 0, 0])) in indices
    assert first + 8**9 + sum(e * 4 ** (3 - c) for c, e in enumerate([2, 1, 3, 1])) in indices
    network.save(tmp_path / "n.npz", CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.1, temporal_coherence=False, optimizer="td"))
    loaded, _ = NTupleNetwork.load(tmp_path / "n.npz")
    (tmp_path / "n.npz").unlink()  # hundreds of MB, which pytest would otherwise keep for three runs
    assert loaded.small_shapes == shapes and loaded.features == network.features and loaded.value(packed) == network.value(packed)
    assert "small_shapes" not in plain.features
    for bad in ("0-0-1@128", "0-16@128", "0-1@100", "0@128"):
        with pytest.raises(ValueError, match="shape"):
            NTupleNetwork(SMALL_TUPLES, small_tables=True, small_shapes=parse_shapes(bad))
    with pytest.raises(ValueError, match="small_shapes"):
        NTupleNetwork(SMALL_TUPLES, small_shapes=shapes)
