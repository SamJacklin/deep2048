import numpy as np
import pytest

from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import NETWORKS, CoherenceTraces, TupleLayout, evaluate, load_traces, update_coherent, weight_indices
from deep_2048.game import bitboard as bb

from tests.helpers import SMALL_TUPLES, random_boards

SPLIT = {"downgrade_tile": 16384, "downgrade_rule": "split512", "small_tables": True}
SIZES = [16 ** len(cells) for cells in SMALL_TUPLES]
STARTS = [sum(SIZES[:t]) for t in range(len(SIZES))]
TUPLE_READS = len(SMALL_TUPLES) * bb.NUM_SYMMETRIES


def board(rows: list[list[int]]) -> np.uint64:
    return np.uint64(bb.from_array(np.array(rows)))


EARLY = board([[8192, 4096, 2, 0], [2048, 4, 0, 0], [0] * 4, [0] * 4])
MAKES_16384 = board([[16384, 4096, 2, 0], [2048, 4, 0, 0], [0] * 4, [0] * 4])
LATE = board([[16384, 8192, 2, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
LATE_512 = board([[16384, 8192, 512, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
MAKES_32768 = board([[32768, 8192, 2, 0], [4096, 4, 0, 0], [0] * 4, [0] * 4])
# after a 32768 the search reads the board halved above its largest gap, which still holds a 16384
AFTER_32768 = np.uint64(bb.downgrade(board([[32768, 16384, 2, 0], [8192, 4, 0, 0], [0] * 4, [0] * 4]), 15))
LATER = [MAKES_16384, LATE, LATE_512, MAKES_32768, AFTER_32768]


def test_the_arms_have_the_weights_the_assignment_counts() -> None:
    shapes = (((0, 1, 2, 3, 4, 5, 6, 7, 8), 64), ((0, 1, 2, 3, 4, 5, 6, 7, 9), 64), ((0, 1, 2, 4, 5, 6, 8, 9, 10), 64))

    def build(**more: object) -> int:
        return TupleLayout.build(NETWORKS["8x6"], **SPLIT, small_shapes=shapes, **more).n_weights

    assert build() == 288_832_981
    assert build(lap_tile=16384, lap_tables=(1, 5)) == 322_387_413
    assert build(lap_tile=16384) == 423_050_709
    assert build(global_features=True) == 288_832_981 + 132_260


def test_only_the_named_tables_are_copied() -> None:
    plain, partial = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    assert partial.n_weights == plain.n_weights + SIZES[0] + SIZES[2]
    assert list(partial.sharing.lap_offsets) == [plain.n_weights, 0, plain.n_weights + SIZES[0] - STARTS[2]]
    assert partial.sharing.small_offset == plain.sharing.small_offset


def test_naming_every_table_is_the_full_copy() -> None:
    full, named = TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384), TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 1, 2))
    assert full.n_weights == named.n_weights and list(full.sharing.lap_offsets) == list(named.sharing.lap_offsets)
    for b in [EARLY] + LATER:
        assert list(weight_indices(full, b, b)) == list(weight_indices(named, b, b))


@pytest.mark.parametrize("late", LATER)
def test_a_later_board_reads_the_copies_of_the_named_tables_and_shares_the_rest(late: np.uint64) -> None:
    plain, partial = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    assert list(weight_indices(partial, EARLY, EARLY)) == list(weight_indices(plain, EARLY, EARLY))
    old, new = list(weight_indices(plain, late, late)), list(weight_indices(partial, late, late))
    assert len(new) == len(old)  # one copy of each table is read, never both
    for k in range(TUPLE_READS):
        table = k // bb.NUM_SYMMETRIES
        assert new[k] == old[k] + (0 if table == 1 else int(partial.sharing.lap_offsets[table]))
        if table != 1:
            copy = plain.n_weights + (0 if table == 0 else SIZES[0])
            assert copy <= new[k] < copy + SIZES[table]
    assert new[TUPLE_READS:] == old[TUPLE_READS:]  # the small-tile tables are shared


def test_the_stage_is_the_evaluated_boards_own_and_ignores_a_512() -> None:
    partial = TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    assert list(weight_indices(partial, MAKES_16384, EARLY)) == list(weight_indices(partial, MAKES_16384, MAKES_16384))
    assert list(weight_indices(partial, EARLY, LATE)) == list(weight_indices(partial, EARLY, EARLY))
    plain = TupleLayout.build(SMALL_TUPLES, **SPLIT)
    for late in (LATE, LATE_512):
        assert min(weight_indices(partial, late, late)[: bb.NUM_SYMMETRIES]) >= plain.n_weights


def test_no_two_tables_share_a_weight() -> None:
    partial = TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    plain = TupleLayout.build(SMALL_TUPLES, **SPLIT)
    spans = [(STARTS[t], STARTS[t] + SIZES[t]) for t in range(3)] + [(plain.sharing.small_offset, plain.n_weights)]
    spans += [(STARTS[t] + int(partial.sharing.lap_offsets[t]), STARTS[t] + int(partial.sharing.lap_offsets[t]) + SIZES[t]) for t in (0, 2)]
    spans.sort()
    assert spans[0][0] == 0 and spans[-1][1] == partial.n_weights
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_an_update_changes_the_boards_own_weights_and_sums_alone() -> None:
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    plain = TupleLayout.build(SMALL_TUPLES, **SPLIT)
    assert not network.weights.any()
    for b, later in ((EARLY, False), (LATE, True)):
        weights, traces = network.weights.copy(), CoherenceTraces.zeros(network.weights.size)
        update_coherent(weights, traces, network.layout, b, b, 0.5, 2.0)
        read, counts = np.unique(weight_indices(network.layout, b, b), return_counts=True)
        assert list(np.flatnonzero(weights)) == list(read) == list(np.flatnonzero(traces.abs_errors))
        # a weight with no history takes the whole step each time it is read, and its sums take the error each time
        assert np.allclose(weights[read], 0.5 * 2.0 * counts)
        assert np.allclose(traces.errors[read], 2.0 * counts) and np.allclose(traces.abs_errors[read], 2.0 * counts)
        in_copies = (read >= plain.n_weights).sum()
        assert (in_copies > 0) == later
        if later:  # table 1 stays in the shared tables
            assert ((read >= STARTS[1]) & (read < STARTS[1] + SIZES[1])).any()


def test_a_scratch_network_saves_and_loads_with_its_tables(tmp_path) -> None:
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=(0, 2))
    traces = CoherenceTraces.zeros(network.weights.size)
    for b in [np.uint64(bb.from_array(x)) for x in random_boards(50, 3)] + LATER:
        update_coherent(network.weights, traces, network.layout, b, b, 0.1, 3.0)
    network.save(tmp_path / "net.npz", CheckpointMetadata(games_played=5, moves_played=9, learning_rate=0.02), traces)
    loaded, metadata = NTupleNetwork.load(tmp_path / "net.npz")
    assert loaded.features == network.features and loaded.features["lap_tables"] == [0, 2] and metadata.games_played == 5
    assert np.array_equal(loaded.weights, network.weights) and list(loaded.layout.sharing.lap_offsets) == list(network.layout.sharing.lap_offsets)
    assert np.allclose(load_traces(tmp_path / "net.npz").errors, traces.errors)
    for b in [EARLY] + LATER:
        assert evaluate(loaded.weights, loaded.layout, b, b) == evaluate(network.weights, network.layout, b, b)


def test_without_copies_every_value_is_as_before() -> None:
    rng = np.random.default_rng(0)
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT)
    network.weights[:] = rng.normal(size=network.weights.size).astype(np.float32)
    for b in [np.uint64(bb.from_array(x)) for x in random_boards(300, 1)] + [EARLY] + LATER:
        read = bb.downgrade(b, 14, False, bb.DOWNGRADE_RULES.index("split512"))
        tuples = 0.0
        for t, cells in enumerate(SMALL_TUPLES):
            for s in bb.symmetries(np.uint64(read)):
                tuples += float(network.weights[STARTS[t] + sum(bb.get_cell(np.uint64(s), c) << (4 * k) for k, c in enumerate(cells))])
        small = float(network.weights[weight_indices(network.layout, b, b)[TUPLE_READS:]].sum())
        assert np.isclose(evaluate(network.weights, network.layout, b, b), tuples + small, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("tables", [(), (2, 0), (0, 0), (3,)])
def test_the_named_tables_are_checked(tables: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384, lap_tables=tables)
    with pytest.raises(ValueError):
        TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tables=(0,))
