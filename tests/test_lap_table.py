import numpy as np
import pytest

from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import CoherenceTraces, TupleLayout, evaluate, update, update_coherent, weight_indices
from deep_2048.game import bitboard as bb

from tests.helpers import SMALL_TUPLES, random_boards

SPLIT = {"downgrade_tile": 16384, "downgrade_rule": "split512", "small_tables": True}
TUPLE_WEIGHTS = sum(16 ** len(cells) for cells in SMALL_TUPLES)
TUPLE_READS = len(SMALL_TUPLES) * bb.NUM_SYMMETRIES


def board(rows: list[list[int]]) -> np.uint64:
    return np.uint64(bb.from_array(np.array(rows)))


EARLY = board([[8192, 4096, 2, 0], [2048, 4, 0, 0], [0] * 4, [0] * 4])
LATE = board([[16384, 8192, 2, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
MIRROR = board([[8192, 4096, 2, 0], [2048, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
LATE_512 = board([[16384, 8192, 512, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
LATER = board([[32768, 16384, 2, 0], [8192, 4, 0, 0], [0] * 4, [0] * 4])


def test_a_lap_copies_the_tuple_tables_alone() -> None:
    plain, lapped = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384)
    assert lapped.n_weights == plain.n_weights + TUPLE_WEIGHTS
    assert lapped.sharing.lap_offset == plain.n_weights and lapped.sharing.small_offset == plain.sharing.small_offset


@pytest.mark.parametrize("late", [LATE, LATE_512, LATER])
def test_a_board_with_the_lap_tile_reads_the_second_copy(late: np.uint64) -> None:
    plain, lapped = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384)
    assert list(weight_indices(lapped, EARLY, EARLY)) == list(weight_indices(plain, EARLY, EARLY))
    old, new = list(weight_indices(plain, late, late)), list(weight_indices(lapped, late, late))
    assert new[:TUPLE_READS] == [plain.n_weights + i for i in old[:TUPLE_READS]]
    assert new[TUPLE_READS:] == old[TUPLE_READS:]  # the small-tile tables are shared


def test_the_lap_is_the_evaluated_boards_own() -> None:
    lapped = TupleLayout.build(SMALL_TUPLES, **SPLIT, lap_tile=16384)
    # the afterstate that makes the 16384 reads the second copy whatever board the move was made from, and a board
    # with a 16384 reads it with no 512 on it
    assert list(weight_indices(lapped, LATE, EARLY)) == list(weight_indices(lapped, LATE, LATE))
    assert min(weight_indices(lapped, LATE, EARLY)[:TUPLE_READS]) >= lapped.sharing.lap_offset
    assert max(weight_indices(lapped, EARLY, LATE)[:TUPLE_READS]) < TUPLE_WEIGHTS


def test_copied_tables_keep_every_value_and_learn_apart() -> None:
    rng = np.random.default_rng(0)
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT)
    network.weights[:] = rng.normal(size=network.weights.size).astype(np.float32)
    lapped = NTupleNetwork(SMALL_TUPLES, np.concatenate([network.weights, network.weights[:TUPLE_WEIGHTS]]), **network.features | {"lap_tile": 16384})
    assert lapped.features == network.features | {"lap_tile": 16384}
    boards = [np.uint64(bb.from_array(b)) for b in random_boards(300, 1)] + [EARLY, LATE, LATE_512, LATER]
    for b in boards:
        assert evaluate(lapped.weights, lapped.layout, b, b) == evaluate(network.weights, network.layout, b, b)
    before = lapped.weights.copy()
    update(lapped.weights, lapped.layout, LATE, LATE, 1.0)
    changed = np.flatnonzero(lapped.weights != before)
    assert len(changed) and not ((changed < TUPLE_WEIGHTS).any())  # nothing in the first lap's tuple tables
    # the board it mirrors a lap earlier reads the same entries of the first copy, which the update left alone
    assert [i - network.weights.size for i in weight_indices(lapped.layout, LATE, LATE)[:TUPLE_READS]] == list(weight_indices(lapped.layout, MIRROR, MIRROR)[:TUPLE_READS])
    traces = CoherenceTraces.zeros(lapped.weights.size)
    before = lapped.weights.copy()
    update_coherent(lapped.weights, traces, lapped.layout, EARLY, EARLY, 0.1, 1.0)
    changed = np.flatnonzero(lapped.weights != before)
    assert len(changed) and not ((changed >= network.weights.size).any())  # nothing in the second lap's tables


def test_a_lap_needs_a_single_stage() -> None:
    with pytest.raises(ValueError):
        TupleLayout.build(SMALL_TUPLES, 16384, stage_tile=16384, lap_tile=16384)
