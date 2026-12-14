import numpy as np
import pytest

from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import GLOBAL_SIZES, GLOBAL_WEIGHTS, CoherenceTraces, TupleLayout, evaluate, global_indices, load_traces, update, update_coherent, weight_indices
from deep_2048.game import bitboard as bb

from tests.helpers import SMALL_TUPLES, random_boards

SPLIT = {"downgrade_tile": 16384, "downgrade_rule": "split512", "small_tables": True}
STARTS = [sum(GLOBAL_SIZES[:k]) for k in range(4)]


def board(rows: list[list[int]]) -> np.uint64:
    return np.uint64(bb.from_array(np.array(rows)))


EARLY = board([[8192, 4096, 2, 0], [2048, 4, 0, 0], [0] * 4, [0] * 4])
MAKES_16384 = board([[16384, 4096, 2, 0], [2048, 4, 0, 0], [0] * 4, [0] * 4])
LATE = board([[16384, 8192, 2, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
LATE_512 = board([[16384, 8192, 512, 0], [4096, 4, 0, 0], [2, 0, 0, 0], [0] * 4])
MAKES_32768 = board([[32768, 8192, 2, 0], [4096, 4, 0, 0], [0] * 4, [0] * 4])
AFTER_32768 = np.uint64(bb.downgrade(board([[32768, 16384, 2, 0], [8192, 4, 0, 0], [0] * 4, [0] * 4]), 15))
NAMED = [EARLY, MAKES_16384, LATE, LATE_512, MAKES_32768, AFTER_32768]


def boards(n: int, seed: int) -> list[np.uint64]:
    """Random boards, half of them with a few large tiles set among small ones as late play has."""
    rng = np.random.default_rng(seed)
    out = [np.uint64(bb.from_array(b)) for b in random_boards(n // 2, seed)]
    for _ in range(n - n // 2):
        exponents = rng.integers(0, 6, size=16)
        large = rng.choice(16, int(rng.integers(1, 8)), replace=False)
        exponents[large] = rng.integers(9, 16, size=len(large))
        out.append(np.uint64(sum(int(e) << (4 * i) for i, e in enumerate(exponents))))
    return out


def slow_indices(packed: np.uint64) -> tuple[int, int, int, int]:
    """global_indices() worked out cell by cell from its description."""
    e = [bb.get_cell(packed, i) for i in range(16)]
    top, stage = max(e), int(max(e) >= 14)

    def cells(x: int) -> list[int]:
        return [i for i in range(16) if e[i] == x]

    def apart(x: int, y: int) -> int:
        return min([abs(i // 4 - j // 4) + abs(i % 4 - j % 4) for i in cells(x) for j in cells(y)], default=6)

    masks = []
    for grid in (np.arange(16).reshape(4, 4), np.arange(16).reshape(4, 4).T):
        for turns in range(4):
            masks.append(sum(1 << i for i, source in enumerate(np.rot90(grid, turns).ravel()) if e[source] >= 9))
    present = 0
    while top - 1 - present >= 9 and cells(top - 1 - present):
        present += 1
    links = 0
    while links < present and apart(top - links, top - links - 1) == 1:
        links += 1
    first, second = apart(top, top - 1) if top > 1 else 6, apart(top - 1, top - 2) if top > 2 else 6
    large, empty = sum(x >= 9 for x in e), sum(x == 0 for x in e)
    return stage * 65536 + min(masks), STARTS[1] + (stage * 16 + present) * 16 + links, STARTS[2] + (stage * 7 + first) * 7 + second, STARTS[3] + (stage * 17 + large) * 17 + empty


def test_the_tables_hold_the_weights_the_assignment_counts() -> None:
    assert GLOBAL_SIZES == (131_072, 512, 98, 578) and GLOBAL_WEIGHTS == 132_260
    plain, whole = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, global_features=True)
    assert whole.n_weights == plain.n_weights + GLOBAL_WEIGHTS and whole.sharing.global_offset == plain.n_weights
    assert whole.sharing.small_offset == plain.sharing.small_offset and plain.sharing.global_offset == -1


def test_the_indices_are_the_described_features() -> None:
    for b in boards(3000, 0) + NAMED + [np.uint64(0)]:
        assert tuple(int(i) for i in global_indices(b)) == slow_indices(b)


def test_each_index_stays_in_its_own_table() -> None:
    for b in boards(2000, 1) + NAMED:
        for k, index in enumerate(global_indices(b)):
            assert STARTS[k] <= index < STARTS[k] + GLOBAL_SIZES[k]


def test_the_eight_symmetries_of_a_board_read_the_same_weights() -> None:
    for b in boards(2000, 2) + NAMED:
        assert len({tuple(int(i) for i in global_indices(np.uint64(s))) for s in bb.symmetries(b)}) == 1


def test_the_stage_is_the_boards_own_16384_whatever_else_it_holds() -> None:
    def half(b: np.uint64) -> list[bool]:
        return [int(i - STARTS[k]) >= GLOBAL_SIZES[k] // 2 for k, i in enumerate(global_indices(b))]

    assert half(EARLY) == [False] * 4
    for b in (MAKES_16384, LATE, LATE_512, MAKES_32768, AFTER_32768):
        assert half(b) == [True] * 4
    # the same large cells a stage apart read the same place in each half of the first table
    assert global_indices(LATE)[0] - 65536 == global_indices(board([[8192, 4096, 2, 0], [2048, 4, 0, 0], [2, 0, 0, 0], [0] * 4]))[0]


def test_every_board_reads_four_more_weights_and_no_other_differs() -> None:
    plain, whole = TupleLayout.build(SMALL_TUPLES, **SPLIT), TupleLayout.build(SMALL_TUPLES, **SPLIT, global_features=True)
    for b in boards(500, 3) + NAMED:
        old, new = list(weight_indices(plain, b, b)), list(weight_indices(whole, b, b))
        assert new[: len(old)] == old and new[len(old):] == [plain.n_weights + int(i) for i in global_indices(b)]


def test_the_value_is_the_old_value_plus_the_four_weights() -> None:
    rng = np.random.default_rng(0)
    plain = NTupleNetwork(SMALL_TUPLES, **SPLIT)
    plain.weights[:] = rng.normal(size=plain.weights.size).astype(np.float32)
    extra = rng.normal(size=GLOBAL_WEIGHTS).astype(np.float32)
    whole = NTupleNetwork(SMALL_TUPLES, np.concatenate([plain.weights, extra]), **plain.features | {"global_features": True})
    silent = NTupleNetwork(SMALL_TUPLES, np.concatenate([plain.weights, np.zeros_like(extra)]), **whole.features)
    for b in boards(500, 4) + NAMED:
        old = evaluate(plain.weights, plain.layout, b, b)
        assert evaluate(silent.weights, silent.layout, b, b) == old
        assert np.isclose(evaluate(whole.weights, whole.layout, b, b), old + float(extra[list(global_indices(b))].sum()), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("b", NAMED)
def test_an_update_moves_the_four_weights_as_any_other(b: np.uint64) -> None:
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT, global_features=True)
    assert not network.weights.any()
    start = network.layout.sharing.global_offset
    read, counts = np.unique(weight_indices(network.layout, b, b), return_counts=True)
    own = [start + int(i) for i in global_indices(b)]
    weights, traces = network.weights.copy(), CoherenceTraces.zeros(network.weights.size)
    update_coherent(weights, traces, network.layout, b, b, 0.5, 2.0)
    assert list(np.flatnonzero(weights)) == list(read) == list(np.flatnonzero(traces.abs_errors))
    assert list(np.flatnonzero(weights[start:]) + start) == sorted(own)  # no other entry of the four tables
    assert np.allclose(weights[own], 0.5 * 2.0) and np.allclose(traces.errors[own], 2.0) and np.allclose(traces.abs_errors[own], 2.0)
    assert np.allclose(weights[read], 0.5 * 2.0 * counts)
    # a second error of the other sign halves the coherence of every weight read once
    update_coherent(weights, traces, network.layout, b, b, 0.5, -1.0)
    assert np.allclose(weights[own], 1.0 - 0.5 * 1.0 * 1.0) and np.allclose(traces.errors[own], 1.0) and np.allclose(traces.abs_errors[own], 3.0)
    plainly = network.weights.copy()
    update(plainly, network.layout, b, b, 0.25)
    assert np.allclose(plainly[read], 0.25 * counts) and list(np.flatnonzero(plainly)) == list(read)


def test_a_scratch_network_saves_and_loads_with_its_tables(tmp_path) -> None:
    network = NTupleNetwork(SMALL_TUPLES, **SPLIT, global_features=True)
    traces = CoherenceTraces.zeros(network.weights.size)
    for b in boards(100, 5) + NAMED:
        update_coherent(network.weights, traces, network.layout, b, b, 0.1, 3.0)
    network.save(tmp_path / "net.npz", CheckpointMetadata(games_played=5, moves_played=9, learning_rate=0.02), traces)
    loaded, _ = NTupleNetwork.load(tmp_path / "net.npz")
    assert loaded.features == network.features and loaded.features["global_features"] is True
    assert np.array_equal(loaded.weights, network.weights) and np.allclose(load_traces(tmp_path / "net.npz").abs_errors, traces.abs_errors)
    for b in NAMED:
        assert evaluate(loaded.weights, loaded.layout, b, b) == evaluate(network.weights, network.layout, b, b)


def test_the_tables_need_a_single_stage_without_the_scale_weight() -> None:
    with pytest.raises(ValueError):
        TupleLayout.build(SMALL_TUPLES, 16384, stage_tile=16384, global_features=True)
    with pytest.raises(ValueError):
        TupleLayout.build(SMALL_TUPLES, 16384, scale_feature=True, global_features=True)
