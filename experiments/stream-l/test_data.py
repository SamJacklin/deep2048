"""Tests of Stream L's dataset, features and gates: they read the committed records only, no checkpoint. From the
repository root:
    uv run pytest experiments/stream-l/test_data.py -q"""
import inspect
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402
import dataset  # noqa: E402
import features as F  # noqa: E402
import gates  # noqa: E402
from deep_2048.game import bitboard as bb  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def loaded():
    return gates.load()


def test_k_files_are_the_pinned_ones(monkeypatch):
    for name, digest in dataset.FILES.items():
        assert dataset.sha(dataset.K + name) == digest
    monkeypatch.setitem(dataset.FILES, "pilot-A-seeds.json", "0" * 64)
    with pytest.raises(SystemExit):
        dataset.load("pilot-A-seeds.json")


def test_dataset_rebuilds_every_figure_on_record():
    dataset.build(write=False)


def test_stored_vectors_are_split64_then_split512(loaded):
    d = loaded[0]
    for i in range(0, len(d["board"]), 97):
        m64, m512, i64, i512 = dataset.margins(d["q64"][i], d["q512"][i])
        assert (i64, i512) == (d["a64"][i], d["a512"][i]) and i64 != i512
        assert dataset.margins(d["q512"][i], d["q64"][i]) == (m512, m64, i512, i64)
    use = np.array([dataset.margins(a, b)[0] > dataset.margins(a, b)[1] for a, b in zip(d["q64"], d["q512"])])
    swapped = np.array([dataset.margins(b, a)[0] > dataset.margins(b, a)[1] for a, b in zip(d["q64"], d["q512"])])
    ties = np.array([dataset.margins(a, b)[0] == dataset.margins(a, b)[1] for a, b in zip(d["q64"], d["q512"])])
    assert (use != swapped)[~ties].all() and not use[ties].any() and not swapped[ties].any()


def test_illegal_moves_are_never_chosen(loaded):
    d = loaded[0]
    assert dataset.first_best([NAN, 3.0, NAN, 5.0]) == 3 and dataset.first_best([NAN] * 4) == -1
    for i in range(0, len(d["board"]), 53):
        legal = dataset.legal_mask(d["board"][i])
        assert (np.isnan(d["q64"][i]) == ~legal).all() and (np.isnan(d["q512"][i]) == ~legal).all() and (d["legal"][i] == legal).all()
        assert legal[d["a64"][i]] and legal[d["a512"][i]]


def test_ties_take_the_first_move_and_the_margin_is_strict():
    assert dataset.first_best([2.0, 7.0, 7.0, NAN]) == 1 and F.first_best([2.0, 7.0, 7.0, NAN]) == 1
    m64, m512, i64, i512 = dataset.margins(np.array([10.0, 4.0, NAN, NAN]), np.array([1.0, 7.0, NAN, NAN]))
    assert (m64, m512, i64, i512) == (6.0, 6.0, 0, 1) and not m64 > m512


def test_margin_rule_counts_are_those_on_record(loaded):
    d = loaded[0]
    use = np.array([dataset.margins(a, b)[0] > dataset.margins(a, b)[1] for a, b in zip(d["q64"], d["q512"])])
    assert (int(use[d["panel"] == "A"].sum()), int(use[d["panel"] == "B"].sum())) == (2_184, 2_200)


def test_arrivals_without_a_disagreement_change_nothing(loaded):
    d, o = loaded[:2]
    none = ~o["has_disagreement"]
    assert none.sum() == 679 and (o["k0_final"][none] == o["k1_final"][none]).all() and (o["k0_hit"][none] == o["k1_hit"][none]).all()
    result = gates.score(none.copy(), d, o, np.ones(len(none), bool), 8_000)
    assert result["selected"] == 0 and result["score"]["mean"] == 0 and result["net_hits"] == 0


def test_all_k0_and_all_k1_are_the_recorded_arms(loaded):
    d, o = loaded[:2]
    everyone = np.ones(len(o["seed"]), bool)
    never, always = gates.score(~everyone, d, o, everyone, 8_000), gates.score(everyone, d, o, everyone, 8_000)
    assert never["selected"] == 0 and never["score"]["mean"] == 0
    assert always["selected"] == 6_532 and round(always["score"]["mean"]) == -36
    for panel, expected in (("A", 1_246), ("B", -1_304)):
        assert round(gates.score(everyone, d, o, o["panel"] == panel, 4_000)["score"]["mean"]) == expected


def test_features_are_the_same_under_every_symmetry(loaded):
    d = loaded[0]
    for i in range(0, len(d["board"]), 211):
        mine = F.row_features(d["board"][i], d["q64"][i], d["q512"][i], int(d["mass"][i]), 3)
        for t in range(8):
            board = F.pack(F.turn(F.unpack(d["board"][i]), t))
            q64, q512 = np.full(4, np.nan), np.full(4, np.nan)
            for a in range(4):
                q64[F.ACTIONS[t][a]], q512[F.ACTIONS[t][a]] = d["q64"][i][a], d["q512"][i][a]
            assert (np.isnan(q64) == ~dataset.legal_mask(board)).all()
            other = F.row_features(board, q64, q512, int(d["mass"][i]), 3)
            assert other[3] == mine[3] and all(other[k] == mine[k] for k in range(3))


def test_action_maps_follow_the_moves():
    rng = np.random.default_rng(1)
    for _ in range(20):
        cells = [int(e) for e in rng.integers(0, 5, 16)]
        for t in range(8):
            for a in range(4):
                moved = F.unpack(bb.move(np.uint64(F.pack(cells)), a)[0])
                assert F.unpack(bb.move(np.uint64(F.pack(F.turn(cells, t))), F.ACTIONS[t][a])[0]) == F.turn(moved, t)


def test_a_board_and_its_symmetries_share_a_fold(loaded):
    d, groups = loaded[0], loaded[5]
    for salt, folds in (("outer", gates.OUTER), ("inner", gates.INNER)):
        fold = np.array([gates.fold_of(g, salt, folds) for g in groups])
        for k in range(folds):
            assert not set(groups[fold == k].tolist()) & set(groups[fold != k].tolist())
        assert (fold[::-1] == np.array([gates.fold_of(g, salt, folds) for g in groups[::-1]])).all()
    for i in range(0, len(groups), 400):
        for t in range(8):
            assert F.pack(F.canonical(F.pack(F.turn(F.unpack(d["board"][i]), t)))[0]) == groups[i]


def test_features_read_no_outcome(loaded):
    d, X = loaded[0], loaded[2]
    assert set(d) == {"panel", "seed", "entry_move", "move", "board", "mass", "legal", "q64", "q512", "a64", "a512"}
    only = {k: d[k] for k in ("board", "q64", "q512", "mass", "move", "entry_move")}
    assert np.array_equal(F.extract(only)[0], X, equal_nan=True)
    source = inspect.getsource(F)
    assert not any(word in source for word in ("outcomes", "k0_", "k1_", "final", "hit"))


def test_streams_are_keyed_by_what_they_serve():
    a, b = common.stream(21, 0, 17, 3), common.stream(21, 0, 17, 3)
    assert (a.integers(0, 1 << 30, 16) == b.integers(0, 1 << 30, 16)).all()
    assert (common.stream(21, 0, 17, 3).integers(0, 1 << 30, 16) != common.stream(21, 0, 17, 4).integers(0, 1 << 30, 16)).any()
    assert not any(s in common.FINAL_SEEDS for s in (6_000_000, 6_020_639, 6_500_000, 6_501_999))


def test_an_interrupted_run_resumes_from_its_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", str(tmp_path) + "/")
    calls = []

    def one(item, fail_at=None):
        if item == fail_at:
            raise RuntimeError("interrupted")
        calls.append(item)
        return item * item

    items, pool = list(range(10)), ThreadPoolExecutor(1)
    with pytest.raises(RuntimeError):
        common.sharded("t", items, "key", lambda i: one(i, 7), pool, size=3)
    assert sorted(os.listdir(tmp_path / "shards" / "t")) == ["0000.pkl", "0001.pkl"]
    calls.clear()
    assert common.sharded("t", items, "key", one, pool, size=3) == {i: i * i for i in items} and calls == [6, 7, 8, 9]
    calls.clear()
    common.sharded("t", items, "another key", one, pool, size=3)
    assert calls == items
