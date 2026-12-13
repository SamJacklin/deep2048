import csv

import numpy as np
import pytest

from deep_2048.agents.ntuple import NTupleAgent
from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.models import GameResults, Goal, LambdaReturn, LateStarts, TrainingHistoryRow
from deep_2048.agents.ntuple.network import NETWORKS, NTupleNetwork, evaluate, load_traces, update
from deep_2048.agents.ntuple.train import _append_history, lambda_at, lambda_return, learning_rate_at, play_game, play_games, play_games_threaded, train
from deep_2048.experiments import RunManifest, run_lock
from deep_2048.game import bitboard as bb

from tests.helpers import SMALL_TUPLES, random_boards


def play(network: NTupleNetwork, n: int, learn: bool, seed: int) -> GameResults:
    bb.seed(seed)
    return play_games(n, network.weights, None, network.layout, 0.01, learn)


def test_no_learning_leaves_weights_alone() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    results = play(network, 20, learn=False, seed=0)

    assert not network.weights.any()
    assert (results.scores > 0).all() and (results.moves > 0).all() and (results.max_exponents >= 3).all()


def test_learning_improves_play() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    before = play(network, 200, learn=False, seed=0)
    play(network, 2_000, learn=True, seed=1)
    after = play(network, 200, learn=False, seed=0)

    assert after.scores.mean() > 1.5 * before.scores.mean()


def test_a_checkpoint_can_take_up_repeated_halving_but_not_drop_it(tmp_path) -> None:
    settings = NTupleSettings(LOG_EVERY=100, CHECKPOINT_EVERY=100, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"), DOWNGRADE_TILE=64)
    first = train(total_games=100, settings=settings)
    assert not NTupleNetwork.load(first.checkpoint_path)[0].downgrade_repeat

    second = train(resume_from=first.checkpoint_path, total_games=200, settings=settings.model_copy(update={"DOWNGRADE_REPEAT": True}))
    assert NTupleNetwork.load(second.checkpoint_path)[0].downgrade_repeat
    with pytest.raises(ValueError, match="set the settings to match"):
        train(resume_from=second.checkpoint_path, total_games=300, settings=settings)


def test_small_tile_tables_train_from_the_first_game_and_resume(tmp_path) -> None:
    settings = NTupleSettings(LOG_EVERY=100, CHECKPOINT_EVERY=100, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"),
                              TEMPORAL_COHERENCE=True, SMALL_TABLES=True)
    first = train(total_games=100, settings=settings)
    network, _ = NTupleNetwork.load(first.checkpoint_path)
    small = network.layout.sharing.small_offset
    assert network.small_tables and network.weights[small:].any() and network.weights[:small].any()
    assert load_traces(first.checkpoint_path).abs_errors[small:].any()
    second = train(resume_from=first.checkpoint_path, total_games=200, settings=settings)
    assert second.games_played == 200
    with pytest.raises(ValueError, match="set the settings to match"):
        train(resume_from=first.checkpoint_path, total_games=300, settings=settings.model_copy(update={"SMALL_TABLES": False}))


def test_train_checkpoints_and_resumes(tmp_path) -> None:
    settings = NTupleSettings(
        LOG_EVERY=100,
        CHECKPOINT_EVERY=100,
        CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        OUTPUT_DIR=str(tmp_path / "output"),
    )

    first = train(total_games=200, settings=settings)
    _, metadata = NTupleNetwork.load(first.checkpoint_path)
    assert metadata.games_played == 200

    second = train(resume_from=first.checkpoint_path, total_games=300, settings=settings)
    _, resumed = NTupleNetwork.load(second.checkpoint_path)
    assert second.games_played == 300 and resumed.games_played == 300
    assert resumed.moves_played > metadata.moves_played > 0

    with open(tmp_path / "output" / "training_history.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["games"]) for row in rows] == [100, 200, 300]
    assert int(rows[-1]["moves"]) == resumed.moves_played

    manifest = RunManifest.load_or_create(tmp_path / "output")
    first_session, second_session = manifest.sessions
    assert first_session.resumed_from is None and second_session.resumed_from == str(first.checkpoint_path)
    assert first_session.finished_with == second_session.started_with == {"games_played": 200, "moves_played": metadata.moves_played}
    assert second_session.settings["TRAINING_GAMES"] == 300 and second_session.interrupted is False
    assert first_session.resumed_from_sha256 is None and len(second_session.resumed_from_sha256 or "") == 64
    assert first_session.cpu_seconds and second_session.cpu_seconds and second_session.cpu_seconds > 0


def test_train_saves_snapshots_and_starts_a_fresh_history(tmp_path) -> None:
    settings = NTupleSettings(
        LOG_EVERY=100,
        CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        OUTPUT_DIR=str(tmp_path / "output"),
    )
    train(total_games=100, settings=settings)
    train(total_games=250, snapshot_at=[50, 250], settings=settings)

    _, snapshot = NTupleNetwork.load(tmp_path / "checkpoints" / "games_50.npz")
    assert snapshot.games_played == 50
    assert (tmp_path / "checkpoints" / "games_250.npz").exists()

    with open(tmp_path / "output" / "training_history.csv") as f:
        assert [int(row["games"]) for row in csv.DictReader(f)] == [50, 150, 250]


def test_learning_rate_decays_geometrically_over_the_session() -> None:
    settings = NTupleSettings(LEARNING_RATE=0.01, LEARNING_RATE_END=0.0001)
    rates = [learning_rate_at(settings, 100, 300, games) for games in (100, 200, 300)]
    assert np.allclose(rates, [0.01, 0.001, 0.0001])
    assert learning_rate_at(NTupleSettings(LEARNING_RATE=0.01), 100, 300, 200) == 0.01


def test_temporal_coherence_traces_are_checkpointed_and_resumed(tmp_path) -> None:
    settings = NTupleSettings(
        TEMPORAL_COHERENCE=True,
        LOG_EVERY=100,
        CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        OUTPUT_DIR=str(tmp_path / "output"),
    )
    first = train(total_games=100, settings=settings)
    _, metadata = NTupleNetwork.load(first.checkpoint_path)
    traces = load_traces(first.checkpoint_path)
    assert metadata.temporal_coherence and traces is not None
    first_errors = traces.abs_errors.sum()
    assert first_errors > 0

    train(resume_from=first.checkpoint_path, total_games=200, settings=settings)
    resumed = load_traces(first.checkpoint_path)
    assert resumed is not None and resumed.abs_errors.sum() > first_errors

    # Resetting keeps the weights but starts the sums from zero, so one more game leaves far smaller sums
    reset_settings = settings.model_copy(update={"CHECKPOINT_DIR": str(tmp_path / "reset")})
    reset = train(resume_from=first.checkpoint_path, total_games=201, settings=reset_settings, coherence_scale=0.0)
    reset_traces = load_traces(reset.checkpoint_path)
    assert reset_traces is not None and 0 < reset_traces.abs_errors.sum() < first_errors / 10

    # Scaling keeps that share of the history, plus what the extra game adds
    scale_settings = settings.model_copy(update={"CHECKPOINT_DIR": str(tmp_path / "scaled")})
    scaled = train(resume_from=first.checkpoint_path, total_games=201, settings=scale_settings, coherence_scale=0.5)
    scaled_traces = load_traces(scaled.checkpoint_path)
    resumed_errors = resumed.abs_errors.sum()
    assert scaled_traces is not None and 0.5 * resumed_errors < scaled_traces.abs_errors.sum() < 0.6 * resumed_errors


def test_optimistic_unvisited_fills_only_the_weights_training_never_touched(tmp_path) -> None:
    settings = NTupleSettings(TEMPORAL_COHERENCE=True, LOG_EVERY=100, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    first = train(total_games=100, settings=settings)
    before, _ = NTupleNetwork.load(first.checkpoint_path)
    visited = before.weights != 0
    assert visited.any() and not visited.all()

    optimistic_settings = settings.model_copy(update={"CHECKPOINT_DIR": str(tmp_path / "optimistic")})
    after_summary = train(resume_from=first.checkpoint_path, total_games=101, settings=optimistic_settings, optimistic_unvisited=7.0)
    after, _ = NTupleNetwork.load(after_summary.checkpoint_path)
    # One more game touches few weights, so most of the unvisited ones still hold exactly the optimistic value
    assert (after.weights[~visited] == 7.0).mean() > 0.9
    assert not (after.weights == 0).any()


def test_train_builds_the_configured_network(tmp_path) -> None:
    settings = NTupleSettings(NETWORK="4x6", LOG_EVERY=50, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    summary = train(total_games=50, settings=settings)
    network, _ = NTupleNetwork.load(summary.checkpoint_path)
    assert network.tuples == NETWORKS["4x6"]
    assert NTupleAgent(summary.checkpoint_path).label == "N-tuple TD (50 games, lr 0.0025, 4x6 network)"
    assert RunManifest.load_or_create(tmp_path / "output").sessions[0].settings["NETWORK"] == "4x6"

    with pytest.raises(ValueError, match="holds a 4x6 network"):
        train(resume_from=summary.checkpoint_path, total_games=100, settings=settings.model_copy(update={"NETWORK": "8x6"}))


def test_every_game_can_start_from_a_late_position() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    pool = np.array([bb.from_array(board) for board in random_boards(5, seed=30)], dtype=np.uint64)
    bb.seed(0)
    results = play_games(20, network.weights, None, network.layout, 0.01, True, LateStarts(pool, 1.0, 8))
    assert results.synthetic.all() and not results.harvested.any()


def late_start_settings(tmp_path, name: str) -> NTupleSettings:
    return NTupleSettings(
        LATE_START_FRACTION=0.5,
        LATE_START_TILE=256,
        LOG_EVERY=100,
        CHECKPOINT_DIR=str(tmp_path / name / "checkpoints"),
        OUTPUT_DIR=str(tmp_path / name / "output"),
    )


def test_late_starts_are_reported_separately_and_reproducible(tmp_path) -> None:
    for name in ("first", "second"):
        train(total_games=300, settings=late_start_settings(tmp_path, name))

    histories = []
    for name in ("first", "second"):
        with open(tmp_path / name / "output" / "training_history.csv") as f:
            histories.append([{k: v for k, v in row.items() if k != "games_per_second"} for row in csv.DictReader(f)])
    assert histories[0] == histories[1]
    # The first batch has no pool yet, so its games are all normal
    assert [int(row["synthetic_games"]) for row in histories[0]][0] == 0
    assert sum(int(row["synthetic_games"]) for row in histories[0]) > 50


def test_late_start_tile_must_be_a_power_of_two(tmp_path) -> None:
    settings = late_start_settings(tmp_path, "bad").model_copy(update={"LATE_START_TILE": 300})
    with pytest.raises(ValueError, match="power of two"):
        train(total_games=100, settings=settings)


def test_late_start_tile_must_be_doublable(tmp_path) -> None:
    settings = late_start_settings(tmp_path, "too-big").model_copy(update={"LATE_START_TILE": 16384})
    with pytest.raises(ValueError, match="can't be doubled"):
        train(total_games=100, settings=settings)


def test_train_with_scale_sharing(tmp_path) -> None:
    settings = NTupleSettings(DOWNGRADE_TILE=256, SCALE_FEATURE=True, LOG_EVERY=50, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    summary = train(total_games=50, settings=settings)
    assert NTupleAgent(summary.checkpoint_path).label == "N-tuple TD (50 games, lr 0.0025, downgraded from 256, scale term)"

    with pytest.raises(ValueError, match="'scale_feature': True"):
        train(resume_from=summary.checkpoint_path, total_games=100, settings=settings.model_copy(update={"SCALE_FEATURE": False}))


def test_train_refuses_a_folder_another_process_is_training(tmp_path) -> None:
    settings = NTupleSettings(LOG_EVERY=50, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    with run_lock(tmp_path / "output"):
        with pytest.raises(RuntimeError, match="already being trained"):
            train(total_games=50, settings=settings)
    assert not (tmp_path / "checkpoints").exists()


def test_scale_term_when_downgraded_needs_both_features(tmp_path) -> None:
    settings = NTupleSettings(SCALE_WHEN_DOWNGRADED=True, SCALE_FEATURE=True, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    with pytest.raises(ValueError, match="needs SCALE_FEATURE and DOWNGRADE_TILE"):
        train(total_games=10, settings=settings)

    settings = settings.model_copy(update={"DOWNGRADE_TILE": 256, "LOG_EVERY": 50})
    summary = train(total_games=50, settings=settings)
    assert NTupleAgent(summary.checkpoint_path).label == "N-tuple TD (50 games, lr 0.0025, downgraded from 256, scale term when downgraded)"


def test_threaded_learning_improves_play() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    before = play(network, 200, learn=False, seed=0)
    bb.seed(1)
    learned = play_games_threaded(2_000, network.weights, None, network.layout, 0.01, True, None, threads=2)
    after = play(network, 200, learn=False, seed=0)

    assert (learned.moves > 0).all() and (learned.scores > 0).all()
    assert after.scores.mean() > 1.5 * before.scores.mean()


def test_train_switches_to_threads_after_the_warm_up(tmp_path) -> None:
    settings = NTupleSettings(THREADS=2, THREADS_AFTER=100, LOG_EVERY=100, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    summary = train(total_games=300, settings=settings)
    _, metadata = NTupleNetwork.load(summary.checkpoint_path)
    assert metadata.games_played == 300 and metadata.moves_played > 0

    session = RunManifest.load_or_create(tmp_path / "output").sessions[0]
    assert session.settings["THREADS"] == 2 and session.settings["THREADS_AFTER"] == 100
    with open(tmp_path / "output" / "training_history.csv") as f:
        assert [int(row["games"]) for row in csv.DictReader(f)] == [100, 200, 300]


def test_threads_work_with_scale_sharing_and_late_starts(tmp_path) -> None:
    settings = NTupleSettings(
        THREADS=2,
        THREADS_AFTER=50,
        LOG_EVERY=50,
        DOWNGRADE_TILE=256,
        SCALE_FEATURE=True,
        SCALE_WHEN_DOWNGRADED=True,
        LATE_START_FRACTION=0.5,
        LATE_START_TILE=256,
        CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        OUTPUT_DIR=str(tmp_path / "output"),
    )
    summary = train(total_games=200, settings=settings)
    with open(tmp_path / "output" / "training_history.csv") as f:
        rows = list(csv.DictReader(f))
    assert summary.games_played == 200 and sum(int(row["synthetic_games"]) for row in rows) > 0


def test_thread_count_must_be_available(tmp_path) -> None:
    settings = NTupleSettings(THREADS=10_000, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    with pytest.raises(ValueError, match="THREADS must be between"):
        train(total_games=10, settings=settings)


def test_lambda_return_blends_n_step_returns() -> None:
    # Ring of 4 with the oldest afterstate at 0: rewards and values for the three steps after it
    rewards = np.array([0.0, 4.0, 8.0, 16.0])
    values = np.array([0.0, 100.0, 200.0, 300.0])
    one, two, three = 4 + 100, 4 + 8 + 200, 4 + 8 + 16 + 300
    assert lambda_return(rewards, values, 0, 3, False, 0.5, 3) == 0.5 * one + 0.25 * two + 0.25 * three

    # The game ended after two steps, so the longer returns are just the rewards collected
    assert lambda_return(rewards, values, 0, 2, True, 0.5, 3) == 0.5 * one + 0.25 * (4 + 8) + 0.25 * (4 + 8)
    assert lambda_return(rewards, values, 0, 0, True, 0.5, 3) == 0.0


def test_lambda_with_horizon_one_is_exactly_td_zero() -> None:
    results = []
    for td_lambda in (None, LambdaReturn(0.7, 1)):
        network = NTupleNetwork(tuples=SMALL_TUPLES)
        bb.seed(3)
        played = play_games(300, network.weights, None, network.layout, 0.01, True, None, td_lambda)
        results.append((played.scores.copy(), network.weights.copy()))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_td_lambda_learning_improves_play() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    before = play(network, 200, learn=False, seed=0)
    bb.seed(1)
    play_games(2_000, network.weights, None, network.layout, 0.01, True, None, LambdaReturn(0.5, 3))
    after = play(network, 200, learn=False, seed=0)
    assert after.scores.mean() > 1.5 * before.scores.mean()


def test_lambda_moves_linearly_over_the_session() -> None:
    settings = NTupleSettings(LAMBDA=0.8, LAMBDA_END=0.0)
    assert [lambda_at(settings, 100, 300, games) for games in (100, 200, 300)] == pytest.approx([0.8, 0.4, 0.0])
    assert lambda_at(NTupleSettings(LAMBDA=0.5), 100, 300, 200) == 0.5


def test_lambda_settings_are_checked(tmp_path) -> None:
    settings = NTupleSettings(LAMBDA=1.5, CHECKPOINT_DIR=str(tmp_path / "checkpoints"), OUTPUT_DIR=str(tmp_path / "output"))
    with pytest.raises(ValueError, match="must be between 0 and 1"):
        train(total_games=10, settings=settings)


def test_settings_ignore_dqn_env_vars(monkeypatch) -> None:
    monkeypatch.setenv("LEARNING_RATE", "5e-5")
    monkeypatch.setenv("NTUPLE_TRAINING_GAMES", "123")
    settings = NTupleSettings()
    assert settings.LEARNING_RATE == 0.0025
    assert settings.TRAINING_GAMES == 123


def test_history_keeps_an_older_files_columns(tmp_path) -> None:
    row = TrainingHistoryRow(games=1, moves=2, avg_score=3.0, max_score=4, avg_moves=5.0, rate_2048=6.0, rate_4096=7.0, rate_8192=8.0, rate_16384=9.0, games_per_second=10.0, rate_32768=11.0)
    old_columns = [name for name in TrainingHistoryRow.model_fields if name != "rate_32768"]
    path = tmp_path / "history.csv"
    path.write_text(",".join(old_columns) + "\n")
    _append_history(path, row)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == old_columns and rows[0]["rate_16384"] == "9.0"

    new_path = tmp_path / "new.csv"
    _append_history(new_path, row)
    with open(new_path) as f:
        assert next(csv.DictReader(f))["rate_32768"] == "11.0"


def test_expected_target_averages_the_best_next_value_over_every_spawn() -> None:
    from deep_2048.agents.ntuple.network import evaluate
    from deep_2048.agents.ntuple.train import expected_target

    network = NTupleNetwork(tuples=SMALL_TUPLES)
    network.weights[:] = np.random.default_rng(0).normal(0, 10, network.weights.size).astype(network.weights.dtype)
    afterstate = np.uint64(bb.from_array(np.array([[2, 4, 8, 16], [32, 64, 128, 256], [2, 4, 8, 0], [0, 0, 32, 64]])))
    expected = 0.0
    for cell in (11, 12, 13):
        for exponent, chance in ((1, 0.9), (2, 0.1)):
            board = afterstate | np.uint64(exponent << (4 * cell))
            values = [r + evaluate(network.weights, network.layout, np.uint64(a), board) for a, r in (bb.move(board, m) for m in range(4)) if np.uint64(a) != board]
            expected += chance * (max(values) if values else 0.0) / 3
    assert expected_target(network.weights, network.layout, afterstate) == pytest.approx(expected)


def test_expected_backups_learn_and_improve_play() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    before = play(network, 200, learn=False, seed=0)
    bb.seed(1)
    play_games(2_000, network.weights, None, network.layout, 0.01, True, expected_empty=16)
    after = play(network, 200, learn=False, seed=0)
    assert after.scores.mean() > 1.5 * before.scores.mean()


def afterstate_start(rows: list[list[int]], action: int) -> tuple[np.uint64, np.uint64, int]:
    """A board, the afterstate of `action` from it and the move's reward."""
    state = np.uint64(bb.from_array(np.array(rows)))
    afterstate, reward = bb.move(state, action)
    assert afterstate != state
    return state, np.uint64(afterstate), reward


def move_that_packs_right(rows: list[list[int]]) -> int:
    """The action that slides the rows to the right."""
    state = np.uint64(bb.from_array(np.array(rows)))
    wanted = np.uint64(bb.from_array(np.array([[t for t in row if t == 0] + [t for t in row if t] for row in rows])))
    return next(a for a in range(bb.NUM_ACTIONS) if bb.move(state, a)[0] == wanted)


# One cell is empty after the move and no tile of the full board has an equal neighbour, whichever tile spawns
STUCK = [[16, 8, 16, 0], [16, 8, 16, 8], [8, 16, 8, 16], [16, 8, 16, 8]]


def test_an_afterstate_start_with_no_move_left_learns_towards_zero() -> None:
    state, afterstate, _ = afterstate_start(STUCK, move_that_packs_right(STUCK))
    network, expected = NTupleNetwork(tuples=SMALL_TUPLES), NTupleNetwork(tuples=SMALL_TUPLES)
    network.weights[:], expected.weights[:] = 1.0, 1.0
    update(expected.weights, expected.layout, afterstate, state, 0.01 * -evaluate(expected.weights, expected.layout, afterstate, state))

    bb.seed(0)
    score, _, moves, _ = play_game(network.weights, None, network.layout, 0.01, True, afterstate, 0, None, None, 0, state)
    assert (score, moves) == (0, 0)
    assert (network.weights == expected.weights).all() and (network.weights != 1.0).any()


def test_an_afterstate_start_learns_from_the_first_move_without_its_own_reward() -> None:
    """The game ends on its first move, which makes the goal tile, so the afterstate's one lesson can be checked exactly."""
    rows = [[2, 2, 0, 0], [64, 0, 0, 0], [64, 0, 0, 0], [0, 0, 0, 0]]
    merges_the_twos = next(a for a in range(bb.NUM_ACTIONS) if bb.move(np.uint64(bb.from_array(np.array(rows))), a)[1] == 4)
    state, afterstate, reward = afterstate_start(rows, merges_the_twos)
    network, expected = NTupleNetwork(tuples=SMALL_TUPLES), NTupleNetwork(tuples=SMALL_TUPLES)
    update(expected.weights, expected.layout, afterstate, state, 0.01 * (128 + 5000.0))

    bb.seed(0)
    score, top, moves, _ = play_game(network.weights, None, network.layout, 0.01, True, afterstate, 0, None, Goal(7, 5000.0, False), 0, state)
    assert reward == 4 and (score, top, moves) == (128, 7, 1)
    assert (network.weights == expected.weights).all()


def test_an_afterstate_start_plays_on_as_the_game_would_have() -> None:
    rows = [[2, 4, 8, 0], [0, 16, 32, 64], [0, 0, 0, 2], [0, 0, 0, 0]]
    state, afterstate, _ = afterstate_start(rows, move_that_packs_right(rows))
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    bb.seed(3)
    started = play_game(network.weights, None, network.layout, 0.0, False, afterstate, 0, None, None, 0, state)
    bb.seed(3)
    carried_on = play_game(network.weights, None, network.layout, 0.0, False, np.uint64(bb.spawn_tile(afterstate)), 0)
    assert started == carried_on and started[2] > 0


def afterstate_pool(tmp_path) -> str:
    rows = [afterstate_start(board.tolist(), a)[:2] for board in random_boards(40, seed=31) for a in range(bb.NUM_ACTIONS) if bb.move(np.uint64(bb.from_array(board)), a)[0] != bb.from_array(board)]
    np.save(tmp_path / "pool.npy", np.array(rows, dtype=np.uint64))
    return str(tmp_path / "pool.npy")


def test_a_share_of_training_games_start_from_the_afterstate_pool(tmp_path) -> None:
    settings = late_start_settings(tmp_path, "afterstates").model_copy(update={"AFTERSTATE_POOL": afterstate_pool(tmp_path), "AFTERSTATE_POOL_FRACTION": 0.25, "TEMPORAL_COHERENCE": True})
    train(total_games=400, settings=settings)
    with open(tmp_path / "afterstates" / "output" / "training_history.csv") as f:
        rows = list(csv.DictReader(f))
    from_pool = sum(int(row["afterstate_games"]) for row in rows)
    assert 60 < from_pool < 140 and sum(int(row["afterstate_moves"]) for row in rows) > from_pool
    # The synthetic late starts are still drawn, from the games that don't start from the pool
    assert sum(int(row["synthetic_games"]) for row in rows) > from_pool + 30


def test_the_afterstate_pool_is_checked(tmp_path) -> None:
    pool = afterstate_pool(tmp_path)
    settings = late_start_settings(tmp_path, "bad-pool").model_copy(update={"AFTERSTATE_POOL": pool, "AFTERSTATE_POOL_FRACTION": 0.25})
    with pytest.raises(ValueError, match="plain TD"):
        NTupleSettings(**settings.model_dump() | {"LAMBDA": 0.5})
    with pytest.raises(ValueError, match="AFTERSTATE_POOL_FRACTION"):
        NTupleSettings(**settings.model_dump() | {"AFTERSTATE_POOL_FRACTION": 0.0})
    rows = np.load(pool)
    rows[3, 1] = rows[4, 1]
    np.save(pool, rows)
    with pytest.raises(ValueError, match="not the afterstate"):
        train(total_games=100, settings=settings)


def test_double_target_picks_by_the_current_weights_and_values_by_the_frozen_ones() -> None:
    from deep_2048.agents.ntuple.train import double_target, expected_target

    network, frozen = NTupleNetwork(tuples=SMALL_TUPLES), NTupleNetwork(tuples=SMALL_TUPLES)
    rng = np.random.default_rng(0)
    network.weights[:] = rng.normal(0, 10, network.weights.size).astype(network.weights.dtype)
    frozen.weights[:] = rng.normal(0, 10, network.weights.size).astype(network.weights.dtype)
    afterstate = np.uint64(bb.from_array(np.array([[2, 4, 8, 16], [32, 64, 128, 256], [2, 4, 8, 0], [0, 0, 32, 64]])))
    expected = 0.0
    for cell in (11, 12, 13):
        for exponent, chance in ((1, 0.9), (2, 0.1)):
            board = afterstate | np.uint64(exponent << (4 * cell))
            moves = [(np.uint64(a), r) for a, r in (bb.move(board, m) for m in range(4)) if np.uint64(a) != board]
            a, r = max(moves, key=lambda move: move[1] + evaluate(network.weights, network.layout, move[0], board))
            expected += chance * (r + evaluate(frozen.weights, frozen.layout, a, board)) / 3
    assert double_target(network.weights, frozen.weights, network.layout, afterstate) == pytest.approx(expected)
    assert double_target(network.weights, network.weights, network.layout, afterstate) == pytest.approx(expected_target(network.weights, network.layout, afterstate))


@pytest.mark.parametrize("with_frozen", [False, True])
def test_update_all_teaches_every_legal_afterstate_its_expected_target(with_frozen: bool) -> None:
    from deep_2048.agents.ntuple.train import double_target, expected_target, play_game_all

    network, reference = NTupleNetwork(tuples=SMALL_TUPLES), NTupleNetwork(tuples=SMALL_TUPLES)
    frozen = np.random.default_rng(2).normal(0, 10, network.weights.size).astype(network.weights.dtype) if with_frozen else None
    start = np.uint64(bb.from_array(np.array([[2, 4, 8, 16], [32, 64, 128, 256], [2, 4, 8, 0], [0, 0, 32, 64]])))

    bb.seed(5)
    board, score, moves, weights, layout = start, 0, 0, reference.weights, reference.layout
    while True:
        legal = [(np.uint64(a), r) for a, r in (bb.move(board, m) for m in range(4)) if np.uint64(a) != board]
        if not legal:
            break
        played, reward = max(legal, key=lambda move: move[1] + evaluate(weights, layout, move[0], board))
        for afterstate, _ in legal:
            target = expected_target(weights, layout, afterstate) if frozen is None else double_target(weights, frozen, layout, afterstate)
            update(weights, layout, afterstate, board, 0.01 * (target - evaluate(weights, layout, afterstate, board)))
        board, score, moves = np.uint64(bb.spawn_tile(played)), score + reward, moves + 1

    bb.seed(5)
    assert play_game_all(network.weights, frozen, None, network.layout, 0.01, True, start, 0)[:3] == (score, bb.max_exponent(board), moves)
    assert moves > 5 and network.weights.any()
    assert network.weights == pytest.approx(reference.weights)


def test_update_all_learns_and_improves_play_from_a_frozen_copy() -> None:
    network = NTupleNetwork(tuples=SMALL_TUPLES)
    before = play(network, 200, learn=False, seed=0)
    bb.seed(1)
    frozen = network.weights.copy()
    for _ in range(12):
        frozen[:] = network.weights
        play_games(50, network.weights, None, network.layout, 0.0025, True, update_all=True, frozen=frozen)
    after = play(network, 200, learn=False, seed=0)
    assert after.scores.mean() > 1.5 * before.scores.mean() and np.abs(network.weights).max() < 1_000


def test_update_all_trains_with_a_frozen_copy_and_late_starts(tmp_path) -> None:
    settings = late_start_settings(tmp_path, "all").model_copy(update={"UPDATE_ALL": True, "TARGET_SYNC_GAMES": 100, "TEMPORAL_COHERENCE": True, "THREADS": 2, "THREADS_AFTER": 100})
    train(total_games=300, settings=settings)
    with open(tmp_path / "all" / "output" / "training_history.csv") as f:
        rows = list(csv.DictReader(f))
    assert float(rows[-1]["avg_score"]) > float(rows[0]["avg_score"]) and sum(int(row["synthetic_games"]) for row in rows) > 30


def test_update_all_is_checked() -> None:
    with pytest.raises(ValueError, match="needs UPDATE_ALL"):
        NTupleSettings(TARGET_SYNC_GAMES=100)
    for clash in ({"LAMBDA": 0.5}, {"GOAL_TILE": 2048}, {"EXPECTED_BACKUP_EMPTY": 4}, {"OPTIMIZER": "autotidbd"}):
        with pytest.raises(ValueError, match="UPDATE_ALL works with"):
            NTupleSettings(UPDATE_ALL=True, **clash)
