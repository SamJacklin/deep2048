from pathlib import Path
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel


class CheckpointMetadata(BaseModel):
    games_played: int
    moves_played: int
    learning_rate: float
    temporal_coherence: bool = False
    # "autotidbd" for a network trained with AutoStep TIDBD, whose learning_rate is each weight's initial rate
    optimizer: str | None = None


class GameResults(NamedTuple):
    """Per-game results from a batch of training games. A NamedTuple so numba can build it.

    `synthetic` marks games started from a synthetic late-game position, and `harvested` holds the
    position each normal game donated for making those starts (0 if none). `stats` holds the optimiser's
    counters for the batch (autotidbd.STATS, one row per thread's share of games), empty for other learning rules.
    `from_afterstate` marks the games started from an afterstate (AfterstateStarts), which count as synthetic too.
    """

    scores: np.ndarray
    max_exponents: np.ndarray
    moves: np.ndarray
    synthetic: np.ndarray
    harvested: np.ndarray
    stats: np.ndarray
    from_afterstate: np.ndarray


class LateStarts(NamedTuple):
    """Synthetic late-game positions to start a share of training games from. A NamedTuple so numba can use it.

    Normal games donate the position where they first make a 2**harvest_exponent tile.
    """

    pool: np.ndarray
    fraction: float
    harvest_exponent: int


class AfterstateStarts(NamedTuple):
    """Afterstates to start a share of training games from, each with the board its move was made from. A NamedTuple so numba can use it.

    Such a game spawns a tile on the afterstate and plays on. The afterstate learns from the game's first move as any
    other does, read in the stage of its board, and its own move's reward belongs to the game it came from.
    """

    states: np.ndarray
    afterstates: np.ndarray
    fraction: float


class Goal(NamedTuple):
    """A tile that ends a training game (a tailored first stage). A NamedTuple so numba can use it.

    The move that makes a 2**exponent tile ends the game, and its afterstate is worth `value` (a fixed bonus standing in
    for whatever comes after): moves are chosen with that value exactly, and the afterstate learns towards it unless
    `learned` is off, as it must be where downgrading reads a goal afterstate through entries that boards short of
    the goal read too. A player then has to value the goal as training did (search.Transpositions.goal).
    """

    exponent: int
    value: float
    learned: bool = True


class SearchGuide(NamedTuple):
    """Search during training. A NamedTuple so numba can use it.

    Late decisions (largest tile 2**min_exponent or more) whose greedy relative margin between the top two moves lies in
    [margin_low, margin_high) are searched `depth` moves ahead, and the searched move is played. If rank_step > 0 and
    search prefers another move than greedy play by at least rank_min_gap of its value, a ranking update closes
    rank_step of the gap between the two moves' reward + value (plus rank_margin) directly. `reads` is how many weights
    a board reads. `counts` accumulates, across threads: decisions, searched, disagreements, ranking updates, chance
    nodes expanded, afterstates valued at the horizon.
    """

    depth: int
    min_exponent: int
    margin_low: float
    margin_high: float
    rank_step: float
    rank_margin: float
    rank_min_gap: float
    reads: int
    counts: np.ndarray


class LambdaReturn(NamedTuple):
    """TD(λ) settings: each afterstate learns towards a blend of its 1- to horizon-step returns. A NamedTuple so numba can use it."""

    lam: float
    horizon: int


class TrainingHistoryRow(BaseModel):
    """Progress after a batch. Scores and tile rates cover normal games only, since synthetic ones start mid-game."""

    games: int
    moves: int
    avg_score: float
    max_score: int
    avg_moves: float
    rate_2048: float
    rate_4096: float
    rate_8192: float
    rate_16384: float
    games_per_second: float
    synthetic_games: int = 0
    rate_32768: float = 0.0
    afterstate_games: int = 0
    afterstate_moves: int = 0

    @classmethod
    def from_results(cls, games_played: int, moves_played: int, results: GameResults, seconds: float) -> "TrainingHistoryRow":
        normal = ~results.synthetic
        if not normal.any():
            # Every game started from a fixed pool (START_POOL): summarise them all, scores being what each added
            normal = np.ones_like(normal)
        tiles = np.left_shift(1, results.max_exponents[normal])
        return cls(
            games=games_played,
            moves=moves_played,
            avg_score=float(results.scores[normal].mean()),
            max_score=int(results.scores[normal].max()),
            avg_moves=float(results.moves[normal].mean()),
            rate_2048=100 * float(np.mean(tiles >= 2048)),
            rate_4096=100 * float(np.mean(tiles >= 4096)),
            rate_8192=100 * float(np.mean(tiles >= 8192)),
            rate_16384=100 * float(np.mean(tiles >= 16384)),
            games_per_second=len(results.scores) / max(seconds, 1e-9),
            synthetic_games=int(results.synthetic.sum()),
            rate_32768=100 * float(np.mean(tiles >= 32768)),
            afterstate_games=int(results.from_afterstate.sum()),
            afterstate_moves=int(results.moves[results.from_afterstate].sum()),
        )

    def __str__(self) -> str:
        return (
            f"  games {self.games:>9,}  moves {self.moves / 1e6:>8.1f}M  avg score {self.avg_score:>8.0f}  max {self.max_score:>7}  "
            f"≥2048 {self.rate_2048:5.1f}%  ≥4096 {self.rate_4096:5.1f}%  ≥8192 {self.rate_8192:5.1f}%  "
            f"≥16384 {self.rate_16384:5.1f}%  ≥32768 {self.rate_32768:4.1f}%  "
            f"| {self.games_per_second:6.1f} games/s"
        )


class TrainingSummary(BaseModel):
    games_played: int
    checkpoint_path: Path
    interrupted: bool
