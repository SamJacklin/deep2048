from typing import Literal

from pydantic import model_validator
from pydantic_settings import SettingsConfigDict

from deep_2048.agents.ntuple.network import DEFAULT_NETWORK, NetworkName
from deep_2048.config import Settings


class NTupleSettings(Settings):
    # Without the prefix these would pick up the DQN's LEARNING_RATE etc. from .env
    model_config = SettingsConfigDict(env_prefix="NTUPLE_")

    NETWORK: NetworkName = DEFAULT_NETWORK
    LEARNING_RATE: float = 0.0025
    # If set, the rate decays geometrically from LEARNING_RATE to this over each training session
    LEARNING_RATE_END: float | None = None
    # Scale each weight's rate by how consistently its errors point the same way
    TEMPORAL_COHERENCE: bool = False
    # With temporal coherence, shrink each weight's error sums by this factor before every update, so a weight whose
    # errors have cancelled out over its history can speed up again once they start agreeing (1 never forgets)
    TC_DECAY: float = 1.0
    # The learning rule, if named outright: "td" (constant rate), "tc" (the same as TEMPORAL_COHERENCE) or "autotidbd"
    # (AutoStep TIDBD(0), stage 8: each weight starts at TIDBD_INITIAL_ALPHA and learns its own rate by meta-descent
    # at rate TIDBD_META_RATE, with AutoStep's normaliser decaying over TIDBD_TAU). Unset, TEMPORAL_COHERENCE decides.
    OPTIMIZER: Literal["td", "tc", "autotidbd"] | None = None
    TIDBD_INITIAL_ALPHA: float = 0.004
    TIDBD_META_RATE: float = 0.01
    TIDBD_TAU: float = 10_000.0
    # "global" is the published rule: an update whose effective step is too large divides every weight's step size.
    # "local" (stage 8A, experimental) divides only those of the weights in the trace the step was measured with.
    # "proportional" (also experimental) shares the cut among the weights that made up the step, by how much each did.
    TIDBD_NORMALISATION: Literal["global", "local", "proportional"] = "global"
    # 0 is the published per-weight normaliser, in effect the largest meta-gradient the weight has ever seen. Above 0
    # (experimental) it's a running mean instead, moving this fraction towards each new value.
    TIDBD_NORMALISER_DECAY: float = 0.0
    # TD(λ): if LAMBDA > 0, each afterstate learns LAMBDA_HORIZON moves later towards its λ-return.
    # If LAMBDA_END is set, λ moves linearly from LAMBDA to it over each training session.
    LAMBDA: float = 0.0
    LAMBDA_HORIZON: int = 3
    LAMBDA_END: float | None = None
    # Share of training games started from synthetic late-game positions: normal games donate the
    # position where they first make LATE_START_TILE, and its tiles above the gap are doubled
    LATE_START_FRACTION: float = 0.0
    LATE_START_TILE: int = 8192
    LATE_START_POOL: int = 10_000
    # A .npy file of boards to start every training game from, drawn uniformly: a fixed pool of genuine positions that
    # games never add to or upgrade (stage 6 trains its late-game stage only from first-16384 positions)
    START_POOL: str | None = None
    # The share of training games that start from START_POOL; the rest are whole games
    START_POOL_FRACTION: float = 1.0
    # A .npy file of (board, afterstate) rows: AFTERSTATE_POOL_FRACTION of the training games start from one drawn
    # uniformly, with a tile spawned on the afterstate, which learns from the game's first move (its own move's reward
    # was the earlier game's). The other games start as the settings above have them. Plain TD(0) or TC only.
    AFTERSTATE_POOL: str | None = None
    AFTERSTATE_POOL_FRACTION: float = 0.0
    # Stream G2 (experimental, opt-in): this share of training games restarts from a genuine quarter arrival, the first
    # board (after its tile) of an ordinary training game holding the 16384, 8192 and 4096 and no 32768, unaltered. Each
    # ordinary game donates at most one; synthetic and restarted games donate none. Uniform draws from a pool of the
    # newest QUARTER_POOL, used once it holds QUARTER_MIN_POOL; until then such games start ordinarily. The pool is not
    # checkpointed (as the synthetic one is not). With it on, each game's start is one draw: synthetic below
    # LATE_START_FRACTION, quarter below that plus this, ordinary otherwise; with it 0 the trainer is unchanged.
    QUARTER_START_FRACTION: float = 0.0
    QUARTER_POOL: int = 10_000
    QUARTER_MIN_POOL: int = 256
    # Share late-game knowledge across tile scales: the tuples read boards with this tile or larger
    # with their tiles above the largest gap halved, and SCALE_FEATURE adds a large-tile count term,
    # for every board or, with SCALE_WHEN_DOWNGRADED, only for boards that were downgraded
    DOWNGRADE_TILE: int | None = None
    # Halve again until no DOWNGRADE_TILE or larger is left, so boards with a 32768 read what the stage before learned.
    # A checkpoint trained without it can be resumed with it: the tables are the same.
    DOWNGRADE_REPEAT: bool = False
    # How boards with DOWNGRADE_TILE or larger are read (bb.downgrade): "gap" halves the tiles above the largest missing
    # one, "whole" halves every tile (a 2 stays a 2), "from64" every tile from 64 up (a 64 reads as a 32), "split32" the same with the 32 read as a symbol of its own, "both15" with the 32 and the 64 both read as that symbol, "split64" with the 64 alone read as it, "anchored" renames the large tiles by their place below the
    # largest. A network reads other entries under each, so not something to change on resuming.
    DOWNGRADE_RULE: Literal["gap", "anchored", "whole", "from64", "split32", "both15", "split64", "split128", "split256", "split512", "split1024"] = "gap"
    # Two more tables of 8 cells each, for cells holding nothing above 128: the top two rows and the middle two, read
    # from the real board for every symmetry that qualifies (a single stage; not with autotidbd or search guidance)
    SMALL_TABLES: bool = False
    # How many of a strip's 8 cells may hold a tile above 128 and still be read, by where it sits and not what it is
    # (0, 1 or 2; two also read whether they are equal). Each count has its own part of the table
    SMALL_OVERFLOW: int = 0
    # The step of the entries SMALL_OVERFLOW adds, as a share of the other weights' rate
    SMALL_OVERFLOW_RATE: float = 1.0
    # The largest tile a strip's cell may hold and still be read exactly (128, 256 or 512): larger makes larger tables
    SMALL_LIMIT_TILE: int = 128
    # Above 1, this many copies of each strip table, chosen by the smallest tile of the board's chain (128 or less,
    # 256, 512, ..., the last copy taking everything larger)
    SMALL_CONTEXTS: int = 1
    # A third table of 9 cells holding nothing above 128: the top two rows and the first cell of the third
    SMALL_NINTH: bool = False
    # More small-tile tables over any cells, e.g. "0-1-2-3-4-5-6-7-9@128,0-1-2-4-5-6-8-9@64": each lists its cells (4 * row
    # + column) and the largest tile it reads, and is read for every symmetry whose cells hold nothing larger
    SMALL_SHAPES: str = ""
    SCALE_FEATURE: bool = False
    SCALE_WHEN_DOWNGRADED: bool = False
    # The scale weight's step as a share of the tuples' rate, and whether boards with no tile of 2048 or more skip it
    # (plain TD(0) or TC only: TD(lambda) and autotidbd update every weight they read alike)
    SCALE_RATE: float = 1.0
    SCALE_SKIP_EMPTY: bool = False
    # Boards whose largest tile is SCALE_BELOW_TILE or more read no scale weight
    SCALE_BELOW_TILE: int | None = None
    # Read the scale weight from the board the move is made from, not the afterstate, so it can't separate one move from another
    SCALE_BY_STATE: bool = False
    # A second copy of the weights for boards whose real largest tile is STAGE_TILE or more, so the late
    # game learns values of its own (scripts/add_stage.py starts it as a copy of a trained network)
    STAGE_TILE: int | None = None
    # The second stage's own downgrading tile (0: none), instead of DOWNGRADE_TILE: the first stage can share across
    # scales from 16384 while the late game reads real 16384s and shares only from 32768
    STAGE_DOWNGRADE_TILE: int | None = None
    # A tailored first stage: every training game ends on the move that makes GOAL_TILE, whose afterstate is worth
    # GOAL_VALUE (a fixed bonus for reaching it, standing in for the later stages). Plain TD(0) or TC only, and synthetic
    # late starts only from a LATE_START_TILE under half of it. With START_POOL the games start from its boards (a stage of its own: from the first 16384 to the
    # 32768, say, and with a GOAL_VALUE far above the rewards on the way, the value is the chance of getting there).
    # With downgrading at or below GOAL_TILE the goal's afterstates share entries with boards still short of it, so
    # they are not learned: moves that make the goal are valued exactly, and a search must do the same.
    GOAL_TILE: int | None = None
    GOAL_VALUE: float = 0.0
    # Search during training (stage 5): with GUIDE_DEPTH > 0, decisions from boards holding GUIDE_TILE or more whose greedy
    # relative margin between the top two moves lies in [GUIDE_MARGIN_LOW, GUIDE_MARGIN_HIGH) are searched GUIDE_DEPTH
    # moves ahead and the searched move is played. With RANK_STEP > 0, where search prefers another move by at least
    # RANK_MIN_GAP of its value, a ranking update closes RANK_STEP of the two moves' gap (plus RANK_MARGIN) directly.
    GUIDE_DEPTH: int = 0
    GUIDE_TILE: int = 16384
    GUIDE_MARGIN_LOW: float = 0.0
    GUIDE_MARGIN_HIGH: float = float("inf")
    RANK_STEP: float = 0.0
    RANK_MARGIN: float = 1.0
    RANK_MIN_GAP: float = 0.0
    # Threads playing and learning in parallel without locks: faster, but not bit-reproducible.
    # The first THREADS_AFTER games are single-threaded, since a fresh network collides often.
    # TD(0)'s target for an afterstate with at most this many empty cells is the expectation over every spawn
    # (each cell, 2 or 4) of the best next move's value, not the one spawn sampled. 0 is off.
    EXPECTED_BACKUP_EMPTY: int = 0
    # Every legal afterstate of each board learns towards that expectation, the played one and the others alike
    # (Wang et al., 2025: TDA-all with full backups). Plain TD(0) or TC only.
    UPDATE_ALL: bool = False
    # With UPDATE_ALL, the expectation's values are read from a copy of the weights refreshed every this many games
    # (at the next LOG_EVERY), the current weights choosing each spawn's move. 0 reads the current weights for both,
    # under which the weights of small networks grew without bound.
    TARGET_SYNC_GAMES: int = 0
    THREADS: int = 1
    THREADS_AFTER: int = 10_000
    TRAINING_GAMES: int = 100_000
    LOG_EVERY: int = 1_000
    CHECKPOINT_EVERY: int = 10_000
    SNAPSHOT_AT: list[int] = []

    CHECKPOINT_DIR: str = "checkpoints/ntuple"
    OUTPUT_DIR: str = "output/ntuple"

    @model_validator(mode="after")
    def _optimizer_decides_coherence(self) -> "NTupleSettings":
        if self.OPTIMIZER is not None:
            self.TEMPORAL_COHERENCE = self.OPTIMIZER == "tc"
        return self

    @model_validator(mode="after")
    def _scale_options_fit(self) -> "NTupleSettings":
        if (self.SCALE_RATE != 1.0 or self.SCALE_SKIP_EMPTY or self.SCALE_BELOW_TILE is not None or self.SCALE_BY_STATE) and not self.SCALE_FEATURE:
            raise ValueError("SCALE_RATE, SCALE_SKIP_EMPTY, SCALE_BELOW_TILE and SCALE_BY_STATE need SCALE_FEATURE")
        if self.SCALE_RATE != 1.0 and (self.OPTIMIZER == "autotidbd" or self.LAMBDA > 0):
            raise ValueError("SCALE_RATE works with plain TD(0) or TC only")
        if not self.SCALE_RATE > 0:
            raise ValueError(f"SCALE_RATE must be positive, not {self.SCALE_RATE}")
        return self

    @model_validator(mode="after")
    def _quarter_starts_fit(self) -> "NTupleSettings":
        if self.QUARTER_START_FRACTION > 0:
            if self.OPTIMIZER == "autotidbd" or self.LAMBDA > 0 or self.GUIDE_DEPTH > 0 or self.GOAL_TILE is not None or self.UPDATE_ALL \
                    or self.EXPECTED_BACKUP_EMPTY > 0 or self.START_POOL is not None or self.AFTERSTATE_POOL is not None:
                raise ValueError("QUARTER_START_FRACTION works with plain TD(0) or TC and the original late starts only")
            if not 0 < self.QUARTER_START_FRACTION + self.LATE_START_FRACTION <= 1:
                raise ValueError("QUARTER_START_FRACTION + LATE_START_FRACTION must be at most 1")
            if self.QUARTER_MIN_POOL < 1 or self.QUARTER_POOL < self.QUARTER_MIN_POOL:
                raise ValueError("need 1 <= QUARTER_MIN_POOL <= QUARTER_POOL")
        return self

    @model_validator(mode="after")
    def _afterstate_pool_fits(self) -> "NTupleSettings":
        if self.AFTERSTATE_POOL is None:
            return self
        if not 0 < self.AFTERSTATE_POOL_FRACTION <= 1:
            raise ValueError(f"AFTERSTATE_POOL_FRACTION must be in (0, 1], not {self.AFTERSTATE_POOL_FRACTION}")
        if self.OPTIMIZER == "autotidbd" or self.LAMBDA > 0 or self.GOAL_TILE is not None:
            raise ValueError("AFTERSTATE_POOL works with plain TD(0) or TC only: no autotidbd, LAMBDA or GOAL_TILE")
        return self

    @model_validator(mode="after")
    def _goal_fits(self) -> "NTupleSettings":
        if self.GOAL_TILE is None:
            return self
        if self.GOAL_TILE & (self.GOAL_TILE - 1) or self.GOAL_TILE < 4:
            raise ValueError(f"GOAL_TILE must be a power of two, not {self.GOAL_TILE}")
        if self.OPTIMIZER == "autotidbd" or self.LAMBDA > 0 or self.GUIDE_DEPTH > 0:
            raise ValueError("GOAL_TILE works with plain TD(0) or TC only: no autotidbd, LAMBDA or GUIDE_DEPTH")
        if self.LATE_START_FRACTION > 0 and 2 * self.LATE_START_TILE >= self.GOAL_TILE:
            raise ValueError(f"GOAL_TILE with synthetic late starts needs LATE_START_TILE below {self.GOAL_TILE // 2}: a start's tiles are doubled, and it must not hold the goal")
        if self.STAGE_TILE is not None:
            raise ValueError("GOAL_TILE trains a single-stage network: STAGE_TILE must be unset")
        return self

    @model_validator(mode="after")
    def _update_all_fits(self) -> "NTupleSettings":
        if self.TARGET_SYNC_GAMES < 0 or (self.TARGET_SYNC_GAMES > 0 and not self.UPDATE_ALL):
            raise ValueError("TARGET_SYNC_GAMES is a count of games and needs UPDATE_ALL")
        if self.UPDATE_ALL and (self.OPTIMIZER == "autotidbd" or self.LAMBDA > 0 or self.GUIDE_DEPTH > 0 or self.GOAL_TILE is not None or self.EXPECTED_BACKUP_EMPTY > 0 or self.AFTERSTATE_POOL is not None):
            raise ValueError("UPDATE_ALL works with plain TD(0) or TC only: no autotidbd, LAMBDA, GUIDE_DEPTH, GOAL_TILE, EXPECTED_BACKUP_EMPTY or AFTERSTATE_POOL")
        return self


def get_ntuple_settings() -> NTupleSettings:
    return NTupleSettings()
