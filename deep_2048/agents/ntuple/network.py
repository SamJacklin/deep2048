"""N-tuple network from Szubert & Jaśkowski (2014).

A board's value is a sum of weights from lookup tables. Each tuple is a group of cells whose
exponents index into that tuple's table, and each tuple is read in all 8 rotations and
reflections of the board using the same table. Cells are numbered 4 * row + col.
"""

import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import numpy as np
from numba import njit, types
from numba.core.errors import NumbaIRAssumptionWarning
from numba.extending import overload

from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.game import bitboard as bb

# numba's pedantic IR check flags a variable from the inlined stage-downgrading rule; the compiled code is correct
# (tests/test_stage_downgrade.py), so the warning is only noise in every training log
warnings.filterwarnings("ignore", category=NumbaIRAssumptionWarning)

TUPLES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 2, 4, 5, 6),
    (4, 5, 6, 8, 9, 10),
)

# Weights in the scale table: counts of five tile sizes, each capped at 3, in 2 bits each
SCALE_WEIGHTS = 1 << 10

NetworkName = Literal["2x4-2x6", "4x6", "8x6", "8x6-redundant", "12x6"]
DEFAULT_NETWORK: NetworkName = "2x4-2x6"

# Layouts as given in Guei's thesis (arXiv 2212.11087): 4x6 is Yeh et al.'s (2016), also Jaśkowski's 42-33
# (2018), and 8x6 is Matsuzaki's, used by the state of the art.
NETWORKS: dict[NetworkName, tuple[tuple[int, ...], ...]] = {
    "2x4-2x6": TUPLES,
    "4x6": ((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10)),
    "8x6": (
        (0, 1, 2, 4, 5, 6),
        (4, 5, 6, 7, 8, 9),
        (0, 1, 2, 3, 4, 5),
        (2, 3, 4, 5, 6, 9),
        (0, 1, 2, 5, 9, 10),
        (3, 4, 5, 6, 7, 8),
        (1, 3, 4, 5, 6, 7),
        (0, 1, 4, 8, 9, 10),
    ),
}
# Jaśkowski's (2018) redundant encoding: small tuples read alongside the large ones (straight 4s, 2x2 squares and
# straight 3s), which generalise across positions the large tuples see rarely. They add about 340k weights.
REDUNDANT_TUPLES: tuple[tuple[int, ...], ...] = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 4, 5), (1, 2, 5, 6), (5, 6, 9, 10), (0, 1, 2), (4, 5, 6))
NETWORKS["8x6-redundant"] = NETWORKS["8x6"] + REDUNDANT_TUPLES
# Four 6-cell shapes no rotation or reflection of the 8x6 set covers, reaching from the edge into the middle:
# a central 3x2 block, the edge row with the two middle cells below, a staircase, a cross through the second row
SHAPE_TUPLES: tuple[tuple[int, ...], ...] = ((1, 2, 5, 6, 9, 10), (0, 1, 2, 3, 5, 6), (0, 1, 2, 5, 6, 7), (1, 4, 5, 6, 7, 9))
NETWORKS["12x6"] = NETWORKS["8x6"] + SHAPE_TUPLES
assert set(NETWORKS) == set(get_args(NetworkName))


def network_name(tuples: tuple[tuple[int, ...], ...]) -> NetworkName | None:
    """Return the name of a known network layout, or None for a custom one."""
    return next((name for name, layout in NETWORKS.items() if layout == tuples), None)


def _split_into_runs(cells: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """Split a tuple's cells into runs of adjacent cells in the same row, as (first cell, length, position in tuple)."""
    runs: list[tuple[int, int, int]] = []
    start = 0
    for k in range(1, len(cells) + 1):
        run_ends = k == len(cells) or cells[k] != cells[k - 1] + 1 or cells[k] // 4 != cells[start] // 4
        if run_ends:
            runs.append((cells[start], k - start, start))
            start = k
    return runs


class TupleLayout(NamedTuple):
    """How to read each tuple's weight index from a board.

    Each tuple's cells are split into runs of adjacent cells in the same row, so a run is read
    in one step: run j of tuple t is (board >> shifts[t, j]) & masks[t, j], placed at bit
    dests[t, j] of the index. Tuple t's weights start at offsets[t] in the flat weight array.
    """

    offsets: np.ndarray
    n_runs: np.ndarray
    shifts: np.ndarray
    masks: np.ndarray
    dests: np.ndarray
    n_weights: int
    sharing: "ScaleSharing | None" = None

    @classmethod
    def build(
        cls,
        tuples: tuple[tuple[int, ...], ...],
        downgrade_tile: int | None = None,
        scale_feature: bool = False,
        scale_when_downgraded: bool = False,
        stage_tile: int | None = None,
        stage_downgrade_tile: int | None = None,
        scale_rate: float = 1.0,
        scale_skip_empty: bool = False,
        scale_below_tile: int | None = None,
        scale_by_state: bool = False,
        downgrade_repeat: bool = False,
        small_tables: bool = False,
        small_overflow: int = 0,
        small_limit_tile: int = 128,
        small_contexts: int = 1,
        small_ninth: bool = False,
        small_overflow_rate: float = 1.0,
        small_shapes: tuple[tuple[tuple[int, ...], int], ...] = (),
        downgrade_rule: str = "gap",
        lap_tile: int | None = None,
        lap_tables: tuple[int, ...] | None = None,
        global_features: bool = False,
        small_strips: str = "both",
    ) -> "TupleLayout":
        max_runs = max(len(t) for t in tuples)
        offsets = np.zeros(len(tuples), dtype=np.int64)
        n_runs = np.zeros(len(tuples), dtype=np.int64)
        shifts = np.zeros((len(tuples), max_runs), dtype=np.uint64)
        masks = np.zeros((len(tuples), max_runs), dtype=np.uint64)
        dests = np.zeros((len(tuples), max_runs), dtype=np.uint64)

        table_start = 0
        for t, cells in enumerate(tuples):
            runs = _split_into_runs(cells)
            n_runs[t] = len(runs)
            for j, (first_cell, length, position) in enumerate(runs):
                shifts[t, j] = 4 * first_cell
                masks[t, j] = (1 << (4 * length)) - 1
                dests[t, j] = 4 * position
            offsets[t] = table_start
            table_start += 16 ** len(cells)

        # The small-tile tables follow the tuples'. A second stage is a second copy of every table, theirs included
        small_offset = table_start if small_tables else -1
        if small_overflow not in (0, 1, 2) or (small_overflow and not small_tables):
            raise ValueError(f"small_overflow is 0, 1 or 2 and needs small_tables, not {small_overflow}")
        small_limit = small_limit_tile.bit_length() - 1
        changed = small_limit != 7 or small_contexts != 1 or small_ninth
        if small_limit_tile not in (128, 256, 512) or not 1 <= small_contexts <= 8 or (changed and not small_tables):
            raise ValueError("small_limit_tile is 128, 256 or 512 and small_contexts 1 to 8, and they and small_ninth need small_tables")
        if small_overflow and changed:
            raise ValueError("small_overflow can't be combined with small_limit_tile, small_contexts or small_ninth")
        if small_overflow_rate != 1.0 and not small_overflow:
            raise ValueError("small_overflow_rate needs small_overflow")
        if small_strips not in SMALL_STRIPS or (small_strips != "both" and not small_tables):
            raise ValueError(f"small_strips is one of {SMALL_STRIPS} and any but the first needs small_tables, not {small_strips}")
        strips = SMALL_STRIPS[small_strips]
        strip_weights = small_weights(small_overflow, small_limit, small_contexts, small_ninth, strips)
        if small_tables and strip_weights == 0 and not small_shapes:
            raise ValueError("small_tables without either strip needs small_ninth or small_shapes")
        shape_cells, shape_sizes, shape_limits, shape_offsets = _NO_CELLS, _NO_SHAPES, _NO_SHAPES, _NO_SHAPES
        if small_shapes:
            if not small_tables:
                raise ValueError("small_shapes needs small_tables")
            for cells, tile in small_shapes:
                if not 2 <= len(cells) == len(set(cells)) <= 12 or not all(0 <= c < bb.NUM_CELLS for c in cells) or tile not in (4, 8, 16, 32, 64, 128, 256, 512):
                    raise ValueError(f"A small-tile shape is 2 to 12 different cells and a largest tile from 4 to 512, not {cells}@{tile}")
            shape_cells = np.zeros((len(small_shapes), max(len(cells) for cells, _ in small_shapes)), dtype=np.int64)
            for t, (cells, _) in enumerate(small_shapes):
                shape_cells[t, : len(cells)] = cells
            shape_sizes = np.array([len(cells) for cells, _ in small_shapes], dtype=np.int64)
            shape_limits = np.array([tile.bit_length() - 1 for _, tile in small_shapes], dtype=np.int64)
            weights = (shape_limits + 1) ** shape_sizes
            # the shapes' tables follow the strips' and the 9-cell table
            shape_offsets = strip_weights + np.cumsum(weights) - weights
            table_start += int(weights.sum())
        table_start += strip_weights if small_tables else 0
        stage_size = table_start if stage_tile is not None else 0
        table_start += stage_size
        # A lap's own copy of the tuple tables follows everything else; the small-tile tables are not copied
        lap_offset, lap_offsets = 0, _no_lap_offsets(len(tuples))
        if lap_tables is not None and (lap_tile is None or not lap_tables or list(lap_tables) != sorted(set(lap_tables)) or not all(0 <= t < len(tuples) for t in lap_tables)):
            raise ValueError(f"lap_tables needs lap_tile and is tuple tables' places in rising order, not {lap_tables}")
        if lap_tile is not None:
            if stage_tile is not None or scale_feature or lap_tile < 2 or lap_tile & (lap_tile - 1):
                raise ValueError(f"lap_tile is a power of two and can't be combined with stage_tile or the scale feature, not {lap_tile}")
            lap_offset, lap_offsets = table_start, lap_offsets.copy()
            for t in range(len(tuples)) if lap_tables is None else lap_tables:
                lap_offsets[t] = table_start - offsets[t]
                table_start += 16 ** len(tuples[t])
        # The whole-board tables come last of all
        global_offset = -1
        if global_features:
            if stage_tile is not None or scale_feature:
                raise ValueError("global_features can't be combined with stage_tile or the scale feature")
            global_offset = table_start
            table_start += GLOBAL_WEIGHTS
        sharing = None
        if stage_downgrade_tile is not None and stage_tile is None:
            raise ValueError("stage_downgrade_tile needs a second stage (stage_tile)")
        if (scale_rate != 1.0 or scale_skip_empty or scale_below_tile is not None or scale_by_state) and not scale_feature:
            raise ValueError("scale_rate, scale_skip_empty, scale_below_tile and scale_by_state need the scale feature")
        if scale_below_tile is not None and (scale_below_tile & (scale_below_tile - 1) or scale_below_tile < 2):
            raise ValueError(f"scale_below_tile must be a power of two, not {scale_below_tile}")
        if downgrade_repeat and downgrade_tile is None:
            raise ValueError("downgrade_repeat needs downgrade_tile")
        if downgrade_rule not in bb.DOWNGRADE_RULES or (downgrade_rule != "gap" and downgrade_tile is None):
            raise ValueError(f"downgrade_rule is one of {bb.DOWNGRADE_RULES} and any but the first needs downgrade_tile, not {downgrade_rule}")
        if downgrade_rule in ("split32", "both15", "split64", "split128", "split256", "split512") and downgrade_repeat:
            raise ValueError("split32, both15 and the split rules above them have one spare symbol, for boards halved once: not with downgrade_repeat")
        if small_tables and scale_feature:
            raise ValueError("small_tables can't be combined with the scale feature")
        n_weights = table_start + (SCALE_WEIGHTS if scale_feature else 0)
        if downgrade_tile is not None or scale_feature or stage_tile is not None or small_tables or lap_tile is not None or global_features:
            downgrade_exponent = 0 if downgrade_tile is None else downgrade_tile.bit_length() - 1
            sharing = ScaleSharing(
                downgrade_exponent=downgrade_exponent,
                scale_offset=table_start if scale_feature else -1,
                scale_when_downgraded=scale_when_downgraded,
                stage_exponent=0 if stage_tile is None else stage_tile.bit_length() - 1,
                stage_size=stage_size,
                # 0 turns downgrading off in the second stage; None (-1) reads it as the first stage does
                stage_downgrade_exponent=-1 if stage_downgrade_tile is None else max(stage_downgrade_tile.bit_length() - 1, 0),
                scale_rate=scale_rate,
                scale_skip_empty=scale_skip_empty,
                scale_below_exponent=0 if scale_below_tile is None else scale_below_tile.bit_length() - 1,
                scale_by_state=scale_by_state,
                downgrade_repeat=downgrade_repeat,
                small_offset=small_offset,
                small_overflow=small_overflow,
                small_limit=small_limit,
                small_contexts=small_contexts,
                small_ninth=small_ninth,
                small_overflow_rate=small_overflow_rate,
                small_strips=strips,
                shape_cells=shape_cells,
                shape_sizes=shape_sizes,
                shape_limits=shape_limits,
                shape_offsets=shape_offsets,
                downgrade_rule=bb.DOWNGRADE_RULES.index(downgrade_rule),
                lap_exponent=0 if lap_tile is None else lap_tile.bit_length() - 1,
                lap_offset=lap_offset,
                lap_offsets=lap_offsets,
                global_offset=global_offset,
            )
        return cls(
            offsets=offsets,
            n_runs=n_runs,
            shifts=shifts,
            masks=masks,
            dests=dests,
            n_weights=n_weights,
            sharing=sharing,
        )


# A layout without small-tile shapes
_NO_CELLS = np.zeros((0, 1), dtype=np.int64)
_NO_SHAPES = np.zeros(0, dtype=np.int64)

# The whole-board tables (global_indices()): large-tile cells, chain, distances, inventory, each for two stages
GLOBAL_SIZES = (2 * 65536, 2 * 16 * 16, 2 * 7 * 7, 2 * 17 * 17)
GLOBAL_TABLES, GLOBAL_WEIGHTS = len(GLOBAL_SIZES), sum(GLOBAL_SIZES)
GLOBAL_LARGE_EXPONENT, GLOBAL_STAGE_EXPONENT = 9, 14
_GLOBAL_STARTS = tuple(sum(GLOBAL_SIZES[:k]) for k in range(GLOBAL_TABLES))
_FIRST_COLUMN, _LAST_COLUMN = np.uint64(0x0001000100010001), np.uint64(0x1000100010001000)


def _canonical_masks() -> np.ndarray:
    """For every set of cells as 16 bits (bit 4 * row + col), the smallest of its eight symmetries' sets."""
    cells = np.arange(16).reshape(4, 4)
    best = np.full(1 << 16, 1 << 16, dtype=np.int64)
    masks = np.arange(1 << 16)
    for flipped in (cells, cells.T):
        for turns in range(4):
            moved = np.rot90(flipped, turns).ravel()  # cell moved[i] of the board lands on cell i
            image = np.zeros(1 << 16, dtype=np.int64)
            for target, source in enumerate(moved):
                image |= ((masks >> source) & 1) << target
            best = np.minimum(best, image)
    return best.astype(np.uint16)


_CANONICAL_MASKS = _canonical_masks()


@lru_cache
def _no_lap_offsets(n_tuples: int) -> np.ndarray:
    """ScaleSharing.lap_offsets of a layout without lap copies: one array for each size, so such layouts compare equal."""
    return np.zeros(n_tuples, dtype=np.int64)


class ScaleSharing(NamedTuple):
    """How a layout shares late-game knowledge across tile scales. A NamedTuple so numba can use it.

    Boards with a 2**downgrade_exponent tile or larger are read by the tuples with their tiles above
    the largest gap halved (0 turns this off). If scale_offset isn't -1, one more weight is added
    from a table there, indexed by how many tiles of each size from 2048 to 32768 the real board has:
    for every board, or only for boards that were downgraded if scale_when_downgraded is set.
    """

    downgrade_exponent: int
    scale_offset: int
    scale_when_downgraded: bool = False
    # Boards whose real largest tile is 2**stage_exponent or more read the second stage's tables, stage_size
    # weights further on (0 means a single stage)
    stage_exponent: int = 0
    stage_size: int = 0
    # Above 0, the second stage plays only a window: boards whose largest tile is exactly 2**stage_exponent and whose
    # tiles sum to at least stage_sum, the last stretch before the next tile (the finisher's stage). Tiles only ever sum
    # to more, so a game enters the window once and leaves it when the next tile is made.
    stage_sum: int = 0
    # The second stage's own downgrading: boards read in it are downgraded from 2**stage_downgrade_exponent (0: not
    # at all) instead of from 2**downgrade_exponent; -1 reads them as the first stage does
    stage_downgrade_exponent: int = -1
    # The scale weight's own step, as a share of the tuples' rate: a board reads 64 tuple weights but one scale weight,
    # so at 1 that single, heavily shared weight takes as big a step as each tuple weight and can soak up the error
    scale_rate: float = 1.0
    # Boards with no tile of 2048 or more read no scale weight: their entry would be one bias shared by every early board
    scale_skip_empty: bool = False
    # Above 0, boards whose real largest tile is 2**scale_below_exponent or more read no scale weight: the table only
    # gives context below that tile, so it can't learn a value offset for the boards that downgrading reads at a smaller scale
    scale_below_exponent: int = 0
    # Read the scale weight from the board the move is made from (as the stage is chosen) instead of the afterstate:
    # every move of a decision then reads the same entry, so the table can't make one move look better than another,
    # only take up the part of the value that the large tiles already on the board explain
    scale_by_state: bool = False
    # Above 0, a second window with tables of its own, 2 * stage_size weights on: boards whose largest tile is exactly
    # 2**window2_exponent and whose tiles sum to at least window2_sum (a second finisher, below the first's tile)
    window2_exponent: int = 0
    window2_sum: int = 0
    # Boards are halved until no tile of 2**downgrade_exponent or more is left (bb.downgrade's repeat), so play after a
    # 32768 reads the entries the stage before it trained. A board holding a 32768 also chooses its stage halved once:
    # a finisher's window then opens again for the build of the next 16384 beside the 32768.
    downgrade_repeat: bool = False
    # From 0 up, two more tables start there, each indexed by 8 cells holding nothing above 128: the top two rows
    # (area_index) and the middle two. Every board reads them, from the real board, once for each symmetry whose cells
    # qualify. A 6-cell tuple sees only part of the half of the board where the small tiles are worked. Each stage has
    # its own copy, at the same place within the stage.
    small_offset: int = -1
    # How many of a strip's 8 cells may hold a tile above 128 and still be read (0, 1 or 2): see small_index()
    small_overflow: int = 0
    # The largest tile a strip's cell may hold and still be read exactly, as an exponent (7, 8 or 9: 128, 256 or 512)
    small_limit: int = 7
    # Above 1, each strip table has this many copies, chosen by the smallest tile of the board's chain (the largest
    # tile, half of it, and so on while present): 128 or less, 256, 512, ... with the last copy taking everything larger
    small_contexts: int = 1
    # A third table of 9 cells holding nothing above 128: the top two rows and the first cell of the third
    small_ninth: bool = False
    # The step of the entries small_overflow adds (strips holding a large tile), as a share of the other weights' rate
    small_overflow_rate: float = 1.0
    # Which of the two strip tables the network has: 1 the top two rows, 2 the middle two, 3 both, 0 neither. The
    # tables it has sit in that order, and the 9-cell table and the shapes' tables follow them
    small_strips: int = 3
    # More small-tile tables, each over any cells: shape t reads cells shape_cells[t, :shape_sizes[t]] of each symmetry
    # exactly when none holds a tile above 2**shape_limits[t], in base shape_limits[t] + 1 from its first cell, in a
    # table shape_offsets[t] weights past small_offset
    shape_cells: np.ndarray = _NO_CELLS
    shape_sizes: np.ndarray = _NO_SHAPES
    shape_limits: np.ndarray = _NO_SHAPES
    shape_offsets: np.ndarray = _NO_SHAPES
    # How boards with a 2**downgrade_exponent tile or larger are read, as a place in bb.DOWNGRADE_RULES: halved above
    # the largest gap (0), by bb.anchored() (1) or by bb.halved() (2). The last two leave a missing tile missing
    downgrade_rule: int = 0
    # An afterstate whose own largest tile is 2**lap_exponent or more reads a second copy of the tuple tables, which
    # start lap_offset weights on (0: none). The small-tile tables are not copied: every lap reads the same ones. The
    # lap is the evaluated board's, not that of the board the move was made from, so with lap_exponent at
    # downgrade_exponent the second copy holds exactly the entries read downgraded
    lap_exponent: int = 0
    lap_offset: int = 0
    # How far past tuple table t its second copy is: 0 for a table every lap shares (all of them without lap_exponent)
    lap_offsets: np.ndarray = _NO_SHAPES
    # From 0 up, the four whole-board tables start there: every board reads one weight from each (global_indices())
    global_offset: int = -1


@njit
def _board_sum(board: np.uint64) -> int:
    """The sum of the board's tiles. A call rather than inlined, which numba's inliner mishandles inside the stage rule."""
    total = 0
    for i in range(bb.NUM_CELLS):
        exponent = bb.get_cell(board, i)
        if exponent > 0:
            total += 1 << exponent
    return total


@njit(inline="always")
def _weight_index(layout: TupleLayout, t: int, board: np.uint64) -> int:
    index = np.uint64(0)
    for j in range(layout.n_runs[t]):
        index |= ((board >> layout.shifts[t, j]) & layout.masks[t, j]) << layout.dests[t, j]
    return int(layout.offsets[t] + np.int64(index))


def _tuple_board(layout: TupleLayout, board: np.uint64) -> np.uint64:
    """Return the board the tuples read: downgraded if the layout's sharing asks for it. Numba only."""
    raise NotImplementedError


def _scale_index(layout: TupleLayout, board: np.uint64, tuple_board: np.uint64, state: np.uint64) -> int:
    """Return the board's scale weight index, or -1 if it gets no scale weight. Numba only."""
    raise NotImplementedError


def _stage_tuple_board(layout: TupleLayout, board: np.uint64, stage: int) -> np.uint64:
    """Return the board the tuples read in the given stage (its tables' offset): downgraded as that stage asks. Numba only."""
    raise NotImplementedError


def _stage_offset(layout: TupleLayout, board: np.uint64) -> int:
    """Return where the board's stage's tables start, from its real (not downgraded) largest tile. Numba only."""
    raise NotImplementedError


def _has_sharing(layout_type: types.NamedTuple) -> bool:
    return not isinstance(layout_type.types[layout_type.fields.index("sharing")], types.NoneType)


# These dispatch on the layout's type rather than branching on its values. A runtime check here cost
# about 15% even with sharing off, whereas this compiles plain layouts exactly as before.
@overload(_tuple_board, inline="always")
def _tuple_board_overload(layout, board):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, board: board

    def downgraded(layout, board):  # type: ignore[no-untyped-def]
        if layout.sharing.downgrade_exponent == 0:
            return board
        return bb.downgrade(board, layout.sharing.downgrade_exponent, layout.sharing.downgrade_repeat, layout.sharing.downgrade_rule)

    return downgraded


@njit(inline="always")
def _downgrade_from(board: np.uint64, exponent: int, repeat: bool = False, rule: int = 0) -> np.uint64:
    """The board downgraded from 2**exponent, or unchanged for 0."""
    return board if exponent == 0 else bb.downgrade(board, exponent, repeat, rule)


@overload(_stage_tuple_board, inline="always")
def _stage_tuple_board_overload(layout, board, stage):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, board, stage: board

    def downgraded(layout, board, stage):  # type: ignore[no-untyped-def]
        # Chosen without a branch: an if here trips a pedantic numba warning once inlined into the training loop
        own = int(stage != 0) * int(layout.sharing.stage_downgrade_exponent >= 0)
        return _downgrade_from(board, own * layout.sharing.stage_downgrade_exponent + (1 - own) * layout.sharing.downgrade_exponent, layout.sharing.downgrade_repeat, layout.sharing.downgrade_rule)

    return downgraded


@overload(_scale_index, inline="always")
def _scale_index_overload(layout, board, tuple_board, state):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, board, tuple_board, state: -1

    def scale_index(layout, board, tuple_board, state):  # type: ignore[no-untyped-def]
        if layout.sharing.scale_offset < 0:
            return -1
        if layout.sharing.scale_when_downgraded and tuple_board == board:
            return -1
        counted = state if layout.sharing.scale_by_state else board
        if layout.sharing.scale_below_exponent > 0 and bb.max_exponent(counted) >= layout.sharing.scale_below_exponent:
            return -1
        counts = bb.large_tile_counts(counted)
        if layout.sharing.scale_skip_empty and counts == 0:
            return -1
        return layout.sharing.scale_offset + counts

    return scale_index


def _scale_rate(layout: TupleLayout) -> float:
    """The scale weight's share of the tuples' rate (1 without scale sharing). Numba only."""
    raise NotImplementedError


@overload(_scale_rate, inline="always")
def _scale_rate_overload(layout):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout: 1.0
    return lambda layout: layout.sharing.scale_rate


@overload(_stage_offset, inline="always")
def _stage_offset_overload(layout, board):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, board: 0

    def stage_offset(layout, board):  # type: ignore[no-untyped-def]
        if layout.sharing.stage_exponent == 0:  # a second window needs a second stage, so a single stage stops here
            return 0
        # With downgrade_repeat, a board holding a 32768 chooses its stage halved once. Without it the tile to halve
        # from is one no board holds, which avoids a branch here (see _stage_tuple_board)
        board = bb.downgrade(board, bb.MAX_EXPONENT + 1 - int(layout.sharing.downgrade_repeat))
        if layout.sharing.window2_exponent > 0 and bb.max_exponent(board) == layout.sharing.window2_exponent and _board_sum(board) >= layout.sharing.window2_sum:
            return 2 * layout.sharing.stage_size
        if bb.max_exponent(board) < layout.sharing.stage_exponent:
            return 0
        if layout.sharing.stage_sum > 0 and (bb.max_exponent(board) > layout.sharing.stage_exponent or _board_sum(board) < layout.sharing.stage_sum):
            return 0
        return layout.sharing.stage_size

    return stage_offset


def _in_lap(layout: TupleLayout, board: np.uint64) -> int:
    """Return 1 if the evaluated board reads its lap's own copies of the tuple tables, else 0. Numba only."""
    raise NotImplementedError


@overload(_in_lap, inline="always")
def _in_lap_overload(layout, board):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, board: 0

    def in_lap(layout, board):  # type: ignore[no-untyped-def]
        return int(layout.sharing.lap_exponent != 0 and bb.max_exponent(board) >= layout.sharing.lap_exponent)

    return in_lap


def _lap_offset(layout: TupleLayout, t: int, lap: int) -> int:
    """Return how far past tuple table t the copy a board of this lap (_in_lap) reads is. Numba only."""
    raise NotImplementedError


@overload(_lap_offset, inline="always")
def _lap_offset_overload(layout, t, lap):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout, t, lap: 0
    return lambda layout, t, lap: lap * layout.sharing.lap_offsets[t]


class ResidualLayout(NamedTuple):
    """A frozen network's layout plus a late-game correction, for weights holding the network's then the correction's.

    Once the real afterstate's largest tile reaches 2**gate_exponent, its value adds `scale` times the correction:
    weights[constant_index] plus the residual tuples' weights, which read the real board's tile exponents (no
    downgrading, unlike the base). The gate is decided by the afterstate being valued, wherever it's valued (greedy
    play, training or search), or with `gate_on_state` by the board the move is made from, so every move of a
    decision is judged alike. With `clamp`, a corrected value below 0 counts as 0, as the end of a game does.
    """

    base: TupleLayout
    residual: TupleLayout  # offsets already past the base's weights
    gate_exponent: int
    constant_index: int
    scale: float = 1.0
    gate_on_state: bool = False
    clamp: bool = False


# Weights in a work-area table: 8 cells of 3 bits each (empty, or a tile up to 128)
AREA_WEIGHTS = 1 << 24


class AreaLayout(NamedTuple):
    """A two-stage layout plus a work-area table for its second stage, in weights[area_offset:].

    In the second stage (chosen by the board a move is made from, as the stage's tables are), an afterstate's value
    adds one weight for each symmetry of the real board whose top two rows hold nothing above 128: those 8 cells read
    as one pattern. Late in a build the large tiles fill one half of the board, so the other half is everything that
    changes, and each 6-cell tuple sees only part of it. A second window (the base's window2) reads a table of its own
    at area2_offset. An offset of -1 means that window has no table.
    """

    base: TupleLayout
    area_offset: int
    area2_offset: int = -1


def parse_shapes(text: str) -> tuple[tuple[tuple[int, ...], int], ...]:
    """Small-tile shapes from text such as "0-1-2-3-4-5-6-7-9@128,0-1-2-4-5-6-8-9@64": cells, then the largest tile read."""
    return tuple((tuple(int(c) for c in cells.split("-")), int(tile)) for cells, tile in (shape.split("@") for shape in text.split(",") if shape))


def with_repeated_halving(layout: "TupleLayout | AreaLayout") -> "TupleLayout | AreaLayout":
    """The layout with downgrade_repeat on, to play a network or finisher trained without it: the tables are the same."""
    if isinstance(layout, AreaLayout):
        return layout._replace(base=with_repeated_halving(layout.base))
    if layout.sharing is None or layout.sharing.downgrade_exponent == 0:
        raise ValueError("Repeated halving needs a network that downgrades")
    return layout._replace(sharing=layout.sharing._replace(downgrade_repeat=True))


@njit
def area_index(board: np.uint64) -> int:
    """The board's top two rows as one index, 3 bits a cell, or -1 if any of them holds a tile above 128."""
    half = board & np.uint64(0xFFFFFFFF)
    if half & np.uint64(0x88888888):
        return -1
    # Close up the unused top bit of each cell: pairs of cells, then pairs of pairs, then the two halves
    half = (half & np.uint64(0x07070707)) | ((half & np.uint64(0x70707070)) >> np.uint64(1))
    half = (half & np.uint64(0x003F003F)) | ((half & np.uint64(0x3F003F00)) >> np.uint64(2))
    return np.int64((half & np.uint64(0x00000FFF)) | ((half & np.uint64(0x0FFF0000)) >> np.uint64(4)))  # int() would leave it unsigned


# The small-tile tables: the top two rows, then the middle two
SMALL_TABLES = 2
# Which of them a network has, by name and as small_strips' bits
SMALL_STRIPS = {"both": 3, "top": 1, "middle": 2, "none": 0}
_MIDDLE_SHIFT = np.uint64(16)
# Weights in one small-tile table by how many large tiles a strip may hold: the strips with none; then those with one
# (8 places for it, 7 small cells); then those with two (28 pairs of places, whether the two are equal, 6 small cells)
_ONE_LARGE = 8 << 21
_TWO_LARGE = 28 * 2 << 18
SMALL_BLOCKS = (AREA_WEIGHTS, AREA_WEIGHTS + _ONE_LARGE, AREA_WEIGHTS + _ONE_LARGE + _TWO_LARGE)
# Weights in the 9-cell table: the top two rows' index, for each of the ninth cell's 8 values
NINTH_WEIGHTS = AREA_WEIGHTS << 3
_NINTH_SHIFT = np.uint64(32)


@njit
def _small_block(overflow: int, limit: int) -> int:
    """Weights in one strip table for one chain context."""
    return SMALL_BLOCKS[overflow] if limit == 7 else (limit + 1) ** 8


def small_weights(overflow: int, limit: int, contexts: int, ninth: bool, strips: int = 3) -> int:
    """Weights in a stage's strip tables and 9-cell table."""
    return ((strips & 1) + (strips >> 1)) * contexts * int(_small_block(overflow, limit)) + (NINTH_WEIGHTS if ninth else 0)


@njit
def _drop_cell(half: np.uint64, cell: int) -> np.uint64:
    """The cells with one taken out and those above it moved down a place."""
    shift = np.uint64(4 * cell)
    return (half & ((np.uint64(1) << shift) - np.uint64(1))) | ((half >> (shift + np.uint64(4))) << shift)


@njit
def small_index(board: np.uint64, overflow: int, limit: int = 7) -> int:
    """The board's top two rows as an index into one small-tile table, or -1 if more than `overflow` of the 8 cells hold
    a tile above 128. With `limit` above 7 the cells are read exactly up to 2**limit instead, in base limit + 1.

    With none it is area_index(). A large tile is read only as where it sits, not what it is: the strip's other cells
    keep their exact values, 3 bits each. Two large tiles also say whether they are equal, since equal ones can merge.
    """
    if limit > 7:
        index = 0
        for cell in range(8):
            exponent = np.int64((board >> np.uint64(4 * cell)) & np.uint64(0xF))
            if exponent > limit:
                return -1
            index = index * (limit + 1) + exponent
        return index
    index = area_index(board)
    if index >= 0 or overflow == 0:
        return index
    half = board & np.uint64(0xFFFFFFFF)
    first = second = -1
    for cell in range(8):
        if half & (np.uint64(8) << np.uint64(4 * cell)):
            if first < 0:
                first = cell
            elif second < 0:
                second = cell
            else:
                return -1
    if second < 0:
        return AREA_WEIGHTS + (first << 21) + area_index(_drop_cell(half, first))
    if overflow < 2:
        return -1
    equal = ((half >> np.uint64(4 * first)) & np.uint64(0xF)) == ((half >> np.uint64(4 * second)) & np.uint64(0xF))
    pair = first * (15 - first) // 2 + second - first - 1
    return AREA_WEIGHTS + _ONE_LARGE + ((2 * pair + equal) << 18) + area_index(_drop_cell(_drop_cell(half, second), first))


def _small_offset(layout: TupleLayout) -> int:
    """Where the layout's small-tile tables start, or -1 without them. Numba only."""
    raise NotImplementedError


def _global_offset(layout: TupleLayout) -> int:
    """Where the layout's whole-board tables start, or -1 without them. Numba only."""
    raise NotImplementedError


@overload(_global_offset, inline="always")
def _global_offset_overload(layout):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout: -1
    return lambda layout: layout.sharing.global_offset


@njit(inline="always")
def _cells_holding(board: np.uint64, exponent: int) -> np.uint64:
    """A mask with the lowest bit of every cell holding 2**exponent set."""
    other = board ^ (np.uint64(exponent) * bb._LOW_BIT_OF_EACH_CELL)
    other |= other >> np.uint64(1)
    other |= other >> np.uint64(2)
    return ~other & bb._LOW_BIT_OF_EACH_CELL


@njit(inline="always")
def _cells_beside(cells: np.uint64) -> np.uint64:
    """The cells next to any cell of a mask from _cells_holding()."""
    return ((cells << np.uint64(4)) & ~_FIRST_COLUMN) | ((cells >> np.uint64(4)) & ~_LAST_COLUMN) | (cells << np.uint64(16)) | (cells >> np.uint64(16))


@njit(inline="always")
def _cells_apart(cells: np.uint64, others: np.uint64) -> int:
    """The fewest steps between a cell of one mask and a cell of the other, 6 if either is empty. The two share no cell."""
    if cells == 0 or others == 0:
        return 6
    steps = 0
    while (cells & others) == 0:
        cells |= _cells_beside(cells)
        steps += 1
    return steps


@njit
def global_indices(board: np.uint64) -> tuple[int, int, int, int]:
    """Where the board's four whole-board weights are, counted from the start of the whole-board tables. Each table is
    indexed with the board's stage (a 16384 or more on it, or not) and, where a large tile is a 512 or more:

    - which cells hold large tiles, the same entry for all eight symmetries of the board;
    - how many sizes below the largest tile are present without a gap, down to 512, and how many of those links
      are adjacent on the board without a break from the top;
    - the fewest steps from the largest tile to one of half its size, and from that size to the next;
    - how many cells hold large tiles and how many are empty.
    """
    top = bb.max_exponent(board)
    stage = int(top >= GLOBAL_STAGE_EXPONENT)
    filled = board | (board >> np.uint64(1)) | (board >> np.uint64(2))
    large = (board >> np.uint64(3)) & filled & bb._LOW_BIT_OF_EACH_CELL
    # Each row's four cells, 4 bits apart, drawn together into its lowest 4 bits, then the rows into 16 bits
    rows = large | (large >> np.uint64(3)) | (large >> np.uint64(6)) | (large >> np.uint64(9))
    mask = (rows & np.uint64(0xF)) | ((rows >> np.uint64(12)) & np.uint64(0xF0)) | ((rows >> np.uint64(24)) & np.uint64(0xF00)) | ((rows >> np.uint64(36)) & np.uint64(0xF000))
    present, links, linked = 0, 0, True
    upper = _cells_holding(board, top)
    for exponent in range(top - 1, GLOBAL_LARGE_EXPONENT - 1, -1):
        lower = _cells_holding(board, exponent)
        if lower == 0:
            break
        present += 1
        linked = linked and (_cells_beside(upper) & lower) != 0
        links += int(linked)
        upper = lower
    first = _cells_apart(_cells_holding(board, top), _cells_holding(board, top - 1)) if top > 1 else 6
    second = _cells_apart(_cells_holding(board, top - 1), _cells_holding(board, top - 2)) if top > 2 else 6
    return (
        stage * 65536 + int(_CANONICAL_MASKS[int(np.int64(mask))]),
        _GLOBAL_STARTS[1] + (stage * 16 + present) * 16 + links,
        _GLOBAL_STARTS[2] + (stage * 7 + first) * 7 + second,
        _GLOBAL_STARTS[3] + (stage * 17 + bb._count_cells(large)) * 17 + bb.count_empty(board),
    )


@njit
def _global_value(weights: np.ndarray, offset: int, board: np.uint64) -> float:
    """The sum of the four whole-board weights the board reads. A call rather than inlined, as _small_value is."""
    first, second, third, fourth = global_indices(board)
    return weights[offset + first] + weights[offset + second] + weights[offset + third] + weights[offset + fourth]


@njit
def _global_update_coherent(weights: np.ndarray, traces: "CoherenceTraces", offset: int, board: np.uint64, learning_rate: float, error: float) -> None:
    """update_coherent() for the four whole-board weights the board reads."""
    for index in global_indices(board):
        _update_coherent_weight(weights, traces, offset + index, learning_rate, error)


@overload(_small_offset, inline="always")
def _small_offset_overload(layout):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout: -1
    return lambda layout: layout.sharing.small_offset


def _small_spec(layout: TupleLayout) -> tuple[int, int, int, bool, float, int]:
    """The layout's small-tile options: (overflow, limit, contexts, ninth, overflow rate, strips). Numba only."""
    raise NotImplementedError


@overload(_small_spec, inline="always")
def _small_spec_overload(layout):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout: (0, 7, 1, False, 1.0, 3)
    return lambda layout: (layout.sharing.small_overflow, layout.sharing.small_limit, layout.sharing.small_contexts, layout.sharing.small_ninth, layout.sharing.small_overflow_rate, layout.sharing.small_strips)


def _small_shapes(layout: TupleLayout) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The layout's small-tile shapes: (cells, sizes, limits, offsets). Numba only."""
    raise NotImplementedError


@overload(_small_shapes, inline="always")
def _small_shapes_overload(layout):  # type: ignore[no-untyped-def]
    if not _has_sharing(layout):
        return lambda layout: (_NO_CELLS, _NO_SHAPES, _NO_SHAPES, _NO_SHAPES)
    return lambda layout: (layout.sharing.shape_cells, layout.sharing.shape_sizes, layout.sharing.shape_limits, layout.sharing.shape_offsets)


@njit(inline="always")
def _shape_index(symmetric_board: np.uint64, cells: np.ndarray, size: int, limit: int) -> int:
    """The shape's cells as an index into its table, or -1 if one holds a tile above 2**limit."""
    index = 0
    for k in range(size):
        exponent = np.int64((symmetric_board >> np.uint64(4 * cells[k])) & np.uint64(0xF))
        if exponent > limit:
            return -1
        index = index * (limit + 1) + exponent
    return index


@njit
def _chain_context(board: np.uint64, contexts: int) -> int:
    """Which copy of the strip tables the board reads: 0 while its chain's smallest tile is 128 or less, 1 for 256, and
    so on, the last copy taking everything larger. The chain is the largest tile, half of it, and so on while present."""
    if contexts == 1:
        return 0
    present = 0
    for i in range(bb.NUM_CELLS):
        present |= 1 << bb.get_cell(board, i)
    smallest = bb.max_exponent(board)
    while smallest > 1 and present & (1 << (smallest - 1)):
        smallest -= 1
    return min(max(smallest - 7, 0), contexts - 1)


@njit(inline="always")
def _small_reads(symmetric_board: np.uint64, context: int, spec: tuple[int, int, int, bool, float, int]) -> tuple[int, int, int]:
    """Where one symmetry's three small-tile reads sit within the stage's small-tile tables (-1: not read): the top two
    rows, the middle two, and the 9 cells."""
    overflow, limit, contexts, ninth, _, strips = spec
    block = _small_block(overflow, limit)
    top = middle = -1
    if strips & 1:
        top = small_index(symmetric_board, overflow, limit)
        if top >= 0:
            top += context * block
    if strips & 2:
        middle = small_index(symmetric_board >> _MIDDLE_SHIFT, overflow, limit)
        if middle >= 0:
            middle += ((strips & 1) * contexts + context) * block
    nine = -1
    if ninth:
        cell = np.int64((symmetric_board >> _NINTH_SHIFT) & np.uint64(0xF))
        area = area_index(symmetric_board)
        if area >= 0 and cell < 8:
            nine = ((strips & 1) + (strips >> 1)) * contexts * block + (cell << 24) + area
    return top, middle, nine


@njit
def fill_small_indices(offset: int, board: np.uint64, indices: np.ndarray, k: int, spec: tuple[int, int, int, bool, float, int], shapes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> int:
    """Write the small-tile weights the real board reads into indices[k:] (room for 3 and one a shape, a symmetry) and
    return the new count."""
    context = _chain_context(board, spec[2])
    cells, sizes, limits, offsets = shapes
    for symmetric_board in bb.symmetries(board):
        for index in _small_reads(symmetric_board, context, spec):
            if index >= 0:
                indices[k] = offset + index
                k += 1
        for t in range(len(sizes)):
            index = _shape_index(symmetric_board, cells[t], sizes[t], limits[t])
            if index >= 0:
                indices[k] = offset + offsets[t] + index
                k += 1
    return k


@njit
def _small_value(weights: np.ndarray, offset: int, board: np.uint64, spec: tuple[int, int, int, bool, float, int], shapes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> float:
    """The sum of the small-tile weights the real board reads. A call rather than inlined, as _area_value is."""
    # ponytail: the real board's symmetries are worked out again here, which costs about 18% of training speed; reuse
    # the tuples' when the board wasn't downgraded if that matters
    total = 0.0
    context = _chain_context(board, spec[2])
    cells, sizes, limits, offsets = shapes
    for symmetric_board in bb.symmetries(board):
        for index in _small_reads(symmetric_board, context, spec):
            if index >= 0:
                total += weights[offset + index]
        for t in range(len(sizes)):
            index = _shape_index(symmetric_board, cells[t], sizes[t], limits[t])
            if index >= 0:
                total += weights[offset + offsets[t] + index]
    return total


@njit(inline="always")
def evaluate(weights: np.ndarray, layout: TupleLayout, board: np.uint64, state: np.uint64) -> float:
    """The afterstate's value: the network's sum of weights, plus the late-game correction for a ResidualLayout."""
    return _value(weights, layout, board, state)


def _value(weights: np.ndarray, layout: TupleLayout, board: np.uint64, state: np.uint64) -> float:
    """Dispatch evaluate() on the layout's type. Numba only."""
    raise NotImplementedError


def _is_residual(layout_type: types.Type) -> bool:
    return isinstance(layout_type, types.BaseNamedTuple) and "residual" in layout_type.fields


def _is_area(layout_type: types.Type) -> bool:
    return isinstance(layout_type, types.BaseNamedTuple) and "area_offset" in layout_type.fields


@overload(_value, inline="always")
def _value_overload(weights, layout, board, state):  # type: ignore[no-untyped-def]
    if _is_area(layout):
        return lambda weights, layout, board, state: _area_value(weights, layout, board, state)
    if not _is_residual(layout):
        return lambda weights, layout, board, state: _tuple_value(weights, layout, board, state)

    return lambda weights, layout, board, state: _corrected_value(weights, layout, board, state)


@njit
def _area_start(layout: AreaLayout, state: np.uint64) -> int:
    """Where the work-area table of the state's window starts, or -1 outside the windows or in one without a table."""
    stage = _stage_offset(layout.base, state)
    if stage == 0:
        return -1
    return layout.area_offset if stage == layout.base.sharing.stage_size else layout.area2_offset


@njit
def _area_value(weights: np.ndarray, layout: AreaLayout, board: np.uint64, state: np.uint64) -> float:
    """The staged value, plus the work-area weights of the state's window. A call rather than inlined, as
    _corrected_value is."""
    total = _tuple_value(weights, layout.base, board, state)
    start = _area_start(layout, state)
    if start >= 0:
        for symmetric_board in bb.symmetries(board):
            index = area_index(symmetric_board)
            if index >= 0:
                total += weights[start + index]
    return total


def fill_indices(layout: "TupleLayout | AreaLayout", board: np.uint64, state: np.uint64, indices: np.ndarray) -> int:
    """Every weight evaluate() reads, for either layout: the tuples', then the stage's small-tile weights, then the
    whole-board weights, then an AreaLayout's work-area weights. Numba only."""
    raise NotImplementedError


@njit
def _fill_with_small(layout: TupleLayout, board: np.uint64, state: np.uint64, indices: np.ndarray) -> int:
    k = fill_weight_indices(layout, board, state, indices)
    small = _small_offset(layout)
    if small >= 0:
        k = fill_small_indices(_stage_offset(layout, state) + small, board, indices, k, _small_spec(layout), _small_shapes(layout))
    whole = _global_offset(layout)
    if whole >= 0:
        for index in global_indices(board):
            indices[k] = whole + index
            k += 1
    return k


@overload(fill_indices)
def _fill_indices_overload(layout, board, state, indices):  # type: ignore[no-untyped-def]
    if not _is_area(layout):
        return lambda layout, board, state, indices: _fill_with_small(layout, board, state, indices)

    def with_area(layout, board, state, indices):  # type: ignore[no-untyped-def]
        k = _fill_with_small(layout.base, board, state, indices)
        start = _area_start(layout, state)
        if start >= 0:
            for symmetric_board in bb.symmetries(board):
                index = area_index(symmetric_board)
                if index >= 0:
                    indices[k] = start + index
                    k += 1
        return k

    return with_area


@njit
def _corrected_value(weights: np.ndarray, layout: ResidualLayout, board: np.uint64, state: np.uint64) -> float:
    """The base's value, plus the constant and residual past the gate. A call rather than inlined, which numba's
    inliner mishandles when one function values several boards."""
    total = _tuple_value(weights, layout.base, board, state)
    if bb.max_exponent(state if layout.gate_on_state else board) >= layout.gate_exponent:
        total += layout.scale * (weights[layout.constant_index] + _residual_value(weights, layout.residual, board))
        if layout.clamp and total < 0.0:
            total = 0.0
    return total


@njit
def _residual_value(weights: np.ndarray, layout: TupleLayout, board: np.uint64) -> float:
    """Sum the residual tuples' weights over the real board's symmetries. A separate call, so numba doesn't inline the
    same loop twice into one function."""
    total = 0.0
    for symmetric_board in bb.symmetries(board):
        for t in range(len(layout.offsets)):
            total += weights[_weight_index(layout, t, symmetric_board)]
    small = _small_offset(layout)
    if small >= 0:  # the residual's own small-tile tables
        total += _small_value(weights, small, board, _small_spec(layout), _small_shapes(layout))
    return total


@njit(inline="always")
def _tuple_value(weights: np.ndarray, layout: TupleLayout, board: np.uint64, state: np.uint64) -> float:
    """Sum the weights each tuple reads from each symmetry of the board, plus the scale weight if any."""
    stage = _stage_offset(layout, state)
    tuple_board = _stage_tuple_board(layout, board, stage)
    lap = _in_lap(layout, board)
    boards = bb.symmetries(tuple_board)
    total = 0.0
    for t in range(len(layout.offsets)):
        tables = stage + _lap_offset(layout, t, lap)
        for symmetric_board in boards:
            total += weights[tables + _weight_index(layout, t, symmetric_board)]
    scale = _scale_index(layout, board, tuple_board, state)
    if scale >= 0:
        total += weights[scale]
    small = _small_offset(layout)
    if small >= 0:
        total += _small_value(weights, stage + small, board, _small_spec(layout), _small_shapes(layout))
    whole = _global_offset(layout)
    if whole >= 0:
        total += _global_value(weights, whole, board)
    return total


@njit
def weight_indices(layout: TupleLayout, board: np.uint64, state: np.uint64) -> np.ndarray:
    """Return the index of every weight evaluate() reads for this board, repeats included, as an update touches them."""
    indices = np.empty((len(layout.offsets) + SMALL_TABLES + 1 + len(_small_shapes(layout)[1])) * bb.NUM_SYMMETRIES + 1 + GLOBAL_TABLES, dtype=np.int64)
    return indices[: _fill_with_small(layout, board, state, indices)]


@njit(inline="always")
def fill_weight_indices(layout: TupleLayout, board: np.uint64, state: np.uint64, indices: np.ndarray) -> int:
    """Write weight_indices() into `indices` (room for one per tuple and symmetry, plus one) and return how many there
    are. The small-tile tables' weights aren't among them: fill_small_indices() adds those, as weight_indices() does."""
    stage = _stage_offset(layout, state)
    tuple_board = _stage_tuple_board(layout, board, stage)
    lap = _in_lap(layout, board)
    boards = bb.symmetries(tuple_board)
    k = 0
    for t in range(len(layout.offsets)):
        tables = stage + _lap_offset(layout, t, lap)
        for symmetric_board in boards:
            indices[k] = tables + _weight_index(layout, t, symmetric_board)
            k += 1
    scale = _scale_index(layout, board, tuple_board, state)
    if scale >= 0:
        indices[k] = scale
        k += 1
    return k


@njit(inline="always")
def update(weights: np.ndarray, layout: TupleLayout, board: np.uint64, state: np.uint64, delta: float) -> None:
    """Add delta to every weight read for this board."""
    stage = _stage_offset(layout, state)
    tuple_board = _stage_tuple_board(layout, board, stage)
    lap = _in_lap(layout, board)
    boards = bb.symmetries(tuple_board)
    for t in range(len(layout.offsets)):
        tables = stage + _lap_offset(layout, t, lap)
        for symmetric_board in boards:
            weights[tables + _weight_index(layout, t, symmetric_board)] += delta
    scale = _scale_index(layout, board, tuple_board, state)
    if scale >= 0:
        weights[scale] += delta * _scale_rate(layout)
    small = _small_offset(layout)
    if small >= 0:
        _small_update(weights, stage + small, board, delta, _small_spec(layout), _small_shapes(layout))
    whole = _global_offset(layout)
    if whole >= 0:
        for index in global_indices(board):
            weights[whole + index] += delta


@njit(inline="always")
def _small_rate(index: int, spec: tuple[int, int, int, bool, float, int]) -> float:
    """The share of the rate a small-tile weight learns at: small_overflow_rate for the entries small_overflow adds."""
    return spec[4] if spec[4] != 1.0 and index % SMALL_BLOCKS[spec[0]] >= AREA_WEIGHTS else 1.0


@njit
def _small_update(weights: np.ndarray, offset: int, board: np.uint64, delta: float, spec: tuple[int, int, int, bool, float, int], shapes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Add delta to every small-tile weight the real board reads."""
    context = _chain_context(board, spec[2])
    cells, sizes, limits, offsets = shapes
    for symmetric_board in bb.symmetries(board):
        for index in _small_reads(symmetric_board, context, spec):
            if index >= 0:
                weights[offset + index] += delta * _small_rate(index, spec)
        for t in range(len(sizes)):
            index = _shape_index(symmetric_board, cells[t], sizes[t], limits[t])
            if index >= 0:
                weights[offset + offsets[t] + index] += delta


class CoherenceTraces(NamedTuple):
    """Running sums of each weight's errors and their sizes, for temporal coherence learning. A NamedTuple so numba can use it.

    Built by zeros() or from_arrays(), the sums are float64 and each weight's two sit side by side in one array:
    - float32 sums of a much-used weight grow so large that a typical error rounds to nothing when added,
      freezing its rate (25,000 of the long run's weights had reached that by 1.5M games);
    - side by side, an update reads both sums from one cache line instead of two.
    """

    errors: np.ndarray
    abs_errors: np.ndarray
    # Each update first shrinks the weight's sums by this factor, so its rate follows its recent errors rather than
    # its whole history (1 keeps everything, as in Beal & Smith)
    decay: float = 1.0

    @classmethod
    def zeros(cls, n_weights: int) -> "CoherenceTraces":
        return cls.from_arrays(np.zeros(n_weights), np.zeros(n_weights))

    @classmethod
    def from_arrays(cls, errors: np.ndarray, abs_errors: np.ndarray, decay: float = 1.0) -> "CoherenceTraces":
        """Return traces holding these sums as float64, side by side per weight."""
        sums = np.empty((len(errors), 2))
        sums[:, 0], sums[:, 1] = errors, abs_errors
        return cls(sums[:, 0], sums[:, 1], decay)


@njit(inline="always")
def update_coherent(weights: np.ndarray, traces: CoherenceTraces, layout: TupleLayout, board: np.uint64, state: np.uint64, learning_rate: float, error: float) -> None:
    """Move each weight read for this board by learning_rate * coherence * error.

    A weight's coherence is |sum of its errors| / sum of their sizes: near 1 while its errors keep
    pointing the same way, and near 0 once they cancel out. A weight with no history learns at the full rate.
    """
    stage = _stage_offset(layout, state)
    tuple_board = _stage_tuple_board(layout, board, stage)
    lap = _in_lap(layout, board)
    boards = bb.symmetries(tuple_board)
    for t in range(len(layout.offsets)):
        tables = stage + _lap_offset(layout, t, lap)
        for symmetric_board in boards:
            _update_coherent_weight(weights, traces, tables + _weight_index(layout, t, symmetric_board), learning_rate, error)
    scale = _scale_index(layout, board, tuple_board, state)
    if scale >= 0:
        _update_coherent_weight(weights, traces, scale, learning_rate * _scale_rate(layout), error)
    small = _small_offset(layout)
    if small >= 0:
        _small_update_coherent(weights, traces, stage + small, board, learning_rate, error, _small_spec(layout), _small_shapes(layout))
    whole = _global_offset(layout)
    if whole >= 0:
        _global_update_coherent(weights, traces, whole, board, learning_rate, error)


@njit(inline="always")
def _update_coherent_weight(weights: np.ndarray, traces: CoherenceTraces, i: int, learning_rate: float, error: float) -> None:
    coherence = abs(traces.errors[i]) / traces.abs_errors[i] if traces.abs_errors[i] > 0 else 1.0
    weights[i] += learning_rate * coherence * error
    traces.errors[i] = traces.decay * traces.errors[i] + error
    traces.abs_errors[i] = traces.decay * traces.abs_errors[i] + abs(error)


@njit
def _small_update_coherent(weights: np.ndarray, traces: CoherenceTraces, offset: int, board: np.uint64, learning_rate: float, error: float, spec: tuple[int, int, int, bool, float, int],
                           shapes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    """update_coherent() for every small-tile weight the real board reads."""
    context = _chain_context(board, spec[2])
    cells, sizes, limits, offsets = shapes
    for symmetric_board in bb.symmetries(board):
        for index in _small_reads(symmetric_board, context, spec):
            if index >= 0:
                _update_coherent_weight(weights, traces, offset + index, learning_rate * _small_rate(index, spec), error)
        for t in range(len(sizes)):
            index = _shape_index(symmetric_board, cells[t], sizes[t], limits[t])
            if index >= 0:
                _update_coherent_weight(weights, traces, offset + offsets[t] + index, learning_rate, error)


class NTupleNetwork:
    def __init__(
        self,
        tuples: tuple[tuple[int, ...], ...] = TUPLES,
        weights: np.ndarray | None = None,
        downgrade_tile: int | None = None,
        scale_feature: bool = False,
        scale_when_downgraded: bool = False,
        stage_tile: int | None = None,
        stage_downgrade_tile: int | None = None,
        scale_rate: float = 1.0,
        scale_skip_empty: bool = False,
        scale_below_tile: int | None = None,
        scale_by_state: bool = False,
        downgrade_repeat: bool = False,
        small_tables: bool = False,
        small_overflow: int = 0,
        small_limit_tile: int = 128,
        small_contexts: int = 1,
        small_ninth: bool = False,
        small_overflow_rate: float = 1.0,
        small_shapes: tuple[tuple[tuple[int, ...], int], ...] = (),
        downgrade_rule: str = "gap",
        lap_tile: int | None = None,
        lap_tables: tuple[int, ...] | list[int] | None = None,
        global_features: bool = False,
        small_strips: str = "both",
    ) -> None:
        self.tuples = tuples
        self.downgrade_tile = downgrade_tile
        self.scale_feature = scale_feature
        self.scale_when_downgraded = scale_when_downgraded
        self.stage_tile = stage_tile
        self.stage_downgrade_tile = stage_downgrade_tile
        self.scale_rate = scale_rate
        self.scale_skip_empty = scale_skip_empty
        self.scale_below_tile = scale_below_tile
        self.scale_by_state = scale_by_state
        self.downgrade_repeat = downgrade_repeat
        self.small_tables = small_tables
        self.small_overflow = small_overflow
        self.small_limit_tile = small_limit_tile
        self.small_contexts = small_contexts
        self.small_ninth = small_ninth
        self.small_overflow_rate = small_overflow_rate
        self.small_shapes = tuple((tuple(cells), int(tile)) for cells, tile in small_shapes)  # lists, from a checkpoint
        self.downgrade_rule = downgrade_rule
        self.lap_tile = lap_tile
        self.lap_tables = None if lap_tables is None else tuple(int(t) for t in lap_tables)  # a list, from a checkpoint
        self.global_features = global_features
        self.small_strips = small_strips
        self.layout = TupleLayout.build(tuples, downgrade_tile, scale_feature, scale_when_downgraded, stage_tile, stage_downgrade_tile, scale_rate, scale_skip_empty,
                                        scale_below_tile, scale_by_state, downgrade_repeat, small_tables, small_overflow, small_limit_tile, small_contexts, small_ninth, small_overflow_rate,
                                        self.small_shapes, downgrade_rule, lap_tile, self.lap_tables, global_features, small_strips)
        self.weights = np.zeros(self.layout.n_weights, dtype=np.float32) if weights is None else weights

    @property
    def features(self) -> dict[str, Any]:
        """The scale-sharing options, as saved with a checkpoint."""
        return {
            "downgrade_tile": self.downgrade_tile,
            "scale_feature": self.scale_feature,
            "scale_when_downgraded": self.scale_when_downgraded,
            "stage_tile": self.stage_tile,
        } | ({} if self.stage_downgrade_tile is None else {"stage_downgrade_tile": self.stage_downgrade_tile}) \
          | ({} if self.scale_rate == 1.0 else {"scale_rate": self.scale_rate}) | ({"scale_skip_empty": True} if self.scale_skip_empty else {}) \
          | ({} if self.scale_below_tile is None else {"scale_below_tile": self.scale_below_tile}) | ({"scale_by_state": True} if self.scale_by_state else {}) \
          | ({"downgrade_repeat": True} if self.downgrade_repeat else {}) | ({"small_tables": True} if self.small_tables else {}) \
          | ({"small_overflow": self.small_overflow} if self.small_overflow else {}) | ({} if self.small_limit_tile == 128 else {"small_limit_tile": self.small_limit_tile}) \
          | ({} if self.small_contexts == 1 else {"small_contexts": self.small_contexts}) | ({"small_ninth": True} if self.small_ninth else {}) \
          | ({} if self.small_overflow_rate == 1.0 else {"small_overflow_rate": self.small_overflow_rate}) \
          | ({"small_shapes": [[list(cells), tile] for cells, tile in self.small_shapes]} if self.small_shapes else {}) \
          | ({} if self.downgrade_rule == "gap" else {"downgrade_rule": self.downgrade_rule}) | ({} if self.lap_tile is None else {"lap_tile": self.lap_tile}) \
          | ({} if self.lap_tables is None else {"lap_tables": list(self.lap_tables)}) | ({"global_features": True} if self.global_features else {}) \
          | ({} if self.small_strips == "both" else {"small_strips": self.small_strips})

    @property
    def n_features(self) -> int:
        return len(self.tuples) * bb.NUM_SYMMETRIES

    def value(self, board: np.uint64, state: np.uint64 | None = None) -> float:
        """The afterstate's value, read in the stage of `state`, the board the move was made from (default: the board itself)."""
        return float(evaluate(self.weights, self.layout, np.uint64(board), np.uint64(board if state is None else state)))

    def update(self, board: np.uint64, delta: float) -> None:
        update(self.weights, self.layout, np.uint64(board), np.uint64(board), delta)

    def save(self, path: str | Path, metadata: CheckpointMetadata, traces: CoherenceTraces | None = None, extra: dict[str, Any] | None = None, compress: bool = False) -> None:
        """Save the network, plus its temporal coherence traces if it's being trained with them and any `extra` arrays
        (another optimiser's state). `compress` trades a slower save for a smaller file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        features = json.dumps(self.features)
        arrays: dict[str, Any] = {"weights": self.weights, "tuples": json.dumps(self.tuples), "features": features, "metadata": metadata.model_dump_json()}
        if traces is not None:
            # Stored as float32 to keep checkpoints small: rounding a sum once costs nothing, only accumulating in float32 does
            arrays |= {"coherence_errors": traces.errors.astype(np.float32), "coherence_abs_errors": traces.abs_errors.astype(np.float32)}
        arrays |= extra or {}
        # Write then rename so a Ctrl-C mid-save can't leave a broken checkpoint
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            (np.savez_compressed if compress else np.savez)(f, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> tuple["NTupleNetwork", CheckpointMetadata]:
        """Load a checkpoint and return (network, metadata)."""
        with np.load(path) as data:
            tuples = tuple(tuple(t) for t in json.loads(str(data["tuples"])))
            # Checkpoints from before scale sharing have no features entry
            features = json.loads(str(data["features"])) if "features" in data else {}
            network = cls(tuples=tuples, weights=data["weights"], **features)
            metadata = CheckpointMetadata.model_validate_json(str(data["metadata"]))
        return network, metadata


def load_traces(path: str | Path) -> CoherenceTraces | None:
    """Load a checkpoint's temporal coherence traces, or None if it was trained without them."""
    with np.load(path) as data:
        if "coherence_errors" not in data:
            return None
        return CoherenceTraces.from_arrays(data["coherence_errors"], data["coherence_abs_errors"])
