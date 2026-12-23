"""Stream K's routing rule: which network searches a real board. The player and the tests read the same functions.

The main network plays before the first 16384 and Split512 after the first 32768, in every arm. Between them an arm
is three choices by the board's mass M, the sum of its real tile faces: one below `enter`, one from `enter` to below
`leave`, one from `leave` on. A move keeps the mass and a spawn adds 2 or 4, so the three are passed in order, and a
tile never shrinks, so the part of the game is read off the board."""
import itertools
import sys
from typing import NamedTuple

from numba import njit

sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb  # noqa: E402

MAIN, X, Y, POST = 0, 1, 2, 3
ENTER, LEAVE = 32_000, 32_512
THRESHOLDS = (31_744, 32_000, 32_256, 32_512, 32_768)


class Arm(NamedTuple):
    """`route` is the slot (X or Y) searching below `enter`, inside the window and from `leave` on. Slot X is always
    Split512, slot Y the network named by `alternate`."""

    enter: int
    leave: int
    route: tuple[int, int, int]
    alternate: str
    purpose: str


ARMS = {
    "K0": Arm(ENTER, LEAVE, (X, X, X), "split64", "Split512 throughout: the incumbent"),
    "K0-sham": Arm(ENTER, LEAVE, (X, Y, X), "split512", "K1's routing with Split512 in both slots: the implementation control"),
    "K1": Arm(32_000, 32_512, (X, Y, X), "split64", "Split64 for 32,000 <= M < 32,512: the primary hypothesis"),
    "K2": Arm(32_256, 32_512, (X, Y, X), "split64", "Split64 for 32,256 <= M < 32,512: is preparation necessary?"),
    "K3": Arm(31_744, 32_512, (X, Y, X), "split64", "Split64 for 31,744 <= M < 32,512: does earlier preparation help?"),
    "K4": Arm(32_000, 32_768, (X, Y, X), "split64", "Split64 for 32,000 <= M < 32,768: does a later return help?"),
    "K5": Arm(ENTER, LEAVE, (Y, Y, Y), "split64", "Split64 throughout until the first 32768: the single-expert control"),
}
# K-D's crossed paths: the network preparing to M >= 32,000, the one in the window, the one finishing (5 Split512, 6 Split64)
for _path in itertools.product("56", repeat=3):
    ARMS["D" + "".join(_path)] = Arm(ENTER, LEAVE, tuple(Y if c == "6" else X for c in _path), "split64", "crossed path: " + " then ".join("Split64" if c == "6" else "Split512" for c in _path))


@njit
def real_mass(board):
    """The sum of the board's real tile faces."""
    total = 0
    for i in range(16):
        exponent = bb.get_cell(board, i)
        if exponent > 0:
            total += 1 << exponent
    return total


@njit
def expert(board, enter, leave, below, inside, above):
    """The slot that searches a real board: MAIN, X, Y or POST."""
    top = bb.max_exponent(board)
    if top < 14:
        return MAIN
    if top >= 15:
        return POST
    mass = real_mass(board)
    return below if mass < enter else inside if mass < leave else above


def choose_expert(board, arm):
    """The name of the network that searches a real board in an arm."""
    a = ARMS[arm]
    return {MAIN: "main", X: "split512", Y: a.alternate, POST: "split512"}[expert(board, a.enter, a.leave, *a.route)]
