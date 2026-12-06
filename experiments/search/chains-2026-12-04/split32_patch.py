"""Apply the split32 reading rule to a copy of the repository: python split32_patch.py ROOT. Writes nothing unless every pattern is found."""
import sys
from pathlib import Path
root, edits = Path(sys.argv[1]), []
def sub(path, old, new):
    text = next((t for p, t in edits if p == path), None) or (root / path).read_text()
    assert text.count(old) == 1, (path, old)
    edits[:] = [(p, t) for p, t in edits if p != path] + [(path, text.replace(old, new))]

B = "deep_2048/game/bitboard.py"
sub(B, 'DOWNGRADE_RULES = ("gap", "anchored", "whole", "from64")', 'DOWNGRADE_RULES = ("gap", "anchored", "whole", "from64", "split32")')
sub(B, "rule 3 by halved() with 32 and smaller left alone; none fills a gap.",
    "rule 3 by halved() with 32 and smaller left alone,\n    and rule 4 the same with the 32 read as a symbol of its own; none fills a gap.")
sub(B, "    if rule == 3:\n        return halved(board, min_exponent, repeat, 5)\n",
    "    if rule == 3:\n        return halved(board, min_exponent, repeat, 5)\n    if rule == 4:\n        return halved(board, min_exponent, repeat, 5, True)\n")
sub(B, "def halved(board: np.uint64, min_exponent: int, repeat: bool = False, floor: int = 1) -> np.uint64:",
    "def halved(board: np.uint64, min_exponent: int, repeat: bool = False, floor: int = 1, split: bool = False) -> np.uint64:")
sub(B, "how the others are read. The price is at the bottom: a 2 and a 4 read alike (and an 8 too once halved twice).\n",
    "how the others are read. The price is at the bottom: a 2 and a 4 read alike (and an 8 too once halved twice).\n\n"
    "    With `split` the 2**floor tile itself reads as 15, which no board halved once holds (its largest tile reads as 14 at\n"
    "    most), so it and the next size up no longer read alike. Not for boards halved more than once.\n")
sub(B, "            exponent = max(exponent - steps, floor)\n",
    "            exponent = max(exponent - steps, floor)\n        elif split and exponent == floor:\n            exponent = 15\n")
N = "deep_2048/agents/ntuple/network.py"
sub(N, '''            raise ValueError(f"downgrade_rule is one of {bb.DOWNGRADE_RULES} and any but the first needs downgrade_tile, not {downgrade_rule}")\n''',
    '''            raise ValueError(f"downgrade_rule is one of {bb.DOWNGRADE_RULES} and any but the first needs downgrade_tile, not {downgrade_rule}")\n'''
    '''        if downgrade_rule == "split32" and downgrade_repeat:\n            raise ValueError("split32 has one spare symbol, for boards halved once: not with downgrade_repeat")\n''')
C = "deep_2048/agents/ntuple/config.py"
sub(C, '"from64" every tile from 64 up (a 64 reads as a 32), "anchored"', '"from64" every tile from 64 up (a 64 reads as a 32), "split32" the same with the 32 read as a symbol of its own, "anchored"')
sub(C, 'DOWNGRADE_RULE: Literal["gap", "anchored", "whole", "from64"] = "gap"', 'DOWNGRADE_RULE: Literal["gap", "anchored", "whole", "from64", "split32"] = "gap"')
T = "tests/test_stage_downgrade.py"
sub(T, "    assert [bb.get_cell(bb.downgrade(small, 14, False, 3), i) for i in range(9)] == [13, 12, 6, 5, 5, 3, 2, 1, 0]\n",
    "    assert [bb.get_cell(bb.downgrade(small, 14, False, 3), i) for i in range(9)] == [13, 12, 6, 5, 5, 3, 2, 1, 0]\n"
    "    # split32 reads that 32 as 15, the one symbol a board halved once never holds\n"
    "    assert [bb.get_cell(bb.downgrade(small, 14, False, 4), i) for i in range(9)] == [13, 12, 6, 5, 15, 3, 2, 1, 0]\n")
sub(T, "    assert bb.halved(below, 14) == below and", "    assert bb.downgrade(below, 14, False, 4) == below\n    assert bb.halved(below, 14) == below and")
for path, text in edits:
    (root / path).write_text(text)
print("edited", [p for p, _ in edits])
