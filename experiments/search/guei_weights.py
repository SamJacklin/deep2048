"""Guei's released TDL2048+ weights (https://huggingface.co/moporgic/TDL2048, MIT licence) as one of our checkpoints, to
measure against only, never to train from. His 8x6patt is our "8x6": the same eight patterns in the same order, a
tuple's first cell in the index's lowest four bits, cell 0 in the board's lowest four bits. From the repository root:
    uv run python experiments/search/guei_weights.py 8x6patt.w checkpoints/ntuple/guei-8x6patt/latest.npz"""
import struct, sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.agents.ntuple.network import NETWORKS

tables = []
with open(sys.argv[1], "rb") as f:
    code, count = struct.unpack("<BI", f.read(5))
    assert code == 0 and count == 8, (code, count)
    for cells in NETWORKS["8x6"]:
        _, sign, _, _ = struct.unpack("<BIHH", f.read(9))
        assert f"{sign:06x}" == "".join(f"{c:x}" for c in cells), (hex(sign), cells)
        blocks = []  # the values, then the temporal coherence sums
        while (width := struct.unpack("<H", f.read(2))[0]) != 0:
            assert width == 4
            blocks.append(np.fromfile(f, "<f4", struct.unpack("<Q", f.read(8))[0]))
        assert len(blocks[0]) == 16 ** 6
        tables.append(blocks[0])
    assert f.read() == b""
NTupleNetwork(NETWORKS["8x6"], np.concatenate(tables)).save(sys.argv[2], CheckpointMetadata(games_played=0, moves_played=0, learning_rate=0.0))
print("saved", sys.argv[2])
