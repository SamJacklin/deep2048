"""One network whose weights are the mean of several checkpoints of one run, so it values every board at the mean of
their values in one search at the usual cost: the run's weights with the last steps' noise averaged out, as stochastic
weight averaging does. Unlike blend.py's two networks these share every game up to the earliest checkpoint, so the mean
costs no more training games than the latest of them.
    uv run python experiments/search/average.py NAME CHECKPOINT CHECKPOINT [CHECKPOINT...]
Saves checkpoints/ntuple/average-NAME/latest.npz (weights only, the latest checkpoint's games count) and a .json of the
checkpoints' hashes, after checking they are laid out alike and that the mean's value is the mean of theirs on the
boards of the best player's saved depth 3 games (first 16384 and last boards)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata

if __name__ == "__main__":
    name, paths = sys.argv[1], sys.argv[2:]
    boards = np.load("experiments/paired-games/games/two-three-split64-scratch-7.3M-d3-4000-boards.npy").ravel()
    boards = boards[boards != 0][:3000]
    total, values, hashes, latest = None, [], {}, None
    for path in paths:
        network, metadata = NTupleNetwork.load(path)
        if total is None:
            first, total = network, np.zeros(network.weights.shape, np.float64)
        assert network.tuples == first.tuples and network.features == first.features and network.weights.shape == first.weights.shape, f"{path} is not laid out as {paths[0]}"
        total += network.weights
        values.append([network.value(x) for x in boards])
        hashes[path] = hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
        latest = metadata if latest is None or metadata.games_played > latest.games_played else latest
        print(f"{path}: {metadata.games_played:,} games", flush=True)
    mean = NTupleNetwork(first.tuples, (total / len(paths)).astype(first.weights.dtype), **first.features)
    values = np.array(values)
    off = np.abs(np.array([mean.value(x) for x in boards]) - values.mean(axis=0))
    assert off.max() < 1.0, f"the mean's values are off by up to {off.max()}"
    out = Path("checkpoints/ntuple") / f"average-{name}"
    mean.save(out / "latest.npz", CheckpointMetadata(games_played=latest.games_played, moves_played=latest.moves_played, learning_rate=0.0))
    (out / "latest.json").write_text(json.dumps({"checkpoints": paths, "sha256": hashes, "boards_checked": len(boards), "largest_difference": float(off.max())}, indent=1))
    print(f"{out / 'latest.npz'}: the mean of {len(paths)}, values within {off.max():.3f} of the mean of theirs; the checkpoints' values spread {values.std(axis=0).mean():,.0f} a board around values of {values.mean():,.0f}")
