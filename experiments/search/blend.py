"""One network that values every board as a weighted mean of two (the 8 December roadmap's A2). The scratch and the
repaired split64 networks read the same entries for every board, so (1 - BETA) of one's weights plus BETA of the
other's is the mean of their values at every board a search values, in one tree at the usual cost. It is not the mean
of two searches' answers: a search takes the best move at each step, and the best of a mean is not the mean of two bests.
    uv run python experiments/search/blend.py BETA [BETA...]
Saves checkpoints/ntuple/blend-split64/bBETA.npz (weights only: a blend has no coherence sums to carry on training with)
after checking the two networks are laid out alike, and that the blend's value is the mean of theirs on the boards of
experiments/targeted/roots.npz (the 16384 stage) and on the last boards of saved depth 3 games, as they are and halved
at the root as two_nets.py reads a board holding a 32768. Its games count is the two networks' together."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.models import CheckpointMetadata
from deep_2048.game import bitboard as bb

SCRATCH = Path("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz")
REPAIRED = Path("checkpoints/ntuple/split64/latest.npz")
OUT = Path("checkpoints/ntuple/blend-split64")


def root_halved(board: int) -> int:
    """two_nets.py's reading of a board holding a 32768: the tiles above its largest missing one halved."""
    missing = bb.largest_gap(np.uint64(board))
    if bb.max_exponent(np.uint64(board)) < 15 or missing == 0:
        return board
    return board - sum(1 << 4 * i for i in range(16) if (board >> 4 * i) & 15 > missing)


if __name__ == "__main__":
    (a, meta_a), (b, meta_b) = NTupleNetwork.load(SCRATCH), NTupleNetwork.load(REPAIRED)
    assert a.tuples == b.tuples and a.features == b.features and a.weights.shape == b.weights.shape and a.weights.dtype == b.weights.dtype, "the two networks are not laid out alike"
    games = "experiments/paired-games/games/"
    ends = np.concatenate([np.load(games + f"two-three-split64-scratch-7.3M-d3-4000{tail}-boards.npy").ravel() for tail in ("", "-from100000")])
    ends = [int(x) for x in ends[ends != 0]]
    boards = np.array([int(x) for x in np.load("experiments/targeted/roots.npz")["board"][::4]] + ends + [root_halved(x) for x in ends], np.uint64)
    values = np.array([[n.value(x) for x in boards] for n in (a, b)], np.float64)
    print(f"laid out alike ({a.weights.size:,} weights, {a.features['downgrade_rule']}); {len(boards):,} boards to check, {np.mean([bb.max_exponent(x) >= 15 for x in boards]):.0%} of them holding a 32768; "
          f"the two networks differ on them by {np.abs(values[0] - values[1]).mean():,.0f} on average (values of {values[0].mean():,.0f})")
    hashes = {str(p): hashlib.file_digest(open(p, "rb"), "sha256").hexdigest() for p in (SCRATCH, REPAIRED)}
    for beta in (float(x) for x in sys.argv[1:]):
        weights = np.empty_like(a.weights)
        for lo in range(0, weights.size, 1 << 24):  # in pieces, to stay small beside a training run
            weights[lo:lo + (1 << 24)] = (1 - beta) * a.weights[lo:lo + (1 << 24)].astype(np.float64) + beta * b.weights[lo:lo + (1 << 24)]
        blend = NTupleNetwork(a.tuples, weights, **a.features)
        off = np.abs(np.array([blend.value(x) for x in boards]) - ((1 - beta) * values[0] + beta * values[1]))
        assert off.max() < 1.0, f"the blend's values are off by up to {off.max()}"
        path = OUT / f"b{beta:g}.npz"
        blend.save(path, CheckpointMetadata(games_played=meta_a.games_played + meta_b.games_played, moves_played=meta_a.moves_played + meta_b.moves_played, learning_rate=0.0))
        (OUT / f"b{beta:g}.json").write_text(json.dumps({"beta": beta, "scratch": str(SCRATCH), "repaired": str(REPAIRED), "sha256": hashes, "boards_checked": len(boards), "largest_difference": float(off.max())}, indent=1))
        print(f"beta {beta:g}: {path}, values within {off.max():.3f} of the mean of the two (mean {off.mean():.4f})", flush=True)
