"""Why does carrying the from-64 network on in the 16384 stage alone make its play in that stage worse (prob_train.py:
greedy conversion 33% to 21% in 200,000 games, with a fixed value for the 32768 or without)? One guess: its entries are
shared with the stage before, and drift once that stage is no longer trained. So here a SHARE of the training games start
from the same pool of first-16384 boards and the rest are whole games, with nothing else changed. From the repository root:
    uv run python experiments/search/pool_mix.py SHARE GAMES RATE ROUNDS
Each round trains GAMES more games (run pool-mix-SHARE, started from the from-64 network as it stands, sums kept, saved once
a round), and before each round and after the last the network plays without learning: 4,000 games from the pool (how
many make the 32768) and 2,000 whole games. SHARE = 1 is the stage alone, SHARE = 0 the from-64 run carried on.
POOL=boards.npy in the environment trains from another pool (two_nets.py's POOL option makes one from the search player's
boards; run pool-mix-SHARE-NAME with NAME from the environment), and the first-16384 pool is still measured beside it."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.models import LateStarts
from deep_2048.agents.ntuple.train import play_games_threaded, train

SOURCE, FIRST = "methods-8x6-scratch-stall-small-three-from64", "experiments/prob-three-from64/start-pool.npy"
POOL = os.environ.get("POOL", FIRST)


def measure(path: Path, whole_games: int = 2000) -> None:
    network, progress = NTupleNetwork.load(path)
    play = lambda n, starts: play_games_threaded(n, network.weights, None, network.layout, 0.0, False, starts, 8)
    stage = play(4000, LateStarts(np.load(FIRST).astype(np.uint64), 1.0, 0))
    if POOL != FIRST:
        own = play(4000, LateStarts(np.load(POOL).astype(np.uint64), 1.0, 0))
        print(f"MEASURE {progress.games_played:,} games: from the training pool {100 * (own.max_exponents >= 15).mean():.1f}% make the 32768 (score from there {own.scores.mean():,.0f})")
    whole = play(whole_games, None)
    made, reached = (whole.max_exponents >= 15).mean(), (whole.max_exponents >= 14).mean()
    print(f"MEASURE {progress.games_played:,} games: from the pool {100 * (stage.max_exponents >= 15).mean():.1f}% make the 32768 "
          f"(score from there {stage.scores.mean():,.0f}); whole games {whole.scores.mean():,.0f}, >=16384 {100 * reached:.1f}%, "
          f">=32768 {100 * made:.1f}%, 16384->32768 {100 * made / reached:.1f}%", flush=True)


if __name__ == "__main__":
    share, games, rate, rounds = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    was = json.loads(Path(f"experiments/{SOURCE}/manifest.json").read_text())["sessions"][-1]["settings"]
    was = {k: v for k, v in was.items() if v is not None}  # unset, and the infinite margin json wrote as null
    run = f"pool-mix-{sys.argv[1]}" + (f"-{os.environ['NAME']}" if "NAME" in os.environ else "")
    settings = NTupleSettings(**was | {
        "LEARNING_RATE": rate, "LATE_START_FRACTION": 0.0, "START_POOL": POOL, "START_POOL_FRACTION": share,
        "CHECKPOINT_EVERY": 10**9, "CHECKPOINT_DIR": f"checkpoints/ntuple/{run}", "OUTPUT_DIR": f"experiments/{run}"})
    own = Path(settings.CHECKPOINT_DIR) / "latest.npz"
    for _ in range(rounds):
        path = own if own.exists() else Path(f"checkpoints/ntuple/{SOURCE}/latest.npz")
        measure(path)
        train(path, NTupleNetwork.load(path)[1].games_played + games, settings=settings)
    measure(own)
