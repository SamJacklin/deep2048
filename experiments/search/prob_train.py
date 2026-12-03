"""Train a network for the 16384 stage alone, with the 32768 worth a fixed amount: every game starts from a first board
holding a 16384 (two_nets.py's handover boards, on seeds no test uses) and ends on the move that makes the 32768, worth
GOAL, or at the game's end. Plain TD with temporal coherence, the from-64 network's settings and tables. From the
repository root:
    uv run python experiments/search/prob_train.py GAMES RATE GOAL
The first call carries the from-64 network on as it stands, coherence sums and all, for GAMES more games; later calls
resume the run, with another GOAL if asked. That network values a newly made 32768 at 219,000 (sd 8,000) and collects
180,000 in rewards from a start board on average (243,000 when it gets there, which 34% do), so GOAL = 219,000 is its own
objective with the play after the 32768 held fixed, and a larger GOAL weighs getting there above the rewards on the way.
Raise it in steps: started at GOAL = 10,000,000 with the sums reset and rate 0.02 (the value all but the chance of
getting there), 1% of games made the 32768 in the first 1,000 and 0.1% after 200,000, with the weights first multiplied up
to that scale or not.
two_nets.py plays it with PROB=checkpoints/ntuple/prob-three-from64/latest.npz GOAL=the last GOAL."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.config import NTupleSettings
from deep_2048.agents.ntuple.train import train

RUN, SOURCE = "prob-three-from64", "methods-8x6-scratch-stall-small-three-from64"
GAMES_DIR, POOL = Path("experiments/paired-games/games"), Path(f"experiments/{RUN}/start-pool.npy")

if __name__ == "__main__":
    games, rate, goal = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    if not POOL.exists():
        boards = np.concatenate([np.load(f)[:, 0] for f in sorted(GAMES_DIR.glob("prob-pool-d*-boards.npy"))])
        POOL.parent.mkdir(exist_ok=True)
        np.save(POOL, boards[boards != 0])
    pool = np.load(POOL)
    assert len(pool) > 1000 and all(max((int(b) >> 4 * i) & 15 for i in range(16)) == 14 for b in pool[:200])
    was = json.loads(Path(f"experiments/{SOURCE}/manifest.json").read_text())["sessions"][-1]["settings"]
    was = {k: v for k, v in was.items() if v is not None}  # unset, and the infinite margin json wrote as null
    settings = NTupleSettings(**was | {
        "LEARNING_RATE": rate, "LATE_START_FRACTION": 0.0, "START_POOL": str(POOL), "GOAL_TILE": 32768, "GOAL_VALUE": goal,
        "CHECKPOINT_DIR": f"checkpoints/ntuple/{RUN}", "OUTPUT_DIR": f"experiments/{RUN}"})
    own = Path(settings.CHECKPOINT_DIR) / "latest.npz"
    if own.exists():
        played = NTupleNetwork.load(own)[1].games_played
        train(own, played + games, settings=settings)
    else:
        source = Path(f"checkpoints/ntuple/{SOURCE}/latest.npz")
        print(f"{len(pool):,} start boards")
        train(source, NTupleNetwork.load(source)[1].games_played + games, settings=settings)
