"""Stream J, smoke test: what a run of 3,000 games left behind (smoke.sh). Finite weights and values, the saved sums,
the two sessions in the manifest, which tables were visited, and the saved file read back compressed (park.py)."""
import csv, json, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import tables
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate, load_traces
from deep_2048.game import bitboard as bb

if __name__ == "__main__":
    arm, path, out = sys.argv[1:]
    network, meta = NTupleNetwork.load(path)
    traces, lay, w = load_traces(path), network.layout, network.weights
    names, _, _, starts, sizes = tables(lay)
    assert np.isfinite(w).all() and np.isfinite(traces.errors).all() and np.isfinite(traces.abs_errors).all()
    assert ((traces.abs_errors > 0) >= (w != 0)).all()  # no weight moved without a history
    rng, values, boards = np.random.default_rng(0), [], []
    for _ in range(200):
        board = bb.initial_board()
        for _ in range(int(rng.integers(1, 200))):
            after, _ = bb.move(np.uint64(board), int(rng.integers(4)))
            if after != board:
                board = bb.spawn_tile_seeded(np.uint64(after), rng)
        boards.append(np.uint64(board))
        values.append(evaluate(w, lay, np.uint64(board), np.uint64(board)))
    assert np.isfinite(values).all()
    sessions = json.load(open(f"{out}/manifest.json"))["sessions"]
    rows = list(csv.DictReader(open(f"{out}/training_history.csv")))
    assert meta.games_played == 3000 and len(sessions) == 2 and sessions[1]["started_with"]["games_played"] == 2000 and int(rows[-1]["games"]) == 3000
    assert sessions[1]["resumed_from_sha256"] and not sessions[0]["resumed_from"]
    copy = path + ".copy.npz"
    shutil.copy(path, copy)
    subprocess.run([sys.executable, "experiments/stream-j/park.py", copy], check=True, capture_output=True)
    parked, parked_traces = NTupleNetwork.load(copy)[0], load_traces(copy)
    assert np.array_equal(parked.weights, w) and np.array_equal(parked_traces.errors, traces.errors) and np.array_equal(parked_traces.abs_errors, traces.abs_errors)
    assert all(evaluate(parked.weights, parked.layout, b, b) == v for b, v in zip(boards, values))
    import os
    os.remove(copy)
    print(f"{arm}: {meta.games_played:,} games, {meta.moves_played:,} moves in two sessions (peak {max(s['peak_memory_gb'] for s in sessions):.2f} GB); weights and sums finite; "
          f"values of 200 random boards {min(values):,.0f} to {max(values):,.0f}; last 500 games' mean score {float(rows[-1]['avg_score']):,.0f}; compressed copy reads the same; visited: "
          + ", ".join(f"{n} {int((traces.abs_errors[s: s + z] > 0).sum()):,}" for n, s, z in zip(names, starts, sizes)))
