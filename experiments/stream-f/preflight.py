"""Stream F, preflight: each arm's settings against the original Split512 run's, and what the trainer makes of them
before any game. For every arm (control, partial, full, global), with the settings of arms.sh in the environment:
    the settings the trainer reads, against session 0 of the original run's manifest, key by key
    the network and coherence sums the trainer would start from: weight count, all zero, games played 0
    where each block of tables sits
From the repository root:    bash experiments/stream-f/preflight.sh"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.config import get_ntuple_settings
from deep_2048.agents.ntuple.network import GLOBAL_WEIGHTS
from deep_2048.agents.ntuple.train import _load_or_create, _load_or_create_traces

ORIGINAL = "experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json"
EXPECTED = {"control": 288_832_981, "partial": 322_387_413, "full": 423_050_709, "global": 288_832_981 + GLOBAL_WEIGHTS}
# Settings added to the trainer since the original run, and the value at which each is off
ADDED_OFF = {"UPDATE_ALL": False, "TARGET_SYNC_GAMES": 0, "LAP_TILE": None, "LAP_TABLES": None, "GLOBAL_FEATURES": False}
PER_RUN = ("TRAINING_GAMES", "SNAPSHOT_AT", "CHECKPOINT_DIR", "OUTPUT_DIR")

if __name__ == "__main__":
    arm = sys.argv[1]
    settings = get_ntuple_settings()
    # through JSON as the manifest was written, where an infinite margin is null
    mine, original = json.loads(settings.model_dump_json()), json.load(open(ORIGINAL))["sessions"][0]["settings"]
    differ = {k: (original[k], mine.get(k, "missing")) for k in original if k not in PER_RUN and mine.get(k, "missing") != original[k]}
    added = {k: v for k, v in mine.items() if k not in original and k not in PER_RUN}
    on = {k: v for k, v in added.items() if k in ADDED_OFF and v != ADDED_OFF[k]}
    unknown = {k: v for k, v in added.items() if k not in ADDED_OFF}
    print(f"{arm}: {len(original) - len(PER_RUN)} original settings compared, {len(differ)} differ{'' if not differ else ' ' + str(differ)}; "
          f"{len(added)} settings added since, switched on: {on or 'none'}" + (f"; not known to this check: {unknown}" if unknown else ""))
    assert not differ, differ
    network, progress = _load_or_create(None, settings)
    traces = _load_or_create_traces(None, network, settings)
    lay = network.layout
    tuple_weights = int(lay.offsets[-1]) + 16 ** 6
    copies = [(t, int(lay.offsets[t] + lay.sharing.lap_offsets[t])) for t in range(8) if lay.sharing.lap_offsets[t]]
    assert network.weights.size == EXPECTED[arm] == lay.n_weights, (network.weights.size, EXPECTED[arm])
    assert network.weights.dtype == np.float32 and not network.weights.any()
    assert traces is not None and not traces.errors.any() and not traces.abs_errors.any() and traces.decay == 1.0
    assert progress.games_played == 0 and progress.moves_played == 0
    print(f"    {network.weights.size:,} weights, every one 0; coherence sums {traces.errors.size:,} + {traces.abs_errors.size:,} ({traces.errors.dtype}), every one 0; "
          f"games played {progress.games_played}, moves {progress.moves_played}")
    print(f"    tuple tables 0 to {tuple_weights:,}; small tables from {lay.sharing.small_offset:,}; "
          f"later-stage copies {', '.join(f'table {t} at {at:,}' for t, at in copies) or 'none'}; whole-board tables {'from ' + format(lay.sharing.global_offset, ',') if lay.sharing.global_offset >= 0 else 'none'}")
    print(f"    features saved with a checkpoint: {json.dumps(network.features)}")
