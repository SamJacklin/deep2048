"""Stream J, preflight: an arm's settings against the original Split512 run's, and what the trainer makes of them
before any game. With the arm's settings (arms.sh) in the environment:
    the settings the trainer reads, against session 0 of the original run's manifest, key by key: only the small-tile
    tables' own settings may differ
    the network and coherence sums the trainer would start from: weight count, all zero, games played 0
    each table, where it sits and its size
From the repository root:    bash experiments/stream-j/preflight.sh ARM [ARM ...]"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-j")
from common import tables
from deep_2048.agents.ntuple.config import get_ntuple_settings
from deep_2048.agents.ntuple.train import _load_or_create, _load_or_create_traces

ORIGINAL = "experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json"
EXPECTED = {"control": 288_832_981, "r1": 248_479_374, "r2": 272_055_765, "r3": 272_055_765, "r4": 255_278_549, "f1": 254_244_175, "f2": 254_244_175,
            "f3": 265_256_590, "f4": 265_256_590, "f6": 288_832_981, "f7": 382_697_102, "f8": 382_697_102, "p1": 282_033_806, "p3": 248_479_374, "r5": 231_702_158, "p7": 265_256_590, "p8": 282_033_806}
# Settings added to the trainer since the original run, and the value at which each is off
ADDED_OFF = {"UPDATE_ALL": False, "TARGET_SYNC_GAMES": 0, "LAP_TILE": None, "LAP_TABLES": None, "GLOBAL_FEATURES": False, "SMALL_STRIPS": "both"}
PER_RUN = ("TRAINING_GAMES", "SNAPSHOT_AT", "CHECKPOINT_DIR", "OUTPUT_DIR")
ARCHITECTURE = ("SMALL_SHAPES",)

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
    assert set(differ) <= set(ARCHITECTURE) and set(on) <= {"SMALL_STRIPS"} and not unknown, (differ, on, unknown)
    network, progress = _load_or_create(None, settings)
    traces = _load_or_create_traces(None, network, settings)
    lay = network.layout
    assert network.weights.size == EXPECTED[arm.removeprefix("smoke-")] == lay.n_weights, (network.weights.size, arm)
    assert network.weights.dtype == np.float32 and not network.weights.any()
    assert traces is not None and not traces.errors.any() and not traces.abs_errors.any() and traces.decay == 1.0
    assert progress.games_played == 0 and progress.moves_played == 0
    print(f"    {network.weights.size:,} weights, every one 0; coherence sums {traces.errors.size:,} + {traces.abs_errors.size:,} ({traces.errors.dtype}), every one 0; "
          f"games played {progress.games_played}, moves {progress.moves_played}")
    names, cells, limits, starts, sizes = tables(lay)
    print("    tables: " + "; ".join(f"{n} {'-'.join(map(str, c))} to {1 << l} at {s:,} ({z:,})" for n, c, l, s, z in zip(names, cells, limits, starts, sizes)))
    print(f"    features saved with a checkpoint: {json.dumps(network.features)}")
