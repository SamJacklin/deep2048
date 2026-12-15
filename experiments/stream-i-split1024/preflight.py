"""Stream I preflight: the settings train.sh resolves (the trainer's own NTupleSettings, from the same environment)
against the first session of Stream G's control (split512, seed 42, from scratch on the tower) and of the original
split512 run (Apple M4). The only expected difference is DOWNGRADE_RULE; per-session fields and settings added since
the original (at their off values) are listed.
    bash -c 'source <(sed -n "/^export/,/^unset/p" experiments/stream-i-split1024/train.sh); uv run python experiments/stream-i-split1024/preflight.py'"""
import json, sys
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.config import NTupleSettings

now = NTupleSettings(LEARNING_RATE=0.02).model_dump(mode="json")
PER_SESSION = {"TRAINING_GAMES", "SNAPSHOT_AT", "CHECKPOINT_DIR", "OUTPUT_DIR"}
OFF = {"QUARTER_START_FRACTION": 0.0, "UPDATE_ALL": False, "TARGET_SYNC_GAMES": 0, "QUARTER_POOL": 10000, "QUARTER_MIN_POOL": 256}
bad = 0
for name, path in (("Stream G control", "experiments/stream-g-split512-control-42/manifest.json"),
                   ("original split512", "experiments/methods-8x6-scratch-stall-small-three-split512/manifest.json")):
    ref = json.load(open(path))["sessions"][0]["settings"]
    print(f"## against {name}")
    for k in sorted(set(ref) | set(now)):
        if k in PER_SESSION:
            continue
        if k not in ref:
            ok = k in OFF and now[k] == OFF[k]
            print(f"  {'new, off' if ok else 'NEW, NOT OFF'}: {k} = {now[k]}"); bad += not ok
        elif k not in now:
            print(f"  MISSING NOW: {k} ({ref[k]})"); bad += 1
        elif k == "GUIDE_MARGIN_HIGH" and ref[k] is None and now[k] == float("inf"):
            pass
        elif ref[k] != now[k]:
            expected = k == "DOWNGRADE_RULE" and ref[k] == "split512" and now[k] == "split1024"
            print(f"  {'expected' if expected else 'DIFFERS'}: {k}: {ref[k]!r} -> {now[k]!r}"); bad += not expected
    print(f"  {len(ref)} settings compared")
print(f"{bad} problems")
sys.exit(1 if bad else 0)
