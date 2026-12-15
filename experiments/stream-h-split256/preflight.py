"""Stream H1 preflight: the settings train.sh resolves (read here with the trainer's own NTupleSettings, from the same
environment) against the original Split256 run's last session (experiments/methods-8x6-scratch-stall-small-three-
split256/manifest.json). Expected differences: the per-session fields (TRAINING_GAMES, SNAPSHOT_AT, CHECKPOINT_DIR,
OUTPUT_DIR, LEARNING_RATE set per session) and settings added since (which must be at their off values).
    bash -c 'source <(sed -n "/^export/,/^unset/p" experiments/stream-h-split256/train.sh); uv run python experiments/stream-h-split256/preflight.py'"""
import json, sys
sys.path.insert(0, ".")
from deep_2048.agents.ntuple.config import NTupleSettings

orig = json.load(open("experiments/methods-8x6-scratch-stall-small-three-split256/manifest.json"))["sessions"][-1]["settings"]
now = NTupleSettings(LEARNING_RATE=0.02).model_dump(mode="json")
PER_SESSION = {"TRAINING_GAMES", "SNAPSHOT_AT", "CHECKPOINT_DIR", "OUTPUT_DIR"}
OFF = {"QUARTER_START_FRACTION": 0.0, "UPDATE_ALL": False, "TARGET_SYNC_GAMES": 0}
bad = 0
for k in sorted(set(orig) | set(now)):
    if k in PER_SESSION:
        continue
    if k not in orig:
        ok = k in OFF and now[k] == OFF[k] or k in ("QUARTER_POOL", "QUARTER_MIN_POOL")
        print(f"{'new, off' if ok else 'NEW, NOT OFF'}: {k} = {now[k]}")
        bad += not ok
    elif k not in now:
        print(f"MISSING NOW: {k} (original {orig[k]})"); bad += 1
    elif k == "GUIDE_MARGIN_HIGH" and orig[k] is None and now[k] == float("inf"):
        print(f"same: {k}: the manifest JSON writes inf as null (default inf in ea6ac9c and now; unused with GUIDE_DEPTH=0)")
    elif orig[k] != now[k]:
        print(f"DIFFERS: {k}: original {orig[k]!r}, now {now[k]!r}"); bad += 1
print(f"{len(orig)} original settings compared; {bad} problems")
sys.exit(1 if bad else 0)
