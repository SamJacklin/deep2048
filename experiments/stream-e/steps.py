"""Stream E, E5: the step sizes a training checkpoint has reached, by block of tables. A weight's step is the rate
times its coherence, |sum of its errors| / sum of their sizes (1 with no history). From the repository root:
    uv run python experiments/stream-e/steps.py CHECKPOINT [CHECKPOINT ...]      checkpoints saved with their sums"""
import json, sys
import numpy as np

TUPLE_WEIGHTS = 8 * 16 ** 6

for path in sys.argv[1:]:
    z = np.load(path)
    meta, features = json.loads(str(z["metadata"])), json.loads(str(z["features"]))
    errors, sizes = z["coherence_errors"], z["coherence_abs_errors"]
    n = len(errors)
    base = n - TUPLE_WEIGHTS if features.get("lap_tile") else n
    print(f"{path}: {meta['games_played']:,} games, rate {meta['learning_rate']}, {n:,} weights")
    print("| Tables | Weights with a history | Mean coherence over them | Coherence weighted by the size of the errors | Median |\n|---|---:|---:|---:|---:|")
    for name, a, b in (("tuple tables, first copy", 0, TUPLE_WEIGHTS), ("small tables", TUPLE_WEIGHTS, base), ("tuple tables, second copy", base, n)):
        if b <= a:
            continue
        e, s = np.abs(errors[a:b]), sizes[a:b]
        seen = s > 0
        c = e[seen] / s[seen]
        print(f"| {name} | {int(seen.sum()):,} | {c.mean():.3f} | {e[seen].sum(dtype=np.float64) / s[seen].sum(dtype=np.float64):.3f} | {np.median(c):.3f} |")
