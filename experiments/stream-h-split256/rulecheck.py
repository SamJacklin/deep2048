"""Stream H4: the evaluation path uses each network's own downgrade rule. Loads each checkpoint as the evaluators do
(NTupleNetwork.load -> .layout, the layout core.py and search.py pass to `evaluate`) and prints the rule in the layout.
Then rebuilds the same weights twice from the checkpoint's own features, once with downgrade_rule forced to split256
and once to split512, and on 2,000 random boards holding a 16384 over a 256 to 8192 chain checks that the loaded
network's values equal the rebuild with its own rule on every board and differ from the other rule's on every board
where the two rules downgrade differently. (A downgraded board is not a fixed point: its symbol 15 is read again.)
    uv run python experiments/stream-h-split256/rulecheck.py SPLIT256.npz SPLIT512.npz"""
import json, sys
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import evaluate
from deep_2048.game import bitboard as bb


@njit
def val(w, l, b):
    return evaluate(w, l, b, b)


rng = np.random.default_rng(0)
boards = []
for _ in range(2000):
    cells = rng.integers(0, 8, 16)
    pos = rng.permutation(16)
    for j, e in enumerate((14, 13, 12, 11, 10, 9, 8)):
        cells[pos[j]] = e
    boards.append(np.uint64(sum(int(c) << (4 * i) for i, c in enumerate(cells))))
for rule, path in zip(("split256", "split512"), sys.argv[1:3]):
    n = NTupleNetwork.load(path)[0]
    got = bb.DOWNGRADE_RULES[n.layout.sharing.downgrade_rule]
    other = "split512" if rule == "split256" else "split256"
    with np.load(path) as d:
        tuples = tuple(tuple(t) for t in json.loads(str(d["tuples"])))
        feats = json.loads(str(d["features"]))
    rebuilt = {r: NTupleNetwork(tuples=tuples, weights=n.weights, **(feats | {"downgrade_rule": r})) for r in (rule, other)}
    same = differ = parts = 0
    for b in boards:
        v = val(n.weights, n.layout, b)
        same += v == val(n.weights, rebuilt[rule].layout, b)
        e = n.layout.sharing
        if bb.downgrade(b, e.downgrade_exponent, e.downgrade_repeat, bb.DOWNGRADE_RULES.index(rule)) != bb.downgrade(b, e.downgrade_exponent, e.downgrade_repeat, bb.DOWNGRADE_RULES.index(other)):
            parts += 1
            differ += v != val(n.weights, rebuilt[other].layout, b)
    print(f"{path}: layout rule {got} (expected {rule}); equal to the {rule} rebuild on {same} of {len(boards)}; "
          f"the rules part on {parts}, where the {other} rebuild's value differs on {differ}")
    assert got == rule and same == len(boards) and differ == parts
print("ok")
