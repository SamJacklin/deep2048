"""Score more networks against the played-out games calibrate.py saved, without playing any more: for each NET, the
same rows calibrate.py prints for spawned boards and for a root's moves, and the error its spawn values carry that is
unrelated to the truth (the predicted spread times sqrt(1 - correlation squared)). From the repository root:
    uv run python experiments/search/calibrate_score.py SAVED.npz NAME=NET.npz [NAME=NET.npz ...]"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path[:0] = [".", "experiments/search"]
from calibrate import W, compare, predict
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import with_repeated_halving

if __name__ == "__main__":
    d, pool = np.load(sys.argv[1]), ThreadPoolExecutor(8)
    roots, states, chance = d["roots"], d["states"], d["chance"]
    worth = d["gained"] + W * d["made"]
    move_true = d["rewards"][:, :, None] + (chance[:, :, :, None] * worth).sum(2)
    r_m, a_m = np.nonzero(~np.isnan(d["rewards"]))
    r_s, a_s, k_s = np.nonzero((chance > 0) & (states != 0))
    print("| Network | Spawns: predicted spread | true | slope | correlation | error unrelated to truth | Moves, no search: slope | Moves, depth 3: slope |\n|---|---|---|---|---|---|---|---|")
    for spec in sys.argv[2:]:
        name, path = spec.split("=")
        net = NTupleNetwork.load(path)[0]
        w, lay = net.weights, with_repeated_halving(net.layout) if net.downgrade_tile and net.downgrade_rule == "gap" else net.layout
        q1, q3, u = (np.array(x) for x in zip(*pool.map(lambda i: predict(w, lay, roots[i], states[i]), range(len(roots)))))
        sp, st, slope, corr = compare(u[r_s, a_s, k_s], worth[r_s, a_s, k_s], chance[r_s, a_s, k_s], 4 * r_s + a_s)
        moves = [compare(q[r_m, a_m], move_true[r_m, a_m], np.ones(len(r_m)), r_m)[2] for q in (q1, q3)]
        print(f"| {name} | {sp:,.0f} | {st:,.0f} | {slope:.2f} | {corr:.2f} | {sp * (1 - min(corr, 1) ** 2) ** .5:,.0f} | {moves[0]:.2f} | {moves[1]:.2f} |", flush=True)
        del net, w
