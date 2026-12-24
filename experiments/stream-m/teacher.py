"""Stream M's teachers: the replay table of Stream L's arm B at 10,000 continuations, solved two ways on one graph.
From the repository root:
    uv run python experiments/stream-m/teacher.py
Rebuilds L's second-round state set with L's own functions, checks it against every figure L recorded, and writes
the graph and both tables to data/graph/ (not committed) and their facts to data/teacher.json.
    M48     L's 48 synchronous backups from P7's values
    Mexact  the same backup taken once a state in descending tile mass: every edge inside the set adds the 2 or 4 of
            its spawn, so a state's children are final before it is read"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
import residual as R  # noqa: E402
import train as T  # noqa: E402

DATA = "experiments/stream-m/data/"
GRAPH = DATA + "graph/"
L_FACTS = common.DATA + "residual-B-10000.json"
HALF, ROOM, HELD_REPLICATES = 5_000, 1_200, 4
ROUND = ("states", "spawns_with_a_move_inside", "moves_inside_the_set", "sweeps", "last_change", "mean_shift", "rms_shift")
ARRAYS = ("states", "offsets", "probability", "fixed", "child", "reward", "base", "rest", "m48", "mexact")


def masses(states):
    """Each board's sum of real tile faces."""
    total = np.zeros(len(states), np.int64)
    for i in range(16):
        exponent = ((states >> np.uint64(4 * i)) & np.uint64(15)).astype(np.int64)
        total += np.where(exponent > 0, 1 << exponent, 0)
    return total


def graph_of(nets, pool, states):
    """L's backup graph over a sorted set of afterstates, by L's own count and build."""
    n, spans, wp, lp = len(states), T.spans_of(pool, len(states)), nets.p7.weights, nets.p7.layout
    live = np.zeros(n, np.int64)
    list(pool.map(lambda span: T.count(states, span[0], span[1], live), spans))
    offsets = np.concatenate([[0], np.cumsum(live)]).astype(np.int64)
    rows = int(offsets[-1])
    g = {"states": states, "offsets": offsets, "probability": np.zeros(rows, np.float32), "fixed": np.zeros(rows, np.float32), "child": np.full((rows, 4), -1, np.int32),
         "reward": np.zeros((rows, 4), np.float32), "base": np.zeros(n), "rest": np.zeros(n)}
    anchor = np.zeros(n, np.uint64)
    list(pool.map(lambda span: T.build(wp, lp, states, offsets, span[0], span[1], g["probability"], g["fixed"], g["child"], g["reward"], g["base"], g["rest"], anchor), spans))
    return g


def backup(g, pool, values):
    """One synchronous backup by L's sweep: (new values, largest change)."""
    updated = np.zeros(len(values))
    changes = pool.map(lambda span: T.sweep(values, updated, g["offsets"], span[0], span[1], g["probability"], g["fixed"], g["child"], g["reward"], g["rest"]), T.spans_of(pool, len(values)))
    return updated, max(changes)


def swept(g, pool, sweeps=T.SWEEPS):
    values, change = g["base"], np.inf
    for _ in range(sweeps):
        values, change = backup(g, pool, values)
    return values, change


@njit(nogil=True)
def _in_order(order, values, offsets, probability, fixed, child, reward, rest):
    for s in order:
        T.sweep(values, values, offsets, s, s + 1, probability, fixed, child, reward, rest)


def solved(g):
    """The fixed point of L's backup on the graph, one state at a time from the largest mass down."""
    mass, parent = masses(g["states"]), np.repeat(np.arange(len(g["states"])), np.diff(g["offsets"]))
    for k in range(4):
        inside = g["child"][:, k] >= 0
        added = mass[g["child"][inside, k]] - mass[parent[inside]]
        assert np.isin(added, (2, 4)).all(), "an edge inside the set does not add one spawn's mass"
    values = np.full(len(mass), np.nan)
    _in_order(np.argsort(-mass, kind="stable"), values, g["offsets"], g["probability"], g["fixed"], g["child"], g["reward"], g["rest"])
    assert not np.isnan(values).any()
    return values


def second_round_states(nets, pool, facts):
    """The states L's second round was swept on: 5,000 greedy continuations under P7, the first round's correction
    fitted again, 5,000 more under it, and the union."""
    starts, held = T.arrivals("training"), T.arrivals("held-out")
    assert (len(starts), len(held)) == (facts["training_arrivals"], facts["held_out_arrivals"])

    def replicates(half):
        return [(starts[c % len(starts)], c // len(starts)) for c in range(half * HALF, (half + 1) * HALF)]

    log, wanted = {}, facts["rounds"][0]
    first, hits = T.collected(nets, None, starts, replicates(0), HALF * ROOM)
    held_states, _ = T.collected(nets, None, held, [(h, r) for h in held for r in range(HELD_REPLICATES)], len(held) * HELD_REPLICATES * ROOM)
    base, values, anchor = T.replayed(nets, pool, first, log)
    held_base, held_values, _ = T.replayed(nets, pool, held_states, {})
    anchors = np.setdiff1d(np.unique(anchor[anchor != 0]), first)
    table = T.fitted(pool, np.concatenate([first, anchors]), np.concatenate([values - base, np.zeros(len(anchors))]), held_states, held_values - held_base, log)
    log.update(greedy_hit_rate=hits / HALF, anchors=len(anchors), held_out_states=len(held_states))
    different = [k for k in log if log[k] != wanted[k]]
    assert not different, f"round 1 is not L's: {different}"
    print(f"[teacher] round 1 rebuilt: {len(first):,} afterstates and the fitted correction, all {len(log)} recorded figures equal", flush=True)
    second, hits = T.collected(nets, table, starts, replicates(1), HALF * ROOM)
    assert hits / HALF == facts["rounds"][1]["greedy_hit_rate"]
    return np.union1d(first, second)


def load():
    """The cached graph and tables, checked against the committed facts."""
    facts = json.load(open(DATA + "teacher.json"))
    g = {name: np.load(GRAPH + name + ".npy") for name in ARRAYS}
    for name in ("states", "m48", "mexact"):
        if R.table_sha(g[name]) != facts["sha256"][name]:
            raise SystemExit(f"{GRAPH}{name}.npy is not the array data/teacher.json describes: run teacher.py again")
    return g


def main():
    began, facts, nets = time.perf_counter(), json.load(open(L_FACTS)), common.load("p7")
    assert facts["base"] == list(common.CHECKPOINTS["p7"]) and facts["version"] == R.VERSION
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        states = second_round_states(nets, pool, facts)
        g = graph_of(nets, pool, states)
        g["m48"], change = swept(g, pool)
        shift, wanted = g["m48"] - g["base"], facts["rounds"][1]
        found = dict(zip(ROUND, (len(states), len(g["fixed"]), int((g["child"] >= 0).sum()), T.SWEEPS, float(change), float(shift.mean()), float(np.sqrt((shift**2).mean())))))
        different = [k for k in ROUND if found[k] != wanted[k]]
        assert not different, f"round 2 is not L's: {different}"
        print(f"[teacher] round 2 rebuilt: {len(states):,} afterstates, {found['moves_inside_the_set']:,} moves inside the set, last of 48 changes {change:,.2f}: all {len(ROUND)} recorded figures equal", flush=True)
        solving = time.perf_counter()
        g["mexact"] = solved(g)
        solving = time.perf_counter() - solving
        _, residual = backup(g, pool, g["mexact"])
    gap = np.abs(g["mexact"] - g["m48"])
    os.makedirs(GRAPH, exist_ok=True)
    for name in ARRAYS:
        np.save(GRAPH + name + ".npy", g[name])
    exact_shift = g["mexact"] - g["base"]
    out = {"graph": found, "mexact_seconds": round(solving, 2), "mexact_residual_after_one_l_backup": float(residual),
           "abs_mexact_minus_m48": {"median": float(np.median(gap)), "p99": float(np.percentile(gap, 99)), "max": float(gap.max()), "mean": float(gap.mean()), "states_that_differ": int((gap > 0).sum()), "states_differing_by_over_1": int((gap > 1).sum())},
           "mexact_minus_p7": {"mean": float(exact_shift.mean()), "rms": float(np.sqrt((exact_shift**2).mean()))}, "identical": bool(np.array_equal(g["m48"], g["mexact"])),
           "sha256": {name: R.table_sha(g[name]) for name in ("states", "m48", "mexact")}, "seconds": round(time.perf_counter() - began)}
    json.dump(out, open(DATA + "teacher.json", "w"), indent=1)
    print(f"[teacher] Mexact in {solving:.2f} s: one L backup changes it by at most {residual:g}; |Mexact - M48| median {out['abs_mexact_minus_m48']['median']:,.2f}, p99 {out['abs_mexact_minus_m48']['p99']:,.0f}, "
          f"max {gap.max():,.0f}, over 1 point in {out['abs_mexact_minus_m48']['states_differing_by_over_1']:,} states; {out['seconds']} s in all", flush=True)


if __name__ == "__main__":
    main()
