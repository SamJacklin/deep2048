"""Stream L's screens of a correction to frozen P7 (L3): paired games from natural gate arrivals, each arm from the
arrival's own board, score and generator state. From the repository root:
    uv run python experiments/stream-l/evaluate.py parity
    uv run python experiments/stream-l/evaluate.py screen ARM [--block development|second] [--finish split512 p7]
    uv run python experiments/stream-l/evaluate.py chain ARM
    uv run python experiments/stream-l/evaluate.py report
ARM is P7 (frozen, uncorrected), Split512 (the reference late network) or a correction's name (A-10000).
    parity  a table of zeros against unmodified P7 on gate arrivals, chain512 boards and the 45 rare positions
    screen  the arm from every arrival of a block to its first 32768 or its end; with --finish, each first 32768
            carried to the end of the game by the named finishers (split512: the diagnostic player, the common
            finisher; p7: the compact player, P7's own play after the tile)
    chain   the arm from the 3,129 live chain512 boards to the first 32768, the rare positions among them
    report  every screen on disk against P7 and Split512, the viability and advance rules, to data/l3.json"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "experiments/stream-l")
import common  # noqa: E402
import features  # noqa: E402
import residual as R  # noqa: E402

DEVELOPMENT = 512
CHAIN = "experiments/paired-games/games/arrivals-chain512-split512-d3-4000-from300000.pkl"
CHAIN_RESULTS = {"P7": "experiments/stream-j/data/screen-chain512-p7-6400000.npy", "Split512": "experiments/paired-games/games/chain512-split512-beta0-boundary-to32-d3-4000-from300000.npy"}
CHAIN_FIRST = 300_000
RARE = [14, 13, 12, 11, 9, 10] + [0] * 10
VIABLE_CONVERSION, VIABLE_SE = -0.03, -2.0


def arrivals(block):
    """A block's gate arrivals in seed order, the development block's first 512: (seed, score, board, state)."""
    games = pickle.load(open(common.DATA + f"natural-{block}.pkl", "rb"))["games"]
    found = [(s, games[s][0], games[s][1], games[s][3]) for s in sorted(games) if games[s][1] != 0]
    return found[:DEVELOPMENT] if block == "development" else found


def chain_boards():
    """The live chain512 boards in seed order: (seed, score, board, state)."""
    games = pickle.load(open(CHAIN, "rb"))["games"]
    return [(s, g[0], g[2], g[4]) for s, g in sorted(games.items()) if g[2] != 0]


def is_rare(board):
    cells, _ = features.canonical(board)
    return [e if e >= 9 else 0 for e in cells] == RARE


def arm_of(nets, name):
    """(late network, table or None, a key that names what plays)."""
    if name == "P7":
        return nets.p7, None, common.CHECKPOINTS["p7"][1]
    if name == "Split512":
        return nets.split512, None, common.CHECKPOINTS["split512"][1]
    table = R.load(name)
    return nets.p7, table, (common.CHECKPOINTS["p7"][1], R.table_sha(table))


def to32(nets, late, table, start):
    seed, score, board, state = start
    return R.play(nets, late, late, table, board, score, common.restored(state), full=False)


def run(nets, name, label, starts, pool):
    """The arm from every start to its first 32768 or its end, in resumable shards: {seed: record}."""
    late, table, key = arm_of(nets, name)
    by_seed, began = {s[0]: s for s in starts}, time.perf_counter()

    def tell(out):
        hits = sum(r["first32"] is not None for r in out.values())
        print(f"[{label} {name}] {len(out):,} of {len(starts):,} in {time.perf_counter() - began:,.0f} s: {hits:,} make the 32768 ({hits / len(out):.1%}), mean score there or at the end {np.mean([r['to32'][0] for r in out.values()]):,.0f}", flush=True)

    return common.sharded(f"l3-{label}-{name}", list(by_seed), ("to32", label, key), lambda s: to32(nets, late, table, by_seed[s]), pool, size=128, tell=tell)


def finished(nets, name, block, finisher, records, pool):
    """Each first 32768 of a screen carried to the end by a finisher: {seed: (score, tile, board, moves, why)}."""
    network, began = getattr(nets, finisher), time.perf_counter()
    seeds = [s for s, r in records.items() if r["first32"] is not None]

    def tell(out):
        print(f"[{block} {name} + {finisher}] {len(out):,} of {len(seeds):,} finished in {time.perf_counter() - began:,.0f} s: mean final score {np.mean([e[0] for e in out.values()]):,.0f}", flush=True)

    return common.sharded(f"l3-{block}-{name}-finish-{finisher}", seeds, ("finish", block, arm_of(nets, name)[2], common.CHECKPOINTS[finisher][1]), lambda s: R.finish(nets, network, records[s]["first32"]), pool, size=64, tell=tell)


def screen(nets, name, block, finishers, pool):
    path = common.DATA + f"l3-screen-{block}-{name}.pkl"
    saved = pickle.load(open(path, "rb")) if os.path.exists(path) else {"finish": {}}
    records = run(nets, name, block, arrivals(block), pool)
    saved.update(arm=name, block=block, to32=records)
    for finisher in finishers:
        saved["finish"][finisher] = finished(nets, name, block, finisher, records, pool)
    common.write(path, saved)


def chain(nets, name, pool):
    records = run(nets, name, "chain512", chain_boards(), pool)
    common.write(common.DATA + f"l3-chain512-{name}.pkl", {"arm": name, "to32": {s: r["to32"][:2] for s, r in records.items()}})


def same(a, b):
    return a["to32"] == b["to32"] and (a["first32"] is None) == (b["first32"] is None)


def parity(nets, pool):
    """A table of zeros must leave P7 move for move as it was: the same score, board and move count at the first
    32768 or the end, from gate arrivals, chain512 boards and the rare positions."""
    zeros, out = R.new_table(), {}
    gate = arrivals("development")[:128]
    plain = list(pool.map(lambda s: to32(nets, nets.p7, None, s), gate))
    zeroed = list(pool.map(lambda s: to32(nets, nets.p7, zeros, s), gate))
    out["gate arrivals"] = {"starts": len(gate), "equal": sum(same(a, b) for a, b in zip(plain, zeroed)), "corrected_searches": sum(r["eligible"] for r in zeroed), "against": "the uncorrected search (dual.py) from the same arrivals"}
    boards, saved = chain_boards(), np.load(CHAIN_RESULTS["P7"])
    rare = [b for b in boards if is_rare(b[2])]
    for label, starts in (("chain512", boards[:128]), ("rare positions", rare)):
        zeroed = list(pool.map(lambda s: to32(nets, nets.p7, zeros, s), starts))
        equal = sum(r["to32"][:2] == tuple(int(v) for v in saved[s[0] - CHAIN_FIRST]) for r, s in zip(zeroed, starts))
        out[label] = {"starts": len(starts), "equal": equal, "corrected_searches": sum(r["eligible"] for r in zeroed), "hits": sum(r["first32"] is not None for r in zeroed), "against": "Stream J's saved P7 results (score and largest tile)"}
    for label, row in out.items():
        print(f"[parity] {label}: {row['equal']} of {row['starts']} equal with a table of zeros, over {row['corrected_searches']:,} corrected searches", flush=True)
    assert all(row["equal"] == row["starts"] for row in out.values()), "a table of zeros changed P7's play"
    json.dump(out, open(common.DATA + "l3-parity.json", "w"), indent=1)


def paired(a, b):
    """Mean of a - b over the same arrivals with its standard error and 95% interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "se": float(se), "low": float(d.mean() - 1.96 * se), "high": float(d.mean() + 1.96 * se)}


def columns(saved):
    """A screen as arrays over its arrivals in seed order: hit, score at the first 32768 or the end, and the final
    score under each finisher it has."""
    seeds = sorted(saved["to32"])
    out = {"seeds": seeds, "hit": np.array([saved["to32"][s]["first32"] is not None for s in seeds], float), "to32": np.array([saved["to32"][s]["to32"][0] for s in seeds], float)}
    for finisher, ends in saved["finish"].items():
        if all(s in ends for s in seeds if saved["to32"][s]["first32"] is not None):
            out[finisher] = np.array([ends[s][0] if s in ends else saved["to32"][s]["to32"][0] for s in seeds], float)
    return out


def report():
    screens = {}
    for path in sorted(glob.glob(common.DATA + "l3-screen-*.pkl")):
        saved = pickle.load(open(path, "rb"))
        screens.setdefault(saved["block"], {})[saved["arm"]] = columns(saved)
    out = {"rules": {"viable": "conversion no more than 3 points below P7's and score at the first 32768 or the end no more than 2 standard errors below", "advance": "conversion and final score above P7's in both blocks and final score not below Split512's"}, "blocks": {}}
    for block, arms in screens.items():
        rows, p7, split = {}, arms.get("P7"), arms.get("Split512")
        for name, c in arms.items():
            row = {"arrivals": len(c["seeds"]), "conversion": float(c["hit"].mean()), "score_to_first_32768_or_end": float(c["to32"].mean()), "final": {f: float(c[f].mean()) for f in ("split512", "p7") if f in c}}
            for other, label in ((p7, "minus P7"), (split, "minus Split512")):
                if other is None or other is c or other["seeds"] != c["seeds"]:
                    continue
                row[label] = {"conversion": paired(c["hit"], other["hit"]), "score_to_first_32768_or_end": paired(c["to32"], other["to32"])}
                for mine, theirs, tag in (("split512", "split512", "final, both finished by Split512"), ("p7", "p7", "final, both finished by P7"), ("p7", "split512", "final, this arm finished by P7 and the other by Split512")):
                    if mine in c and theirs in other and not (label == "minus P7" and mine != theirs):
                        row[label][tag] = paired(c[mine], other[theirs])
            if "minus P7" in row and name != "Split512":
                d = row["minus P7"]
                row["viable"] = bool(d["conversion"]["mean"] >= VIABLE_CONVERSION and d["score_to_first_32768_or_end"]["mean"] >= VIABLE_SE * d["score_to_first_32768_or_end"]["se"])
            rows[name] = row
        out["blocks"][block] = rows
        print(f"\n{block}: {len(next(iter(arms.values()))['seeds'])} gate arrivals")
        print(f"{'arm':<12}{'conversion':>11}{'to 32768/end':>14}{'+Split512':>11}{'+P7':>10}{'conv − P7 [95% CI]':>28}{'score − P7 [95% CI]':>32}{'viable':>8}")
        for name, row in rows.items():
            d = row.get("minus P7")
            conv = f"{d['conversion']['mean']:+.1%} [{d['conversion']['low']:+.1%}, {d['conversion']['high']:+.1%}]" if d else ""
            score = f"{d['score_to_first_32768_or_end']['mean']:+,.0f} [{d['score_to_first_32768_or_end']['low']:+,.0f}, {d['score_to_first_32768_or_end']['high']:+,.0f}]" if d else ""
            final = [f"{row['final'][f]:,.0f}" if f in row["final"] else "" for f in ("split512", "p7")]
            print(f"{name:<12}{row['conversion']:>11.1%}{row['score_to_first_32768_or_end']:>14,.0f}{final[0]:>11}{final[1]:>10}{conv:>28}{score:>32}{str(row.get('viable', '')):>8}")
    chains = {}
    live = chain_boards()
    rare = {b[0] for b in live if is_rare(b[2])}
    for name, path in CHAIN_RESULTS.items():
        rows = np.load(path)
        chains[name] = {b[0]: (int(rows[b[0] - CHAIN_FIRST][0]), int(rows[b[0] - CHAIN_FIRST][1])) for b in live}
    for path in sorted(glob.glob(common.DATA + "l3-chain512-*.pkl")):
        saved = pickle.load(open(path, "rb"))
        chains[saved["arm"]] = saved["to32"]
    out["chain512"] = {}
    print(f"\nchain512: {len(live):,} live boards, {len(rare)} rare positions")
    for name, results in chains.items():
        hit = np.array([results[b[0]][1] >= 32768 for b in live], float)
        row = {"conversion": float(hit.mean()), "score": float(np.mean([results[b[0]][0] for b in live])), "rare_hits": int(sum(results[s][1] >= 32768 for s in rare)), "rare": len(rare)}
        if name != "P7":
            row["conversion minus P7"] = paired(hit, np.array([chains["P7"][b[0]][1] >= 32768 for b in live], float))
        out["chain512"][name] = row
        print(f"{name:<12} conversion {row['conversion']:.1%}, mean score {row['score']:,.0f}, rare positions {row['rare_hits']} of {row['rare']}")
    json.dump(out, open(common.DATA + "l3.json", "w"), indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("parity", "screen", "chain", "report"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--block", default="development", choices=("development", "second"))
    parser.add_argument("--finish", nargs="*", default=[], choices=("split512", "p7"))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.command == "report":
        report()
        raise SystemExit
    nets = common.load("main", "split512", "p7")
    R.play(nets, nets.p7, nets.p7, R.new_table(), common.DEAD_BOARD, 0, common.stream(0))  # compiled before the threads start
    with ThreadPoolExecutor(args.workers) as pool:
        if args.command == "parity":
            parity(nets, pool)
        elif args.command == "screen":
            screen(nets, args.arm, args.block, args.finish, pool)
        else:
            chain(nets, args.arm, pool)
