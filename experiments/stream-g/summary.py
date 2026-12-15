"""Stream G: training summary per arm from the run's own logs (category_history.csv, training_history.csv, manifest).
    uv run python experiments/stream-g/summary.py [--visitation N]
Per arm and 100,000-game block: games, environment transitions and mean rewards after the start by category (0 ordinary,
1 synthetic late start, 2 genuine quarter restart), realised start shares, ordinary games' 16384 and 32768 rates,
quarter pool occupancy, additions and turnover, and session wall/CPU/peak memory. With --visitation, the share of the
288,832,981 weights that are not zero in games_N.npz (feature visitation)."""
import csv, json, sys
import numpy as np

ARMS = ["control", "late40", "quarter20"]
NAMES = {0: "ordinary", 1: "synthetic", 2: "quarter"}
for arm in ARMS:
    d = f"experiments/stream-g-split512-{arm}-42"
    try:
        rows = list(csv.DictReader(open(f"{d}/category_history.csv")))
    except FileNotFoundError:
        continue
    m = json.load(open(f"{d}/manifest.json"))
    print(f"\n## {arm}")
    print("| Games | Category | Games | Share | Transitions | Share of transitions | Mean rewards after start | Moves a game | Reach 16384 | Reach 32768 | Pool end | Pool added | Evicted |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    games = np.array([int(r["games"]) for r in rows]); cat = np.array([int(r["category"]) for r in rows])
    for hi in range(100000, games.max() + 1, 100000):
        blk = (games > hi - 100000) & (games <= hi)
        n_all = sum(int(r["n"]) for r, b in zip(rows, blk) if b)
        mv_all = sum(int(r["moves"]) for r, b in zip(rows, blk) if b)
        for c in sorted(set(cat[blk])):
            sel = [r for r, b in zip(rows, blk) if b and int(r["category"]) == c]
            n = sum(int(r["n"]) for r in sel); mv = sum(int(r["moves"]) for r in sel); sc = sum(int(r["score_sum"]) for r in sel)
            r16 = sum(int(r["reach_16384"]) for r in sel); r32 = sum(int(r["reach_32768"]) for r in sel)
            pool = sel[-1]["pool_size"]; added = sum(int(r["pool_added"] or 0) for r in sel); ev = sum(int(r["pool_evicted"] or 0) for r in sel)
            pool_s = f"{pool} | {added:,} | {ev:,}" if c == 2 else "| |"
            print(f"| {hi:,} | {NAMES[c]} | {n:,} | {n / n_all:.1%} | {mv / 1e6:,.1f}M | {mv / mv_all:.1%} | {sc / max(n, 1):,.0f} | {mv / max(n, 1):,.0f} | "
                  f"{r16 / max(n, 1):.1%} | {r32 / max(n, 1):.1%} | {pool_s} |")
    print("| Session | Games | Transitions | Wall | CPU s | Peak GB | Commit (dirty) |")
    print("|---|---|---:|---|---:|---:|---|")
    from datetime import datetime
    for s in [s for s in m["sessions"] if s.get("finished_at")]:
        w = (datetime.fromisoformat(s["finished_at"].rstrip("Z")) - datetime.fromisoformat(s["started_at"].rstrip("Z"))).total_seconds() if s.get("finished_at") else float("nan")
        print(f"| {s['started_with']['games_played']:,}-{(s.get('finished_with') or {}).get('games_played', 0):,} | | "
              f"{((s.get('finished_with') or {}).get('moves_played', 0) - s['started_with']['moves_played']) / 1e6:,.0f}M | {w / 60:.1f} min | "
              f"{s.get('cpu_seconds') or 0:,.0f} | {s.get('peak_memory_gb') or 0:.2f} | {s['environment']['git_commit'][:7]} ({s['environment']['git_dirty']}) |")
    if "--visitation" in sys.argv:
        n = int(sys.argv[sys.argv.index("--visitation") + 1])
        w = np.load(f"checkpoints/ntuple/stream-g-split512-{arm}-42/games_{n}.npz")["weights"]
        print(f"visitation at {n:,}: {np.count_nonzero(w):,} of {w.size:,} weights not zero ({np.count_nonzero(w) / w.size:.2%})")
