"""Stream B8: each policy against the reference on the same arrivals, game for game.
    uv run python experiments/stream-b8/analyze.py NAME [NAME ...]      (NAME: chain, chain512, ...)
Conversion = makes the first 32768. Paired se = sd of the per-game difference / sqrt(n). Up to the first override a
policy's game is the reference's move for move (same tile generator, same moves), so the games with an override are
chosen by information available before it: the difference on those games alone is a fair estimate of the effect of
having (at least) one override, and is reported beside the all-games figure."""
import sys
import numpy as np

for name in sys.argv[1:]:
    ref = np.load(f"experiments/stream-b8/games/{name}-ref.npz")
    m = ref["arrived"]
    rc, rs = ref["tile"][m] >= 32768, ref["score"][m]
    print(f"\n## {name}: {m.sum():,} arrivals; reference makes the 32768 {rc.mean():.1%}, mean score {rs.mean():,.0f}, "
          f"moves to the stop {ref['moves'][m].mean():.0f}")
    print("| Policy | P | Makes 32768 | Difference (points ± se) | Score difference (± se) | Eligible a game | Overrides a game | Games with an override | "
          "Difference on those games (points; score) | First override: median move (share of reference's moves) | Overrides with a real 512 | Wall s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pol in ("once", "sparse", "all"):
        try:
            x = np.load(f"experiments/stream-b8/games/{name}-{pol}.npz")
        except FileNotFoundError:
            continue
        assert (x["seeds"] == ref["seeds"]).all()
        c, s = x["tile"][m] >= 32768, x["score"][m]
        dc, ds = c.astype(float) - rc, s - rs
        o = x["overrides"][m]
        h = o > 0
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        log = x["log"][m]
        first = log[h, 0, 0]
        share = first / np.maximum(ref["moves"][m][h], 1)
        k = np.minimum(o, log.shape[1]).astype(int)
        with512 = np.concatenate([log[i, :k[i], 2] for i in range(len(k))]) if k.sum() else np.array([0])
        print(f"| {pol} | {float(x['p']):g} | {c.mean():.1%} | {100 * dc.mean():+.2f} ± {100 * se(dc):.2f} | {ds.mean():+,.0f} ± {se(ds):,.0f} | "
              f"{x['eligible'][m].mean():.1f} | {o.mean():.2f} | {h.mean():.1%} | "
              f"{100 * dc[h].mean():+.2f} ± {100 * se(dc[h]):.2f}; {ds[h].mean():+,.0f} ± {se(ds[h]):,.0f} | "
              f"{np.median(first):.0f} ({np.median(share):.0%}) | {with512.mean():.0%} | {float(x['wall']):,.0f} |")
        if pol == "once":
            # by where the single override fell
            print(f"\n  once, by the first override's position (share of the reference's moves to its stop): ", end="")
            for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 10)):
                sel = (share >= lo) & (share < hi)
                if sel.sum() > 20:
                    print(f"{lo:.0%}-{hi if hi < 10 else 1:.0%}: {sel.sum()} games {100 * dc[h][sel].mean():+.1f} ± {100 * se(dc[h][sel]):.1f} pts; ", end="")
            print("\n  once, by whether a real 512 was on the board at the override: " + "; ".join(
                f"{'512' if v else 'no 512'}: {np.sum(log[h, 0, 2] == v)} games {100 * dc[h][log[h, 0, 2] == v].mean():+.1f} ± {100 * se(dc[h][log[h, 0, 2] == v]):.1f} pts"
                for v in (1, 0) if np.sum(log[h, 0, 2] == v) > 20) + "\n")
    print(f"  overrides per game (sparse): " + (", ".join(f"{v}: {n}" for v, n in zip(*np.unique(np.load(f'experiments/stream-b8/games/{name}-sparse.npz')['overrides'][m].astype(int), return_counts=True)))))
