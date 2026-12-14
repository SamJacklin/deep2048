"""Stream E, E3: whether compact whole-board features (geometry.py) say anything the evaluator does not.
E3.3, on e1.py's sample of the network's own greedy games: what the value misses is predicted from the board's lap and
progress alone (the control), then with each family of features added, by ridge regression fitted on four fifths of the
source games and scored on the other fifth, five ways round. Two targets:
    lap      the rewards collected to the end of the lap, plus the value there if the lap is completed, less the value
    game     the rewards collected to the end of the game less the value (much noisier)
E3.4, on e1_rank.py's pairs of moves from one board: whether the difference in features between two competing
afterstates predicts which goes on to do better, beyond the difference in their values.
Features enter as themselves and, for those with at most 17 levels, as one indicator a level. From the repository root:
    uv run python experiments/stream-e/e3.py"""
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "experiments/stream-e")
import geometry
from e1 import CELLS

FOLDS, RIDGE = 5, 10.0


def expand(x, levels=None):
    """Columns standardised, plus indicators for each level of a column with few levels (levels fixed by the caller)."""
    cols, kept = [], levels if levels is not None else []
    for j in range(x.shape[1]):
        cols.append(x[:, j])
        if levels is None:
            u = np.unique(x[:, j])
            kept.append(u if 2 < len(u) <= 17 and (u == np.round(u)).all() else None)
        if kept[j] is not None:
            for u in kept[j][1:]:
                cols.append((x[:, j] == u).astype(float))
    return np.column_stack(cols), kept


def fit_predict(xa, ya, xb):
    mean, sd = xa.mean(0), xa.std(0)
    ok = sd > 1e-9
    a, b = (xa[:, ok] - mean[ok]) / sd[ok], (xb[:, ok] - mean[ok]) / sd[ok]
    coef = np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (ya - ya.mean()))
    return ya.mean() + b @ coef


def held_out(x, y, groups):
    """Predictions for every row from a model fitted without its source game's fold."""
    fold = groups % FOLDS
    out = np.zeros(len(y))
    for f in range(FOLDS):
        out[fold == f] = fit_predict(x[fold != f], y[fold != f], x[fold == f])
    return out


def gain(pred, base, y, groups):
    """Share of the control's held-out squared error removed, ± over source games (jackknife over the folds' games)."""
    d = (y - base) ** 2 - (y - pred) ** 2
    ids = np.unique(groups, return_inverse=True)[1]
    per, tot = np.bincount(ids, d), np.bincount(ids, (y - base) ** 2)
    g = per.sum() / tot.sum()
    se = np.sqrt(len(per) * np.var(per - g * tot, ddof=1)) / tot.sum()
    return g, se


def report(name, x_control, families, y, groups, rows):
    control, _ = expand(x_control)
    base = held_out(control, y, groups)
    flat = np.full(len(y), 0.0)
    for f in range(FOLDS):
        flat[groups % FOLDS == f] = y[groups % FOLDS != f].mean()
    g0, s0 = gain(base, flat, y, groups)
    print(f"| {name} | {rows:,} | {np.sqrt(np.mean((y - flat) ** 2)):,.0f} | {100 * g0:+.2f} ± {100 * s0:.2f}% | " + " | ".join(
        "{:+.2f} ± {:.2f}%".format(*(100 * v for v in gain(held_out(np.column_stack([control, expand(fam)[0]]), y, groups), base, y, groups))) for fam in families) + " |", flush=True)


if __name__ == "__main__":
    z = np.load("experiments/stream-e/data/e1-split512.npz")
    keep = np.flatnonzero(z["cells"] >= 2)[::2]  # from the first 8192 on
    afters, values, game, cells, laps = z["afters"][keep], z["values"][keep].astype(float), z["game"][keep], z["cells"][keep], z["laps"][keep]
    feats = geometry.all_features(afters)
    names = list(geometry.FAMILIES)
    fam = [feats[:, geometry.SLICES[n]] for n in names] + [feats]
    # the rewards to the end of the lap, then the value of the lap's last afterstate if the game goes on to the next lap
    end_return, end_value, reached = z["lap_end_return"][game, laps], z["lap_end_value"][game, laps], z["lap_reached"]
    nxt = np.where(laps < 2, reached[game, np.minimum(laps + 1, 2)], False)
    y_lap = (z["returns"][keep] - end_return) + np.where(nxt, end_value, end_return) - values
    y_game = z["returns"][keep] - values
    inv = feats[:, geometry.SLICES["inventory"]]
    empties, mass, done = feats[:, geometry.NAMES.index("empty cells")], inv[:, 15], inv[:, 16]
    control = np.column_stack([values, cells, empties, mass, done, feats[:, geometry.NAMES.index("largest missing size below the top")], inv[:, :15] @ (2.0 ** np.arange(1, 16))])
    print(f"E3.3: {len(keep):,} afterstates from the first 8192 on, {len(np.unique(game)):,} source games, {feats.shape[1]} features; ridge {RIDGE:g}, {FOLDS} folds by source game")
    print("Control: the value, the cell of the game (lap, 512, full chain), empty cells, small-tile mass, share of the lap done, largest missing size, tile sum.")
    print("| Target and afterstates | n | Root mean square of the target | Control: squared error removed | " + " | ".join(f"Adding {n}" for n in names) + " | Adding all four |")
    print("|---|---:|---:|---:|" + "---:|" * (len(names) + 1))
    for label, y in (("to the end of the lap", y_lap), ("to the end of the game", y_game)):
        report(f"{label}, all", control, fam, y, game, len(y))
        for group, sel in (("lap 1 with an 8192", cells < 4), ("lap 2", (cells >= 4) & (cells < 8)), ("lap 2, full chain", (cells == 5) | (cells == 7)), ("lap 3", cells == 8)):
            report(f"{label}, {group}", control[sel], [f[sel] for f in fam], y[sel], game[sel], int(sel.sum()))

    r = np.load("experiments/stream-e/data/e1-rank.npz")
    f1, f2 = geometry.all_features(r["first"]), geometry.all_features(r["second"])
    dq = (r["r1"] + r["out1"][..., 0].mean(1)) - (r["r2"] + r["out2"][..., 0].mean(1))
    dlap = (r["r1"] + r["out1"][..., 1].mean(1)) - (r["r2"] + r["out2"][..., 1].mean(1))
    dconv = 100 * (r["out1"][..., 2].mean(1) - r["out2"][..., 2].mean(1))
    margin = (r["r1"] + r["v1"]) - (r["r2"] + r["v2"])
    df = f1 - f2
    control = np.column_stack([margin, np.sign(margin) * np.log1p(np.abs(margin)), r["r1"] - r["r2"], r["kind"]])
    fam = [df[:, geometry.SLICES[n]] for n in names] + [df]
    print(f"\nE3.4: {len(dq):,} pairs of competing afterstates (e1_rank.py), first less second; the control is the margin in value, its signed logarithm, the difference in reward and the kind of root")
    print("| Target and roots | n | Root mean square of the target | Control: squared error removed | " + " | ".join(f"Adding {n}" for n in names) + " | Adding all four |")
    print("|---|---:|---:|---:|" + "---:|" * (len(names) + 1))
    for label, y in (("rewards to the end of the game", dq), ("rewards to the end of the lap", dlap), ("making the next largest tile, points", dconv)):
        report(f"{label}, all roots", control, fam, y, r["game"], len(y))
        report(f"{label}, lap 2 roots", control[r["kind"] >= 1], [f[r["kind"] >= 1] for f in fam], y[r["kind"] >= 1], r["game"][r["kind"] >= 1], int((r["kind"] >= 1).sum()))
    # would choosing by the fitted features do better than the network's choice? held-out prediction of dq below zero means "take the second move"
    pred = held_out(np.column_stack([expand(control)[0], expand(df)[0]]), dq, r["game"])
    base = held_out(expand(control)[0], dq, r["game"])
    for name, p in (("control alone", base), ("control and all four families", pred)):
        switch = p < 0
        print(f"  switching to the second move where the held-out model ({name}) predicts it better: {int(switch.sum()):,} of {len(dq):,} roots, "
              f"rewards gained on those {-dq[switch].mean() if switch.any() else 0:+,.0f} ± {dq[switch].std(ddof=1) / np.sqrt(max(switch.sum(), 1)) if switch.sum() > 1 else 0:,.0f} a root")
