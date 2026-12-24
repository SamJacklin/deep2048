"""Stream L's gates (L1): at the first move where Split64 and Split512 part inside the window, choose once between
K0 (Split512 for the rest of the window) and K1 (Split64 for the rest of it). Stream K's paired games give each
choice's outcome exactly, so a gate is scored on them with no new play. Needs no checkpoint. From the repository root:
    uv run python experiments/stream-l/gates.py
Reads data/decisions.npz and outcomes.npz (dataset.py), writes data/l1.json, data/l1_predictions.npz and prints the
tables of L1_REPORT.md.

A gate's gain is the mean over every quarter arrival of (uses K1) x (K1's final score - K0's): an arrival with no
disagreement, or one the gate leaves with K0, counts zero. Models are fitted to that score difference on the
disagreement rows of the training games only and choose K1 where they predict more than zero."""
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, "experiments/stream-l")
import features as F  # noqa: E402

DATA = "experiments/stream-l/data/"
VERSION = "stream-l/v1"
OUTER, INNER, BOOTSTRAP, BINS = 5, 4, 2_000, 32
ALPHAS, DEPTHS, SETS = (1.0, 100.0, 10_000.0), (2, 3), (1, 2, 3)
TREES, RATE, LEAF = 100, 0.05, 100


def fold_of(group, salt, folds):
    """A group's fold, from its canonical board alone: the same whatever the order or the other rows."""
    return int.from_bytes(hashlib.sha256(f"{VERSION}/{salt}/{int(group)}".encode()).digest()[:8], "big") % folds


def unit(key):
    """A deterministic uniform number in [0, 1) for a key."""
    return int.from_bytes(hashlib.sha256(f"{VERSION}/{key}".encode()).digest()[:8], "big") / 2**64


class Ridge:
    """Least squares on columns standardised by the training rows, with alpha times the squared weights added to the
    unnormalised sum of squared errors; the intercept is not shrunk."""

    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean, self.scale = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        Z = (X - self.mean) / self.scale
        self.bias = y.mean()
        self.weights = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (y - self.bias))
        return self

    def predict(self, X):
        return self.bias + ((X - self.mean) / self.scale) @ self.weights


class Boosting:
    """Gradient boosting with squared loss: TREES trees of a fixed depth, each fitted to the residual on columns cut
    into quantile bins of the training rows, every leaf holding at least LEAF rows."""

    def __init__(self, depth):
        self.depth = depth

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j], side="right") for j in range(X.shape[1])], 1)

    def fit(self, X, y):
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, BINS + 1)[1:-1])) for j in range(X.shape[1])]
        B, self.bias, self.trees = self._bin(X), y.mean(), []
        residual = y - self.bias
        for _ in range(TREES):
            tree = self._tree(B, residual)
            residual = residual - RATE * self._apply(tree, B)
            self.trees.append(tree)
        return self

    def _tree(self, B, residual):
        """A tree as {node: (column, bin, left, right) or leaf value}, grown level by level."""
        tree, node_of, frontier, new = {}, np.zeros(len(residual), int), [0], 1
        for _ in range(self.depth):
            grown = []
            for node in frontier:
                rows = np.flatnonzero(node_of == node)
                best, total, n = None, residual[rows].sum(), len(rows)
                for j in range(B.shape[1]):
                    sums = np.cumsum(np.bincount(B[rows, j], weights=residual[rows], minlength=BINS))[:-1]
                    counts = np.cumsum(np.bincount(B[rows, j], minlength=BINS))[:-1]
                    ok = (counts >= LEAF) & (n - counts >= LEAF)
                    if ok.any():
                        gain = np.where(ok, sums**2 / np.maximum(counts, 1) + (total - sums) ** 2 / np.maximum(n - counts, 1), -np.inf)
                        k = int(gain.argmax())
                        if best is None or gain[k] > best[0]:
                            best = (gain[k], j, k)
                if best is None or best[0] <= total**2 / n + 1e-9:
                    tree[node] = residual[rows].mean() if n else 0.0
                    continue
                tree[node] = (best[1], best[2], new, new + 1)
                node_of[rows[B[rows, best[1]] > best[2]]] = new + 1
                node_of[rows[B[rows, best[1]] <= best[2]]] = new
                grown += [new, new + 1]
                new += 2
            frontier = grown
        for node in frontier:
            rows = node_of == node
            tree[node] = residual[rows].mean() if rows.any() else 0.0
        return tree

    @staticmethod
    def _apply(tree, B):
        out, node_of = np.zeros(len(B)), np.zeros(len(B), int)
        pending = [0]
        while pending:
            node = pending.pop()
            rows = np.flatnonzero(node_of == node)
            if isinstance(tree[node], tuple):
                j, k, left, right = tree[node]
                node_of[rows[B[rows, j] <= k]], node_of[rows[B[rows, j] > k]] = left, right
                pending += [left, right]
            else:
                out[rows] = tree[node]
        return out

    def predict(self, X):
        B = self._bin(X)
        return self.bias + RATE * sum(self._apply(tree, B) for tree in self.trees)


FAMILIES = {"ridge": [(s, a) for s in SETS for a in sorted(ALPHAS, reverse=True)], "boosting": [(s, d) for s in SETS for d in DEPTHS]}


def make(family, setting):
    return Ridge(setting[1]) if family == "ridge" else Boosting(setting[1])


def choose(family, X, y, groups, sets):
    """The family's setting with the best policy gain on the training rows, each predicted by a model that did not
    see its group. Ties go to the simpler setting (the earlier in FAMILIES)."""
    folds = np.array([fold_of(g, "inner", INNER) for g in groups])
    best = None
    for setting in FAMILIES[family]:
        columns, predicted = sets[setting[0]], np.zeros(len(y))
        for k in range(INNER):
            held = folds == k
            if held.any():
                predicted[held] = make(family, setting).fit(X[~held][:, columns], y[~held]).predict(X[held][:, columns])
        gain = float(((predicted > 0) * y).mean())
        if best is None or gain > best[0]:
            best = (gain, setting)
    return best[1], best[0]


def fit_predict(family, X, y, groups, sets, train, test):
    """A family chosen and fitted on the training rows, and its predictions for the test rows."""
    setting, inner_gain = choose(family, X[train], y[train], groups[train], sets)
    model = make(family, setting).fit(X[train][:, sets[setting[0]]], y[train])
    return model.predict(X[test][:, sets[setting[0]]]), setting, inner_gain


def interval(values):
    values = np.asarray(values, float)
    mean, se = values.mean(), values.std(ddof=1) / np.sqrt(len(values))
    return {"n": len(values), "mean": float(mean), "se": float(se), "lower": float(mean - 1.96 * se), "upper": float(mean + 1.96 * se)}


def bootstrap(per_arrival, clusters, seed):
    """A 95% interval for the mean over arrivals, resampling whole clusters (a canonical decision board with every
    game that reached it; an arrival with no disagreement on its own)."""
    ids, index = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(index, weights=per_arrival), np.bincount(index)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), (BOOTSTRAP, len(ids)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(use, d, o, keep, source_games, seed=0):
    """A gate's result on the arrivals `keep`: `use` is its choice of K1 on every arrival (False where there is no
    disagreement)."""
    use = use & o["has_disagreement"]
    delta, hit = (o["k1_final"] - o["k0_final"]).astype(float), o["k1_hit"].astype(int) - o["k0_hit"].astype(int)
    to_stop = (o["k1_to_stop"] - o["k0_to_stop"]).astype(float)
    gain, n = (use * delta)[keep], int(keep.sum())
    low, high = bootstrap(gain, o["cluster"][keep], seed)
    return {"arrivals": n, "selected": int(use[keep].sum()), "switch_fraction_of_disagreements": float(use[keep].sum() / max(o["has_disagreement"][keep].sum(), 1)), "score": interval(gain),
            "score_bootstrap": [low, high], "score_per_source_game": float(gain.sum() / source_games), "hits": interval(100.0 * (use * hit)[keep]), "net_hits": int((use * hit)[keep].sum()),
            "rescues": int((use & o["k1_hit"] & ~o["k0_hit"])[keep].sum()), "losses": int((use & o["k0_hit"] & ~o["k1_hit"])[keep].sum()),
            "score_to_first_tile": float((use * to_stop)[keep].mean()), "score_after_tile": float((use * (delta - to_stop))[keep].mean())}


def versus(use, other, o, keep):
    delta = (o["k1_final"] - o["k0_final"]).astype(float)
    return interval(((use & o["has_disagreement"]).astype(float) - (other & o["has_disagreement"]))[keep] * delta[keep])


def load():
    """The decisions with their features, and the outcomes with each arrival's cluster and row in the decisions."""
    d, o = dict(np.load(DATA + "decisions.npz")), dict(np.load(DATA + "outcomes.npz"))
    X, names, sets, groups = F.extract(d)
    at = {(str(p), int(s)): i for i, (p, s) in enumerate(zip(d["panel"], d["seed"]))}
    o["row"] = np.array([at.get((str(p), int(s)), -1) for p, s in zip(o["panel"], o["seed"])])
    o["cluster"] = np.array([f"board{int(groups[r])}" if r >= 0 else f"none{p}{s}" for r, p, s in zip(o["row"], o["panel"], o["seed"])])
    y = (o["k1_final"] - o["k0_final"]).astype(float)[o["row"] >= 0]
    assert (o["row"][o["row"] >= 0] == np.arange(len(y))).all(), "the decisions are not in the arrivals' order"
    return d, o, X, names, sets, groups, y


def spread(per_row, o, fill=False):
    """A per-decision array laid out over every arrival."""
    out = np.full(len(o["row"]), fill, dtype=per_row.dtype)
    out[o["row"] >= 0] = per_row
    return out


if __name__ == "__main__":
    d, o, X, names, sets, groups, y = load()
    panel_of_row, arrivals = d["panel"], {"A": o["panel"] == "A", "B": o["panel"] == "B", "pooled": np.ones(len(o["panel"]), bool)}
    sources = {"A": 4_000, "B": 4_000, "pooled": 8_000}
    m64 = np.array([F.value_features(a, b)["m64"] for a, b in zip(d["q64"], d["q512"])])
    m512 = np.array([F.value_features(a, b)["m512"] for a, b in zip(d["q64"], d["q512"])])
    margin = spread(m64 > m512, o)
    result = {"version": VERSION, "rows": len(y), "features": len(names), "feature_sets": {str(k): len(v) for k, v in sets.items()}, "distinct_canonical_boards": len(set(groups.tolist())),
              "outer_folds": OUTER, "inner_folds": INNER, "gates": {}, "transfer": {}, "folds": {}}
    outer = np.array([fold_of(g, "outer", OUTER) for g in groups])
    predictions = {"panel": d["panel"], "seed": d["seed"], "group": groups, "outer_fold": outer, "margin": m64 - m512}

    gates = {"always K0": np.zeros(len(o["row"]), bool), "always K1": o["has_disagreement"].copy(), "margin rule": margin}
    for family in FAMILIES:
        predicted, chosen = np.zeros(len(y)), []
        for k in range(OUTER):
            test = outer == k
            predicted[test], setting, inner_gain = fit_predict(family, X, y, groups, sets, ~test, test)
            chosen.append({"fold": k, "test_rows": int(test.sum()), "test_groups": len(set(groups[test].tolist())), "feature_set": setting[0], "setting": setting[1], "inner_gain_per_training_row": inner_gain})
            print(f"  {family}, fold {k}: {int(test.sum()):,} held rows in {chosen[-1]['test_groups']:,} groups, feature set {setting[0]}, setting {setting[1]:g}", flush=True)
        result["folds"][family] = chosen
        predictions[family] = predicted
        gates[f"{family}, out of fold"] = spread(predicted > 0, o)
    rate = float(gates["ridge, out of fold"].sum() / o["has_disagreement"].sum())
    gates["random, ridge's rate"] = spread(np.array([unit(f"random/{p}/{s}") < rate for p, s in zip(d["panel"], d["seed"])]), o)
    for name, use in gates.items():
        result["gates"][name] = {p: score(use, d, o, keep, sources[p]) for p, keep in arrivals.items()}
        if name not in ("always K0", "margin rule"):
            result["gates"][name]["minus_margin_rule"] = {p: versus(use, margin, o, keep) for p, keep in arrivals.items()}
    result["random_expected_gain"] = {p: float(rate * (o["k1_final"] - o["k0_final"])[keep & o["has_disagreement"]].sum() / keep.sum()) for p, keep in arrivals.items()}

    for source, target in (("A", "B"), ("B", "A")):
        train, test = panel_of_row == source, panel_of_row == target
        overlap = np.isin(groups, groups[test]) & train
        entry = {"training_rows": int(train.sum()), "removed_for_shared_boards": int(overlap.sum()), "test_rows": int(test.sum())}
        for family in FAMILIES:
            predicted, setting, inner_gain = fit_predict(family, X, y, groups, sets, train & ~overlap, test)
            use = np.zeros(len(y), bool)
            use[test] = predicted > 0
            predictions[f"{family}_{source}_to_{target}"] = np.full(len(y), np.nan)
            predictions[f"{family}_{source}_to_{target}"][test] = predicted
            entry[family] = {"feature_set": setting[0], "setting": setting[1], **score(spread(use, o), d, o, arrivals[target], sources[target]), "minus_margin_rule": versus(spread(use, o), margin, o, arrivals[target])}
            print(f"  {family}, fitted on {source} and scored on {target}: feature set {setting[0]}, setting {setting[1]:g}", flush=True)
        result["transfer"][f"{source} to {target}"] = entry

    delta = y
    for family in FAMILIES:
        order = np.argsort(predictions[family])
        result.setdefault("calibration", {})[family] = [{"predicted": float(predictions[family][part].mean()), "realised": float(delta[part].mean()), "se": float(delta[part].std(ddof=1) / np.sqrt(len(part))), "rows": len(part)}
                                                         for part in np.array_split(order, 5)]
    order = np.argsort(m64 - m512)
    result["calibration"]["margin difference"] = [{"predicted": float((m64 - m512)[part].mean()), "realised": float(delta[part].mean()), "se": float(delta[part].std(ddof=1) / np.sqrt(len(part))), "rows": len(part)} for part in np.array_split(order, 5)]
    waits = (d["move"] - d["entry_move"] + 1).astype(float)
    result["search_overhead"] = {"second_searches_to_the_first_disagreement_mean": float(waits.mean()), "second_searches_where_no_disagreement_mean": float(o["decisions"][~o["has_disagreement"] & (o["decisions"] > 0)].mean()),
                                 "arrivals_entering_without_disagreement": int((~o["has_disagreement"] & (o["decisions"] > 0)).sum())}
    json.dump(result, open(DATA + "l1.json", "w"), indent=1, default=float)
    np.savez_compressed(DATA + "l1_predictions.npz", **predictions)

    def cells(r, base=None):
        s, h = r["score"], r["hits"]
        return [f"{r['selected']:,}", f"{s['mean']:+,.0f} [{s['lower']:+,.0f}, {s['upper']:+,.0f}]", f"[{r['score_bootstrap'][0]:+,.0f}, {r['score_bootstrap'][1]:+,.0f}]", f"{r['net_hits']:+d} ({r['rescues']} − {r['losses']})",
                f"{h['mean']:+.2f} [{h['lower']:+.2f}, {h['upper']:+.2f}]", f"{r['score_per_source_game']:+,.0f}"]

    for p in arrivals:
        print(f"\n### {p}: {int(arrivals[p].sum()):,} arrivals\n\n| Gate | Chooses K1 | Score gain per arrival [95% CI] | Cluster bootstrap | Net hits (rescues − losses) | Hit gain, pp [95% CI] | Gain per source game |\n|---|---:|---:|---:|---:|---:|---:|")
        for name in gates:
            print(f"| {name} | " + " | ".join(cells(result["gates"][name][p])) + " |")
    print("\n### Transfer\n\n| Fitted on → scored on | Model | Feature set, setting | Chooses K1 | Score gain per arrival [95% CI] | Net hits | Minus the margin rule [95% CI] |\n|---|---|---|---:|---:|---:|---:|")
    for name, entry in result["transfer"].items():
        for family in FAMILIES:
            r = entry[family]
            print(f"| {name} | {family} | {r['feature_set']}, {r['setting']:g} | {r['selected']:,} | {r['score']['mean']:+,.0f} [{r['score']['lower']:+,.0f}, {r['score']['upper']:+,.0f}] | {r['net_hits']:+d} | {r['minus_margin_rule']['mean']:+,.0f} [{r['minus_margin_rule']['lower']:+,.0f}, {r['minus_margin_rule']['upper']:+,.0f}] |")
    print(f"\nwritten to {DATA}l1.json and l1_predictions.npz")
