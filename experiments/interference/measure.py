"""Do the early and late stages pull the same weights in opposite directions? (roadmap B2)

A frozen network plays greedy games as training plays them, and every TD(0) error is added to each weight its update
would touch, separately for moves made from boards below 16384 (early) and from boards holding one (late), and for
games with even and odd seeds (halves A and B). Nothing is learned. The two halves share no games, so a weight's bias
that shows in both is real and one that shows in only one is noise. From the repository root:
    uv run python experiments/interference/measure.py CHECKPOINT NAME [GAMES] [SUPPORT]
GAMES defaults to 20,000 and SUPPORT (the visits a weight needs in each stage to be compared) to 20. Seeds start at
50,000,000. The summary goes to experiments/interference/NAME.json and the compared weights' sums to NAME-weights.npz
(index, visits, errors by half and absolute errors for each stage), which specialise.py selects from. Needs about
10 GiB for an 8x6 network."""
import json, sys, time
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.network import fill_indices
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.bench import file_sha256
from deep_2048.game import bitboard as bb

FIRST_SEED, LATE_EXPONENT, REPORT_EVERY = 50_000_000, 14, 500


@njit(nogil=True)
def play(weights, layout, rng, half, errors, abs_errors, visits, indices, totals):
    """One greedy game; returns (score, largest exponent). errors[stage, half], abs_errors[stage] and visits[stage]
    are per weight; totals[stage] is (updates, sum of errors, sum of absolute errors)."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    previous_afterstate = previous_state = np.uint64(0)
    previous_value = 0.0
    score = 0
    while True:
        afterstate, reward, value = _best_move(weights, layout, board)
        over = value == -np.inf
        if previous_afterstate != np.uint64(0):
            error = (0.0 if over else value) - previous_value
            stage = 1 if bb.max_exponent(previous_state) >= LATE_EXPONENT else 0
            for j in range(fill_indices(layout, previous_afterstate, previous_state, indices)):
                i = indices[j]
                errors[stage, half, i] += error
                abs_errors[stage, i] += abs(error)
                visits[stage, i] += 1
            totals[stage, 0] += 1
            totals[stage, 1] += error
            totals[stage, 2] += abs(error)
        if over:
            return score, bb.max_exponent(board)
        previous_afterstate, previous_state, previous_value = afterstate, board, value - reward
        score += reward
        board = bb.spawn_tile_seeded(afterstate, rng)


def cancellation(a, b):
    """The share of |a| + |b| that cancels in a + b, over all weights: 0 if every pair agrees in sign, 1 if every pair
    is equal and opposite, 0.29 for independent noise."""
    total = np.abs(a).sum(dtype=np.float64) + np.abs(b).sum(dtype=np.float64)
    return float((total - np.abs(a + b).sum(dtype=np.float64)) / total) if total else float("nan")


def repeatable(first, second, absolute):
    """The share of the absolute error that is a per-weight bias both halves show (the sign from one half applied to
    the other's sum, both ways). Noise averages to 0."""
    agree = (np.sign(first) * second).sum(dtype=np.float64) + (np.sign(second) * first).sum(dtype=np.float64)
    return float(agree / absolute.sum(dtype=np.float64))


def weighted_mean(x, w):
    return float((x * w).sum(dtype=np.float64) / w.sum(dtype=np.float64))


def summarise(errors, abs_errors, visits, support, families):
    """Tables for all weights, then one block for each family of weights (name, first index, end index)."""
    out = {}
    early_seen, late_seen = visits[0] > 0, visits[1] > 0
    both = early_seen & late_seen
    kept = (visits[0] >= support) & (visits[1] >= support)
    mass = [float(visits[s].sum(dtype=np.float64)) for s in (0, 1)]
    out["weights"] = {"visited early": int(early_seen.sum()), "visited late": int(late_seen.sum()), "visited in both": int(both.sum()), f"at least {support} visits in each": int(kept.sum())}
    out["share of visits on weights both stages use"] = {"early": float(visits[0][both].sum(dtype=np.float64) / mass[0]), "late": float(visits[1][both].sum(dtype=np.float64) / mass[1])}
    out[f"share of visits on weights with at least {support} in each"] = {"early": float(visits[0][kept].sum(dtype=np.float64) / mass[0]), "late": float(visits[1][kept].sum(dtype=np.float64) / mass[1])}
    del early_seen, late_seen, both
    for name, start, end in [("all", 0, visits.shape[1])] + families:
        k = np.flatnonzero(kept[start:end]) + start
        if len(k) == 0:
            continue
        ea, eb, la, lb = (errors[s, h][k].astype(np.float64) for s in (0, 1) for h in (0, 1))
        ve, vl = visits[0][k].astype(np.float64), visits[1][k].astype(np.float64)
        early_abs, late_abs = abs_errors[0][k].astype(np.float64), abs_errors[1][k].astype(np.float64)
        early, late = ea + eb, la + lb
        # per-visit biases from each half, each half holding about half of a weight's visits
        bea, beb, bla, blb = 2 * ea / ve, 2 * eb / ve, 2 * la / vl, 2 * lb / vl
        w = np.minimum(ve, vl)
        cross = weighted_mean(bea * blb + beb * bla, w) / 2
        var_early, var_late = weighted_mean(bea * beb, w), weighted_mean(bla * blb, w)
        stable_early, stable_late = np.sign(ea) == np.sign(eb), np.sign(la) == np.sign(lb)
        opposed = np.sign(early) != np.sign(late)
        block = {
            "weights": len(k),
            "share of late visits": float(vl.sum() / mass[1]),
            "repeatable bias, share of absolute error": {"early": repeatable(ea, eb, early_abs), "late": repeatable(la, lb, late_abs)},
            "cancellation": {"early against late": cancellation(early, late), "early A against early B": cancellation(ea, eb), "late A against late B": cancellation(la, lb),
                             "early against late, per visit": cancellation(early / ve * w, late / vl * w)},
            "correlation of the two stages' biases, noise removed": float(cross / np.sqrt(var_early * var_late)) if var_early > 0 and var_late > 0 else float("nan"),
            "bias a visit, root mean square": {"early": float(np.sqrt(max(var_early, 0.0))), "late": float(np.sqrt(max(var_late, 0.0)))},
            "absolute error a visit": {"early": float(early_abs.sum() / ve.sum()), "late": float(late_abs.sum() / vl.sum())},
            "share of late visits by sign (noise gives 12.5%, 12.5%, 75%)": {
                "stable in both halves, stages opposed": weighted_mean((stable_early & stable_late & opposed).astype(np.float64), vl),
                "stable in both halves, stages agree": weighted_mean((stable_early & stable_late & ~opposed).astype(np.float64), vl),
                "not stable": weighted_mean((~(stable_early & stable_late)).astype(np.float64), vl)},
        }
        out[name] = block
    return out


def show(summary):
    for key, value in summary.items():
        if not isinstance(value, dict) or "weights" not in value or key == "weights":
            print(f"{key}: " + ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v:.1%}" for k, v in value.items()), flush=True)
            continue
        print(f"\n{key}: {value['weights']:,} weights, {value['share of late visits']:.1%} of late visits", flush=True)
        for k, v in value.items():
            if isinstance(v, dict):
                print(f"  {k}: " + ", ".join(f"{a} {b:.4g}" for a, b in v.items()), flush=True)
            elif k not in ("weights", "share of late visits"):
                print(f"  {k}: {v:.4g}", flush=True)


def main() -> None:
    checkpoint, name = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000
    support = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    network, metadata = NTupleNetwork.load(checkpoint)
    weights, layout = network.weights, network.layout
    n = len(weights)
    errors, abs_errors, visits = np.zeros((2, 2, n), np.float32), np.zeros((2, n), np.float32), np.zeros((2, n), np.uint32)
    totals, indices = np.zeros((2, 3)), np.empty(1024, np.int64)
    print(f"{name}: {checkpoint} ({metadata.games_played:,} games, {n:,} weights), {games:,} greedy games from seed {FIRST_SEED:,}", flush=True)
    scores, tops, started = np.zeros(games, np.int64), np.zeros(games, np.int64), time.time()
    for g in range(games):
        scores[g], tops[g] = play(weights, layout, np.random.default_rng(FIRST_SEED + g), g % 2, errors, abs_errors, visits, indices, totals)
        if (g + 1) % REPORT_EVERY == 0 or g + 1 == games:
            print(f"  games {g + 1:>7,}  avg score {scores[:g + 1].mean():>9,.0f}  ≥16384 {(tops[:g + 1] >= 14).mean():6.1%}  ≥32768 {(tops[:g + 1] >= 15).mean():6.1%}  "
                  f"updates early {totals[0, 0] / 1e6:,.1f}M late {totals[1, 0] / 1e6:,.1f}M  |  {(g + 1) / (time.time() - started):.1f} games/s", flush=True)
    small = layout.sharing.small_offset if layout.sharing is not None else -1
    families = [("tuple tables", 0, small), ("small-tile tables", small, n)] if small > 0 else []
    summary = {"checkpoint": checkpoint, "sha256": file_sha256(checkpoint), "games": games, "first_seed": FIRST_SEED, "support": support,
               "average score": float(scores.mean()), "reach 16384": float((tops >= 14).mean()), "reach 32768": float((tops >= 15).mean()),
               "updates": {"early": int(totals[0, 0]), "late": int(totals[1, 0])},
               "mean error an update": {"early": totals[0, 1] / totals[0, 0], "late": totals[1, 1] / max(totals[1, 0], 1)},
               "mean absolute error an update": {"early": totals[0, 2] / totals[0, 0], "late": totals[1, 2] / max(totals[1, 0], 1)}}
    for key in ("updates", "mean error an update", "mean absolute error an update"):
        print(f"{key}: " + ", ".join(f"{k} {v:,.1f}" for k, v in summary[key].items()), flush=True)
    summary |= summarise(errors, abs_errors, visits, support, families)
    show({k: v for k, v in summary.items() if isinstance(v, dict) and k not in ("updates", "mean error an update", "mean absolute error an update")})
    path = Path("experiments/interference") / f"{name}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    k = np.flatnonzero((visits[0] >= support) & (visits[1] >= support))
    np.savez(path.with_name(f"{name}-weights.npz"), index=k, small_offset=small, visits=visits[:, k], errors=errors[:, :, k], abs_errors=abs_errors[:, k])
    print(f"\nsaved {path} and {name}-weights.npz ({len(k):,} weights)", flush=True)


if __name__ == "__main__":
    main()
