"""Stream K's analysis: each arm against K0 on the same source games, game for game. From the repository root:
    uv run python experiments/stream-k/analyse.py PANEL ARM [ARM ...] [--tag NAME] [--control K0]
Reads experiments/stream-k/data/PANEL-ARM-full[-TAG].pkl (or -to32 where no full run exists), checks the pairing and
the records, prints the tables and writes data/analysis-PANEL[-TAG].json.

Every difference is the arm minus the control, one value a source game, with a large-sample 95% interval (mean ± 1.96
standard errors). Rates are in percentage points. The principal analysis is over every quarter arrival, deaths before
the switch included; the same differences over all the panel's source games count a game that ended before its
arrival as zero. Scores are capped as the reference's are (a game stops at a second 32768)."""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
from policy import ARMS, THRESHOLDS  # noqa: E402

DATA = "experiments/stream-k/data/"
CAPPED = "two 32768s (capped)"


def paired_summary(candidate, control):
    c = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    assert c.shape == b.shape and c.ndim == 1 and c.size > 1
    d = c - b
    assert np.isfinite(d).all()
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(d.size)
    return dict(n=d.size, mean=mean, se=se, lower=mean - 1.96 * se, upper=mean + 1.96 * se)


def load(panel, arm, tag):
    for stop in ("full", "to32"):
        path = f"{DATA}{panel}-{arm}-{stop}" + (f"-{tag}" if tag else "") + ".pkl"
        if os.path.exists(path):
            return pickle.load(open(path, "rb"))
    raise SystemExit(f"no run of {arm} on panel {panel}" + (f" tagged {tag}" if tag else ""))


def outcomes(run):
    """Each game's outcomes as arrays in seed order: whether it was carried on, made the 32768, crossed and was alive
    at each mass, its score at the first 32768 or the end before it, its points after the 32768 and its final score."""
    games = [run["games"][s] for s in run["seeds"]]
    full = all(g["end"] is not None for g in games)
    out = {"carried": np.array([not g["before"] for g in games]), "hit": np.array([g["first32"] is not None for g in games], float),
           "start": np.array([g["start"][0] if g["start"] else 0 if not g["before"] else g["to32"][0] for g in games], float),
           "to_stop": np.array([g["to32"][0] for g in games], float), "full": full}
    for t in THRESHOLDS:
        out[f"reach{t}"] = np.array([t in g["thresholds"] for g in games], float)
        out[f"live{t}"] = np.array([t in g["thresholds"] and g["thresholds"][t][4] > 0 for g in games], float)
    if full:
        out["final"] = np.array([g["end"][0] for g in games], float)
        out["post"] = out["final"] - out["to_stop"]
        out["capped"] = np.array([g["end"][4] == CAPPED for g in games])
        assert (out["post"][out["hit"] == 0] == 0).all() and (out["post"] >= 0).all()
    return out


def validate(run, control):
    """The pairing and each record, as the plan's invariants state them."""
    assert run["seeds"] == control["seeds"] and len(set(run["seeds"])) == len(run["seeds"]), "the two runs are not the same games"
    assert run["inputs"] == control["inputs"], "the two runs did not read the same checkpoints, code and panel"
    for s in run["seeds"]:
        g, k = run["games"][s], control["games"][s]
        assert g["before"] == k["before"] and g["start"] == k["start"], f"game {s} starts differently"
        assert g["to32"] is not None, f"game {s} is not finished"
        if g["before"]:
            assert g["to32"] == k["to32"] and g["end"] == k["end"]
            continue
        if g["first32"]:
            assert 32_768 in g["thresholds"] and g["to32"][1] == 32768
        assert g["switch"]["turns"] <= 2 and (g["switch"]["turns"] <= 1 or run["arm"].startswith("D"))
        if g["switch"]["decisions"] == 0 and k["switch"]["decisions"] == 0 and ARMS[run["arm"]].route[0] == ARMS[control["arm"]].route[0]:
            assert g["to32"] == k["to32"] and g["first32"] == k["first32"] and (g["end"] is None or k["end"] is None or g["end"] == k["end"]), f"game {s} never switched and still differs"
        crossed = sorted(g["thresholds"])
        assert crossed == list(THRESHOLDS[: len(crossed)]), f"game {s} skips a mass"


def row(name, o, base, keep):
    n = int(keep.sum())
    cells = [name, f"{n:,}", f"{int(o['live32512'][keep].sum()):,}", f"{int(o['hit'][keep].sum()):,} ({o['hit'][keep].mean():.1%})"]
    if base is None:
        return cells + ["reference", "—", "—", "reference" if o["full"] else "pending"]
    hit = paired_summary(100 * o["hit"][keep], 100 * base["hit"][keep])
    stop = paired_summary(o["to_stop"][keep], base["to_stop"][keep])
    cells += [f"{hit['mean']:+.2f} [{hit['lower']:+.2f}, {hit['upper']:+.2f}]", f"{stop['mean']:+,.0f} ± {stop['se']:,.0f}"]
    if not (o["full"] and base["full"]):
        return cells + ["pending", "pending"]
    after, final = paired_summary(o["post"][keep], base["post"][keep]), paired_summary(o["final"][keep], base["final"][keep])
    return cells + [f"{after['mean']:+,.0f} ± {after['se']:,.0f}", f"{final['mean']:+,.0f} [{final['lower']:+,.0f}, {final['upper']:+,.0f}]"]


def table(header, rows):
    print("| " + " | ".join(header) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|")
    for cells in rows:
        print("| " + " | ".join(cells) + " |")
    print()


def switching(run, control):
    """What the alternate did in an arm's games: entries, decisions, where it first parted from Split512, how its turn ended."""
    games = [run["games"][s] for s in run["seeds"] if not run["games"][s]["before"]]
    entered = [g for g in games if g["switch"]["decisions"]]
    if not entered:
        return None
    out = {"entered": len(entered), "decisions_mean": float(np.mean([g["switch"]["decisions"] for g in entered])), "returned": sum(g["switch"]["return"] >= 0 for g in entered),
           "ended_in_turn": sum(g["switch"]["return"] < 0 and g["first32"] is None for g in entered), "made_tile_in_turn": sum(g["switch"]["return"] < 0 and g["first32"] is not None for g in entered)}
    shadowed = [g for g in entered if g["switch"]["shadow"]]
    if shadowed:
        offsets = np.array([g["switch"]["first_differ"][0] - g["switch"]["entry"] for g in shadowed if g["switch"]["first_differ"]])
        out.update(shadowed=len(shadowed), parted=len(offsets), first_decision_differs=int((offsets == 0).sum()), offsets_quartiles=[float(q) for q in np.percentile(offsets, [25, 50, 75])] if len(offsets) else None,
                   differing_share=float(sum(g["switch"]["differ"] for g in shadowed) / sum(g["switch"]["decisions"] for g in shadowed)))
    differs = sum(run["games"][s]["to32"] != control["games"][s]["to32"] for s in run["seeds"])
    out["games_ending_differently_to_stop"] = differs
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--tag", default="")
    parser.add_argument("--control", default="K0")
    args = parser.parse_args()
    control = load(args.panel, args.control, args.tag)
    base = outcomes(control)
    carried, everyone = base["carried"], np.ones(len(control["seeds"]), bool)
    result = {"panel": args.panel, "tag": args.tag, "control": args.control, "games": len(control["seeds"]), "arrivals": int(carried.sum()), "arms": {}}
    runs = {arm: load(args.panel, arm, args.tag) for arm in args.arms}
    for arm, run in runs.items():
        validate(run, control)
    done = {arm: outcomes(run) for arm, run in runs.items()}

    print(f"## Panel {args.panel}" + (f", {args.tag}" if args.tag else "") + f": {int(carried.sum()):,} arrivals of {len(control['seeds']):,} source games, each arm minus {args.control}\n")
    header = ["Panel / arm", "N", "Live at M ≥ 32,512", "Hits", "Δ hit pp [95% CI]", "Δ score to stop ± se", "Δ post score ± se", "Δ final score [95% CI]"]
    table(header, [row(f"{args.panel} / {args.control}", base, None, carried)] + [row(f"{args.panel} / {arm}", o, base, carried) for arm, o in done.items()])
    print(f"Counting a game that ended before its arrival as zero, over all {len(control['seeds']):,} source games:\n")
    table(header, [row(f"{args.panel} / {args.control}", base, None, everyone)] + [row(f"{args.panel} / {arm}", o, base, everyone) for arm, o in done.items()])

    print("Games crossing each mass, through the first 32768 or the end before it (alive there in brackets), and the tile:\n")
    table(["Arm", *(f"M ≥ {t:,}" for t in THRESHOLDS), "Tile made", "Ends in [32,256, 32,512)"],
          [[arm, *(f"{int(o[f'reach{t}'][carried].sum()):,} ({int(o[f'live{t}'][carried].sum()):,})" for t in THRESHOLDS), f"{int(o['hit'][carried].sum()):,}", f"{int((o['reach32256'] - o['reach32512'])[carried].sum()):,}"]
           for arm, o in [(args.control, base), *done.items()]])

    for arm, o in done.items():
        run, a = runs[arm], {}
        for key in ("hit", *(f"reach{t}" for t in THRESHOLDS), *(f"live{t}" for t in THRESHOLDS)):
            a[key] = paired_summary(100 * o[key][carried], 100 * base[key][carried])
        a["to_stop"] = paired_summary(o["to_stop"][carried], base["to_stop"][carried])
        only, lost = int(((o["hit"] == 1) & (base["hit"] == 0))[carried].sum()), int(((o["hit"] == 0) & (base["hit"] == 1))[carried].sum())
        assert only - lost == int(o["hit"][carried].sum() - base["hit"][carried].sum())
        a["discordant"] = {"arm_only": only, "control_only": lost, "net_hits": only - lost}
        print(f"### {arm} minus {args.control}\n")
        print(f"- Makes the 32768 where {args.control} does not in {only:,} games, fails where {args.control} makes it in {lost:,}: net {only - lost:+,} hits.")
        print("- Reaching each mass, points: " + ", ".join(f"{t:,} {a[f'reach{t}']['mean']:+.2f} ± {a[f'reach{t}']['se']:.2f}" for t in THRESHOLDS) + ".")
        print("- Alive at each mass, points: " + ", ".join(f"{t:,} {a[f'live{t}']['mean']:+.2f} ± {a[f'live{t}']['se']:.2f}" for t in THRESHOLDS) + ".")
        if o["full"] and base["full"]:
            for key in ("post", "final"):
                a[key] = paired_summary(o[key][carried], base[key][carried])
            assert abs(a["to_stop"]["mean"] + a["post"]["mean"] - a["final"]["mean"]) < 1e-6
            a["final_all_games"] = paired_summary(o["final"], base["final"])
            a["means"] = {"arm_final": float(o["final"][carried].mean()), "control_final": float(base["final"][carried].mean()), "paired_sd": float((o["final"] - base["final"])[carried].std(ddof=1))}
            a["capped"] = {"arm": int(o["capped"][carried].sum()), "control": int(base["capped"][carried].sum())}
            print(f"- Final score {o['final'][carried].mean():,.0f} against {base['final'][carried].mean():,.0f}: {a['final']['mean']:+,.0f} [{a['final']['lower']:+,.0f}, {a['final']['upper']:+,.0f}], of which {a['to_stop']['mean']:+,.0f} to the first 32768 or the end before it and {a['post']['mean']:+,.0f} after it. Paired SD {a['means']['paired_sd']:,.0f}.")
            print(f"- Games stopped at two 32768s (capped): {a['capped']['arm']:,} against {a['capped']['control']:,}.")
        for t in (32_512,):
            both = (o[f"live{t}"] == 1) & (base[f"live{t}"] == 1) & carried
            arm_only, control_only = (o[f"live{t}"] == 1) & (base[f"live{t}"] == 0) & carried, (o[f"live{t}"] == 0) & (base[f"live{t}"] == 1) & carried
            a["exit"] = {"both_live": int(both.sum()), "arm_only": int(arm_only.sum()), "control_only": int(control_only.sum()),
                         "arm_hits_given_live": float(o["hit"][(o[f"live{t}"] == 1) & carried].mean()), "control_hits_given_live": float(base["hit"][(base[f"live{t}"] == 1) & carried].mean()),
                         "arm_hits_where_only_arm_live": float(o["hit"][arm_only].mean()) if arm_only.any() else None, "arm_hits_where_both_live": float(o["hit"][both].mean()), "control_hits_where_both_live": float(base["hit"][both].mean())}
            e = a["exit"]
            print(f"- Alive at M ≥ {t:,}: both {e['both_live']:,}, {arm} only {e['arm_only']:,}, {args.control} only {e['control_only']:,}. Of those alive there, {arm} makes the 32768 in {e['arm_hits_given_live']:.1%} and {args.control} in {e['control_hits_given_live']:.1%} (different boards: a description, not a comparison of finishers)."
                  + (f" Where only {arm} is alive it makes it in {e['arm_hits_where_only_arm_live']:.1%}; where both are, {e['arm_hits_where_both_live']:.1%} against {e['control_hits_where_both_live']:.1%}." if e["arm_hits_where_only_arm_live"] is not None else ""))
        s = switching(run, control)
        if s:
            a["switch"] = s
            print(f"- The alternate network took its turn in {s['entered']:,} games, {s['decisions_mean']:,.0f} decisions each: {s['returned']:,} handed back, {s['ended_in_turn']:,} ended in its turn, {s['made_tile_in_turn']:,} made the tile in it. {s['games_ending_differently_to_stop']:,} games reach a different result at the first 32768 or the end before it.")
            if "shadowed" in s:
                print(f"- Split512 would have moved differently on {s['differing_share']:.1%} of the alternate's decisions; in {s['parted']:,} of {s['shadowed']:,} games at least once, in {s['first_decision_differs']:,} on the very first. Decisions from the entry to the first difference, quartiles: {s['offsets_quartiles']}.")
        print()
        result["arms"][arm] = a
    path = f"{DATA}analysis-{args.panel}" + (f"-{args.tag}" if args.tag else "") + ".json"
    json.dump(result, open(path, "w"), indent=1, default=float)
    print(f"written to {path}")
