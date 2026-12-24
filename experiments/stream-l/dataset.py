"""Stream L's dataset (L0): Stream K's paired games rebuilt from its committed run files, checked against the
figures on record, and one first-disagreement row an eligible game. Needs no checkpoint. From the repository root:
    uv run python experiments/stream-l/dataset.py
Writes experiments/stream-l/data/decisions.npz (what a gate may see at the first disagreement), outcomes.npz (what
happened afterwards, kept apart so nothing that reads decisions can read an outcome) and l0.json (the aggregates).

An arrival is a source game that reached its quarter board. K0 is Split512 throughout; K1 is Split64 while the real
board's mass is at least 32,000 and below 32,512. The two play the same game until Split64's first move that
Split512 would not have made, so each game's pair of outcomes is what a single choice at that move would have got."""
import hashlib
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb  # noqa: E402

K = "experiments/stream-k/data/"
OUT = "experiments/stream-l/data/"
K_COMMIT = "b6afeace8b5e3fa67abad9f43df2bd268cbd4154"
FILES = {
    "A-K0-full.pkl": "a3171343fca61957b5bdfa9fa82c6b7a36beb88f9309a03be3a5579fa6983a42",
    "A-K1-full.pkl": "bae21f1b4c1881a60067f2b7af677dc57984d6aa9fe3e33c00a782e0b66f9704",
    "B-K0-full.pkl": "b7ed94bf647c03bd6d272a4fa9493bb0b8da49f115e88a1eecadfebcc536454b",
    "B-K1-full.pkl": "b81308664a6252429a38f3d7b8dc7b7c449bbd8207b50e6f60e5251f9b4953a2",
    "A-K2-full.pkl": "df78336b30af5b038abd0e95da3af1ef39c9d319cc5f6488008bffa182f9759e",
    "A-D566-to32.pkl": "253dd5df974b77663b492b6bc24055d0b3c291050827b5ae2364d84030a454ae",
    "pilot-A-seeds.json": "b64bfd1d041bb4d6582c4693c91f3c03801829a6e2b71b76e4b7691a07450746",
}
PANELS = {"A": (0, 3_999), "B": (300_000, 303_999)}
ENTRY, EXIT = 32_000, 32_512
EXPECTED = {
    "A": {"arrivals": 3585, "disagreements": 3255, "k0_live_exit": 2959, "k1_live_exit": 3042, "k0_hits": 2313, "k1_hits": 2335, "k1_only_hits": 622, "k0_only_hits": 600, "final_difference": 1246,
          "margin_selected": 2184, "margin_net_hits": 32, "margin_gain": 2445},
    "B": {"arrivals": 3626, "disagreements": 3277, "k0_live_exit": 3008, "k1_live_exit": 3061, "k0_hits": 2357, "k1_hits": 2338, "k1_only_hits": 593, "k0_only_hits": 612, "final_difference": -1304,
          "margin_selected": 2200, "margin_net_hits": 16, "margin_gain": 2247},
    "pooled": {"arrivals": 7211, "disagreements": 6532, "final_difference": -36, "margin_selected": 4384, "margin_net_hits": 48, "margin_gain": 2345,
               "survival": {"k1_only": (442, 317), "k0_only": (306, 231), "both": (5661, 4439, 4356), "neither": 802}},
    "d566": {"live_exits": 3042, "split512_hits": 2335, "split64_hits": 2228},
}


def sha(path):
    return hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()


def load(name):
    """One of Stream K's run files, read only if it is the file committed at K_COMMIT."""
    found = sha(K + name)
    if found != FILES[name]:
        raise SystemExit(f"{K}{name} is not the file Stream K committed (sha256 {found[:12]}, expected {FILES[name][:12]}): not loaded")
    return json.load(open(K + name)) if name.endswith(".json") else pickle.load(open(K + name, "rb"))


def first_best(values):
    """The first of the best legal moves, as the player picks: -1 if none is legal."""
    best = -1
    for a in range(4):
        if not np.isnan(values[a]) and (best < 0 or values[a] > values[best]):
            best = a
    return best


def cells(board):
    """A packed board's sixteen exponents in the project's cell order (cell i is bits 4i to 4i + 3)."""
    return [int((int(board) >> (4 * i)) & 15) for i in range(16)]


def mass(board):
    return sum(1 << e for e in cells(board) if e)


def legal_mask(board):
    return np.array([bb.move(np.uint64(board), a)[0] != np.uint64(board) for a in range(4)])


def live(game, threshold):
    return threshold in game["thresholds"] and game["thresholds"][threshold][4] > 0


def margins(q64, q512):
    """Each network's preference for its own move over the other's, by its own values, and the two moves."""
    i64, i512 = first_best(q64), first_best(q512)
    return q64[i64] - q64[i512], q512[i512] - q512[i64], i64, i512


def panel_rows(panel, k0, k1):
    """A panel's arrivals joined game for game, with every check the pairing rests on."""
    low, high = PANELS[panel]
    assert k0["seeds"] == k1["seeds"] == list(range(low, high + 1)), f"panel {panel}: the two runs are not the panel's source games in order"
    assert k0["inputs"] == k1["inputs"] and k0["arm"] == "K0" and k1["arm"] == "K1" and k1["shadow"], f"panel {panel}: the runs read different inputs"
    rows = []
    for seed in k0["seeds"]:
        g0, g1 = k0["games"][seed], k1["games"][seed]
        assert g0["seed"] == g1["seed"] == seed and g0["before"] == g1["before"] and g0["start"] == g1["start"], f"{panel} {seed}: the pair starts differently"
        if g0["before"]:
            assert g0["to32"] == g1["to32"] and g0["end"] == g1["end"], f"{panel} {seed}: a game over before its arrival differs between arms"
            continue
        for threshold in (31_744, ENTRY):
            assert g0["thresholds"].get(threshold) == g1["thresholds"].get(threshold), f"{panel} {seed}: the arms part before the entry"
        row = {"panel": panel, "seed": seed, "entry_move": g1["switch"]["entry"], "decisions": g1["switch"]["decisions"], "differing": g1["switch"]["differ"],
               "k0_hit": g0["first32"] is not None, "k1_hit": g1["first32"] is not None, "k0_final": g0["end"][0], "k1_final": g1["end"][0], "k0_to_stop": g0["to32"][0], "k1_to_stop": g1["to32"][0],
               "k0_live_exit": live(g0, EXIT), "k1_live_exit": live(g1, EXIT), "start_score": g0["start"][0], "first": None}
        first = g1["switch"]["first_differ"]
        if first is None:
            assert g0["to32"] == g1["to32"] and g0["first32"] == g1["first32"] and g0["end"] == g1["end"], f"{panel} {seed}: no disagreement, yet the outcomes differ"
        else:
            move, board, real_mass, q64, q512 = first
            q64, q512 = np.array(q64, float), np.array(q512, float)
            mask = legal_mask(board)
            assert (~np.isnan(q64) == mask).all() and (~np.isnan(q512) == mask).all(), f"{panel} {seed}: the value vectors' legal moves are not the board's"
            m64, m512, i64, i512 = margins(q64, q512)
            assert i64 != i512 and mask[i64] and mask[i512], f"{panel} {seed}: the two networks' moves at the first disagreement are the same"
            assert mass(board) == real_mass and ENTRY <= real_mass < EXIT and max(cells(board)) == 14, f"{panel} {seed}: the disagreement is not inside the window"
            assert g1["switch"]["entry"] <= move < g1["switch"]["entry"] + g1["switch"]["decisions"]
            row["first"] = {"move": move, "board": board, "mass": real_mass, "q64": q64, "q512": q512, "a64": i64, "a512": i512, "m64": m64, "m512": m512}
        rows.append(row)
    return rows


def check(found, expected, what):
    assert found == expected, f"{what}: {found} here, {expected} on record"


def aggregates(rows):
    """The figures on record, from the rows."""
    hit0, hit1 = np.array([r["k0_hit"] for r in rows]), np.array([r["k1_hit"] for r in rows])
    delta = np.array([r["k1_final"] - r["k0_final"] for r in rows], float)
    has = np.array([r["first"] is not None for r in rows])
    use64 = np.array([r["first"] is not None and r["first"]["m64"] > r["first"]["m512"] for r in rows])
    live0, live1 = np.array([r["k0_live_exit"] for r in rows]), np.array([r["k1_live_exit"] for r in rows])
    return {"arrivals": len(rows), "disagreements": int(has.sum()), "k0_live_exit": int(live0.sum()), "k1_live_exit": int(live1.sum()), "k0_hits": int(hit0.sum()), "k1_hits": int(hit1.sum()),
            "k1_only_hits": int((hit1 & ~hit0).sum()), "k0_only_hits": int((hit0 & ~hit1).sum()), "final_difference": float(delta.mean()), "k0_final": float(np.mean([r["k0_final"] for r in rows])),
            "k1_final": float(np.mean([r["k1_final"] for r in rows])), "margin_selected": int(use64.sum()), "margin_net_hits": int((hit1.astype(int) - hit0)[use64].sum()), "margin_gain": float((delta * use64).mean()),
            "survival": {"k1_only": (int((live1 & ~live0).sum()), int(hit1[live1 & ~live0].sum())), "k0_only": (int((live0 & ~live1).sum()), int(hit0[live0 & ~live1].sum())),
                         "both": (int((live0 & live1).sum()), int(hit0[live0 & live1].sum()), int(hit1[live0 & live1].sum())), "neither": int((~live0 & ~live1).sum())}}


def check_d566(k1, d566):
    """Stream K's Split64 finish starts from K1's exits exactly: board, score, move count and generator state."""
    exits = [s for s in k1["seeds"] if not k1["games"][s]["before"] and live(k1["games"][s], EXIT)]
    assert d566["seeds"] == k1["seeds"] and all(d566["games"][s]["thresholds"][EXIT] == k1["games"][s]["thresholds"][EXIT] for s in exits), "D566 does not start from K1's exits"
    return {"live_exits": len(exits), "split512_hits": sum(k1["games"][s]["first32"] is not None for s in exits), "split64_hits": sum(d566["games"][s]["first32"] is not None for s in exits)}


def build(write=True):
    """Every check, the two arrays and the aggregates."""
    runs = {(p, a): load(f"{p}-{a}-full.pkl") for p in PANELS for a in ("K0", "K1")}
    rows, found = [], {}
    for panel in PANELS:
        mine = panel_rows(panel, runs[(panel, "K0")], runs[(panel, "K1")])
        found[panel] = aggregates(mine)
        for key, value in EXPECTED[panel].items():
            check(round(found[panel][key]) if isinstance(value, int) else found[panel][key], value, f"panel {panel}, {key}")
        rows += mine
    found["pooled"] = aggregates(rows)
    for key, value in EXPECTED["pooled"].items():
        check(found["pooled"][key] if key == "survival" else round(found["pooled"][key]), value, f"pooled, {key}")
    s = found["pooled"]["survival"]
    assert s["k1_only"][1] - s["k0_only"][1] + s["both"][2] - s["both"][1] == found["pooled"]["k1_hits"] - found["pooled"]["k0_hits"] == 3
    found["d566"] = check_d566(runs[("A", "K1")], load("A-D566-to32.pkl"))
    check(found["d566"], EXPECTED["d566"], "D566 on K1's exits")
    found["no_disagreement"] = sum(r["first"] is None for r in rows)
    found["files"] = FILES
    found["k_commit"] = K_COMMIT
    found["k_inputs"] = runs[("A", "K0")]["inputs"] | runs[("B", "K0")]["inputs"]

    has = [r for r in rows if r["first"] is not None]
    decisions = {"panel": np.array([r["panel"] for r in has]), "seed": np.array([r["seed"] for r in has]), "entry_move": np.array([r["entry_move"] for r in has]),
                 "move": np.array([r["first"]["move"] for r in has]), "board": np.array([r["first"]["board"] for r in has], np.uint64), "mass": np.array([r["first"]["mass"] for r in has]),
                 "legal": np.array([legal_mask(r["first"]["board"]) for r in has]), "q64": np.array([r["first"]["q64"] for r in has]), "q512": np.array([r["first"]["q512"] for r in has]),
                 "a64": np.array([r["first"]["a64"] for r in has]), "a512": np.array([r["first"]["a512"] for r in has])}
    outcomes = {"panel": np.array([r["panel"] for r in rows]), "seed": np.array([r["seed"] for r in rows]), "has_disagreement": np.array([r["first"] is not None for r in rows]),
                **{key: np.array([r[key] for r in rows]) for key in ("k0_hit", "k1_hit", "k0_final", "k1_final", "k0_to_stop", "k1_to_stop", "k0_live_exit", "k1_live_exit", "start_score", "decisions", "differing")}}
    if write:
        os.makedirs(OUT, exist_ok=True)
        np.savez_compressed(OUT + "decisions.npz", **decisions)
        np.savez_compressed(OUT + "outcomes.npz", **outcomes)
        json.dump(found, open(OUT + "l0.json", "w"), indent=1)
    return decisions, outcomes, found


if __name__ == "__main__":
    decisions, outcomes, found = build()
    print("Stream K's records reproduce every figure on record:\n")
    print("| Measure | A | B | Combined |\n|---|---:|---:|---:|")
    for label, key in (("Quarter arrivals", "arrivals"), ("First disagreement available", "disagreements"), ("K0 live at M ≥ 32,512", "k0_live_exit"), ("K1 live at M ≥ 32,512", "k1_live_exit"),
                       ("K0 makes the 32768", "k0_hits"), ("K1 makes the 32768", "k1_hits"), ("K1-only hits", "k1_only_hits"), ("K0-only hits", "k0_only_hits"), ("K0 final score", "k0_final"), ("K1 final score", "k1_final"),
                       ("K1 minus K0 final score", "final_difference"), ("Margin rule selects K1", "margin_selected"), ("Margin rule net extra hits", "margin_net_hits"), ("Margin rule score gain per arrival", "margin_gain")):
        signed = key in ("final_difference", "margin_net_hits", "margin_gain")
        print(f"| {label} | " + " | ".join(f"{found[p][key]:+,.0f}" if signed else f"{found[p][key]:,.0f}" for p in ("A", "B", "pooled")) + " |")
    s = found["pooled"]["survival"]
    print(f"\nAlive at M ≥ 32,512, pooled: K1 only {s['k1_only'][0]} (K1 converts {s['k1_only'][1]}), K0 only {s['k0_only'][0]} (K0 converts {s['k0_only'][1]}), both {s['both'][0]:,} (K0 {s['both'][1]:,}, K1 {s['both'][2]:,}), neither {s['neither']}.")
    print(f"D566 starts from K1's {found['d566']['live_exits']:,} live exits exactly: Split512 makes {found['d566']['split512_hits']:,}, Split64 {found['d566']['split64_hits']:,}.")
    print(f"{found['no_disagreement']} arrivals have no disagreement and the same outcome under both.\nWritten to {OUT}decisions.npz, outcomes.npz and l0.json.")
