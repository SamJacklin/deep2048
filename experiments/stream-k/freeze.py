"""Writes Stream K's plan once, before any switching arm is run on a panel: the inputs' digests, the panels, the
routes, the comparisons, the analysis and the decision rules. From the repository root:
    uv run python experiments/stream-k/freeze.py
It refuses to write over experiments/stream-k/plan.json: a later change is a new, dated entry in PROGRESS.md and is
exploratory."""
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))
import player  # noqa: E402
from experiments.audit import ref  # noqa: E402
from policy import ARMS, THRESHOLDS  # noqa: E402

PLAN = "experiments/stream-k/plan.json"
CODE = ("experiments/stream-k/policy.py", "experiments/stream-k/player.py", "experiments/stream-k/run.py", "experiments/stream-k/analyse.py", "experiments/stream-k/parity.py",
        "experiments/search/dual.py", "experiments/audit/ref.py")
ARCHIVE = ("q4-split512-beta0-boundary-to32-d3-4000", "q4-split64-beta0-boundary-to32-d3-4000", "q4b-split512-beta0-boundary-to32-d3-4000-from300000", "post32-split512-beta0-boundary-d3-4000")


def panel(path, source):
    games = pickle.load(open(path, "rb"))["games"]
    seeds = sorted(games)
    return {"file": path, "sha256": player.sha(path), "seeds": [seeds[0], seeds[-1]], "source_games": len(seeds), "quarter_arrivals": sum(games[s][2] != 0 for s in seeds), "played_to_the_arrival_by": source}


if __name__ == "__main__":
    if os.path.exists(PLAN):
        raise SystemExit(f"{PLAN} exists and is not rewritten")
    for name, (path, digest) in player.CHECKPOINTS.items():
        assert player.sha(path) == digest, f"{name} is not the pinned checkpoint"
    plan = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "question": "Does a temporary turn under Split64, while the real board's mass is at least 32,000 and below 32,512, leave Split512 with more games it can finish, at a higher mean score?",
        "checkpoints": {name: {"path": path, "sha256": digest} for name, (path, digest) in player.CHECKPOINTS.items()},
        "roles": {"main": "plays to the first 16384 in every arm", "split512": "the incumbent late network, and every arm's network after the first 32768", "split64": "the temporary expert"},
        "not_used": {"p7": {"path": "checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_6400000.npz", "sha256": "f80987726340950157ef6ca3a827ec5638ef0bc2abe8074302da5f9a40c28d1f",
                            "note": "frozen for later work; outside the primary experiment. P7 did not become the incumbent (Stream J: -4,113 +/- 5,447 against Split512 over 2,000 whole games)"}},
        "code_sha256": {path: player.sha(path) for path in CODE},
        "archive_sha256": {stem: {"games": player.sha(f"{ref.GAMES}{stem}.npy"), "boards": player.sha(f"{ref.GAMES}{stem}-boards.npy")} for stem in ARCHIVE}
        | {"post32-q4-split512-beta0-boundary-to32-d3-4000.pkl": player.sha(ref.POST32), "chain-split512-d3-4000-from300000-reference.pkl": player.sha(ref.CHAIN_REFERENCE)},
        "panels": {"A": panel(ref.QUARTER, "Split64 (6.4M)"), "B": panel(ref.QUARTER_B, "Split512 (6.6M)")},
        "search": "dual.py's own functions, loaded unchanged: three player decisions, two chance layers between them, every legal move, every empty cell, 90% twos and 10% fours, no cutoff, the first of the best moves. BOUNDARY=1, BETA=0, SHARE=1, GOAL=0, OWN and HANDOVER unset. One network searches the whole tree from a root",
        "mass": "M is the sum of the real tile faces of the board a move is chosen from. Thresholds are read on the first board after a spawn at or above them",
        "thresholds": list(THRESHOLDS),
        "arms": {name: arm._asdict() for name, arm in ARMS.items()},
        "primary": {"comparison": "K1 minus K0", "panels": ["A", "B"], "unit": "one quarter arrival, paired by source seed with the same board, score and generator state",
                    "outcomes": ["final raw score (capped as the reference's: a game stops at a second 32768)", "whether the first 32768 is made", "score to the first 32768 or the end before it", "points after the first 32768, zero for a game that ended first"],
                    "also": "the same differences over all 4,000 source games of a panel, a game that ended before its arrival counting zero"},
        "analysis": {"interval": "mean +/- 1.96 standard errors of the per-game differences, standard deviation with ddof 1", "rates": "percentage points", "panels": "A and B reported separately; neither is independent confirmation, both informed earlier research",
                     "exploratory": "timing variants K2 to K4, K5, the crossed paths, subgroups and any rare-configuration counts"},
        "advance_k1_to_fresh_whole_games_if": ["on each panel the conversion gain is at least 2 percentage points (72 more hits of 3,585 on A, 73 more of 3,626 on B) and the mean final-score difference is positive",
                                              "or, with a smaller conversion gain, both panels' 95% intervals for the final-score difference are above zero"],
        "otherwise": {"K1 loses games before 32,256": "K2", "K1 stays weak inside the interval and parts very late": "K3", "K1 reaches 32,512 more often but loses afterwards": "the crossed pilot, then K4 if indicated",
                      "K1 works on A only": "the crossed pilot on B", "no change in survival, conversion or score although actions change": "close the timing experiment",
                      "rule": "one justified variant at a time, on A first and then B, under the same advancement rule; every variant tried is reported and K1's result stays in the report"},
        "crossed_pilot": {"games": 500, "sample": "numpy default_rng(731).choice of the panel's sorted arriving seeds, without replacement, before any filtering on outcomes",
                          "paths": "D555 to D666: the network to M >= 32,000, the one to M >= 32,512, the one to the first 32768; Split512 after it. Paths that share a prefix are the same game to the fork, so each is run from the arrival"},
        "fresh_screen": {"seeds": [800_000, 801_999], "games": 2_000, "note": "whole games from the deal, K0 against the one frozen candidate, run only if a candidate advances. Not used anywhere before (PROGRESS.md lists the seed blocks found in use)"},
        "confirmation": "not started by Stream K without the user's word: its seeds, size and rule are frozen then. The final evaluation seeds 200,000 to 209,999 are not read",
        "scoring_caveat": "every score here is capped as the archived ones are. An uncapped claim needs the wider board of the runbook's section 5.3, not yet built",
        "already_seen_when_written": {
            "panel A, K0 (archived)": {"arrivals": 3585, "M>=32000": 3259, "M>=32256": 3214, "M>=32512": 2962, "M>=32768": 2593, "tile": 2313},
            "panel A, K5 (archived)": {"arrivals": 3585, "M>=32000": 3221, "M>=32256": 3147, "M>=32512": 3016, "M>=32768": 2560, "tile": 2245},
            "panel B, K0 (archived)": {"arrivals": 3626, "M>=32000": 3280, "M>=32256": 3231, "M>=32512": 3011, "M>=32768": 2646, "tile": 2357},
            "final scores (capped), each game carried on from its own stream": {"panel A, K0": 598_387, "panel B, K0": 596_500},
            "a trial of analyse.py on panel A's first 200 source games": "K5 minus K0 in final score -14,501 [-48,729, +19,728] over 186 arrivals; the files were deleted",
            "hybrid arms": "none. K1 had been played only by the replay tests, on panel A's first 32 arrivals, read as pass or fail"},
    }
    json.dump(plan, open(PLAN, "w"), indent=1)
    print(f"{PLAN} written at commit {plan['commit'][:7]}")
