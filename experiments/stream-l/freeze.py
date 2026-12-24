"""Writes Stream L's plan once, before any model is fitted to an outcome or any new game is played: the inputs'
digests, what is already known, the comparisons, the splits, the random streams, the sizes, the cost limits and the
rules for going further. From the repository root:
    uv run python experiments/stream-l/freeze.py
It refuses to write over experiments/stream-l/plan.json: a later change is a dated entry in PROGRESS.md."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

sys.path.insert(0, "experiments/stream-l")
import dataset  # noqa: E402

PLAN = "experiments/stream-l/plan.json"
VERSION = 20261224
CHECKPOINTS = {
    "main": ("checkpoints/ntuple/small-three-nolate/latest.npz", "73007d74400bb4cec3ea21eb7c201649fcd53f9751a2334d9f88072b5681739a"),
    "split512": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz", "a9668d825c2f3b7d6c0f44a57ed6c8afe261014712da57b036a74ed26cda5118"),
    "split64": ("checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split64/latest.npz", "9655030b3c080611bf169c474bc7619213a27fdabe68438f40d6e84af06c2955"),
    "p7": ("checkpoints/ntuple/stream-j-p7-r5-two-eights-128-seed42/games_6400000.npz", "f80987726340950157ef6ca3a827ec5638ef0bc2abe8074302da5f9a40c28d1f"),
}
sha = lambda path: hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()

if __name__ == "__main__":
    if os.path.exists(PLAN):
        raise SystemExit(f"{PLAN} exists and is not rewritten")
    for name, (path, digest) in CHECKPOINTS.items():
        assert sha(path) == digest, f"{name} is not the pinned checkpoint"
    found = json.load(open(dataset.OUT + "l0.json"))
    plan = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "base": {"branch": "exp/stream-k-short-switch", "commit": dataset.K_COMMIT, "k_files_sha256": dataset.FILES},
        "machine": f"{platform.machine()}, {os.cpu_count()} threads, 16 GB; one job at a time that loads the networks",
        "objective": "raise the mean raw whole-game score at full-width fixed depth 3 towards 580,000. Main + Split512 is the incumbent (563,971 over its 8,000 historical games); every claim uses a paired control played now. Greedy is secondary",
        "questions": ["L1: when Split64 and Split512 first disagree in the window, can what is known at that move say when to use Split64 for the rest of the window?",
                      "L2: is any advantage one move, a short sequence or a sustained change of policy, and does it persist under new spawns?",
                      "L3: can a compact correction to frozen P7 learn useful decisions under its own search, improve on P7 and beat Split512 within the original late network's weight budget?"],
        "hypotheses": {"L1": "a gate fitted to the paired score difference gains over K0 in both transfer directions and over the raw margin rule pooled. Expected weak: the margin rule's own interval spans zero and both panels have been looked at",
                       "L2": "if the margin rule's gain is real, RW minus R0 is positive on new futures in the games it selects and not in the games it leaves; R1 against R8 against RW says how long Split64 must stay",
                       "L3": "a correction of at most 8,388,608 weights raises P7's conversion from the gate arrival at depth 3 without lowering its score; the rare chain512 positions (P7 0 of 45, Split512 33) are a regression probe, not the target"},
        "checkpoints": {name: {"path": path, "sha256": digest} for name, (path, digest) in CHECKPOINTS.items()},
        "invariants": "standard legal play, the reference's two-tile deal and random stream, the real merge score, three player decisions and two chance layers, every legal move and every empty cell at 90% twos and 10% fours, no cutoff, the first of the best moves, BOUNDARY=1, BETA=0, SHARE=1, GOAL=0, OWN and HANDOVER unset. Main plays to the first real 16384. One network searches a whole tree; tables are separate by network, phase and residual version. Scores are capped as the reference's (a game stops at a second 32768) and labelled so",
        "already_known": {"L0 aggregates (Stream K's records, reproduced by dataset.py)": {p: {k: found[p][k] for k in ("arrivals", "disagreements", "k0_hits", "k1_hits", "final_difference", "margin_selected", "margin_net_hits", "margin_gain")} for p in ("A", "B", "pooled")},
                          "margin rule": "post hoc: the rule m64 > m512 was found on these same two panels after several candidate rules were looked at; its pooled nominal interval is about -1,630 to +6,320 points an arrival. It is a fixed exploratory baseline, never a fresh replication",
                          "pooled survival split": found["pooled"]["survival"], "D566": found["d566"],
                          "rare chain512 positions": "45 source games, 44 distinct canonical boards, 0 hits by P7 at 6.4M, 33 by Split512 (checked from the committed files before this plan)",
                          "P7 at 6.4M": "2,000 whole games, seeds 0 to 1,999: 560,376 against Split512's 564,489, -4,113 +/- 5,447; chain512 73.4% against 75.3%",
                          "nothing else": "no learned gate has been fitted, no new future played, no residual trained; features.py was run on the decisions only (no outcomes) and the models on synthetic numbers only"},
        "L1": {
            "intervention": "follow K0 below M = 32,000; inside the window search with both networks until their moves first differ; there choose once between K0 and K1 for the rest of the window, the deciding move included; Split512 from M >= 32,512 or the first 32768. Stream K's paired games give both outcomes exactly for this one choice and for nothing else",
            "primary_target": "K1's final capped score minus K0's; also the difference in making the 32768, and the score split at the first tile",
            "denominators": "every gain is a mean over all quarter arrivals of a panel (3,585 and 3,626; 7,211 pooled), an arrival with no disagreement or left with K0 counting zero; also per source game (4,000 a panel)",
            "controls": ["always K0", "always K1", "the raw margin rule (use Split64 if m64 > m512, strictly)", "a deterministic random switch at the ridge gate's selection rate"],
            "models": {"ridge (primary)": "score difference on columns standardised by the training rows, alpha in {1, 100, 10,000} on the unnormalised squared-error sum; K1 where the prediction is above zero",
                       "boosting (comparison)": "squared loss, 100 trees, learning rate 0.05, depth 2 or 3, at least 100 rows a leaf, columns cut at 32 quantiles of the training rows; written in numpy here (no scikit-learn in the environment), no random numbers",
                       "neural (optional)": "two hidden layers of 32 and 16, three seeds, only if the ridge or boosting gate gains over K0 in both transfer directions"},
            "feature_sets": {"1": "the two value vectors (23 columns)", "2": "adds the board (82)", "3": "adds the two moves' afterstates before any spawn (127)", "symmetry": "read off the canonical board with the moves turned the same way", "excluded": "seed, panel, outcomes, generator state, later disagreements, later survival, later boards, remaining length"},
            "validation": {"groups": "rows with the same canonical decision board stay together (2,267 distinct boards among 6,532 rows); a source game has one row", "outer": "5 folds by sha256 of 'stream-l/v1/outer/<canonical board>'",
                           "inner": "4 folds by 'stream-l/v1/inner/<canonical board>' within the training rows; the setting (feature set and alpha or depth) with the best mean policy gain, ties to the simpler",
                           "transfer": "fit on A and score on B, then B on A; training rows whose canonical board appears in the destination panel are removed and counted; nothing is tuned on the destination",
                           "uncertainty": "paired interval over arrivals (mean +/- 1.96 se); a bootstrap of 2,000 draws over clusters (a canonical board with all its games; an arrival with no disagreement alone), seed 0. Out-of-fold intervals ignore refitting and are descriptive"},
            "decision": "at most one learned rule goes forward: it needs a positive estimated gain over K0 in both transfer directions and a pooled out-of-fold gain above the margin rule's. Otherwise the margin rule stays as a diagnostic only. A small noisy positive mean does not justify two searches a move",
            "online_replay": "the margin gate played online on 64 games (32 a panel: the first by seed among those it sends to K1, to K0 and with no disagreement, in the ratio 12:12:8) must equal the chosen historical path exactly",
            "exploratory": "the margin rule on K2's first disagreements (window from 32,256, panel A)"},
        "L2": {
            "restore": "from the saved state at M >= 32,000 the common moves are replayed with the reference generator to the stored decision; board, mass, legal moves, both networks' moves and values must equal the record. The original future is then replayed under K0 and K1 and must equal Stream K's results: a parity check, not a new draw",
            "sample": {"roots": 128, "per_panel": 64, "rule": f"numpy default_rng([{VERSION}, 20, panel index]).permutation of the panel's disagreement seeds in order; rows are taken in that order, skipping a canonical board already taken (either panel), until 64; no outcome is read", "smoke": "the first 16 roots of the list (8 a panel)"},
            "arms": {"R0": "Split512's move, Split512 throughout", "R1": "Split64's move, then Split512", "R8": "Split64 for at most eight real moves, the first included, then Split512", "RW": "Split64 to M >= 32,512, then Split512"},
            "rules": "Split64 only while 32,000 <= M < 32,512 and before the first 32768; Split512 after the first 32768 in every arm; R8's horizon is fixed at eight before any run",
            "futures": {"per_root": 8, "stream": f"numpy default_rng([{VERSION}, 21, panel index, source seed, future index]): the same for the four arms, independent of the order of jobs; the standard spawn; no draw is ever redrawn", "to_the_end": "future indices 0 and 1 of every root and arm are played to game over (1,024 branches); the others stop at the first 32768 or the end before it, their states saved"},
            "analysis": "a root's paired differences are averaged over its futures, then roots are averaged, with the standard error over roots; R1-R0, R8-R0, RW-R0, R8-R1, RW-R8; conversion, score to stop, live exit, and full score on the completed futures only; panels separately. The margin rule and L1's held-out choices are scored on RW minus R0 with nothing fitted to these outcomes. Margin bands fixed here: m64 - m512 <= -100, (-100, 0], (0, 100], > 100",
            "expansion": "512 new distinct roots and 16 futures for R0 and one intervention only if that intervention's conversion difference is positive on both panels and its pooled full-score difference is not negative, or if one named uncertainty could change the training target; the reason is recorded first. New roots are reported apart from the pilot",
            "reading": {"R1 keeps the effect": "rank single actions (L3-C as planned)", "only R8 or RW helps": "a temporally extended choice; L3-C is then reported as a single-action ablation", "unstable": "keep the data for diagnosis; use model-based targets from natural P7 play"}},
        "L3": {
            "base": "Main to the first 16384, then P7 at 6.4M frozen. 265,256,590 late weights; the correction may add at most 23,576,391",
            "correction": {"form": "V(x) = V_P7(x) + alpha * gate * R(x), alpha 1, in score units",
                           "gate": "the whole depth-3 tree of a real root whose largest tile is 16384 and whose mass is at least 31,744; never a leaf that holds a 32768 (P7's boundary reading stands), never after the first 32768. The same rule when targets are made. Fixed here",
                           "tables": "8 tables of 2^20 float32: 8,388,608 weights, 32 MiB, kept apart from P7's arrays", "orientation": "the real afterstate turned to the largest of its eight packed symmetries",
                           "features": ["rows 0-1 (cells 0-7), every rank", "rows 1-2", "rows 2-3", "columns 0-1", "columns 2-3", "the board with ranks below 512 blanked (where the large tiles sit)",
                                        "the board with ranks from 512 up set to one symbol (the small tiles and the empty cells)", "which neighbouring pairs are equal, which cells are empty and the largest equal pair's rank"],
                           "hashing": "each feature's 64-bit pattern times a fixed odd constant, top 20 bits; collisions and update counts are logged", "update": "a step is shared equally by the eight tables"},
            "why_this_differs": ["the late residual and fine-table fits (scalar fits to a one-move lookahead or to TD on greedy games, read everywhere after the 16384) lost because their error flipped near-tied moves: here the correction is read only in the last stretch where games are lost, is judged by depth-3 returns rather than fit, and each arm is screened against frozen P7 on the same games",
                                 "Stream C's search-aware fit found no signal against 83,000 points of noise a pair: L3-C compares two forced moves on the same new spawns, names the better move on some draws and scores it on others, and trains only where the evidence is clear",
                                 "the overrides of Stream B8 replaced moves by another network's at every disagreement and lost: L1 tests one commitment whose outcome is known exactly, and L2 separates one move from a sequence with new futures before anything is trained on it"],
            "seeds": {"training": [6_000_000, 6_001_535], "held_out_training": [6_001_536, 6_001_791], "development": "games 6,010,000 on in order until 512 gate arrivals (at most 6,010,999)", "second_development_block": [6_020_000, 6_020_639],
                      "whole_game_screen_reserved": [6_500_000, 6_501_999], "note": "nothing in the repository uses 6,000,000 to 6,999,999. Stream K's ledger missed scripts/stage8.py's use of 800,000 to 800,999, so its reserved 800,000 block is not used here"},
            "natural_positions": "each game is played from the deal by Main then P7 at depth 3 to its gate arrival: the first board after a spawn whose largest tile is 16384 and whose mass is at least 31,744. Board, score, moves and generator state are saved; games that end first are kept and counted",
            "arms": {
                "A": "conventional TD on the correction only: greedy play under the corrected value from the training arrivals to the first 32768 or the end, the project's afterstate TD(0) with temporal-coherence steps (its own sums), rate 0.02 shared by the eight tables; target 0 at the end of a game, P7's boundary reading when the 32768 is made",
                "B": "model-based replay: the afterstates visited by greedy continuations and one runner-up a decision; for each, every spawn and every legal move with its reward once; a child in the set takes its current value, any other P7's; 0 at the end of a game, P7's boundary reading at the 32768; two rounds of collection (the second under the first round's correction), up to 48 sweeps each, stopping when the largest change is below 1 point. The correction is fitted to (updated - P7) by backfitting with 8 pseudo-counts a table cell, one uncovered child a state as an anchor at zero, and stopped on the held-out games' states",
                "C": "search-aware preference: at roots along P7's own depth-3 continuations (half uniform, half with a top-two gap below the median), each of the top two depth-3 moves is forced and P7 continues, on the same new spawns; a move's return is its score to the first 32768 or the end plus P7's boundary reading if the tile is made. The better move is named on 8 draws and scored on 8 others. The correction is stepped so the named move's depth-3 value exceeds the other's by min(500, the named difference), weighted by the evidence (difference over its standard error, capped at 1), through the probability-weighted leaves of the current best replies; roots with evidence below 0.5 are anchors whose gap is held at P7's"},
            "sizes": {"A and B": "10,000 continuations, then 50,000 and 100,000 for an arm still viable, each from the same list of training arrivals with streams default_rng([%d, 30, source seed, replicate])" % VERSION,
                      "C": "1,024 roots (32,768 forced continuations), then 2,048 and 4,096 for an arm still viable; streams default_rng([%d, 31, source seed, root move, future])" % VERSION},
            "parity": "with a zero correction the player must equal unmodified P7 move for move on at least 100 starts of each benchmark used (gate arrivals, chain512, the 45 rare positions); P7's arrays are hashed before and after training",
            "screens": {"development": "each candidate from the same 512 gate arrivals on each game's own saved stream, against frozen P7 and Split512 from the same arrivals; with Split512 after the first 32768 in every arm (the diagnostic player) and with P7's own play after it (the compact player)",
                        "viable": "an arm goes on to the next size if it is numerically sound and, on the 512, its conversion is no more than 3 points below P7's and its score to the first tile or the end no more than 2 standard errors below",
                        "looks": "three looks an arm (10k, 50k, 100k or their equivalents), uncorrected: development figures", "at 100k": "the surviving arms on the 512 and the second block, with chain512 and the rare positions"},
            "advance": "one candidate goes to L4 only if its conversion and final-score differences against frozen P7 are positive in both development blocks and its final-score estimate against Split512 is not negative. At most one configuration is extended to 500k, and only with that pattern; a second training seed comes before any tuning"},
        "L4": "2,000 whole games from seeds 6,500,000 to 6,501,999 for Main + Split512, Main + P7 and the one candidate, only if L3 or L1 justifies it; candidate minus Split512 is primary, candidate minus P7 the mechanism check. A two-network gate is never called compact. No confirmation is started here",
        "cost_limits": {"L2 pilot": "0.5 machine-hours", "L2 expansion": "0.5", "L3 natural positions": "1.5", "L3 training and screens": "3", "L4": "about 7, run only if justified and the machine allows; otherwise the exact commands are left", "rule": "a limit reached is reported with what was finished; nothing scheduled is described as done"},
        "exclusions": "the final evaluation seeds 200,000 to 209,999 and anything derived from them are never read; no checkpoint is changed; nothing is merged or promoted",
    }
    json.dump(plan, open(PLAN, "w"), indent=1)
    print(f"{PLAN} written at commit {plan['commit'][:7]}")
