# Response to the technical review and roadmap v2

**Date:** 27 November 2026
**Responds to:** `TECHNICAL_REVIEW.md` (26 November 2026) and `ROADMAP.md` v2.0
**Repository state:** PR #30 at `28d8720`, the commit the review read. No code has changed since. One training run (B2) is live.

## Summary

The review's diagnosis and its reading of the code are accurate. The disagreements are about the plan: its guiding principle, its order, and how much of it is needed now that B2 has an interim result the review did not have.

Of 36 points: **15 agree, 9 partly, 10 disagree, 2 for the project owner to settle.**

Only three of the disagreements are about substance rather than order or scope:

1. **We do not think the project is short of games** (rows 16, 17, 23). The 8×6 base stopped improving at about 4.6M games of a 20M budget.
2. **The score-potential transform (F6) gives identical learning from a worse start** (row 18).
3. **A conversion-probability term in move choice changes the objective** (row 15).

Everything else in the disagree column is priority, timing or process.

## How to read this

Every claim carries one of four labels, so nothing has to be taken on trust:

| Label | Meaning |
|---|---|
| **Measured** | From paired games or training logs in the repository. |
| **Code** | Read from the source at `28d8720`. Not run or tested for this response. |
| **Derived** | Algebra or arithmetic worked through for this response. Not run. |
| **Judgement** | An opinion. Open to argument. |

Conventions: every ± is one standard error. "Paired" means the same seeds for both players. The 10,000-game set is seeds 0–4999 and 20000–24999; the 50,000-game set adds seeds 30000–69999. "Conversion" is the share of games reaching 16384 that go on to reach 32768.

## New information: B2 interim result

The review lists B2 (two small-tile tables) as running with the result unknown. It is still running, so what follows is interim.

**Update, 27 November 01:40: first stall (Measured).** Added after the rest of this section was written; the snapshot figures below are kept as they were. The run met the stall rule at 3.6M games (the 8×6 at 2.4M), kept that checkpoint, reset the TC sums and went on into its second phase. Over the 50,000-game set, greedy, no finishers:

| Player | Avg score | ≥16384 | ≥32768 | Conversion | B2 first stall minus this player |
|---|---|---|---|---|---|
| **B2 at its first stall, 3.6M** | 356,756 | 81.5% | 20.1% | 24.6% | — |
| **The same with repeated halving at play** | 370,221 | 81.5% | 20.1% | 24.6% | −13,465 ± 211 |
| 8×6 at its first stall, 2.4M | 305,681 | 73.3% | 7.3% | 10.0% | +51,075 ± 834 |
| 8×6 at the same games, 3.6M (its second stall) | 324,374 | 77.3% | 10.6% | 13.8% | +32,383 ± 851 |
| 8×6 finished control base, 6.65M | 336,911 | 79.9% | 12.7% | 15.9% | +19,846 ± 849 |
| 8×6 finished base with expected backups, 6.65M | 341,704 | 80.9% | 13.3% | 16.4% | +15,052 ± 847 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +5,366 ± 870 |

With repeated halving at play and no finisher, the first-stall network scores 370,221, above the 362,514 of the previous best player (different players' games, not paired here). The open questions listed below still stand, except that the comparison is now at a matched stall.

**Update, 27 November 03:55: second stall (Measured).** The reset phase ran from 3.6M to a stall at 4.8M (the 8×6: 2.4M to 3.6M), and the run went on to the 0.005 phase. Over the same 50,000-game set:

| Player | Avg score | ≥16384 | ≥32768 | Conversion | B2 second stall minus this player |
|---|---|---|---|---|---|
| **B2 at its second stall, 4.8M** | 362,729 | 82.8% | 21.1% | 25.4% | — |
| **The same with repeated halving at play** | 377,252 | 82.8% | 21.1% | 25.4% | −14,523 |
| B2 at its first stall, 3.6M | 356,756 | 81.5% | 20.1% | 24.6% | +5,973 ± 882 |
| 8×6 at its second stall, 3.6M | 324,374 | 77.3% | 10.6% | 13.8% | +38,355 ± 838 |
| 8×6 nearest in games, 4.6M (its third stall) | 334,115 | 79.2% | 12.5% | 15.7% | +28,614 ± 842 |
| 8×6 finished base with expected backups, 6.65M | 341,704 | 80.9% | 13.3% | 16.4% | +21,024 ± 840 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +11,338 ± 861 |

The lead has survived the reset, which answers the first open question below: it is smaller stall against stall than at the first stall (+38k against +51k) and still several times the 5k mark. The 12×6's lead had gone by this point.

**Update, 27 November 06:20: third stall (Measured).** The 0.005 phase ran from 4.8M to a stall at 5.8M (the 8×6: 3.6M to 4.6M), and the run went on to its last phase at 0.00125. Over the same 50,000-game set:

| Player | Avg score | ≥16384 | ≥32768 | Conversion | B2 third stall minus this player |
|---|---|---|---|---|---|
| **B2 at its third stall, 5.8M** | 370,992 | 84.5% | 22.3% | 26.5% | — |
| **The same with repeated halving at play** | 386,505 | 84.5% | 22.3% | 26.5% | −15,513 |
| B2 at its second stall (4.8M) | 362,729 | 82.8% | 21.1% | 25.4% | +8,264 ± 873 |
| 8×6 third stall (4.6M) | 334,115 | 79.2% | 12.5% | 15.7% | +36,878 ± 841 |
| 8×6 nearest in games (5.6M, its fourth stall) | 330,357 | 78.6% | 11.7% | 14.9% | +40,635 ± 840 |
| 8×6 finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +29,288 ± 838 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +19,602 ± 861 |

The lead is unchanged stall against stall (+37k here, +38k at the second stall): the 0.005 phase added 8.3k to B2 and 9.7k to the 8×6.

**Update, 27 November 08:35: run finished (Measured).** The 0.00125 phase ran from 5.8M to a stall at 7.0M and the run ended there (the 8×6 ended at 5.6M). Over the same 50,000-game set:

| Player | Avg score | ≥16384 | ≥32768 | Conversion | B2 final minus this player |
|---|---|---|---|---|---|
| **B2 final, 7.0M** | 370,749 | 84.0% | 22.8% | 27.1% | — |
| **The same with repeated halving at play** | 386,652 | 84.0% | 22.8% | 27.1% | −15,903 |
| B2 third stall (5.8M) | 370,992 | 84.5% | 22.3% | 26.5% | −244 ± 871 |
| B2 first stall (3.6M) | 356,756 | 81.5% | 20.1% | 24.6% | +13,993 ± 887 |
| 8×6 final stall (5.6M) | 330,357 | 78.6% | 11.7% | 14.9% | +40,392 ± 848 |
| 8×6 best stall (4.6M) | 334,115 | 79.2% | 12.5% | 15.7% | +36,634 ± 846 |
| 8×6 after the second reset (6.4M) | 336,910 | 79.8% | 12.9% | 16.1% | +33,839 ± 843 |
| 8×6 finished base with expected backups (6.65M) | 341,704 | 80.9% | 13.3% | 16.4% | +29,044 ± 842 |
| That base with both finishers | 351,390 | 81.8% | 17.9% | 21.9% | +19,358 ± 862 |

The last phase added nothing (−244 ± 871 on the third stall; +147 ± 1,040 with repeated halving). The lead over the 8×6 at the end of the same schedule is +40k. The finishers and expected backups have not been run on B2, and it is one seed.

**Setup (Code, Measured).** Run `methods-8x6-scratch-stall-small`, from zero weights, on the same stall schedule, seed, thread count, rates and late-start settings as the 8×6 run `methods-8x6-scratch-stall`. Launched 26 November at 19:42.

**Status (Measured).** At 2.92M games it is still in its first phase (rate 0.02 a weight). It has not met the stall rule at any check so far; the 8×6 run stalled at 2.4M. The last check, at 2.9M, showed +5,684 score and +1.49 points of 32768 over the previous 500k games.

**Paired games (Measured).** A copy of the latest checkpoint at 2.47M games, against 8×6 networks on the 10,000-game set. No player here uses repeated halving at play, except where stated.

| Player | Avg score | ≥16384 | ≥32768 | Conversion | B2 snapshot minus this player |
|---|---|---|---|---|---|
| **B2 snapshot, 2.47M, first phase** | 347,469 | 80.1% | 18.0% | 22.5% | — |
| 8×6 at its first stall, 2.4M | 306,034 | 73.2% | 7.5% | 10.2% | +41,436 ± 1,846 |
| 8×6 at its third stall, 4.6M | 335,284 | 79.7% | 12.4% | 15.5% | +12,185 ± 1,879 |
| 8×6 finished control base, 6.65M | 337,223 | 80.1% | 12.7% | 15.8% | +10,246 ± 1,892 |
| 8×6 finished base with expected backups, 6.65M | 342,289 | 80.8% | 13.6% | 16.8% | +5,180 ± 1,885 |
| The same control with repeated halving at play | 344,441 | 80.1% | 12.7% | 15.8% | +3,028 ± 1,995 |
| Expected-backups base with both finishers | 350,603 | 81.5% | 17.8% | 21.9% | −3,134 ± 1,930 |

**Training averages (Measured).** Ordinary games only, both runs in their first phase.

| Games | B2 score | 8×6 score | Δ | B2 ≥32768 | 8×6 ≥32768 |
|---|---|---|---|---|---|
| 0.25–0.50M | 283,693 | 259,839 | +23,853 | 8.4% | 3.6% |
| 0.75–1.00M | 325,632 | 283,019 | +42,613 | 14.6% | 5.5% |
| 1.25–1.50M | 336,344 | 296,420 | +39,924 | 16.5% | 6.6% |
| 2.00–2.25M | 347,237 | 302,680 | +44,557 | 18.2% | 7.1% |

**What is not yet known.**

- Whether the lead survives the reset and the lower-rate phases. The 12×6 network led by 11.7k at 2.4M and finished 1.4k behind. B2's lead differs in kind (the 12×6 gained reach and lost conversion; B2 more than doubles conversion), but the later stalls are the test.
- Whether the finishers still add anything. Their work-area tables do a similar job, and they cannot yet be fitted to a base with small-tile tables (a code change that waits for the run to end).
- Seed variation. This is one run with one seed.
- How often the small-tile readings qualify. Not measured yet.
- The snapshot is mid-phase at 2.47M, compared with a stall checkpoint at 2.4M. The 50,000-game comparisons at matched stalls will follow.

## Project constraints the review may not have had

Set by the project owner:

- **No solved sub-games, as a teacher or as a lookup.** No tablebases and no exact dynamic programming, at play or in training. Gains must come from learning.
- **Plain TD variants are preferred to training-time search.** The finishers' rollout teacher has been accepted so far; more teachers are not the first choice.
- **Starting-weight changes are closed.** Optimistic initialisation was tested and found little to work on (experiments README, lines 487–514).
- **No selecting favourable runs or snapshots as a method.**

Practical (Measured):

- One machine, 8 training threads.
- Code under a live run cannot change, because each 100,000-game session re-imports it.
- B2 trains at about 170 games a second, so about 4 h 45 min to 2.9M games.
- 10,000 evaluation games take about 80 seconds a player.
- Expected backups at 8 empty cells run at roughly 0.3 of normal speed.

## Code claims checked

All by reading the source (Code). None was run.

| Review claim | Finding | Where |
|---|---|---|
| Small tables train at the full rate with no adjustment (§7.1) | True. The driver multiplies the rate by 64 reads and reports 1.28 a board for B2; up to 16 small-tile readings add up to 25% to the step on boards where all qualify. | `scripts/methods.py:353` |
| The late-start pool is lost on resume (§7.3) | True, and documented in the docstring. Every 100,000-game session starts with an empty pool. | `train.py:782–805` |
| Worker threads may not inherit the seed (§7.4) | Looks true. Only the calling thread is seeded, and each batch creates a new thread pool. | `train.py:479`, `train.py:384–385` |
| The finisher's two updates do not cancel on shared weights (§6.1) | True in effect. Both targets are fixed before either update, but each update measures its error against the current value, so the second sees the first's changes. | `finisher.py:248–256`, `finisher.py:65–79` |
| TC needs 16 extra bytes a weight (§5.1) | True in memory (float64 sums). Checkpoints store them as float32. | `network.py:643–661`, `773–774` |

## Point by point

Rows marked "Detail below" have a section under the tables.

### Facts and diagnosis

| # | Point | Verdict | Basis | Reason |
|---|---|---|---|---|
| 1 | Baseline numbers and literature table (review §2) | Agree | Measured | They match the repository's records. |
| 2 | 362,514 is a development figure, and 6.65M is not the whole training count | Agree | Measured | The 6.65M expected-backups snapshot was the favourable one of two (+4,794 ± 805 against its control at 6.65M, +356 ± 806 at 6.9M). Finisher attempts and rollouts are not in the 6.65M. |
| 3 | The gap is conversion after 16384, across the whole chain (§3) | Agree | Measured | The chain-survival table is from the 6.4M 8×6 network and needs re-measuring on B2 before it guides anything. |
| 4 | Lessons drawn from past experiments (§4) | Agree | Measured | All eight match our results. |
| 5 | Code issues: step size, lost pool, worker seeds, 32768 cap (§7.1, 7.3–7.5) | Partly | Code, Judgement | The facts are right (see above). The seeds and the cap are cheap to fix or count. The step size and the pool are not urgent. Detail below. |
| 6 | TC may hide conflict between tile scales (§7.2) | Partly | Judgement | The description of TC is correct. Whether such conflict exists and affects move choice is unmeasured, as the review says. Treated with row 10. |

### Representation

| # | Point | Verdict | Basis | Reason |
|---|---|---|---|---|
| 7 | Work-area tables, then an overflow symbol (§5.3; B2, E3a) | Agree | Measured | B2 is the largest gain from one change so far. An overflow symbol is the natural next test. |
| 8 | A work area that follows the chain (E3b) | Partly | Judgement | Reasonable later. It needs a deterministic, symmetry-safe anchor, which is easy to get subtly wrong, so it should follow the fixed-strip variants. |
| 9 | Compressed relative tuples (§5.1; E2) | Partly | Judgement | B2 supports "fewer symbols, more cells". The relative encoding of large tiles is the unproven part. Detail below. |
| 10 | Aliasing from halving; diagnostic E1 and stage conditioning E4 (§5.2) | Partly | Measured, Judgement | The evidence points both ways, and E1 only matters if it would trigger E4. Detail below. |
| 11 | Seven-tuples deferred (B3) | Agree | Judgement | |

### Learning rules

| # | Point | Verdict | Basis | Reason |
|---|---|---|---|---|
| 12 | Exact ranking update (§6.1; F1) | Partly | Code, Derived | The maths is right. We expect a ceiling of about +3k and would not run it first. Detail below. |
| 13 | All-action expected targets (§6.2; F2) | Agree | Measured | Our own teacherless finisher failed for exactly the reason given (experiments README, line 1217): TD revalued only the moves played, the rejected moves kept the base's higher values, and play drifted to them. F2 also needs no teacher, which suits the project's preference. Cost: expected backups already run at about 0.3 of normal speed. |
| 14 | Frozen targets, Double-Q (§6.2; F3) | Partly | Judgement | Worth running only if F2's targets prove unstable. No evidence yet that they would be. |
| 15 | Conversion-probability head (§6.3; G1) | Disagree | Judgement | As a term in move choice it changes the objective. As a diagnostic it is fine. Detail below. |
| 16 | Backward replay (§6.4; F4) | Disagree | Measured, Judgement | It addresses a shortage of games that we don't see. Detail below (with row 23). |
| 17 | Expected multi-step targets (§6.5; F5) | Disagree | Measured, Judgement | Our multi-step test gave +1–2k, under the pass mark. Detail below (with row 23). |
| 18 | Score potential (§6.6; F6) | Disagree | Derived | Learning the transformed value is identical learning from different starting weights. Detail below. |

### Conversion track

| # | Point | Verdict | Basis | Reason |
|---|---|---|---|---|
| 19 | Refit the finishers on the new base (C1) | Agree | Judgement | The first job once B2 ends. It shows the real distance to 400k. |
| 20 | Teacher gate: a teacher must improve greedy play before it trains anything | Agree | Measured | It matches our finding that stronger search teachers did not make better finishers. |
| 21 | Rollout teachers for earlier chain steps (C2, G2, G3) | Partly | Judgement | Conditional on two things: re-measuring chain survival on B2, since B2 has probably moved the losses, and the project's preference for plain TD. If F2 works, it may do this job without a teacher. |
| 22 | Work-area ablation in the 16384 finisher (C3) | Agree | Judgement | Low priority, as the review says. |

### Plan and process

| # | Point | Verdict | Basis | Reason |
|---|---|---|---|---|
| 23 | Principle: make each game teach more (roadmap §1) | Disagree | Measured, Judgement | The 8×6 base plateaued well inside the budget. Detail below. |
| 24 | Defer the final base until the screens are done (B5 later; §10 checklist) | Disagree | Judgement | B2 is already running on the base's schedule, so a candidate base exists at no extra cost. Detail below. |
| 25 | Screen features by adding them to a trained network for 500k–1M games (§7) | Partly | Measured, Judgement | Untested rather than contradicted. Detail below. |
| 26 | B2-N rate control | Disagree | Measured, Derived | Not needed at this effect size. Detail below. |
| 27 | Second seed for finalists (B6) | Agree | Judgement | |
| 28 | Holdout seeds, 5k and 2k pass marks, reading adjacent snapshots (§4) | Agree | Measured | These are our existing rules. The snapshot rule comes from the swing in row 2. |
| 29 | Phase 0: freeze the baseline, ledger, count 65536 chances, chain metrics | Agree | Judgement | We would skip the effective-step diagnostics (P0.3) unless B2's lead shrinks towards the pass mark. |
| 30 | Seven evidence levels and a hashed record for each arm (§4) | Disagree | Judgement | Process overhead, not compute. Detail below. |
| 31 | Count every rollout path as an episode (§11) | Owner's call | Judgement | Stricter than the papers we compare against. Detail below. |
| 32 | Budget split of 8M, 3M, 3M, 2M, 2M, 2M (§11) | Disagree | Measured, Judgement | Premature. Detail below. |
| 33 | "Exact model enumeration" allowed at training time (§1) | Owner's call | — | Fine if it means enumerating spawn outcomes, as expected backups do. Not allowed if it means solving a sub-game for a teacher. Needs clarifying. |
| 34 | Decision tree and definition of done (§12, §14) | Agree | Judgement | We are on the "B2 succeeds" branch, provisionally. |
| 35 | Five new modules and five scripts (review §10) | Disagree | Judgement | Build each only when its experiment is approved. Detail below. |
| 36 | Status of A1–D1 and the closed list (§3) | Agree | Measured | Except moving the base later (row 24). |

## Detail on the disagreements

### Rows 23, 16 and 17: are we short of games?

The roadmap's principle is to learn more from each game. Replay (F4), multi-step targets (F5) and frozen targets (F3) all follow from it. Our reading is that games have not been the binding limit for the 8×6.

**Evidence (Measured, 50,000 paired games per row):**

| 8×6 checkpoint | Games | Avg score | ≥16384 | ≥32768 |
|---|---|---|---|---|
| First stall | 2.4M | 305,681 | 73.3% | 7.3% |
| Second stall (after a reset) | 3.6M | 324,374 | 77.3% | 10.6% |
| Third stall (rate 0.005) | 4.6M | 334,115 | 79.2% | 12.5% |
| Fourth stall (rate 0.00125) | 5.6M | 330,357 | 78.6% | 11.7% |
| Second reset from 4.6M | 6.4M | 336,910 | 79.8% | 12.9% |

- From 4.6M to 6.4M the base gained 2.8k in 1.8M games. That gain disappeared once finishers were refitted on both networks (original roadmap, D1).
- Carrying older fixed-rate runs to 10M games reached 326–331k (experiments README, lines 1157–1158).
- TD(λ = 0.5) for the last 250k–500k games gave +1,911 ± 808 at 6.65M and +1,012 ± 810 at 6.9M, with +948 in the training average. That is under the 2k mark.
- The finished base used 6.65M of the 20M budget.

**Where we could be wrong.** This is about the 8×6. A larger network may need more games: B2 is at 2.9M and has not stalled, where the 8×6 stalled at 2.4M. If a larger network turns out to be still improving when the budget runs out, replay and multi-step targets become relevant again. Early in training games clearly matter (+18.7k from 2.4M to 3.6M); the claim is only about the plateau.

**On F5 specifically.** Expected backups and TD(λ) cannot currently be combined, as the review notes. Building a combined target is a substantial piece of work for an effect whose two parts measured about +2.7k (expected backups, training average) and +1–2k (λ).

### Row 18: the score potential (F6)

The review's algebra is correct: with Φ(board) = Σ tile × (log2(tile) − 1), a merge raises Φ by exactly its score, a spawned 2 adds 0 and a spawned 4 adds 4. The review also says that transforming the existing evaluator changes nothing, and proposes learning the transformed value W = V + Φ instead. We think that changes nothing useful either.

**Derivation (Derived, not run).** Write x for an afterstate, z for the spawned tile, r′ for the next reward and x′ for the next afterstate. Then Φ(x′) = Φ(x) + Φ(z) + r′.

1. The ordinary TD error is δ_V = r′ + V(x′) − V(x).
2. The review's backup for W has target W(x′) − Φ(z), so δ_W = W(x′) − Φ(z) − W(x).
3. Substituting W = V + Φ gives δ_W = V(x′) − V(x) + [Φ(x′) − Φ(x) − Φ(z)] = V(x′) − V(x) + r′ = δ_V.
4. At the end of a game the W target is Φ(x), so δ_W = Φ(x) − W(x) = −V(x), which is again δ_V with a target of 0.
5. Move choice is the same too: W(x_a) = r_a + V(x_a) + Φ(s), and Φ(s) is the same for every move.

So the errors, the moves and the features are identical, which makes the weight updates identical under both plain TD and TC (TC's sums are sums of these errors).

**What differs is only the starting point.** Φ is a sum of one term per cell, and every cell is read by at least one tuple, so the tables can represent Φ exactly. Learning W from zero weights is therefore the same as learning V from starting weights that represent −Φ. That start is worse in two ways:

- Every move ties at the start, where V from zero at least prefers the larger merge.
- The network has to learn Φ from play. A single 16384 contributes 16384 × 13 ≈ 213k that the tables must absorb. This quantity is known exactly, and V already leaves it out.

**It also clashes with halving.** Once a 16384 is on the board the tuples read the halved board. Different real boards then share table entries while having different Φ, so W is no longer representable there and its targets carry large offsets that V's do not.

**The other variant** (predicting expected merges by tile size, or the final tile structure, and recombining with the scoring formula) is not covered by this argument. We see it as the same family as row 15.

### Row 15: conversion-probability head (G1)

- **As a diagnostic** (fit it, check calibration, compare with rollouts, change no play): no objection.
- **As a blend** (Q′ = r + V + β·P): this changes what the player maximises, as the review says. The value already includes the worth of converting, so β double-counts unless it is tuned, and it would be tuned on the development seeds. A conversion gain bought with whole-game score is not a gain for this project.
- **As a decomposition** (conversion probability times conditional scores): more principled, but it means several quantities to learn instead of one, and move choice then depends on small differences in probability multiplied by scores of several hundred thousand. Close decisions are where that noise would hurt.

We would revisit this only if, after B2 and refitted finishers, conversion is still the gap and the diagnostic ranks moves better than the value does.

### Row 24: when to train the final base

The roadmap moves the final base behind the E, F and G screens, and its checklist requires most of them first.

- B2 is already running on the base's own schedule, matched to the 8×6 run. When it ends there is a candidate base at no extra cost.
- Repeated halving at play, refitted finishers, and a last phase with no late starts and expected backups are all measured ingredients. Putting them on the B2 network gives the actual distance to 400k.
- That distance decides how much of E, F and G is needed. Screening first means choosing among ten arms without knowing whether the gap is 5k or 30k.

We agree with the roadmap that a second seed (B6) and a frozen protocol must come before any headline number.

### Row 26: the B2-N control

The confound is real (Code): the small-tile readings train at the full per-weight rate, so the step a board takes is up to 25% larger when all 16 readings qualify.

Why we don't think it needs a control at this effect size:

- **The B2 snapshot is above anything the 8×6 reached at any rate (Measured).** In its first phase at 2.47M it scores 347,469, against 337,223 for the finished 8×6 control at 6.65M, after two resets and two rate cuts, on the same 10,000 seeds (+10,246 ± 1,892). A larger step can change how fast a plateau is reached; we have no case of it raising the plateau by this much.
- **The shape of the gain (Measured).** Conversion goes from 10.2% to 22.5%. Past rate comparisons at matched budgets differed by a few percent of score once training was under way.

What we concede: we have not measured how often the small-tile readings qualify, and early in training rates do matter a lot (doubling the rate added 15% at 200k games in early 4×6 screens). If B2's lead falls towards the 5k pass mark at a later stall, B2-N becomes worth running.

### Row 30: evidence levels and records

This is a judgement about overhead, not compute. Compute is cheap here: a 500k-game TD screen is under an hour and 50,000 evaluation games take about seven minutes a player.

- We already work with two levels (10,000 and 50,000 paired games), the two-snapshot rule and the pass marks. The roadmap's seven levels add names more than evidence.
- Each run already writes its settings, sessions and history (`manifest.json`, `methods.json`, `training_history.csv`).
- We would adopt checkpoint hashes for the frozen baseline (P0.1) and for anything in the final lineage. A hashed YAML record for every screening arm seems more than the screens need.

### Row 31: episode accounting

For the project owner to decide. Our view:

- The papers in the comparison table count training games (or moves). None counts teacher search as episodes.
- A rollout is a short continuation, not a game. Counting each as an episode makes the finishers look far more expensive than a per-move count would.
- We suggest reporting full training games, finisher attempts, teacher rollouts and total moves as separate lines, and stating the 20M limit against training games plus finisher attempts.
- We agree the ledger is needed either way, and that the PR's title ("at 6.65M games") overstates how little training the 362,514 player had. The ledger has not been compiled yet.

### Row 32: the budget split

- The phases are tied to components that have not passed a test. If F and G are not adopted, 5M of the allocation has no purpose.
- The one measured base needed 4.6M–6.65M games, not 8M; B2 may need more. We will know when it finishes.
- We would set the split after the recipe is chosen, and keep only the 20M ceiling and the contingency idea for now.

### Row 35: new modules and scripts

The review lists `features.py`, `ranking.py`, `counterfactual.py`, `conversion.py`, `replay.py` and five scripts. It says no large refactor is required first, which we agree with. Our only point is that each should be written when its experiment is approved, since several may never run.

## Detail on the main "partly" rows

### Row 5: step size and the late-start pool

- **Step size.** See row 26. A separate rate for the small-tile tables is a reasonable later tuning arm.
- **Pool.** Every run in the repository uses 100,000-game sessions, so all comparisons share the behaviour. The A4 result (+1,871 ± 808 and +2,931 ± 806 from dropping late starts in the last phase) reduces what is at stake further. Persisting the pool would be a new arm, as the review says, and we would not spend one on it now.
- **Seeds.** Seeding inside the worker is a small change worth making before the final lineage. The README's reproducibility claim needs qualifying now.
- **32768 cap.** Counting the positions where two 32768 tiles could merge is trivial and we will add it. We expect none at this level, but that is unmeasured.

### Row 9: relative tuples

- B2 is the "compressed eight-cell, 8 symbols" row of the review's own sizing table, so the general idea has support.
- For large tiles, halving already acts as a relative encoding: boards with a 16384 are read as if the tiles above the largest gap were one step smaller.
- A rank-based encoding goes further and, as the review notes, treats tiles that cannot merge as if they could.
- We would test the overflow symbol first (E3a) because it extends what worked, then one relative vocabulary.

### Row 10: aliasing, E1 and E4

Evidence for the hypothesis (Measured):

- Training with repeated halving lost 4.0k and 4.7k against control (A3).
- The network values a first 16384 about 50% too high, and afterstate values in the 16384 and 32768 stages are 77–94k too high against greedy rollouts (experiments README, lines 821–822).

Evidence against it being the main limit (Measured, with a Judgement step):

- Repeated halving at play gained 9.9k: after a 32768, shared and trained entries beat exact but untrained ones.
- Dedicated late stages and score residuals failed.
- B2's gain comes from a spatial feature with no stage information. Concluding from this that aliasing was not the main limit is our inference.

Our position: E1 costs little, but its only consumer is E4, and E4 sits close to approaches that have failed. We would run E1 only with a stated threshold that would trigger E4.

### Row 12: exact ranking update (F1)

- **Code.** The current update sets both targets first (teacher's move up by half the shortfall, student's move down by half), then applies them one after the other. The review is right that shared weights move twice and that the second error is measured after the first update.
- **Not measured.** How many weights the two afterstates share in window boards. That count is cheap and would show whether exact cancellation can matter.
- **Ceiling (Derived from the review's figures).** The final-window finisher converts 63.9% against its teacher's 68.1%. If the student matched the teacher exactly, the 32768 rate would rise from 17.9% to about 19.1%, worth about 3.2k at the review's 2.74k a point. F1 can close part of that. We have not worked out the same bound for the 16384-window finisher.
- **Control.** The proposal also replaces TC with a plain normalised step, which changes two things at once.
- **Timing.** It depends on finishers still mattering on a B2 base, so it follows C1.

### Row 25: warm-start screens

- The one case we have agrees with warm starts: four tuples added to a trained 8×6 gave +559 ± 794, and the same 12×6 trained from scratch also finished level (−1,440 at the last stall). So the screen gave the right final answer there.
- What is untested is the opposite case: whether a feature that works from scratch shows up when added to a trained network. Phase 2 depends on that.
- We propose a calibration: add the small-tile tables to the finished 8×6 base, train 500k–1M games, and see how much of B2's gain appears. If most of it does, the Phase 2 screens can be trusted.

## What we would do next

1. Let B2 finish. Play 50,000 paired games at each stall against the matching 8×6 stall, and add repeated halving at play.
2. Re-measure chain survival on the B2 network.
3. Make the finishers accept a base with small-tile tables, and refit them (C1).
4. Run the warm-start calibration (row 25).
5. Test the overflow symbol (E3a), then one relative vocabulary (E2a) if the calibration supports screening.
6. Run one screen of all-action expected targets (F2).
7. Train the final base on the best representation with a second seed, no late starts and expected backups in the last phase; refit the finishers; evaluate once on seeds 100,000–149,999.

Alongside: freeze and hash the 362,514 player, compile the ledger, seed the workers, count 65536 opportunities, and qualify the README's reproducibility claim.

## Questions for the reviewer

1. **Games.** What evidence suggests we are limited by games, given the plateau table under rows 23, 16 and 17? Is there a result that would change your view, or ours?
2. **F6.** The update errors for the transformed value equal the current ones, so learning it is today's learning from different starting weights. Is there an error in that derivation? If not, what would the experiment test?
3. **Relative tuples.** What do they add beyond what halving already shares, and which vocabulary would you try first?
4. **Aliasing.** What E1 result would justify E4? And how does E4 differ in kind from the dedicated stages and residuals that failed?
5. **F1.** Do you agree the ceiling is about 3k for the final-window finisher? Since the proposal also drops TC, what is the control?
6. **Warm-start screens.** Would the calibration in row 25 satisfy you that a 500k–1M screen can detect a feature that works from scratch? If not, what would?
7. **B2-N.** Does the argument in row 26 hold for you? Which measurement (for example, how often the small-tile readings qualify) would you want before accepting B2 without the control?
8. **Accounting.** Why count each short rollout as an episode when the comparison papers count games? Would separate lines for games, attempts, rollouts and moves be acceptable?
9. **Enumeration.** Does "exact model enumeration" mean spawn outcomes only? Solved sub-games are excluded here, even as a teacher.
10. **Teachers.** For the middle of the chain, is there a route that does not need a rollout teacher, other than F2?
11. **Reprioritising.** Given the interim B2 result, which items in roadmap v2 would you now cut, and which would you move up?
