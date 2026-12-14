# Stream B8: sparse policy intervention

Branch `exp/tower-b8-c-g`, from Stream B (`streamb/gameplay-tower`, `7e8deda`). Run on the tower (AMD Ryzen 7 9850X3D,
8 cores / 16 threads, 27 GB) on 14 December 2026, 18:50 to 19:11. ± is one standard error, paired game for game.
The reference player and the champion were not changed, no checkpoint was written, and the final evaluation seeds
200,000 to 209,999 were not touched (the scripts refuse them).

## Answers

- **Does a single sparse override improve gameplay? No.** At most one override per game, accepted at 5% of eligible
  disagreements: −0.33 ± 0.63 points of conversion on chain and −0.03 ± 0.40 on chain512. On the games where it
  actually overrode (62.6% and 32.0%), the difference is −0.53 ± 1.01 and −0.10 ± 1.24 points. B4's rollouts priced
  such a move at +6,000 to +8,000 points, which is about +2.4 points of conversion at Stream B's 3,300 points per point
  (B3). On chain that is about 3 standard errors above what was observed.
- **Do infrequent repeated overrides improve gameplay? No.** With an independent 5% at each eligible disagreement and
  no cap (1.02 and 0.41 overrides a game): −0.85 ± 0.69 and −0.48 ± 0.41 points.
- **Does intervention frequency explain the failure of the unrestricted vote? No.** On the same benchmarks the
  unrestricted vote (the negative control: every eligible disagreement overridden, 19.7 and 7.1 times a game) loses
  −1.79 ± 1.06 and −1.82 ± 0.98 points. The point estimates are ordered by frequency, but limiting the policy to zero
  or one change does not turn the loss into a gain. Single changes show no gain either, so the failure is not only an
  effect of overrides piling up.
- **What remains unresolved.** A real effect of up to about +0.9 points (chain, once; upper end of a 95% interval) is
  not excluded. The sparse policies and the B4 rollouts draw positions from different distributions: B4 sampled roots
  uniformly over the last quarter of 700 source games, while these overrides fall at the eligible disagreements after the
  chain arrivals. Individual counterfactual preferences are not shown to be wrong. What is shown is that following them
  prospectively, under these rules, does not improve play.

Outcome **C** of the assignment: neither sparse policy helps. The independent-quarter extension was not run, because
neither policy showed a positive signal. No other frequency was tried, as instructed.

These players use 24.4M games of training ancestry (Main 4.8M plus seeds 42, 43 and 44). Even a positive result would
have been diagnostic only.

## B8.0 Verification of Stream B's counterfactual data (`verify.py`, `replay.py`, `verify.log`)

**Milestone termination.** `rollouts.py` makes the forced root move, spawns its tile and calls `core.play_on`, which
tests for the first 32768 (and for two 32768s) only after a move of its own. A forced move that itself made the
milestone would have been followed by one more player move. The bug is real but latent. In all five rollout files
(`roll-q4ref42-d3`, `roll-ref42-d3`, `roll-ref42-d1`, `roll-ref44-d3`, `roll-ref44-d1`; 48,672 continuations) **no
continuation is affected**. No pre-32768 root holds two 16384s, except one root in `roots-ref44` that was never played
out, and no forced move after the 32768 made a second one. No label needed correcting. `roll-q4ref42-d3-corrected.npz` (identical
to the original, with an empty `corrected` index) is the copy Stream C reads. `rollouts.py` now has a guard that ends such a continuation at the forced
move. It changes none of the saved rows.

Other checks, on every row of the five files:

| Check | Result |
|---|---|
| Forced move legal on the real board | 48,672 of 48,672 |
| `ret = rewards + POST · made` (immediate reward counted once, POST only when the 32768 is made) | all rows |
| `rewards` ≥ the forced move's reward | all rows |
| Pre-32768 rows end by death (code 0) or the first 32768 (code 1), and `made` matches the last board | all rows |
| Truncated rows (move limit) | 0 (`MAXMOVES` 0) |
| Continuation network = the reference (network 0) | all five files |
| Checkpoint sha256 saved in the roots files = the files now | seeds 42, 43, 44 all match |
| Exact replay of 48 random continuations of `roll-q4ref42-d3` (forced move, tile from the `[root, seed, rep, 20261214]` generator, then `play_on`) | 48 of 48 identical in return, moves and last board |

The second 32768 cap is handled by `has_two_top_tiles` in `play_on` (code 2, one row in `roll-ref44-d1`). Spawn timing:
the forced move's tile is drawn before the player's first move from the same generator, and the replay confirms it.

**Report corrections** (made in `experiments/streamb/README.md`). The summary said that cheap features reach an
out-of-sample r of at most 0.1. The larger last-quarter run reached r 0.118 to 0.167, with the sign right 50 to 51% of
the time against a 50% majority. That is weak evidence, not a decision rule; the B6 table and summary now say so.
"The last quarter decides the game" now reads "most lost games end in the last quarter". This says where games end,
not which decisions lost them.

## B8.1 to B8.2 Policies and screen (`sparse.py`, `run.sh`, `analyze.py`, `logs/`)

Eligibility, as in the unrestricted vote: seeds 43 and 44 choose the same depth 3 move, and it differs from seed 42's.
Every move comes from the reference search, `core.late_values` (full width, depth 3, BOUNDARY, halved root after a
32768, each network with its own transposition table). Whether to accept is decided by a generator of its own, seeded
`[source seed, 20261215]` and drawn only at eligible disagreements; the tile generator is never touched by it. Every
policy starts each arrival from the same tile-generator state. Up to its first override a policy's game is the
reference's move for move, so the games that receive an override are chosen by information available before it. The
two sparse policies share their draws, so their first override is the same. After a divergence the tiles fall on
different boards, so the trajectories are no longer paired move for move.

`ref` reproduces the benchmarks' saved reference games: 3,303 of 3,303 (chain) and 3,129 of 3,129 (chain512) scores
identical.

| Benchmark | Policy | Makes the 32768 | Difference (points) | Score difference | Eligible a game | Overrides a game | Games with an override | Difference on those games |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| chain, 3,303 | reference | 71.4% | | | | | | |
| | B8-A once | 71.0% | −0.33 ± 0.63 | −208 ± 425 | 12.9 (to the first override) | 0.63 | 62.6% | −0.53 ± 1.01 |
| | B8-B sparse | 70.5% | −0.85 ± 0.69 | −554 ± 459 | 20.9 | 1.02 | 62.6% | −1.35 ± 1.10 |
| | all (control) | 69.6% | −1.79 ± 1.06 | −1,236 ± 710 | 19.7 | 19.70 | 100% | −1.79 ± 1.06 |
| chain512, 3,129 | reference | 75.3% | | | | | | |
| | B8-A once | 75.3% | −0.03 ± 0.40 | −31 ± 264 | 6.5 | 0.32 | 32.0% | −0.10 ± 1.24 |
| | B8-B sparse | 74.8% | −0.48 ± 0.41 | −328 ± 274 | 8.1 | 0.41 | 32.0% | −1.50 ± 1.29 |
| | all (control) | 73.5% | −1.82 ± 0.98 | −1,245 ± 651 | 7.1 | 7.13 | 99.1% | −1.84 ± 0.99 |

Overrides per game, B8-B: chain 0: 1,235, 1: 1,146, 2: 631, 3: 215, 4: 61, 5: 11, 6: 4; chain512 0: 2,127, 1: 777,
2: 188, 3: 29, 4: 8.

**Where the interventions fall.** The first override comes a median 97 moves after the chain arrival and 106 after
chain512's. That is 21% and 46% of the way to the reference's stop. A real 512 was on the board at 18% of chain's first
overrides and 26% of all of B8-B's, and at 66 to 72% on chain512.

The table below breaks B8-A down by position. These subgroups are descriptive. The position is measured against the
reference's own game length, which is known only after the game, so the bins are not prospective.

| | 0-25% | 25-50% | 50-75% | 75-100% |
|---|---|---|---|---|
| chain | −1.1 ± 1.4 (1,151) | −1.4 ± 2.4 (423) | +0.4 ± 3.1 (252) | +2.9 ± 1.5 (242) |
| chain512 | −1.1 ± 2.5 (377) | +4.9 ± 4.1 (144) | −9.4 ± 4.3 (85) | +1.0 ± 1.0 (396) |

Eight bins, no consistent pattern. chain512's 294 first overrides without a 512 all fall in the last ~20 moves before
a 32768 that both games make: their conversion difference is exactly 0 (scores differ).

## Compute

Evaluation games only; nothing was trained. Model-based search calls are depth 3 root searches, one per network asked.

| Run | Moves played | Depth 3 root searches | Wall | CPU |
|---|---:|---:|---:|---:|
| chain ref / once / sparse / all | 1,506,188 / 1,507,173 / 1,504,458 / 1,486,660 | 1.51M / 3.21M / 4.51M / 4.46M | 72 / 153 / 212 / 206 s | 1,020 / 2,378 / 3,278 / 3,236 s |
| chain512 ref / once / sparse / all | 734,779 / 732,474 / 731,286 / 717,851 | 0.73M / 1.96M / 2.19M / 2.15M | 42 / 90 / 104 / 99 s | 511 / 1,350 / 1,549 / 1,527 s |
| B8.0 replay | 48 continuations at depth 3 | | ~1 min | |

16 threads, peak resident memory 3.8 GB (three networks).

## Reproduce

    uv run python experiments/stream-b8/verify.py experiments/streamb/b4/roots-q4ref42.npz experiments/streamb/b4/roll-q4ref42-d3.npz OUT.npz
    uv run python experiments/stream-b8/replay.py experiments/streamb/b4/roots-q4ref42.npz experiments/streamb/b4/roll-q4ref42-d3.npz 48
    bash experiments/stream-b8/run.sh > experiments/stream-b8/logs/screen.log      # ~20 minutes, 16 threads
    uv run python experiments/stream-b8/analyze.py chain chain512

Benchmarks: `arrivals-chain-split512-d3-4000-from300000.pkl` (sha256 `7d5da520…`) and
`arrivals-chain512-split512-d3-4000-from300000.pkl` (`bc31776e…`), from `origin/exp/stream-a-search-audit`. Their
hashes match that branch's MANIFEST, and both record their source as `arrivals-q4b-…-from300000.pkl` (`1baca7e1…`, which
matches the local file). Per-game results: `experiments/stream-b8/games/{chain,chain512}-{ref,once,sparse,all}.npz`.
These hold per game the score, tile, moves, eligible disagreements, overrides and up to 64 overrides' (move, gap
exponent, real 512).
