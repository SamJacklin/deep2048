# Stream H: Split256 maturity

Branch `exp/stream-h-split256`, from `exp/tower-b8-c-g` (`757ea5a`). Run on the tower (AMD Ryzen 7 9850X3D, 8 cores /
16 threads, 27 GB) on 15 December 2026. ± is one standard error, paired game for game. The champion (Main 4.8M then
split512 seed 42 6.6M, depth 3, BOUNDARY=1) and every original checkpoint are unchanged. The final evaluation seeds
200,000 to 209,999 were not used, nor any cached prefix or board derived from them.

Split256 (`DOWNGRADE_RULE=split256`: on boards with a 16384, tiles of 128 and smaller as they are, the 256 read as
symbol 15, 512 and larger halved) was continued from its original 1M checkpoint on the fixed Split512 schedule. Training
was **stopped at 3.3M (3.4M saved)** for a substantial persistent deficit under depth 3 search (H6); the 4.6M to 6.6M
part of the schedule was not run. Nothing is adopted. This is one training seed.

## Answers

1. **Was the original 1M lineage recovered intact? Yes.** The MacBook's `games_1000000.npz` = `latest.npz` (sha256
   `e466ff19…`) was copied without touching that machine's runs. Its rule, tuples, small tables, metadata (1,000,000
   games, 10,623,593,642 moves), history (ends at 1M) and both temporal-coherence accumulators (finite, |E| ≤ A, nonzero
   on the same 66,640,837 entries as the weights) are as written. Resuming it for 1,000 games with the original trainer
   (`ea6ac9c`, a worktree) and the current one gives identical weights, both accumulators, metadata and history
   (`logs/identity.log`). The 60 original settings resolve identically from `train.sh` (`logs/preflight.log`); every
   option added since is at its off value. Nothing was reset or reconstructed.
2. **Does Split256 remain competitive as training matures? Greedily, roughly; under depth 3, no.** Greedy play is level
   to 2M and 2 standard errors behind at 3.3M. Under the champion's depth 3 search it is 5 to 9 points of conversion
   behind at every age from 1M to 3.3M, with no trend towards closing (tables below).
3. **Does it learn more efficiently per transition? No.** It plays almost exactly as many moves per game (41.67B
   transitions at 3.3M against Split512's 41.87B, 0.5% fewer), so equal games is equal transitions within 0.5%, and at
   every equal age it is level or behind.
4. **Does it perform better under full-width depth 3? No, worse.** At 1M the two are level at depth 1 (chain 54.7%
   against 54.8%) and depth 3 adds 2.3 points to Split256 but 10.6 to Split512. Whole games after Main at depth 3, seeds
   0 to 999: −15,434 ± 7,414 at 1M and −17,996 ± 7,542 at 2M. Not a search-compatibility bug: BOUNDARY=0 gives the same
   57.0%, and the search reproduces `vote.py` exactly (3,303 of 3,303).
5. **Does it improve conversion through the final quarter? No.** At 2M, against the same-machine Stream G control: q4
   −6.1 ± 1.1, q4b −6.5 ± 1.1 points, after the 32768 −10,216 ± 2,497. The original Split512 at 2M is level with that
   control (q4 −0.1, q4b −2.1, after the 32768 −994).
6. **Is the special-symbol position important? Yes, on this evidence.** Moving the symbol from the 512 to the 256,
   with everything else fixed, costs 5 to 9 points of depth 3 conversion. The anatomy points at the boundary itself:
   Split256 is far less decided on moves that make a 512 (median margin 1,733 against 7,313 before the 16384, 2,378
   against 5,196 after, at 3.3M), while symbol-15 reads, cross-stage sharing, value calibration and the first-16384
   transition are alike.
7. **Does it justify replacing Split512? No.** One seed cannot show an encoding is universally worse, but nothing here
   favours it, and its deficit is under the search the champion uses.

## Training (H1 to H3)

`train.sh` exports every setting (NETWORK=8x6, split256, TC, LATE_START 0.2 / 8192 / 10,000, small tables, THREADS=8,
288,832,981 weights) and runs 100,000-game sessions on the fixed schedule: 0.02 to 3.3M, one coherence reset at 3.3M
(applied to the 3.3M → 3.4M session: "Temporal coherence sums reset"), then 0.02 to 4.6M. Sessions from 1M: 24, all at
`757ea5a` with a clean tree, 13:18 to 21:28 (8.2 h wall), 58.7 CPU hours, peak 8.5 GB. 74 to 111 games a second (lower
while evaluations shared the machine). The original 0 to 1M ran on an Apple M4 (19.8 CPU hours, 10 sessions).

Snapshots: 1.5M, 2.0M, 2.5M, 3.0M, 3.3M and `latest.npz` (3.4M, resumable). The original stall rule, applied after
the fact (`stall.py`, which reproduces Split512's 3.3, 4.6, 5.6, 6.6M stalls and 5.2, 6.1M would-haves): phase 1's
criteria were first met at 2.5M, so the adaptive schedule would have moved on at 2.5M, not 3.3M. Recorded only.

Training average every 100,000 games (rolling 1,000): Split256 at 1.5M / 1.7M / 1.8M 396,071 / 389,089 / 398,936 against
the original Split512's 389,808 / 411,265 / 408,661 (32768 rate 31.0 / 29.1 / 31.8% against 28.0 / 34.0 / 34.3%).

## Benchmarks (H4)

The champion's own search throughout (`experiments/streamb/whole.py`, `vote.py`, `core.late_values`: full width, depth
3, BOUNDARY=1, halved root after a 32768), with the candidate's own rule (`logs/rulecheck.log`: the loaded layout equals
the split256 rebuild on 2,000 of 2,000 boards and differs from split512's on all). Greedy: 4,000 whole games, seeds
600,000 to 603,999, the network alone and after Main. chain and chain512: the network alone at depth 3 from 3,303 and
3,129 arrivals (source games 300,000+).

Split256 minus Split512 at the same age (original run at 1M, 2M, 3.3M, cross-machine; Stream G's fresh control at
1.5M, same machine):

| Age | Greedy alone | Main + net | chain | chain512 |
|---|---:|---:|---:|---:|
| 1M | +1,092 ± 3,964 | −570 ± 3,222 | −8.4 ± 1.2 | −8.1 ± 1.1 |
| 1.5M (G control) | −614 ± 4,191 | +1,409 ± 3,248 | −6.8 ± 1.1 | −6.1 ± 1.1 |
| 2M | −4,458 ± 4,170 | +3,857 ± 3,379 | −4.6 ± 1.1 | −7.0 ± 1.1 |
| 2.5M (vs Split512 3.3M) | −14,875 ± 4,344 | −3,395 ± 3,398 | −6.8 ± 1.1 | −8.6 ± 1.1 |
| 3.0M (vs Split512 3.3M) | −13,377 ± 4,327 | −4,157 ± 3,458 | −6.6 ± 1.1 | −7.5 ± 1.1 |
| 3.3M | −8,590 ± 4,333 | −2,615 ± 3,512 | −6.4 ± 1.1 | −8.6 ± 1.1 |

Conversion levels (chain / chain512): Split256 57.0 / 62.1 (1M), 61.9 / 64.7 (2M), 62.3 / 65.1 (3.3M); Split512 65.4 /
70.2, 66.5 / 71.7, 68.8 / 73.7; Stream G control 64.2 / 70.0 (1M), 67.0 / 73.4 (2M); champion network 6.6M 71.4 / 75.3.
Split256 at 3.3M converts worse than Split512 at 1M. The Stream G control sits within 1.7 points of the original
Split512 at 1M and 2M, so the cross-machine comparison is not what separates them.

Depth 3 whole games, Main's cached depth-3 handovers then the network (seeds 0 to 999; the champion's games on these
seeds are reproduced 16 of 16, `logs/d3-parity.log`):

| Network | Average | 32768 | vs Split512 same age | 32768 points | vs champion |
|---|---:|---:|---:|---:|---:|
| Split512 1M | 507,669 | 44.9% | | | −53,589 ± 7,655 |
| Split256 1M | 492,235 | 42.2% | −15,434 ± 7,414 | −2.7 ± 2.2 | −69,023 ± 7,479 |
| Split512 2M | 535,031 | 52.7% | | | −26,227 ± 7,919 |
| Split256 2M | 517,034 | 48.3% | −17,996 ± 7,542 | −4.4 ± 2.2 | −44,223 ± 7,857 |
| Champion (6.6M) | 561,258 | 58.3% | | | |

Late benchmarks at depth 3 (conversion of the first-16384 arrivals to the 32768, points; after the 32768, score of the
2,313 games), against Stream G's control at 2M:

| Network | q4 | vs control | q4b | vs control | After 32768 | vs control |
|---|---:|---:|---:|---:|---:|---:|
| G control 2M | 61.3% | | 61.0% | | 705,514 | |
| Split512 2M | 61.3% | −0.1 ± 1.2 | 58.9% | −2.1 ± 1.1 | 704,519 | −994 ± 2,544 |
| Split256 2M | 55.2% | −6.1 ± 1.1 | 54.5% | −6.5 ± 1.1 | 695,298 | −10,216 ± 2,497 |
| Split256 3.3M | 54.1% | | 56.5% | | 698,385 | |
| Champion network 6.6M | 64.5% | +3.2 ± 1.2 | 65.0% | +4.0 ± 1.1 | 715,878 | +10,364 ± 2,520 |

Split256 at 3.3M against Split512 at 2M: q4 −7.1 ± 1.2, q4b −2.4 ± 1.2. Against Split512 at 3.3M (its late set was run
later, in Stream I: `experiments/stream-i-split1024/logs/compare-late-3.3M.log`): q4 −8.3 ± 1.1, q4b −5.1 ± 1.1, after
the 32768 698,385 against 710,830, −12,445 ± 2,448.

**Depth dependence** at 1M, chain / chain512 conversion (`logs/chain-depth1-1M.log`, `searchvar-1M.log`):

| Depth | Split256 | Split512 |
|---|---|---|
| 1 | 54.7 / 61.4 | 54.8 / 62.4 |
| 2 | 56.6 / 58.6 | 63.2 / 66.7 |
| 3 | 57.0 / 62.1 | 65.4 / 70.2 |

## Why it differs (H5, `anatomy.py`, `logs/anatomy-*.log`)

2,000 greedy games of the network alone (seeds 700,000+), every move recorded; Split256 against Split512 at the same age.

| | 2M Split256 | 2M Split512 | 3.3M Split256 | 3.3M Split512 |
|---|---:|---:|---:|---:|
| Late reads holding symbol 15 | 16.6% | 15.7% | 17.1% | 15.7% |
| Late-read weights also read early | 47.2% | 47.5% | 47.7% | 48.4% |
| Median margin, moves making a 256, early / late | 4,920 / 3,334 | 2,030 / 2,957 | 4,009 / 3,070 | 1,812 / 2,806 |
| Median margin, moves making a 512, early / late | 2,084 / 2,647 | 8,640 / 6,199 | 1,733 / 2,378 | 7,313 / 5,196 |
| Median margin, moves making a 1024, early / late | 2,558 / 1,646 | 3,187 / 3,422 | 2,489 / 1,411 | 3,090 / 2,955 |
| TD error at the first 16384 (mean) | +14,366 | +15,419 | | |
| Late value − realised, last quarter | +123,701 | +114,958 | +110,591 | +111,136 |
| Greedy / depth 3 agreement, late boards | 72.0% | 70.5% | 69.9% | 70.2% |

- The symbol-15 read share, cross-stage visitation, the first-16384 transition and late value calibration (the
  realised-return correlation is 0.19 to 0.21 in the last quarter for both) are alike. Neither encoding shares more
  weights across stages or reads the symbol much more.
- The consistent difference is at the 512 (and the late 1024): Split512's moves that make a 512 have median margins
  three to four times Split256's, at both ages and in both stages. Under Split256 the late 512 is read as a halved
  tile, sharing entries with the early 256, while the 256 gets the symbol; under Split512 the late 512 has the symbol
  and the late 1024 shares with the early 512. A less decided value at the tile sizes the depth 3 search mostly weighs
  in late play is consistent with search adding less, but this is descriptive, not a demonstrated cause.
- Greedy / depth 3 agreement differed at 2M (72.0 against 70.5%: search changes fewer of Split256's moves) but not at
  3.3M (69.9 against 70.2%), so it does not explain the persistent gap on its own.

## Deferred evaluations and why

Stopped at the instruction closing Stream H (the depth 3 deficit was judged sufficient evidence):
- 3.3M depth 3 whole games (1,000 seeds) for Split256 and Split512, and Split512's 3.3M late benchmarks;
- 4,000-game paired depth 3 confirmation and fresh-seed confirmation (only called for if competitive; it was not);
- the 4.0M to 6.6M checkpoints and their benchmarks (training stopped at 3.3M under H6);
- the cross-stage interference measurement (`experiments/interference/measure.py`, ~10 GB): the anatomy's visitation
  answered the sharing question at lower cost.

## Compute

| Work | Wall | CPU | Peak memory |
|---|---:|---:|---:|
| Training 1M → 3.4M (24 sessions) | 8.2 h | 58.7 h | 8.5 GB |
| Greedy + chain evaluation, per checkpoint | ~5 min (8 threads) | | |
| Late set (q4, q4b, after 32768), per checkpoint | ~85 min (8 threads) | | |
| Depth 3 whole games, 1,000 seeds | ~31 min (8 threads) | | |
| Anatomy, 2,000 games + 3,000 depth 3 boards | ~2.5 min | | |

## Deviations

- The first watcher was started untracked; a `pkill -f watch.sh` matched its own shell and stopped it. It was relaunched
  as a tracked task with no evaluation lost. Exact PIDs were used from then on.
- Comparisons at 2.5M and 3.0M are against Split512 at 3.3M (no original Split512 checkpoint exists at those ages);
  the original Split512 run is on an Apple M4, Split256 from 1M on the tower. Stream G's control (tower) is the
  same-machine check at 1M to 2M.
- Correction: Split256's 3.3M after-32768 run was reported here as cancelled. Killing `final-3.3M.sh` and
  `eval-late.sh` by PID did not stop their running Python child, which completed all 4,000 games at 22:41
  (`post32-g-h-s256-3300k-d3-4000.npy`). The result is complete and is now in the late table above.
- The training loop was stopped by PID between sessions; the running 3.3M → 3.4M session was left to finish and save.

## Reproduce

    bash experiments/stream-h-split256/identity.sh                       # H0 resume identity (needs the ea6ac9c worktree)
    uv run python experiments/stream-h-split256/preflight.py             # settings against the original manifest
    uv run python experiments/stream-h-split256/rulecheck.py
    bash experiments/stream-h-split256/train.sh 3400000                  # resumes from latest.npz
    bash experiments/stream-h-split256/eval.sh TAG CHECKPOINT            # greedy alone, Main + net, chain, chain512
    bash experiments/stream-h-split256/d3.sh TAG CHECKPOINT 0 1000       # depth 3 whole games after Main
    bash experiments/stream-g/eval-late.sh h-TAG CHECKPOINT              # q4, q4b, after the 32768
    uv run python experiments/stream-h-split256/anatomy.py CHECKPOINT TAG 2000
    uv run python experiments/stream-h-split256/compare.py BASE TAG...
    uv run python experiments/stream-h-split256/compare_late.py BASE TAG...
    uv run python experiments/stream-h-split256/stall.py experiments/stream-h-split256-42/training_history.csv
