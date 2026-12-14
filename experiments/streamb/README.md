# Stream B: gameplay and decision quality from the existing networks (tower)

Branch `streamb/gameplay-tower`, from `cc847d7` (the reviewed reference; `origin/feat/targeted-td` fast-forwarded to it on
14 December). Everything here is new scripts and outputs; no training code or checkpoint was changed. Seeds 200,000 to
209,999 are not read (the scripts refuse them; `prefix-final-*` files are never opened). Tower: 16 logical CPUs, 27 GB;
CPUs 0-7 carried the `goal260k` training run (user-requested earlier) until it ended, so Stream B ran on CPUs 8-15.

## Executive summary

- **No new player.** Nothing measured here beats the reference (Main, then split512 seed 42 6.6M, BOUNDARY=1,
  depth 3: 566,149 ± 3,083 on seeds 0-3,999). No player is adopted or frozen.
- **The earlier checkpoints are not better (B1).** 5.6M's +1.6 ± 1.1 points on the original quarter benchmark
  becomes −1.2 ± 1.1 on the independent one; 6.1M is +0.6 ± 1.1; after the 32768, 5.6M is −2.7k ± 2.5k and 6.1M
  −1.8k ± 2.5k.
- **Main's opening is not shown to matter for seed 42 (B2).** Seed 42 alone scores about the same as Main then seed
  42 (+3.3k ± 6.2k for the handover over 2,000 paired seeds); for seed 44 the handover helps (+20.6k ± 8.7k), through conversion of the
  16384, not through reaching it.
- **Most lost games end in the last quarter (B3).** 95.8% reach a 16384; 32.6% of those then die in the last quarter at
  full lap mass, and each point of 16384-to-32768 conversion is worth about 3,300 a game. This locates where games end,
  not where the decisions that lose them were made: those may lie earlier (amended in Stream B8.0).
- **Network disagreements are near-ties and coin flips (B4).** Seeds 42, 43 and 44 choose different depth 3 moves at
  12-22% of positions, almost always where all of them see a gap of ~100 points; played out, the other network's
  move is neither better nor worse at any stage reliably, except in a larger last-quarter sample where it looked
  better one move at a time (+5.9k ± 3.7k, +8.2k ± 3.5k), a gain B5 shows no player can collect.
- **Cheap board features cannot reliably tell the better move (B6):** out-of-sample r ≤ 0.1 in the first four runs and
  0.118-0.167 in the larger last-quarter run, with the sign right 50-51% of the time (majority 50%): weak, not a decision
  rule (amended in Stream B8.0; the summary first said r ≤ 0.1 throughout).
- **No combination helps (B5).** Seed 43 switched in just after the 32768: −870 ± 2,400. A last-quarter majority
  vote of the three networks: −2.6 ± 1.1 points of conversion, although B4's one-move rollouts had favoured the
  other networks' last-quarter moves (+6-8k a disagreement). **B7 was not applicable.**
- **Recommendation:** further points need better last-quarter learning, not recombining the existing networks.

## B0. Reference and evaluation environment

**Checkpoints on the tower** (`checkpoint-hashes.txt`):

| Network | Path | sha256 | Games |
|---|---|---|---|
| Main | `checkpoints/ntuple/small-three-nolate/latest.npz` | `73007d74…681739a` | 4.8M |
| split512 seed 43 | `…-split512-seed43/stall_6400000.npz` | `8ab19697…1a8a35` | 6.4M |
| split512 seed 44 | `…-split512-seed44/stall_6600000.npz` | `98704e74…60ce2` | 6.6M |
| split512 seed 44, 5.6M / 6.1M | `…-seed44/stall_5600000.npz`, `would_stall_6100000.npz` | `eaef4b75…`, `e28725ba…` | |
| split64 seed 42 | `…-split64/latest.npz` | `9655030b…2c955` | 6.4M |
| **split512 seed 42 (the reference), 5.6M, 6.1M, 6.6M** | `…-split512/stall_5600000.npz`, `would_stall_6100000.npz`, `stall_6600000.npz` (copied from the MacBook on 14 December, below) | `cd89ece3…`, `b7b6a1d7…`, `a9668d82…cda5118` | 6.6M |

At first the reference Split512 seed 42 checkpoints were only on the MacBook, and the one bounded repair (pulling them
over SSH) was refused (`Permission denied (publickey,password,keyboard-interactive)`). B2 and B4 were begun on seed 44
as a stated stand-in; once the user authorised the tower's key the checkpoints were copied, and B1, B2 and B4 were
run with seed 42 as specified (the seed 44 runs are kept as a second seed).

**Cached boards and their provenance** (from each pickle's own metadata):

| File | Made by | Seeds |
|---|---|---|
| `prefix-main-d3-4000-from0.pkl` | Main, depth 3, to the first 16384 (sha256 matches) | 0-3,999 |
| `prefix-holdout-d3-4000-from100000.pkl` | the same | 100,000-103,999 |
| `arrivals-q4-d3-4000-from0.pkl` | Main, then **split64** (not split512) to the first 16384+8192+4096 | 0-3,999 (3,585 arrive) |
| `arrivals-q4b-split512-d3-4000-from300000.pkl` | Main, then split512 seed 42 6.6M | 300,000-303,999 (3,626) |
| `post32-q4-split512-beta0-boundary-to32-d3-4000.pkl` | boards at the first 32768 of seed 42 played from the split64-made arrivals | 2,313 boards |

So the original quarter benchmark's arrivals are split64's; the independent set (q4b) is the champion's own.

**Reference values, recomputed from the saved per-game files** (`quarter.py`, `post32.py report`) — all agree with the
assignment and the repository:

| Benchmark | Seed 42 6.6M | 5.6M | 6.1M | seed 43 | seed 44 |
|---|---|---|---|---|---|
| Original quarter (3,585): conversion | 64.5% ± 0.8% | 66.1% (+1.6 ± 1.1) | 64.8% (+0.3 ± 1.1) | 63.0% (−1.6 ± 1.1) | 63.3% (−1.2 ± 1.1) |
| rewards to milestone or death | 76,855 | +1,239 ± 776 | +229 ± 778 | −1,091 ± 795 | −979 ± 815 |
| Independent quarter (3,626): conversion | 65.0% ± 0.8%, rewards 77,111 | not played | not played | | |
| Post-32768 (2,313): points added | 262,827 ± 1,756, second 16384 62.4% | | | 257,695 (−5,132 ± 2,457) | 258,276 (−4,551 ± 2,498) |

**Replay parity on the tower.** `dual.py` seed 43 from the original arrivals 0-199 (BOUNDARY=1, TO32=1): 200 of 200
scores and last boards identical to the MacBook's file (`logs/b0-parity.log`). `core.py` (this stream's search, dual.py's
semantics) matches dual.py on 36 arrivals; `whole.py` matches the saved Main→seed 43 greedy games on 300 of 300 seeds and
reproduces Main's cached depth 3 handovers (score and board) on seeds 0-7.

**Throughput (8 CPUs of the tower):** 200 arrival-to-32768 continuations at depth 3 in 98 s with loading (~25 min for a
whole quarter benchmark); a whole depth 3 game ≈ 49 thread-seconds (1,000 whole games ≈ 100 min); greedy continuations
≈ 0.1 thread-second. 4.0 GB resident per evaluation process.

The seed 42 checkpoints were later copied from the MacBook (14 December, rsync over SSH once the tower's key was
authorised): `stall_5600000.npz` `cd89ece3…251626`, `would_stall_6100000.npz` `b7b6a1d7…29163a`, `stall_6600000.npz`
`a9668d82…cda5118`, each identical to the MacBook's (`shasum -a 256` there) and 6.6M identical to the arrivals file's
record. Every experiment below that names seed 42 used them; the seed 44 runs are kept as a second seed.

## B1. Earlier seed 42 checkpoints on the independent benchmarks

Independent quarter benchmark (`arrivals-q4b-…-from300000.pkl`, 3,626 arrivals made by seed 42 6.6M; BOUNDARY=1,
TO32=1, depth 3; `logs/b1-q4b.log`), paired with 6.6M on the same arrivals and tiles:

| Checkpoint | Makes the 32768 | Minus 6.6M | Rewards to milestone or death | Minus 6.6M | On the original benchmark (for comparison) |
|---|---|---|---|---|---|
| 6.6M | 65.0% ± 0.8% | — | 77,111 | — | 64.5% |
| 5.6M | 63.8% ± 0.8% | −1.2 ± 1.1 points | 76,173 | −938 ± 792 | +1.6 ± 1.1 points |
| 6.1M | 65.6% ± 0.8% | +0.6 ± 1.1 points | 77,410 | +299 ± 795 | +0.3 ± 1.1 points |

After the first 32768 (the 2,313 boards of `post32-q4-…pkl`, to the end of the game; `logs/b1-post32.log`):

| Checkpoint | Added after the 32768 | Second 16384 | Minus 6.6M |
|---|---|---|---|
| 6.6M | 262,827 ± 1,756 | 62.4% | — |
| 5.6M | 260,102 ± 1,759 | 61.2% | −2,724 ± 2,500 |
| 6.1M | 261,066 ± 1,779 | 61.1% | −1,760 ± 2,515 |
| seed 43 6.4M / seed 44 6.6M (for comparison) | 257,695 / 258,276 | 60.5% / 60.3% | −5,132 ± 2,457 / −4,551 ± 2,498 |

**Reading.** 5.6M's lead on the original quarter benchmark (+1.6 ± 1.1) reverses on the independent one (−1.2 ± 1.1):
it was the best of three checkpoints read on one set of 3,585 boards, and the independent set shows the expected
regression. None of the three checkpoints is distinguishable from another on either stage; 6.6M stays the reference,
and no earlier checkpoint is a candidate.

## B2. Does Main's part of the game help? Main then the network against the network alone

`whole.py`, depth 3, seeds 0-999, the same seeds and dealing for both arms (`logs/b2-paired.log`). "Main then" carries
Main's cached depth 3 handovers on; "alone" is the network playing every move (plain search to the first 16384, then
BOUNDARY=1 and the halved root after a 32768, as the player). Differences are game for game over the seeds (the two
games of a seed share their tiles until the first different move; ± is the se of the per-seed difference).

| | seed 42: Main then | seed 42: alone | Difference | seed 44: Main then | seed 44: alone | Difference |
|---|---|---|---|---|---|---|
| Average score | 561,258 | 562,714 | **−1,456 ± 8,902** | 571,050 | 550,416 | **+20,635 ± 8,676** |
| Reaches 16384 | 95.8% | 95.9% | −0.1 ± 0.9 points | 95.8% | 95.4% | +0.4 ± 0.9 points |
| Reaches 32768 | 58.3% | 57.3% | +1.0 ± 2.3 points | 60.7% | 55.3% | +5.4 ± 2.2 points |
| Second 16384 after it | 34.8% | 36.8% | −2.0 ± 2.2 points | 37.4% | 32.3% | +5.1 ± 2.2 points |
| 16384 to 32768 (both arms reach 16384) | 60.8% | 59.4% | +1.4 ± 2.3 points | 63.6% | 57.9% | +5.7 ± 2.3 points |

**Seed 42 on 1,000 more seeds** (1,000-1,999, run in the extra time; `logs/b2-seed42-2000.log`):

| | Seeds 1,000-1,999: Main then | alone | Difference | Seeds 0-1,999 pooled: Main then | alone | Difference |
|---|---|---|---|---|---|---|
| Average score | 567,721 | 559,579 | +8,142 ± 8,504 | 564,489 | 561,147 | **+3,343 ± 6,155** |
| Reaches 16384 | 95.7% | 96.3% | −0.6 ± 0.9 points | 95.8% | 96.1% | −0.4 ± 0.6 points |
| Reaches 32768 | 59.5% | 57.9% | +1.6 ± 2.2 points | 58.9% | 57.6% | +1.3 ± 1.6 points |
| 16384 to 32768 (both reach 16384) | 62.4% | 60.0% | +2.4 ± 2.2 points | 61.6% | 59.7% | +1.9 ± 1.6 points |

**Reading.** Neither arm reaches the 16384 more often: up to the 16384 the split512 networks play as well as Main. For
seed 42 the single network is about as good as the two-network player (+3.3k ± 6.2k for the handover over 2,000
seeds; a gain above ~16k is ruled out at 2 se, a loss of more than ~9k likewise). For seed 44 the handover is worth
+20.6k ± 8.7k, all of it in converting the 16384 (+5.7 ± 2.3 points): seed 44's own boards at the 16384 convert worse
than Main's. The two seeds weighted equally (seed 42 on 2,000 seeds, seed 44 on 1,000): +12.0k ± 5.3k, driven by seed 44. The handover is not shown to matter for the reference; it is kept
because it is the measured player, not because it is shown to help. Playing seed 42 alone would be a
simplification, not an improvement in score.

## B3. Where the points are: stage decomposition and headroom

`stages.py` on the saved whole games (`logs/b3-stages.log`). Champion (Main to the first 16384, split512 seed 42 6.6M
with BOUNDARY=1 after it), depth 3:

| | Seeds 0-3,999 | Seeds 100,000-103,999 |
|---|---|---|
| Average | 566,149 ± 3,083 | 561,792 ± 3,099 |
| Reach 16384 / 32768 | 95.8% / 59.2% | 95.5% / 58.6% |
| 32768 given 16384 | 61.8% | 61.4% |
| Average given 32768 / 16384 without 32768 / no 16384 | 714,225 / 372,453 / 163,638 | 712,049 / 371,445 / 161,736 |
| Score at the first 16384; added after it | 210,069; 373,617 | 210,068; 370,356 |

Where the games with a 16384 and no 32768 die (share of the games that reach 16384): 2.5% in the 16384 stage, 3.1%
with 16384+8192, **32.6% in the last quarter** (16384+8192+4096), with the lap's mass at a median 0.97 of a full
16384 at death: they die one merge chain short. The chain left at death runs down to 4096 (10.5%), 2048 (13.4%),
1024 (14.9%), 512 (15.6%), 256 (14.1%) or lower (24.8%): there is no single depth at which the chain breaks.

Sensitivities (each alone; not forecasts): +1 point of 16384 reach is worth +4,200 a game at the current conversion;
+1 point of conversion +3,275 (a converted game is worth 341,771 more than a 16384 game that dies); +5,000 / +10,000
on every 32768 game +2,961 / +5,923.

**Reading.** 16384 reach is at 95.8% and B2 shows no network reaches it more often; the stage before the 16384 has
little headroom (at most ~4 points × 4,200 ≈ 17k, and nothing reached any of it). The last quarter is where most lost
games end: one third of the games that make a 16384 die there (this says where they end, not which decisions lost them), at full mass, and each point of conversion is worth about
3,300. After the 32768 the remaining spread between networks is ~2-5k (B1). The three places a better player could
gain are, in order of size: last-quarter conversion, then after-32768 play, then 16384 reach.

## B4. Where the networks disagree, and whether the other move is better

**Method.** `roots.py` plays the player (Main, then the reference network) from Main's cached handovers (seeds 0-299)
and samples positions at fixed rates in four stages: the first three quarters of the 16384 stage (stage 0), the last
quarter (1), after the first 32768 while the other tiles are below 8192 (2), and later after it (3). Every network
values every sampled position at depth 3, with the player's rules. `rollouts.py` then plays the competing moves out
on matched tiles from the same position, with the reference network continuing: up to 250 disagreement positions and
60 agreement positions a stage, 8 repetitions each, greedy continuations (a screen); then 60 + 15 a stage, 4
repetitions each, depth 3 continuations (the validation). Positions before the 32768 are played to the 32768 and
then credited with 262,827 (what seed 42 adds after a 32768); positions after it are played to the end. `analyze.py`
reports each network's move minus the reference's, with standard errors from a bootstrap over the source games (all
positions of a game resampled together).

Two runs: seed 44 as the reference with seed 43 the other network (`logs/b4-ref44-analysis-d1.log`, `-d3.log`), and
seed 42 as the reference with seeds 44 and 43 (`logs/b4-ref42-analysis-d1.log`, `-d3.log`).

**How often they differ.** Against seed 42, seed 44's depth 3 move differs at 15.0% / 11.9% / 16.2% / 17.5% of moves
in stages 0-3, and seed 43's at 19.9% / 14.5% / 21.6% / 16.0%. The differences are nearly all near-ties: the
reference values the other network's move a median ~100 points below its own (mean 41-539 points by stage), against a
per-position noise of 40-57k for the played-out difference over 8 repetitions.

**The other network's move minus the reference's, played out** (points; ± se clustered by game):

| Reference, other | Continuation | Stage 0 | Stage 1 (last quarter) | Stage 2 | Stage 3 | All |
|---|---|---|---|---|---|---|
| 42, seed 44 | greedy | +8,315 ± 6,008 | −5,795 ± 5,510 | +3,832 ± 2,762 | −2,538 ± 2,091 | +534 ± 2,443 |
| 42, seed 44 | depth 3 | −5,596 ± 17,496 | −13,381 ± 14,641 | −5,250 ± 8,485 | +3,843 ± 4,659 | −4,554 ± 5,502 |
| 42, seed 43 | greedy | −6,119 ± 4,541 | +1,264 ± 5,016 | **+7,150 ± 2,547** | +1,077 ± 2,080 | +654 ± 1,972 |
| 42, seed 43 | depth 3 | +16,795 ± 17,996 | −22,782 ± 13,237 | +10,515 ± 6,937 | −1,894 ± 5,983 | +714 ± 6,061 |
| 44, seed 43 | greedy | −11,982 ± 4,498 | +836 ± 4,813 | −961 ± 2,443 | −455 ± 2,009 | −3,938 ± 2,011 |
| 44, seed 43 | depth 3 | −2,947 ± 12,766 | +24,437 ± 11,387 | +2,732 ± 6,950 | +2,540 ± 3,957 | +6,691 ± 4,838 |

Per position, the other network's move is the better one 35-58% of the time. No network's moves are better or worse
than the reference's overall at depth 3. Of the 24 stage cells, three exceed 2 se, as about one would by chance, and
none repeats in both continuations and both references: seed 43 early after the 32768 is the most consistent (+7.2k
greedy and +10.5k depth 3 against seed 42) but is −1.0k / +2.7k against seed 44, and seed 43 as a whole player adds
5.1k ± 2.5k *less* than seed 42 after the 32768 (B1).

**Calibration.** Over all played pairs, the realised gap rises with the predicted gap with slopes of 0.63-0.78 (± 0.1
greedy, ± 0.35-0.4 depth 3) for every network: the predicted gaps are about right in scale where they are large (all
networks agree there), and the networks are equally (un)informative where they are small. By the reference's
predicted margin: below 100 points (70% of pairs) the realised gap is indistinguishable from zero; the greedy screen
showed the reference's choice doing worse at margins of 100-2,000 points (−7.7k ± 3.7k and −13.7k ± 5.6k), but the
depth 3 validation did not repeat it (−4.6k ± 6.7k and +14.0k ± 17.5k): an artefact of greedy continuations.

**Last-quarter extension (the extra 8 hours).** Because B3 puts the game's outcome in the last quarter and the depth 3
estimates there were ±13-15k, 4,481 last-quarter positions were sampled from 700 more games (seeds 300-999,
`roots-q4ref42.npz`), and all 936 where seed 44 or 43 differs from seed 42 (plus 100 agreements) played out at depth
3, 4 repetitions (`logs/b4-q4ref42-analysis-d3.log`):

| Other network | Positions where it differs | Its move minus seed 42's | It was right |
|---|---|---|---|
| seed 44 | 616 | +5,933 ± 3,693 | 50% |
| seed 43 | 697 | +8,215 ± 3,468 | 52% |

By who disagrees: seeds 43 and 44 together against seed 42 +6,508 ± 4,973 (345 positions); only seed 43 +10,389 ±
5,021 (320); only seed 44 +5,203 ± 5,949 (239). The earlier, smaller sample had the opposite sign (−13.4k ± 14.6k and
−22.8k ± 13.2k); pooled, seed 43 is about +6.2k ± 3.4k. Read on its own this says seed 42's last-quarter choices are
slightly worse than its peers' at the positions where they differ. B5 tested whether a player can collect that: it
cannot (the vote is 2.6 ± 1.1 points *worse*).

**Reading.** The three networks disagree on 12-22% of moves, almost only where every one of them sees a near-tie. One
move played out, with seed 42 continuing, the other networks' last-quarter moves look a few thousand points better;
but such one-move effects do not predict what a player built on them does (B5): playing those moves consistently makes
the player worse. Disagreement-level rollouts are a poor guide to policy changes here, and no stage shows a network
that should replace or overrule the reference.

## B5. Combinations

Two combinations were tested, each from a hypothesis stated before its run, each paired with seed 42 on the same
boards and tiles. Both scripts reproduce dual.py's saved seed 42 games exactly when the combination is switched off
(`switch.py` 8 of 8 post-32768 games, `vote.py` 16 of 16 arrivals), so the seed 42 arm is its saved file.

**1. Seed 43 just after the 32768** (`switch.py`; B4: seed 43's moves +7,150 ± 2,547 greedy, +10,515 ± 6,937 depth
3 in stage 2). Seed 43 plays while the tiles other than the 32768 sum to under 8192, seed 42 otherwise; the 2,313
post-32768 boards to the end of the game (`logs/b5-switch.log`; seed 43 played 8.5M of the moves):

| Player | Added after the 32768 | Minus seed 42 |
|---|---|---|
| seed 42 | 262,827 ± 1,756 | — |
| seed 43 in stage 2, seed 42 after | 261,956 ± 1,775 | **−870 ± 2,400** |
| seed 43 throughout (for comparison) | 257,695 ± 1,762 | −5,132 ± 2,457 |

**2. A majority vote in the last quarter** (`vote.py`; the B4 last-quarter extension above). From each arrival to the
first 32768, seed 42's move is played unless seeds 43 and 44 both choose the same other move; the independent quarter
benchmark's 3,626 arrivals (`logs/b5-vote.log`; the vote overturned seed 42 at 392,450 moves, ~108 an arrival):

| Player | Makes the 32768 | Minus seed 42 | Rewards | Minus seed 42 |
|---|---|---|---|---|
| seed 42 | 65.0% ± 0.8% | — | 77,111 | — |
| vote of 42, 43, 44 | 62.4% ± 0.8% | **−2.6 ± 1.1 points** | 75,265 | −1,846 ± 793 |

**Reading.** Neither combination helps; the vote measurably hurts (−2.6 points ≈ −8,500 a game at B3's rate). The
moves the other networks prefer look better one at a time but make a worse player together, presumably because each
network's choices serve its own later play and a mixture follows no one plan. No combination is a candidate, and none
is adopted.
## B6. Can cheap board features say which move is better?

`features.py` computes 21 features of a board (tile inventory, missing tile, chain length and adjacency, corner and
edge occupancy of the large tiles, working-area regions, isolated small regions, merges, monotonicity, lap mass).
`analyze.py --features` fits a ridge regression of the realised gap (the other network's move minus the reference's,
at every disagreement) on the difference of the two afterstates' features plus the position's own features, the
reference's margin and how many networks agree, on even source seeds, and scores it on odd ones:

| Run | Test rows | Out-of-sample r (λ = 1 / 10 / 100) | Sign right | Always the majority |
|---|---|---|---|---|
| ref 44, greedy | 389 | +0.087 / +0.087 / +0.081 | 54-57% | 54% |
| ref 44, depth 3 | 118 | +0.050 / +0.022 / −0.005 | 50-53% | 55% |
| ref 42, greedy | 625 | +0.098 / +0.054 / +0.036 | 50-53% | 52% |
| ref 42, depth 3 | 174 | +0.055 / +0.069 / +0.094 | 54-55% | 50% |
| ref 42, last quarter, depth 3 | 627 | +0.160 / +0.167 / +0.118 | 50-51% | 50% |

The largest weights change from run to run (chain adjacency, chain length, working area, merges, monotonicity).
The last-quarter run (added in Stream B8.0; earlier text said r ≤ 0.1 for every run) reaches r 0.12-0.17 but gets the
sign right no more often than always picking the majority: weak evidence, not a decision rule.
Nothing a cheap feature sees reliably separates the better move from the worse at these near-ties: the information is not in
global board shape at this resolution, and a search-aware correction trained on such features would have nothing to
learn from these data.

## B7. MacBook candidate confirmation

Not run: there was no candidate to confirm on the MacBook.

## Experiment table

| Id | Question | Data | Result | Log |
|---|---|---|---|---|
| B0 | Environment, provenance, parity | saved games, pickles | all references reproduced; 200/200 and 300/300 games identical | `b0-parity.log` |
| B1 | Earlier seed 42 checkpoints, independent quarter | 3,626 arrivals | 5.6M −1.2 ± 1.1 points, 6.1M +0.6 ± 1.1 | `b1-q4b.log` |
| B1 | Earlier seed 42 checkpoints, after the 32768 | 2,313 boards | 5.6M −2,724 ± 2,500, 6.1M −1,760 ± 2,515 | `b1-post32.log` |
| B2 | Main then the network against the network alone | 2,000 / 1,000 paired seeds | seed 42 +3,343 ± 6,155 (2,000 seeds); seed 44 +20,635 ± 8,676 | `b2-paired.log`, `b2-seed42-2000.log`, `b2-seed44.log` |
| B3 | Where the points are | 8,000 depth 3 + 30,000 greedy games | last quarter loses 32.6% of 16384 games; 1 point of conversion ≈ 3,300 | `b3-stages.log` |
| B4 | Disagreements played out | 2 references, 2,195 positions greedy, 600 at depth 3 | no network better at any stage reliably; disagreements are near-ties | `b4-ref*-analysis-d*.log` |
| B4 | Last quarter, extended | 936 disagreements at depth 3 | other networks' moves +5.9k ± 3.7k / +8.2k ± 3.5k one at a time | `b4-q4ref42-analysis-d3.log` |
| B5 | Seed 43 just after the 32768 | 2,313 boards | −870 ± 2,400 | `b5-switch.log` |
| B5 | Last-quarter vote of three | 3,626 arrivals | −2.6 ± 1.1 points | `b5-vote.log` |
| B6 | Features predicting the better move | the B4 disagreements | out-of-sample r ≤ 0.1 (0.12-0.17 in the last-quarter run, sign 50-51%) | in the B4 logs |
| B7 | MacBook candidate | — | not applicable | — |

## Future learning recommendation

1. **The player is limited by its value function in the last quarter, not by which network plays it or by search
   choices among near-ties.** One third of the 16384 games die there at full lap mass (B3); three independently
   trained networks reach the same conversion (B0, B1); their move-level disagreements are coin flips (B4); and a
   single network can play the whole game as well as two (B2, seed 42); switching networks after the 32768 gains
   nothing and voting in the last quarter loses 2.6 points (B5). Extra seeds, checkpoints, mixtures, switches and
   votes of existing networks are exhausted as a source of points.
2. **The next gain has to come from what is learnt for the last quarter.** Targets that make last-quarter values
   sharper where the player now sees ties (for example, more of the training budget on last-quarter starts, or
   targets that reach past the 32768 so the network learns what an extra merge chain is worth) are where to look.
   Measure any new network first on the independent quarter benchmark (q4b), where 1 point is ±1.1.
3. **Do not build a learned correction on cheap global features** (B6): they carry no signal about which near-tie is
   better.
4. **Judge changes by whole-policy benchmarks, not by one-move rollouts.** B4's one-move gains were real-looking
   (2.4 se) and the policy built on them was worse (B5). A proposed change to move choice should go straight to the
   quarter or post-32768 benchmark.
5. **Dropping Main** would cost at most a few thousand points for seed 42 (+3.3k ± 6.2k), if a one-network player is
   ever wanted for simplicity.

## Reproducibility

From the repository root on branch `streamb/gameplay-tower`, with the checkpoints in `checkpoint-hashes.txt`:

    uv run python experiments/streamb/core.py                       # search parity against dual.py
    bash experiments/streamb/b2-seed44.sh                           # B2, seed 44 (CPUS=8-15)
    bash experiments/streamb/seed42.sh 1                            # B1 and B4 with seed 42 (CPUs 0-7)
    bash experiments/streamb/seed42.sh 2                            # B2, seed 42 (CPUs 8-15)
    TAG=ref44 REF=<seed 44> NETS="<seed 44> <seed 43>" CPUS=0-15 bash experiments/streamb/b4.sh
    uv run python experiments/streamb/stages.py                     # B3
    uv run python experiments/streamb/b2.py <main-then>.npz <alone>.npz
    uv run python experiments/streamb/analyze.py experiments/streamb/b4/roots-TAG.npz experiments/streamb/b4/roll-TAG-dD.npz --features
    uv run python experiments/search/quarter.py <arrivals>.pkl <baseline>.npy <player>.npy ...
    uv run python experiments/search/post32.py report <post32>.pkl <baseline>.npy <player>.npy ...
    bash experiments/streamb/extend.sh 1 | 2 | 3 | 4                # B5 switch and 6.1M; B4 last quarter; B5 vote; B2 seeds 1,000-1,999

Every random stream is seeded (game seeds as dual.py; continuations `[position, source seed, repetition, 20261214]`;
sampling `[seed, 20261214]`; selection `SELECT_SEED` 1 for the screen, 2 for the validation; bootstraps seed 0).
Outputs: `experiments/streamb/games/`, `experiments/streamb/b4/`, `experiments/paired-games/games/q4b-split512-5.6M-*`,
`-6.1M-*`, `-vote3-*`, `post32-split512-5.6M-*`, `-6.1M-*`, `-switch43s2-*`. Seeds 200,000-209,999 were not used.

## Process notes

- A watcher waited with `pgrep -f` on a pattern that appeared in its own command line, so it never exited; the
  machine was idle from 00:37 (when `goal260k` ended) to 08:15. That cost most of the budget for B5.
- The first copy of the seed 42 checkpoints failed because the MacBook's rsync took an escaped space literally; the
  second, without the escape, succeeded.
- `analyze.py` first printed a "points a game" total that multiplied one move's whole-game effect by every
  disagreement in a game; those effects do not add, and the section was replaced by disagreement rates.
- The first budget (12 hours) ended at 12:45 with B5 unrun; the user then allowed 8 more hours for the idle time.
  The 6.1M run after the 32768, stopped unfinished at the first budget, was rerun in full; B5 and the last-quarter
  B4 extension were run in the extra time.
- `switch.py` does not save last boards, so `post32.py report` shows 0.0% second 16384 for its arm; the score
  comparison is unaffected.
