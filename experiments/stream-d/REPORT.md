# Stream D: learning interference

Branch `exp/stream-de-learning-representation`, from `bcc80ab` (the Stream A follow-up). Run on the laptop (Apple M4,
10 cores, 16 GB) from 10:38 on 14 December. Everything is in `experiments/stream-d/`; each figure names its log under
`logs/`. ± is one standard error. No checkpoint was written or changed.

The evaluator studied is Split512 seed 42 at 6.6M games
(`checkpoints/ntuple/methods-8x6-scratch-stall-small-three-split512/stall_6600000.npz`, sha256 `a9668d82…da5118`), with
earlier checkpoints of the same run where said. Seeds: development seeds 400,000 on, which no benchmark uses. The final
evaluation seeds were not touched.

## D0. The learning rules as they stand

Read from `deep_2048/agents/ntuple/train.py` and `network.py` at this commit, and from the earlier experiments' records.

| | Ordinary TD(0) (`play_game`), the rule every adopted network was trained by | Every legal afterstate (`play_game_all`, `NTUPLE_UPDATE_ALL`), the rule that failed |
|---|---|---|
| Updates a root | One: the afterstate played from the board before, once the next board's best move is known | One for each legal move, up to 4, in the order of the actions |
| Target | The reward and value of the best move from the board that actually came next (one sampled spawn); 0 if the game is over | `expected_target`: the mean over every spawn of the best move's reward and value. With a frozen copy (`NTUPLE_TARGET_SYNC_GAMES`), `double_target`: the live weights choose each spawn's move and the copy values it |
| When the target is read | Immediately before its own update, from the live weights | Immediately before each afterstate's own update. A later action's target at the same root is read after the earlier actions' updates, so the targets of one root are not computed before all of its updates |
| Move played | The best by the live values | The best by the values before the root's updates |
| Rate | `NTUPLE_LEARNING_RATE` is a rate a weight, not a board. Each read of a weight adds rate × coherence × error | The same, for each afterstate. Nothing divides the rate by the number of afterstates updated, so a weight shared by several of a root's afterstates moves once for each |
| Coherence | A weight's coherence is \|sum of its errors\| ÷ sum of their sizes, 1 with no history. It is read, the weight moved, and the sums then updated, read by read. A weight read m times by one board gets m updates in a row, its coherence recomputed between them | The same |
| Feature multiplicity | 64 tuple reads (8 six-tuples × 8 symmetries) and up to 40 small-table reads; a board reads 71 to 82 weights and nearly all are different (A5) | The same |
| Target network | None | Optional frozen copy of the weights, refreshed at the first log line after `NTUPLE_TARGET_SYNC_GAMES` games |
| Threads | 8, updating the same weights without locks | The same |

- **Rates used.** Split512: 0.02 to 3.3M games, 0.02 with the coherence sums reset to 4.6M, 0.005 to 5.6M, 0.00125 to
  6.6M. The all-afterstate refinements of the finished network ran at 0.00125 and at 0.000078125, with a copy refreshed
  every 100 games; from scratch at 0.02 with a copy every 1,000 games and with none.
- **Boundary semantics do not match deployed play after the 32768.** Training reads every real board by the network's
  own rule. The deployed player searches a board halved above its gap once a 32768 is real, and reads a horizon
  afterstate that holds a 32768 the same way (`BOUNDARY`). Neither reading is ever a training input. Before the 32768
  the two agree.
- **What had been measured before** (so that D1 to D3 do not repeat it):
  - A5: the size of one update by kind of afterstate, and to first order what the played update and all of a root's
    updates do to the other afterstates of the same root on average.
  - `experiments/interference/measure.py` (split64): on weights both stages visit, 52.2% of late visits fall on weights
    whose early and late errors oppose; `decisions.py`: no effect of those weights on which of greedy's first two
    choices is better.
  - The earlier all-afterstate runs' own diagnosis (`value_gap.py`, `unvisited.py`): the alternatives' errors fall
    and the played move's rise; only 0.7% of the weights an afterstate far behind reads are untrained.
- **What is new here.** D1: the effect of one alternative's update on each other afterstate, on margins and on the
  preferred action, on boards that get no update, and on depth 3 values; the prediction checked against the production
  update. D2: the cap had been proposed and never measured. D3: no projected or anchor-preserving update had been
  tried (the nearest relatives froze weights, capped a taught gap, or taught mistakes only).

## Summary of Stream D

- **Harmful interference: shown in part.** Correcting one unchosen afterstate's whole expected-backup error changes the
  greedy preferred action of its own root at 9.4% of alternatives, and almost all of that is the correction itself: the
  error exceeds the margin at 9.7%. The update also reaches other boards through shared weights. The board one move
  later changes its preferred action at 3.3%, four moves later at 1.5%, 16 later at 0.5%, 64 later at 0.3%, and an
  unrelated board at 0.2%. Summed over the 64 boards that follow, that is about 0.4 changed boards an update against
  0.09 at its own root. Depth 3 disagrees with 64% of the changes that come only through shared weights and with 42% of
  the direct ones.
- **The cap does not act.** At the mature network's rate it acts on 0.00% of updates, chosen or not. At 0.5M games and
  rate 0.02 it acts on 5.0% of unchosen updates and takes 1.4% off the change the chosen values receive from a root's
  other updates. It is not a remedy for the mature collapse, and it is at most a weak safeguard early.
- **Projection protects what it is asked to and nothing else.** The projected update keeps 99.8% of the alternative's
  own step (median) and holds the chosen value still to 0.005 points. At the same adaptation the next board's preferred
  action still changes at 3.2% against 3.3%, depth 3's preferred action at the root at 4.3% against 4.5%, and at the
  next board at 3.3% against 3.6%. The gate for D4 is not met.
- **D4 was skipped**: no learning experiment was justified. Gameplay is unresolved by Stream D: nothing was trained.
- **What this says about the earlier failures.** They were not caused by large single updates (a mature update removes
  0.1% of an error) and a cap or an anchor-preserving update would not have prevented them. The unchosen afterstates'
  errors are large (+12,000 to +32,000 on average) and one sided, and they are errors against a one-move lookahead that
  depth 3 agrees with only 58% of the time when it would change the move. Learning them changes the policy mostly on
  boards other than the one updated, through a handful of shared weights. That is a limit of what the tables can hold
  apart, which is Stream E's question.

| Experiment | Status | Result | Uncertainty | Recommendation |
|---|---|---|---|---|
| D0 Baseline | Done | The two rules set side by side. All-afterstate targets of one root are not computed before its updates; the rate is not divided among a root's afterstates; training never reads the deployed reading after the 32768 | — | Fix those three before any future all-afterstate run |
| D1 Interference | Done | Chosen afterstate receives 1% to 2.5% (median) of an alternative's own change, 27% to 43% at the 95th percentile; 75% to 83% of that comes through five weights. Prediction equals the production update (ratio 1.0000) | 17,998 roots, 44,984 alternatives, from 120 and 60 games | — |
| D2 Cap, β = 0.5 | Done, negative | Acts on 0.00% of updates at 6.6M and 5.6M, 0.35% of unchosen at 4.6M, 0.09% at 3.3M, 0.25% at 2M, 4.99% at 0.5M | 24,000 to 25,000 afterstates a checkpoint | Not a remedy. No refinement run was made to test it |
| D3 Projected update | Done, gate not met | Keeps 99.8% of the step; unintended changes on later boards and in depth 3 values fall by 0% to 10% | 44,984 alternatives; 1,485 for depth 3 | Do not train with it |
| D4 Learning experiment | Skipped: its entry condition is not met | — | — | — |
| D5 Close | Done | This report | — | Proceed to Stream E |

## D1. What one update of an unchosen afterstate does

- **Corpus** (`corpus.py`, `corpus.log`): 18,000 roots, 2,000 for each part of the game from each source. `train` is
  Split512 alone playing 120 greedy whole games on real boards, as it trains (seeds 400,000 to 400,119). `d3` is the
  reference player's 60 depth 3 games (seeds 400,000 to 400,059), read as deployed (halved above the gap after a 32768);
  its boards before the 16384 are the main network's and are left out. Each root has the boards 1, 4, 16 and 64 moves
  later in its game and a board of the same kind from another game.
- **Method** (`interfere.py`, `d1.py`). V(x) = φ(x)·w. One update of x by error e at rate α changes another
  afterstate's value by α e K(y, x), K(y, x) = φ(y)ᵀCφ(x), C the weights' coherence. α K(x, x) is the share of its own
  error an update removes; K(y, x) ÷ K(x, x) is the share of x's own change that y receives. Errors are to
  `expected_target`.
- **The prediction is the production update.** 2,000 updates by `train._learn` on the real weights and sums, put back
  afterwards: actual over predicted change 1.0000 (5% to 95%: 0.9998 to 1.0002) for the alternative and 1.0000 (0.9992
  to 1.0005) for the root's other afterstates; largest difference 3.4 points, float32 rounding.
- **Sizes** (`d1.log` table 1; the two sources agree, `train` shown):

  | Part of the game | Chosen: mean \|error\| | Unchosen: mean error | Step of one update at rate 0.00125, unchosen: median (95th) | Margin to the chosen, median | Error above the margin |
  |---|---:|---:|---:|---:|---:|
  | Before the 16384 | 197 | +32,124 | 0.001 (0.015) | 2,655 | 9.3% |
  | 16384, first three quarters | 136 | +29,867 | 0.001 (0.015) | 2,628 | 9.1% |
  | Last quarter before the full chain | 181 | +13,237 | 0.001 (0.012) | 6,598 | 9.1% |
  | Full chain (d3) | 879 | +12,047 | 0.001 (0.009) | 27,422 | 6.9% |
  | After the 32768 (d3) | 213 | +23,582 | 0.001 (0.014) | 6,156 | 10.6% |

  One update at the mature rate changes a margin by 0.01% to 0.07% of itself and the preferred action at 0.00% to
  0.04% of alternatives. Single updates are not the mechanism.
- **Overlap** (table 2). The chosen afterstate and an alternative of the same root share 6 to 8 of about 75 weights
  (cosine of their reads 0.08 to 0.11).

  | | Chosen receives of the alternative's own change: median (5% to 95%) | Share of it through the largest shared weight | through the five largest | through the small tables |
  |---|---:|---:|---:|---:|
  | All parts, range | 0.010 to 0.025 (0.000 to 0.27–0.43) | 32% to 42% | 75% to 83% | 0.3% to 2.3% |
  | Runner-up (margin 458, error +2,215) | 0.087 (0.000 to 0.393) | | | |
  | Third choice (margin 12,566, error +19,118) | 0.013 (0.000 to 0.287) | | | |
  | Fourth choice (margin 225,764, error +55,149) | 0.000 (0.000 to 0.007) | | | |

  Interference at a root is carried by a few weights, and the moves that matter most (the runner-up) overlap most.
- **Absolute value against relative preference** (table 3; f is the share of the alternative's own error removed):

  | f | Preferred action changes | By the alternative's own change alone | Outcome differs because of the overlap | Changes to a third action |
  |---:|---:|---:|---:|---:|
  | 0.1 | 0.4% to 1.1% | 0.1% to 0.5% | 0.3% to 0.7% | 0.3% to 0.6% |
  | 0.5 | 2.1% to 4.8% | 1.5% to 3.1% | 1.2% to 2.8% | 0.9% to 2.3% |
  | 1.0 | 5.9% to 11.1% | 6.6% to 11.0% | 3.5% to 5.7% | 1.7% to 3.3% |

  At small adaptations the overlap decides as many outcomes as the correction does. At a full correction the
  correction dominates at the root.
- **Boards that get no update** (table 4, f = 1; the two sources and five parts give the ranges):

  | Board | Its best afterstate receives, of the alternative's own change: median (95th) | Its margin, median | Its preferred action changes |
  |---|---:|---:|---:|
  | 1 move later | 0.006 to 0.016 (0.37 to 0.50) | 198 to 2,142 | 1.7% to 3.9% |
  | 4 later | 0.000 to 0.007 (0.15 to 0.26) | 200 to 2,460 | 0.9% to 1.7% |
  | 16 later | 0.000 (0.03 to 0.10) | 181 to 2,710 | 0.3% to 0.8% |
  | 64 later | 0.000 (0.01 to 0.03) | 179 to 2,692 | 0.0% to 0.5% |
  | Unrelated, same part of the game | 0.000 (0.000 to 0.025) | 212 to 2,755 | 0.06% to 0.25% |

  The margin between a board's best two moves is a few hundred points and the alternative's error is tens of
  thousands, so a 1% share of it is enough to reorder them. Interpolating between the lags, one full correction
  changes the preferred action of about 0.4 of the next 64 boards, against 0.094 at its own root. That sum treats the
  boards as independent and the corrections as one at a time; it is an order of magnitude, not a measurement of a
  training run.
- **Depth 3** (table 6, 1,000 d3 roots, weights changed in place and put back). Removing an alternative's whole error
  (+13,000 to +30,000) moves the root's depth 3 action values by 2% of that at the median (17% at the 95th
  percentile), unevenly across the actions (median spread 30 to 211 points against a depth 3 margin of 70 to 609), and
  changes depth 3's preferred action at 3.1% to 5.5% of alternatives. A root afterstate is not a leaf of its own
  root's search, so all of that is through shared weights. Greedy and depth 3 prefer the same move at 70.6% of roots.
- **Are the changes harmful** (`d1_search.log`, 19,937 alternatives of 8,000 d3 roots, depth 3 as the judge):

  | Change of the greedy preferred action at f = 1 | n | Depth 3 values the new action above the chosen one |
  |---|---:|---:|
  | The alternative's own corrected value overtakes | 1,940 | 58.0% |
  | Only through the overlap, to a third action | 499 | 35.9% |
  | The alternative's own corrected value does not overtake (all other alternatives) | 17,997 | 7.5% |

  The correction carries information (58% against a base rate of 12.4%) and is still against the search 42% of the
  time, for a mean lead of +196 points at depth 3. The changes that come through shared weights are against the
  search 64% of the time. Depth 3 is a better judge than greedy and not the truth.

## D2. The cap

`d2.py`, `d2.log`. Cap: multiplier min(1, 0.5 ÷ (α K(x, x))) on the whole update, β = 0.5 set in advance and not
swept. Roots: the training source (10,000 roots, the 6.6M network's boards); each checkpoint at the rate it was
trained at; the chosen afterstate is the checkpoint's own.

| Checkpoint | Rate | Cap acts, unchosen | Cap acts, chosen | Multiplier where it acts | Change of chosen values from a root's other updates, with the cap |
|---|---:|---:|---:|---:|---:|
| 0.5M games | 0.02 | 4.99% (1.0% to 13.1% by part) | 0.020% | 0.83 to 0.90 | 98.6% of the uncapped |
| 2M | 0.02 | 0.25% | 0.000% | 0.84 to 0.97 | 100.0% |
| 3.3M | 0.02 | 0.09% | 0.000% | 0.85 to 0.92 | 100.0% |
| 4.6M (sums reset at 3.3M) | 0.02 | 0.35% | 0.000% | 0.90 to 0.95 | 100.0% |
| 5.6M | 0.005 | 0.00% | 0.000% | — | 100.0% |
| 6.6M | 0.00125 | 0.00% | 0.000% | — | 100.0% |

- The largest step of any afterstate at 6.6M is 0.044 of its error, eleven times under the cap.
- One all-afterstate sweep of a root (each afterstate once, to first order) changes the preferred action at the same
  share of roots with and without the cap at every checkpoint.
- **Conclusion, under the stage's stopping rule.** The cap almost never activates on the mature network and is not a
  plausible standalone remedy for its collapse. No refinement was run. Early in training it trims one unchosen update
  in twenty by 10% to 17%: harmless, and too little to be called a safeguard on this evidence.
- At the same adaptation the capped update is the ordinary one: the cap only makes the update smaller.

## D3. An update that leaves chosen values where they are

`d3.py`, `d3.log`. Three rules on the same 44,984 alternatives, targets and coherence, each scaled to move the
alternative's own value by its whole error:

- **A, ordinary:** Δw = s Cφ(x).
- **B, capped:** A times the cap's multiplier. The cap acts on 0.000% of these updates, and at equal adaptation B is A.
- **C, projected:** Δw = s (Cφ(x) − CAᵀ(ACAᵀ)⁺ACφ(x)), A the reads of the chosen afterstate and, where there is one,
  the best other move within 1,000 points of it (two anchors at 28% to 65% of alternatives by part). Computed on the
  union of the weights read (about 150 to 230), repeats counted, the 2 by 2 system solved in closed form with the
  second anchor dropped when the two are collinear. Coherence is frozen for the update, so this is not the temporal
  coherence rule itself.

| | A, ordinary | C, projected |
|---|---:|---:|
| Share of the alternative's own step kept: median (5% to 95%) | 1 | 0.998 to 0.999 (0.77 to 0.89) |
| Kept under a half | — | 0.0% to 0.5% |
| Size of the weight change for the same adaptation | 1 | 1.02 to 1.035 |
| Check on the real weights, 3,000 updates: chosen value moves at most | — | 0.005 points |
| Chosen value moves, share of the alternative's change | 0.0735 | 0.0000 |
| Unprotected alternatives of the root move | 0.0189 | 0.0167 |
| Root's preferred action changes | 9.35% | 9.58% |
| Next board: best value moves | 0.0813 | 0.0591 |
| Next board: margin between its best two moves | 0.0813 | 0.0839 |
| Next board: preferred action changes | 3.33% | 3.23% |
| 4 moves later: preferred action changes | 1.48% | 1.48% |
| 16 later | 0.54% | 0.54% |
| 64 later | 0.27% | 0.30% |
| Unrelated board | 0.18% | 0.21% |
| Depth 3, root: action values move (1,485 alternatives) | 202 points | 182 |
| Depth 3, root: preferred action changes | 4.51% | 4.31% |
| Depth 3, next board: preferred action changes | 3.64% | 3.30% |

- The useful direction is almost all still there after projecting: an alternative reads about 70 weights and shares 6
  to 8 with the protected afterstates.
- The projection does what it is built to do and little else. The next board's best value moves a quarter less,
  but its margin moves as much, and its preferred action changes as often. Depth 3's values at the root move 10% less.
- It does not push the interference somewhere worse: later and unrelated boards change within 0.03 points of A.
- **Decision gate.** Retains adaptation: yes. Practical: yes (a 2 by 2 solve over about 200 weights). Does not displace
  the interference: yes. Substantially reduces unintended prediction changes: no. Protecting two values at one root
  leaves untouched the hundreds of other values that read the same weights, and those carry the policy changes.
  D4 is skipped.
- Protecting more would need the anchors to be the next boards' moves as well, which are not known when a root is
  updated, and each anchor removes more of the direction. That was not tried: it is a different method, and the gate
  is for this one.

## D5. What the four explanations are, and which the evidence supports

| Explanation | Evidence here | Supported |
|---|---|---|
| Large TD errors | Unchosen afterstates are +12,000 to +32,000 above their values on average, one sided, and 7% to 11% exceed their margin. A correct learner of these targets changes the move at about one alternative in ten by design | Yes: this is the main driver, and it is the target, not a fault of the update |
| Large individual updates | A mature update removes 0.1% of an error (95th percentile 1.5%); the cap never acts | No |
| Cumulative interference | Each full correction reorders the best two moves of about 0.4 of the next 64 boards; those changes are against depth 3 64% of the time; a projection at the root does not reduce them | Yes, as a mechanism. Not measured in a training run |
| Representation limits | 75% to 83% of a root's interference passes through five weights; boards one move apart share enough weights that 1% of an alternative's error reorders their moves | Consistent. The tables cannot hold an unchosen afterstate's value apart from its neighbours' chosen values |

**Implications for representation learning.** A learning rule that updates unchosen afterstates has to change many
values whose differences are a hundredth of the errors it is correcting, on weights it shares with them. Neither a
smaller step nor a projection at the root helps. What could: targets that are right more often than 58% when they
change the move (Stream C's question), or a representation in which the chosen line's values do not ride on the same
few weights. Stream E takes the second.

## Reproducibility

    uv run python experiments/stream-d/corpus.py            3 min 35 s; data/roots.npz
    uv run python experiments/stream-d/d1.py                39 s; data/d1-stall_6600000.npz, -depth3.npz
    uv run python experiments/stream-d/d1_search.py         about 30 s
    uv run python experiments/stream-d/d2.py                about 1 min, six checkpoints
    uv run python experiments/stream-d/d3.py                34 s; data/d3.npz

- Peak memory 11.2 GB (the weights and the coherence sums as float64, as training holds them).
- Wall-clock for Stream D: about 15 minutes of the 4 hours (10:38 to 10:52). Training games: 0. Simulation: 120 greedy and 60 depth 3
  whole games.
- Limits: one network; the roots are the mature network's boards, so the earlier checkpoints in D2 are measured off
  their own distribution; first order throughout (checked exact for one update, not for a sequence); depth 3 is the
  judge of harm and is itself imperfect; the 0.4 boards an update is a sum over lags, not a training measurement.
