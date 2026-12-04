# Finisher m64-d8-r0.01-natural-mistakes

Window: the last 64 of tile sum before a 32768. Teacher: depth 8, cutoff 0.02. Dev set: 1,186 window boards and 500 well-placed arrival positions, 4 continuations each. Differences are paired with the base, ± 95%.

The base alone, from the window: greedy play makes the 32768 in 63.5%, depth 3 in 62.0%, the teacher's search in 72.4%. From arrival, greedy play makes it in 43.5%.

| Attempts | Window, greedy | vs base greedy | Share of the teacher's gain | Window, depth 3 | vs base depth 3 | Arrival, greedy | vs base | Picks the teacher's move | Regret | Value error | Ranking error | Patch weights | In training: teacher / finisher |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 63.5% | | | 62.0% | | 43.5% | | 69.5% | 2,674 | 35,421 | 28,796 | 0 | |
| 10,000 | 67.1% | +3.6% ± 1.6% | 40% | 67.9% | +5.9% ± 1.6% | 43.9% | +0.4% ± 1.7% | 86.5% | 699 | 41,039 | 20,984 | 667,742 | 72.1% / 64.8% |
| 20,000 | 67.2% | +3.7% ± 1.6% | 41% | 65.5% | +3.5% ± 1.6% | 43.9% | +0.4% ± 1.8% | 87.9% | 643 | 41,867 | 20,480 | 902,120 | 71.5% / 68.4% |
| 30,000 | 68.2% | +4.7% ± 1.6% | 52% | 66.2% | +4.2% ± 1.6% | 44.0% | +0.5% ± 1.8% | 88.5% | 537 | 42,331 | 20,165 | 1,061,545 | 72.8% / 68.0% |
| 40,000 | 67.5% | +4.0% ± 1.6% | 45% | 66.6% | +4.6% ± 1.6% | 44.5% | +1.1% ± 1.8% | 89.0% | 527 | 42,722 | 19,951 | 1,222,673 | 72.5% / 68.4% |

Picks the teacher's move: how often the finisher's one-move choice is the teacher's, along the teacher's play from dev boards. Regret: how much more the teacher values its own move than the finisher's, on average. Value error: the mean difference between the two's values of a move. Ranking error: the same once each choice's mean difference is taken off.
