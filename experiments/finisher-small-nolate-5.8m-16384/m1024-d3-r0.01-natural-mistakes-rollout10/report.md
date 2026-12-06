# Finisher m1024-d3-r0.01-natural-mistakes-rollout10

Window: the last 1024 of tile sum before a 32768. Teacher: depth 3, cutoff 0. Dev set: 1,929 window boards and 500 well-placed arrival positions, 4 continuations each. Differences are paired with the base, ± 95%.

The base alone, from the window: greedy play makes the 32768 in 91.1%, depth 3 in 95.6%, the teacher's search in 95.6%. From arrival, greedy play makes it in 87.3%.

| Attempts | Window, greedy | vs base greedy | Share of the teacher's gain | Window, depth 3 | vs base depth 3 | Arrival, greedy | vs base | Picks the teacher's move | Regret | Value error | Ranking error | Patch weights | In training: teacher / finisher |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 91.1% | | | 95.6% | | 87.3% | | 72.6% | 83 | 10,069 | 11,748 | 0 | |
| 5,000 | 89.6% | -1.6% ± 0.9% | -35% | 94.0% | -1.7% ± 0.6% | 84.2% | -3.0% ± 1.8% | 70.2% | 106 | 10,324 | 10,084 | 830,556 | 94.2% / 89.1% |
| 10,000 | 91.2% | +0.0% ± 0.8% | 1% | 93.7% | -1.9% ± 0.6% | 87.6% | +0.3% ± 1.6% | 71.0% | 100 | 10,403 | 9,923 | 1,205,390 | 93.6% / 90.4% |
| 15,000 | 91.2% | +0.1% ± 0.8% | 1% | 94.5% | -1.1% ± 0.6% | 87.5% | +0.1% ± 1.6% | 71.3% | 99 | 10,378 | 9,731 | 1,502,466 | 92.6% / 91.1% |
| 20,000 | 91.9% | +0.7% ± 0.8% | 16% | 93.8% | -1.9% ± 0.6% | 89.0% | +1.7% ± 1.5% | 71.5% | 98 | 10,298 | 9,546 | 1,738,894 | 93.6% / 91.4% |
| 25,000 | 91.5% | +0.3% ± 0.8% | 7% | 93.5% | -2.2% ± 0.7% | 88.0% | +0.8% ± 1.5% | 71.6% | 98 | 10,323 | 9,472 | 1,977,514 | 93.9% / 90.9% |
| 30,000 | 91.6% | +0.4% ± 0.8% | 10% | 94.2% | -1.5% ± 0.6% | 88.8% | +1.5% ± 1.5% | 71.6% | 97 | 10,352 | 9,445 | 2,167,064 | 93.4% / 92.3% |
| 35,000 | 91.2% | +0.1% ± 0.8% | 1% | 93.9% | -1.8% ± 0.6% | 88.0% | +0.8% ± 1.5% | 71.6% | 98 | 10,377 | 9,397 | 2,344,914 | 92.7% / 92.3% |
| 40,000 | 92.2% | +1.0% ± 0.8% | 22% | 93.8% | -1.8% ± 0.6% | 87.8% | +0.5% ± 1.5% | 71.8% | 95 | 10,406 | 9,340 | 2,499,646 | 93.4% / 92.2% |

Picks the teacher's move: how often the finisher's one-move choice is the teacher's, along the teacher's play from dev boards. Regret: how much more the teacher values its own move than the finisher's, on average. Value error: the mean difference between the two's values of a move. Ranking error: the same once each choice's mean difference is taken off.
