2,166 of 5,000 greedy continuations (43.3%) reach the five tiles, after a median of 6,978 moves from the first 16384.

Playing on from the first 600 of those boards, same spawns for every search:

| Search | Makes the 32768 | vs greedy | Score added | Seconds per game |
|---|---|---|---|---|
| greedy | 26.2% |  | 48,847 | 0.0 |
| depth 2 | 34.7% | +8.5 ± 5.3 points | 71,309 | 0.1 |
| depth 3 | 26.8% | +0.7 ± 4.7 points | 59,323 | 1.0 |
| depth 4 | 32.8% | +6.7 ± 4.9 points | 71,752 | 14.1 |
| depth 6, cutoff 0.01 | 39.3% | +13.2 ± 5.2 points | 89,301 | 31.6 |
| depth 8, cutoff 0.005 | 43.5% | +17.3 ± 5.0 points | 98,595 | 189.5 |
