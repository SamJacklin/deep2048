# Offline fit of a fine table to the one-move lookahead

Fitted on the contending moves of 12,991,859 late decisions from 2,000 greedy continuations of the champion; choices measured on 1,907,918 decisions from 300 others;
play is greedy on from 2,000 dev first-16384 positions with shared spawns, paired with the champion ± 95%.

| Value played by | Picks the lookahead's move | Backed-up value given up per decision | Champion's moves changed | Score added | Makes 32768 | vs champion | Share of the lookahead's gain |
|---|---|---|---|---|---|---|---|
| Champion (V) | 72.9% | 91 | — | 164,153 | 11.8% | — | — |
| One-move lookahead (the ceiling) | 100% | 0 | 27.1% | 191,801 | 18.2% | +27,648 ± 5,179 | 100% |
| V + F: real tiles, uncentred | 68.4% | 153 | 26.4% | 90,750 | 2.9% | -73,404 ± 4,536 | -265% |
| V + F: real tiles, centred | 64.2% | 185 | 33.1% | 77,663 | 1.7% | -86,490 ± 4,246 | -313% |
| V + F: halved tiles, centred | 64.6% | 187 | 32.7% | 75,641 | 1.4% | -88,513 ± 4,263 | -320% |
