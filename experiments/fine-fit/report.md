# Offline fit of a fine table to the one-move lookahead

Fitted on 12,991,859 late decisions from 2,000 greedy continuations of the champion; choices measured on 1,907,918 decisions from 300 others;
play is greedy on from 2,000 dev first-16384 positions with shared spawns, paired with the champion ± 95%.

| Value played by | Picks the lookahead's move | Backed-up value given up per decision | Champion's moves changed | Score added | Makes 32768 | vs champion | Share of the lookahead's gain |
|---|---|---|---|---|---|---|---|
| Champion (V) | 72.9% | 91 | — | 164,153 | 11.8% | — | — |
| One-move lookahead (the ceiling) | 100% | 0 | 27.1% | 191,801 | 18.2% | +27,648 ± 5,179 | 100% |
| V + F: real tiles, uncentred | 65.8% | 141 | 29.8% | 80,827 | 1.4% | -83,326 ± 4,105 | -301% |
| V + F: real tiles, centred | 58.7% | 186 | 39.4% | 43,317 | 0.0% | -120,836 ± 3,784 | -437% |
| V + F: halved tiles, centred | 59.2% | 186 | 38.9% | 41,758 | 0.0% | -122,395 ± 3,750 | -443% |
