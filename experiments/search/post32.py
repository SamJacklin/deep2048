"""The part of the game after the first 32768, from the same boards for every player. From the repository root:
    uv run python experiments/search/post32.py build GAMES.npy            the boards where a TO32=1 run's games made the 32768, as post32-GAMES.pkl
    uv run python experiments/search/post32.py report POST32.pkl BASELINE.npy [PLAYER.npy ...]
`build` reads GAMES.npy and its -boards.npy (two_nets.py or dual.py with TO32=1) and gives each board a random stream
of its own, so FROM=POST32.pkl carries every player on from the same board with the same tiles to come. `report`
prints what each player adds after the 32768, and each player's difference from the first, game for game."""
import pickle, sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb

GAMES = "experiments/paired-games/games/"
if sys.argv[1] == "build":
    source = sys.argv[2]
    played, boards = np.load(source), np.load(source.replace(".npy", "-boards.npy"))
    games = {}
    for i, ((score, tile), (_, last)) in enumerate(zip(played, boards)):
        if tile == 32768:
            assert bb.max_exponent(np.uint64(last)) == 15
            games[i] = (int(score), 32768, int(last), int(last), np.random.default_rng([i, 32768]).bit_generator.state)
        else:
            games[i] = (int(score), int(tile), 0, int(last), None)
    name = GAMES + "post32-" + source.split("/")[-1].replace(".npy", ".pkl")
    pickle.dump({"source": source, "games": games}, open(name, "wb"))
    print(f"{name}: {sum(g[2] != 0 for g in games.values()):,} boards at the first 32768 of {len(games):,} games")
else:
    start = pickle.load(open(sys.argv[2], "rb"))["games"]
    rows = np.array([i for i, g in start.items() if g[2] != 0])
    before = np.array([start[i][0] for i in rows], float)
    base = None
    print(f"{len(rows):,} boards at the first 32768, score there {before.mean():,.0f}")
    print(f"{'player':<58} {'added after':>20} {'second 16384':>13} {'minus the first':>18}")
    for path in sys.argv[3:]:
        played, boards = np.load(path)[rows], np.load(path.replace(".npy", "-boards.npy"))[rows, 1]
        added = played[:, 0] - before
        second = np.array([sum(bb.get_cell(np.uint64(b), c) == 14 for c in range(16)) > 0 for b in boards])
        if base is None:
            base = added
        gap = added - base
        versus = "" if gap is base or not gap.any() else f"{gap.mean():+,.0f} ± {gap.std(ddof=1) / len(gap) ** .5:,.0f}"
        print(f"{path.split('/')[-1][:-4]:<58} {added.mean():>11,.0f} ± {added.std(ddof=1) / len(added) ** .5:<6,.0f} {second.mean():>12.1%} {versus:>18}")
