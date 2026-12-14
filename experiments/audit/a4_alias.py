"""A4.2's largest finding: the value steps where a board's reading stops being shared with a board a lap earlier.

Both networks read their tuples from a downgraded board, so a board of the second lap shares tuple weights with a board
of the first. split512 marks the second lap only through a real 512 (read as symbol 15): the chain 16384, 8192, 4096,
2048, 1024 with no 512 reads as the first lap's 8192, 4096, 2048, 1024, 512. Three measurements:
1. r + V(next afterstate) - V(afterstate) along greedy games by the largest tile, the chain below it, the 512s on the
   board and the tile the move makes: the composite player as it reads, and split512 alone on whole games as it trained.
2. Reference depth 3 games from the quarter arrivals: whether the player puts off making the 512 in that state.
3. The sampled roots: how many best moves player.py's ALIAS (those leaves lowered by the measured step) changes.
4. The largest steps for the other two seeds of split512 and for the main network, each alone on whole games.
From the repository root:
    uv run python experiments/audit/a4_alias.py [GREEDY GAMES] [QUARTER GAMES]      default 200 and 600"""
import pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from experiments.audit import a4, player, ref
from experiments.audit.roots import load
from deep_2048.agents.ntuple import NTupleNetwork
from deep_2048.agents.ntuple.search import has_two_top_tiles, new_transpositions
from deep_2048.agents.ntuple.train import _best_move
from deep_2048.game import bitboard as bb

FIELDS = 6


@njit
def chain(board):
    """(how many sizes in a row below the largest tile are on the board, down to the 1024; 512s on the board)."""
    present, top, count = 0, bb.max_exponent(board), 0
    for i in range(16):
        e = bb.get_cell(board, i)
        present |= 1 << e
        count += e == 9
    n = 0
    while top - 1 - n > 9 and present & (1 << (top - 1 - n)):
        n += 1
    return n, count


@njit
def largest_made(board, action):
    best = 0
    for m in range(2, 16):
        if player.moved(board, action, m)[3] > 0:
            best = m
    return best


@njit
def record(out, n, board, made, residual):
    out[n, 0], out[n, 1], out[n, 2], out[n, 3] = bb.max_exponent(board), bb.largest_gap(board), made, residual
    out[n, 4], out[n, 5] = chain(board)


@njit(nogil=True)
def composite(w0, lay0, wa, la, rng, out):
    """A greedy game of the composite player: one record a move after the first."""
    bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    table, n, have, before = new_transpositions(), 0, False, 0.0
    while True:
        best = player.first_best(player.decide(w0, lay0, wa, la, 0, 1, board, table))
        if best < 0:
            return n
        _, reward, now, _ = a4.read(w0, lay0, wa, la, board, best)
        value = now[0] + now[1] + now[2]
        if have and n < len(out):
            record(out, n, board, largest_made(board, best), reward + value - before)
            n += 1
        before, have = value, True
        board = bb.spawn_tile_seeded(bb.move(board, best)[0], rng)
        if has_two_top_tiles(board):
            return n


@njit(nogil=True)
def alone(w, lay, rng, out):
    """A greedy whole game of one network on real boards, as it trained."""
    board = bb.spawn_tile_seeded(bb.spawn_tile_seeded(np.uint64(0), rng), rng)
    n, have, before = 0, False, 0.0
    while True:
        after, reward, total = _best_move(w, lay, board)
        if total == -np.inf:
            return n
        made = 0
        for action in range(4):
            if after != board and bb.move(board, action)[0] == after:
                made = largest_made(board, action)
                break
        if have and n < len(out):
            record(out, n, board, made, total - before)
            n += 1
        before, have = total - reward, True
        board = bb.spawn_tile_seeded(after, rng)
        if has_two_top_tiles(board):
            return n


@njit
def decisions(trace, n, out):
    """A traced game's boards: chain, 512s, whether a move making a 512 is legal, whether the move played makes one."""
    for t in range(n):
        board = trace[t]
        out[t, 0], out[t, 1] = chain(board)
        for action in range(4):
            after, _, _, fills, _ = player.moved(board, action, 9)
            if after == board or fills == 0:
                continue
            out[t, 2] = 1
            if t + 1 < n:
                cells, spawn = 0, True
                for i in range(16):
                    x, y = bb.get_cell(after, i), bb.get_cell(trace[t + 1], i)
                    if x != y:
                        cells += 1
                        spawn = spawn and x == 0 and (y == 1 or y == 2)
                if spawn and cells == 1:
                    out[t, 3] = 1


def run(play, args, games):
    def one(seed):
        out = np.zeros((200_000, FIELDS))
        return out[: play(*args, np.random.default_rng(seed), out)].copy()
    play(*args, np.random.default_rng(0), np.zeros((10, FIELDS)))
    with ThreadPoolExecutor() as pool:
        return np.concatenate(list(pool.map(one, range(games))))


if __name__ == "__main__":
    greedy, quarter = (int(v) for v in (sys.argv[1:3] + ["200", "600"][len(sys.argv) - 1:]))
    e, a = load()
    w = (e.weights, e.layout, a.weights, a.layout)

    print("== 0. one board")
    rows = lambda *r: np.uint64(sum(int(v).bit_length() - 1 << 4 * i for i, v in enumerate(v for row in r for v in row) if v))
    before = rows((2048, 4096, 8192, 16384), (1024, 256, 256, 0), (2, 8, 4, 0), (4, 0, 0, 0))
    spawned = rows((2048, 4096, 8192, 16384), (1024, 256, 256, 0), (2, 8, 4, 0), (4, 0, 0, 2))
    after = rows((2048, 4096, 8192, 16384), (1024, 512, 0, 0), (2, 8, 4, 0), (4, 2, 0, 0))
    assert (int(after), 512) in [(int(m[0]), int(m[1])) for m in (bb.move(spawned, action) for action in range(4))]
    value = lambda board: sum(a4.families(a.weights, a.layout, board)[:3])
    print(f"split512: the afterstate with two 256s beside the full chain {value(before):,.0f}; after a 2 spawns and they merge, reward 512 and value {value(after):,.0f}: a step of {512 + value(after) - value(before):+,.0f}")
    print("\n== 1. the value's step by the tile a move makes, greedy games (seeds 0 on)")
    for name, r in (("the composite player as it reads", run(composite, w, greedy)), ("split512 alone on whole games, as it trained", run(alone, w[2:], greedy))):
        print(f"\n{name}: {greedy} games, {len(r):,} moves\n| Largest tile | Sizes in a row below it, down to the 1024 | 512s on the board | Tile made | n | Mean step (± 1 se) | Median |\n|---:|---:|---:|---:|---:|---:|---:|")
        for top in (13, 14, 15):
            for made in (9, 10, 11, 12, 13, 14, 15):
                for length in range(6):
                    for had in (0, 1, 2):
                        k = (r[:, 0] == top) & (r[:, 2] == made) & (r[:, 4] == length) & (r[:, 5] == had)
                        if k.sum() >= 30:
                            x = r[k, 3]
                            print(f"| {1 << top:,} | {length} of {top - 10} | {had} | {1 << made:,} | {k.sum():,} | {x.mean():+,.0f} ± {x.std(ddof=1) / k.sum() ** .5:,.0f} | {np.median(x):+,.0f} |")

    print(f"\n== 2. reference depth 3 games from the first {quarter} quarter arrivals: the full chain with no 512")
    prefix = pickle.load(open(ref.QUARTER, "rb"))["games"]
    seeds = [s for s in sorted(prefix) if prefix[s][2] != 0][:quarter]
    began = time.perf_counter()

    def play(seed):
        score, _, board, _, state = prefix[seed]
        rng = np.random.default_rng(seed)
        rng.bit_generator.state = state
        trace, stages = np.zeros(40_000, np.uint64), np.zeros(40_000, np.int64)
        _, tile, _, _, n = player.game(*w, 0, 3, True, np.uint64(board), score, rng, trace, stages)
        out = np.zeros((n, 4))
        decisions(trace, n, out)
        return tile, out

    decisions(np.zeros(2, np.uint64), 0, np.zeros((2, 4)))
    with ThreadPoolExecutor() as pool:
        played = list(pool.map(play, seeds))
    rows = []
    for tile, o in played:
        full = o[:, 0] == 4
        bare = full & (o[:, 1] == 0)
        chance = bare & (o[:, 2] > 0)
        rows.append((len(o), full.sum(), bare.sum(), chance.sum(), (chance & (o[:, 3] == 0)).sum(), tile >= 32768, o[-1, 0], o[-1, 1]))
    r = np.array(rows, float)
    reach, dead = r[:, 1] > 0, r[:, 5] == 0
    print(f"{len(r)} games in {time.perf_counter() - began:,.0f} s, {r[:, 5].mean():.1%} make the 32768; {reach.mean():.1%} reach the full chain, and {r[reach, 5].mean():.1%} of those make it")
    print(f"moves a game: {r[:, 0].mean():,.0f} in the quarter, {r[:, 1].mean():,.0f} with the full chain, {r[:, 2].mean():,.0f} of those with no 512; a move making the 512 is legal on {r[:, 3].mean():.2f} of them and the player plays another on {r[:, 4].mean():.2f} ({r[:, 4].sum() / r[:, 3].sum():.1%}); the most in one game {r[:, 4].max():.0f}")
    for low, high in ((0, 0), (1, 100)):
        m = reach & (r[:, 3] > 0) & (r[:, 4] >= low) & (r[:, 4] <= high)
        print(f"  games that put the 512 off {'never' if high == 0 else 'at least once'}: {m.sum()}, {r[m, 5].mean():.1%} make the 32768")
    print(f"the {int(dead.sum())} games that end without the 32768 end with the chain " + ", ".join(f"{k} of 4: {int((r[dead, 6] == k).sum())}" for k in range(5)) + f"; with the full chain and no 512 {int(((r[dead, 6] == 4) & (r[dead, 7] == 0)).sum())}, with a 512 {int(((r[dead, 6] == 4) & (r[dead, 7] > 0)).sum())}")

    print(f"\n== 4. the largest steps for other networks alone on whole greedy games ({greedy} games each, seeds 0 on)")
    keys = (("first lap, full chain, second 512 made", 13, 9, 3, 1), ("first 16384 made", 13, 14, 0, 0), ("second lap, chain to the 2048, first 512 made", 14, 9, 3, 0),
            ("second lap, full chain, first 512 made", 14, 9, 4, 0), ("first 32768 made", 14, 15, 0, 0))
    print("| Network | " + " | ".join(k[0] for k in keys) + " |\n|---|" + "---:|" * len(keys))
    others = (("split512 seed 42 (the reference's)", ref.SPLIT512), ("split512 seed 43", ref.SPLIT512.replace("split512/stall_6600000", "split512-seed43/latest")),
              ("split512 seed 44", ref.SPLIT512.replace("split512/stall_6600000", "split512-seed44/latest")), ("main network", ref.MAIN))
    for name, path in others:
        network = NTupleNetwork.load(path)[0]
        r = run(alone, (network.weights, network.layout), greedy)
        cells = []
        for _, top, made, length, had in keys:
            x = r[(r[:, 0] == top) & (r[:, 2] == made) & (r[:, 4] == length) & (r[:, 5] == had), 3]
            cells.append(f"{x.mean():+,.0f} ± {x.std(ddof=1) / len(x) ** .5:,.0f} ({len(x)})" if len(x) > 1 else "none")
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
        del network

    print("\n== 3. ALIAS at the sampled roots")
    saved, table = np.load("experiments/audit/data/roots.npz"), new_transpositions()
    for stage in range(4):
        boards = [b for b in saved["boards"][saved["stages"] == stage] if not bb.is_game_over(b)]
        changed, moved, lost = 0, 0, []
        for board in boards:
            reference, candidate = player.decide(*w, 0, 3, board, table), player.decide(*w, player.ALIAS, 3, board, table)
            changed += not np.array_equal(reference, candidate, equal_nan=True)
            i, j = player.first_best(reference), player.first_best(candidate)
            if i != j:
                moved += 1
                lost.append(reference[i] - reference[j])
        print(f"{a4.NAMES[stage]}: {len(boards):,} roots, a move's value changes at {changed:,} ({changed / len(boards):.1%}), the best move at {moved} ({moved / len(boards):.2%}), reference value given up there {np.mean(lost) if lost else 0:,.0f}")
