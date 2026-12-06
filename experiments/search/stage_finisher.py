"""A finisher for the whole 16384 stage, taught by depth 3. scripts/finisher.py's window is the last 64 of tile sum
before the 32768, and on the split64 network no search beats greedy there (78.0% greedy, 79.3% at depth 8); over the
whole stage depth 3 makes the 32768 from 56.7% of first-16384 boards and greedy from 43.8%. This is the same patch with
the window as wide as it goes (margin 16383: every board whose largest tile is a 16384) and the --mistakes recipe: where
the finisher's greedy move is not LATE's depth 3 move, the gap between its values of the two is moved to the search's.
Attempts start from the first 16384 of EARLY's greedy games (seeds 2,000,000 up: the boards the two-network greedy
player hands over) and run to the 32768 or the game's end, half by the finisher's own moves and half by the teacher's.
scripts/finisher.py measures at depth 3 from the window after every segment, hours with this window, so this trains
only. Measure with the two-network player, paired with its saved games:
    uv run python experiments/search/stage_finisher.py EARLY.npz LATE.npz NAME ATTEMPTS [DEPTH, default 3]
    FINISHER=checkpoints/ntuple/finisher-stage/NAME.npz uv run python experiments/search/two_nets.py EARLY.npz LATE.npz NAME 1 10000
RATE in the environment is the step a weight (default 0.01, scripts/finisher.py's) and CAP the largest gap taught; MISTAKES=0 teaches values, not mistakes. A run resumes from NAME.npz and its coherence sums, and saves a copy NAME-ATTEMPTS.npz when it gets there."""
import os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path[:0] = [".", "experiments/search"]
from leaf import NTupleNetwork, start
from deep_2048.agents.ntuple.finisher import FinisherNetwork, train_attempts

early, late, name, attempts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
depth, THREADS, RATE, SEGMENT = int(sys.argv[5]) if len(sys.argv) > 5 else 3, 8, float(os.environ.get("RATE", 0.01)), 400
MISTAKES = os.environ.get("MISTAKES", "1") == "1"  # 0: every move's value is taught towards the teacher's searched value of it
CENTRED = "CENTRED" in os.environ  # with MISTAKES=0: the targets at each decision shifted together so their mean error is zero
CAP = float(os.environ.get("CAP", 0))  # the largest gap between two moves a mistake is taught towards (0: the teacher's, whatever its size)
out = Path("checkpoints/ntuple/finisher-stage")
out.mkdir(parents=True, exist_ok=True)
path, sums, boards = out / f"{name}.npz", out / f"{name}.sums.npz", Path(os.environ.get("STARTS", out / "starts.npy"))  # STARTS, MARGIN: another window and its boards, to test the trainer
pool, t = ThreadPoolExecutor(THREADS), time.perf_counter()
if not boards.exists():  # before the finisher is built: the two together would not fit in 16 GB with room to spare
    e = NTupleNetwork.load(early)[0]
    found = np.array(list(pool.map(lambda s: start(e.weights, e.layout, np.random.default_rng(2_000_000 + s)), range(10_000))), np.uint64)
    np.save(boards, found[found != 0])
    del e
starts = np.load(boards)
net = FinisherNetwork.load(path) if path.exists() else FinisherNetwork.from_base(late, 14, int(os.environ.get("MARGIN", (1 << 14) - 1)))
net.progress = net.progress or {"attempts": 0, "moves": 0, "settings": {"depth": depth, "rate": RATE, "mistakes": MISTAKES, "centred": CENTRED, "student_share": 0.5, "starts": early, "cap": CAP}}
assert (net.progress["settings"]["depth"], net.progress["settings"]["rate"], net.progress["settings"].get("cap", 0), net.progress["settings"]["mistakes"], net.progress["settings"].get("centred", False)) == (depth, RATE, CAP, MISTAKES, CENTRED), "another depth, rate, cap or recipe than this patch was trained with: use another NAME"
# ponytail: only the stage's copies of the 8x6 tuples learn (the sums cover no more, and _learn skips a weight without
# sums); its small-tile tables stay the base's. Sums for those too would be 14 GB; float32 sums if they should learn.
n = net.base_layout.sharing.small_offset
assert n == 8 * 16 ** 6, n
errors, abs_errors = np.zeros(n), np.zeros(n)
if "FULL" in os.environ:  # every weight of the stage learns: for a short window, where few pages of the sums are touched
    errors, abs_errors = np.zeros(net.weights.size - net.first, np.float32), np.zeros(net.weights.size - net.first, np.float32)
if sums.exists():
    with np.load(sums) as s:
        errors[s["indices"]], abs_errors[s["indices"]] = s["errors"], s["abs_errors"]
w, lay = net.weights, net.layout
go = lambda k, many, seed: train_attempts(w, errors, abs_errors, lay, net.base_layout, starts, many, depth, 0.0, RATE, 14, net.low, net.first, 0.5, CENTRED, seed + k, MISTAKES, 0, 32, 2.0, False, 0, CAP)
go(0, 0, 0)  # compile
print(f"{name}: LATE {late}, depth {depth} teacher, {len(starts):,} first-16384 boards of {early}, from {net.progress['attempts']:,} attempts, {time.perf_counter() - t:.0f} s", flush=True)
if not path.exists():  # ATTEMPTS 0 leaves an untrained patch, which must play as LATE
    net.save(path)
while net.progress["attempts"] < attempts:
    t0, many = time.perf_counter(), min(SEGMENT, attempts - net.progress["attempts"])
    parts = np.sum(list(pool.map(lambda k: go(k, many // THREADS, 1_000 * (net.progress["attempts"] + 1)), range(THREADS))), axis=0)
    net.progress["attempts"] += many // THREADS * THREADS
    net.progress["moves"] += int(parts[4])
    net.save(path)
    touched = np.flatnonzero(abs_errors)
    np.savez(sums, indices=touched.astype(np.uint32), errors=errors[touched], abs_errors=abs_errors[touched])
    print(f"{time.strftime('%H:%M')} {net.progress['attempts']:,} attempts ({time.perf_counter() - t0:.0f} s, {parts[4] / many:,.0f} moves each): made the 32768 led by the teacher {parts[1] / max(parts[0], 1):.1%}, "
          f"by the finisher {parts[3] / max(parts[2], 1):.1%}; {len(net.patch()[0]):,} weights changed", flush=True)
shutil.copy(path, out / f"{name}-{net.progress['attempts']}.npz")
