"""Stream B8.0: checks of Stream B's rollout datasets (B4) and a correction of milestone labels.
    uv run python experiments/stream-b8/verify.py ROOTS.npz ROLLOUTS.npz [CORRECTED.npz]
rollouts.py makes the forced root move, spawns a tile and then calls core.play_on(..., to32), which tests for the first
32768 only after a move of its own. A forced move that itself makes the first 32768 (or, after the 32768, the second)
was therefore followed by one more player move before the continuation stopped. This counts those rows and checks the
rest from the saved data: legality, reward counted once, termination codes, the stage, the continuation network, the
checkpoint hashes. With CORRECTED the corrected rollout file is written: for affected pre-32768 rows ret = forced move's
reward + POST, rewards = forced move's reward (the extra move's rewards removed); after the 32768 a forced move making
a second 32768 ends the game there (ret = rewards = forced move's reward)."""
import hashlib, sys
import numpy as np
sys.path.insert(0, ".")
from deep_2048.game import bitboard as bb

R, O = np.load(sys.argv[1]), dict(np.load(sys.argv[2]))
boards, stage, seeds = R["boards"], R["rows"][:, 1].astype(int), R["seeds"]
print(f"# {sys.argv[2]} (roots {sys.argv[1]}): {len(O['ret']):,} continuations, depth {int(O['depth'])}, reps {int(O['reps'])}")
for p, h in zip(R["nets"], R["sha256"]):
    now = hashlib.file_digest(open(str(p), "rb"), "sha256").hexdigest()
    print(f"  {p}: saved sha256 {h[:12]}…, now {now[:12]}… {'OK' if now == h else 'DIFFERENT'}")
print(f"  continuation network {O['cont']} (reference = network 0: {str(O['cont']) == str(R['nets'][0])}); POST {O['post']:,.0f}; "
      f"FULL {bool(O['full'])}; MAXMOVES {int(O['maxmoves'])}")
illegal, forced32, forced2, n_pre = 0, [], [], 0
imm = np.zeros(len(O["ret"]))
for k, (i, a) in enumerate(zip(O["root"], O["action"])):
    b = np.uint64(boards[i])
    after, reward = bb.move(b, int(a))
    after = np.uint64(after)
    imm[k] = reward
    if after == b:
        illegal += 1
    pre = stage[i] <= 1
    n_pre += pre
    if pre and bb.max_exponent(after) >= 15:
        forced32.append(k)
    if not pre:
        cnt = sum(bb.get_cell(after, c) == 15 for c in range(16))
        if cnt >= 2:
            forced2.append(k)
forced32, forced2 = np.array(forced32, int), np.array(forced2, int)
ended, moves, made, pre = O["ended"], O["moves"], O["made"], stage[O["root"]] <= 1
print(f"  illegal forced moves: {illegal}")
print(f"  rows before the 32768: {pre.sum():,}; termination codes {np.bincount(ended[pre], minlength=4).tolist()} (0 death, 1 first 32768, 2 cap, 3 move limit)")
print(f"  rows after the 32768: {(~pre).sum():,}; termination codes {np.bincount(ended[~pre], minlength=4).tolist()}")
print(f"  truncated rows (code 3): {(ended == 3).sum()}")
# reward counted once: ret - rewards is POST exactly when made (pre-32768, not FULL), 0 otherwise
d = O["ret"] - O["rewards"]
ok = np.where(pre & made & ~bool(O["full"]), np.isclose(d, O["post"]), np.isclose(d, 0))
print(f"  ret = rewards + POST·made: {ok.sum():,} of {len(ok):,}")
print(f"  rewards ≥ forced move's reward: {(O['rewards'] >= imm - 1e-9).sum():,} of {len(imm):,}")
# made agrees with the last board
lastmax = np.array([bb.max_exponent(np.uint64(x)) for x in O["last"]])
print(f"  pre-32768 `made` agrees with last board's 32768: {np.sum(made[pre] == (lastmax[pre] >= 15)):,} of {pre.sum():,}")
roots32 = np.unique(O["root"][forced32]) if len(forced32) else []
print(f"  forced move makes the first 32768: {len(forced32)} continuations at {len(roots32)} roots "
      f"(moves after it: {np.bincount(moves[forced32].astype(int)).tolist() if len(forced32) else []})")
print(f"  forced move makes a second 32768 (after the 32768): {len(forced2)} continuations")
extra = O["rewards"][forced32] - imm[forced32] if len(forced32) else np.array([])
if len(forced32):
    print(f"  extra rewards credited at those rows: mean {extra.mean():,.0f}, max {extra.max():,.0f}")
    for i in roots32:
        acts = sorted(set(O["action"][O["root"] == i]))
        print(f"    root {i} (seed {seeds[i]}, stage {stage[i]}): actions played {acts}; forced 32768 by "
              f"{sorted(set(O['action'][forced32][O['root'][forced32] == i]))}")
if len(sys.argv) > 3:
    C = dict(O)
    C["rewards"] = O["rewards"].copy(); C["ret"] = O["ret"].copy(); C["moves"] = O["moves"].copy()
    for k in forced32:
        C["rewards"][k] = imm[k]; C["ret"][k] = imm[k] + (0 if O["full"] else O["post"]); C["moves"][k] = 0
    for k in forced2:
        C["rewards"][k] = imm[k]; C["ret"][k] = imm[k]; C["moves"][k] = 0
    C["corrected"] = np.concatenate([forced32, forced2])
    np.savez(sys.argv[3], **C)
    print(f"  wrote {sys.argv[3]} with {len(forced32) + len(forced2)} rows corrected")
