"""Checks on the reviewer's 32/64 collision claim: is symbol 15 unused in the from-64 tables, how often do the 6-tuples
read a real 32 or 64 in the 16384 stage, and do the real 32s and 64s predict the network's value error."""
import zipfile, numpy as np
CK = "checkpoints/ntuple/methods-8x6-scratch-stall-small-three-from64/latest.npz"
tuples = np.array([[0, 1, 2, 4, 5, 6], [4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 9], [0, 1, 2, 5, 9, 10], [3, 4, 5, 6, 7, 8], [1, 3, 4, 5, 6, 7], [0, 1, 4, 8, 9, 10]])
def adj(c, a, b):
    h = ((c[:, :, :-1] == a) & (c[:, :, 1:] == b)) | ((c[:, :, :-1] == b) & (c[:, :, 1:] == a))
    v = ((c[:, :-1] == a) & (c[:, 1:] == b)) | ((c[:, :-1] == b) & (c[:, 1:] == a))
    return h.sum((1, 2)) + v.sum((1, 2))
# 3. does the real identity of 32s and 64s predict the value error? (calibrate.py's last-stretch boards)
c = np.load("experiments/paired-games/games/calibrate-methods-8x6-scratch-stall-small-three-from64-2000-100.npz")
st = c["states"]; ok = st != 0
b = st[ok]; truth = (c["gained"] + 219_000.0 * c["made"])[ok].mean(-1)
cc = ((b[:, None] >> (4 * np.arange(16, dtype=np.uint64))[None]) & np.uint64(15)).astype(np.int8).reshape(-1, 4, 4)
root = np.broadcast_to(np.arange(st.shape[0])[:, None, None], st.shape)[ok]
def demean(x):
    return x - (np.bincount(root, x) / np.bincount(root))[root]
def feats(pairs):
    return np.stack([(cc == a).sum((1, 2)) if a == b_ else adj(cc, a, b_) for a, b_ in pairs] , 1).astype(float)
def fit(resid, X, label):
    X = np.column_stack([demean(X[:, j].astype(float)) for j in range(X.shape[1])]); print('   feature sd within a root', np.round(X.std(0), 2));
    X1 = np.column_stack([np.ones(len(X)), X]); beta, *_ = np.linalg.lstsq(X1, resid, rcond=None)
    e = resid - X1 @ beta; r2 = 1 - e.var() / resid.var()
    # standard errors clustered by root board
    bread = np.linalg.inv(X1.T @ X1); g = np.zeros((st.shape[0], X1.shape[1])); np.add.at(g, root, X1 * e[:, None])
    se = np.sqrt(np.diag(bread @ (g.T @ g) @ bread))
    print(f"  {label}: R2 {r2:.4f}; " + ", ".join(f"{bb_:+,.0f}±{s:,.0f}" for bb_, s in zip(beta[1:], se[1:])))
print(f"{len(b):,} boards from {st.shape[0]} roots; truth sd {truth.std():,.0f}")
for net in ("from64", "main", "guei"):
    resid = truth - c[f"{net}-u"][ok]
    resid = resid - (np.bincount(root, resid) / np.bincount(root))[root]  # within a root: its moves and spawns
    print(net, f"error sd within a root {resid.std():,.0f}")
    fit(resid, np.column_stack([feats([(5, 5), (6, 6)]), adj(cc, 5, 6), adj(cc, 5, 5), adj(cc, 6, 6)]), "32s, 64s, 32|64, 32|32, 64|64 ")
    fit(resid, np.column_stack([feats([(4, 4), (5, 5)]), adj(cc, 4, 5), adj(cc, 4, 4), adj(cc, 5, 5)]), "16s, 32s, 16|32, 16|16, 32|32 ")
    fit(resid, np.column_stack([feats([(6, 6), (7, 7)]), adj(cc, 6, 7), adj(cc, 6, 6), adj(cc, 7, 7)]), "64s, 128s, 64|128, 64|64, 128|128")
