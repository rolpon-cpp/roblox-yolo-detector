# This script was written by Claude Opus 5.5.
"""Optional grouping decision for the grouping tracker (decision "cc"): correlation clustering on the pair model's
log-odds with moves that can undo a merge, pieces weighted by length, and only a penalty (not a ban) for pieces that
were on screen together for a few steps. Settings chosen on the tuning clips and hand-checked YouTube videos."""
import numpy as np

from . import groups as G

PRM = dict(bias=-1.0, alpha=0.5, soft=10, pen=1.0)

NEG = -1e6


def objective(lab, WS):
    tot = 0.0
    for L in np.unique(lab):
        m = np.nonzero(lab == L)[0]
        tot += WS[np.ix_(m, m)].sum() / 2
    return tot


def cc(n, idx, s, ovl, w=None, merges=True, max_rounds=30):
    """s: pair scores for idx (log-odds minus bias); returns list of groups (lists of piece indices)"""
    if n == 0:
        return []
    WS = np.zeros((n, n))
    if len(idx):
        WS[idx[:, 0], idx[:, 1]] = s
        WS[idx[:, 1], idx[:, 0]] = s
    if w is not None:
        WS *= np.outer(w, w)
    hard = ovl.copy()
    np.fill_diagonal(hard, False)
    WS[hard] = NEG
    np.fill_diagonal(WS, 0)
    # greedy agglomeration (sum linkage)
    G = WS.copy()
    np.fill_diagonal(G, -np.inf)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        A = np.where(alive[None] & alive[:, None], G, -np.inf)
        a, b = np.unravel_index(int(np.argmax(A)), A.shape)
        if A[a, b] <= 0:
            break
        G[a] += G[b]
        G[:, a] = G[a]
        G[a, a] = -np.inf
        alive[b] = False
        lab[lab == b] = a
    for _ in range(max_rounds):
        moved = single_moves(lab, WS)
        merged = merge_moves(lab, WS, hard) if merges else 0
        if not moved and not merged:
            break
    out = {}
    for i, L in enumerate(lab):
        out.setdefault(L, []).append(i)
    return list(out.values())


def single_moves(lab, WS, sweeps=20):
    n = len(lab)
    total = 0
    for _ in range(sweeps):
        labs, inv = np.unique(lab, return_inverse=True)
        lab[:] = labs[inv]
        Z = np.zeros((n, len(labs) + n))            # spare columns for new singletons
        Z[np.arange(n), inv] = 1
        cur = inv.copy()
        M = WS @ Z                                  # M[i, k] = sum of i's scores to group k (diag of WS is 0)
        nxt = len(labs)
        changed = 0
        for i in np.random.RandomState(0).permutation(n):
            k0 = cur[i]
            row = M[i, :nxt]
            k1 = int(np.argmax(row))
            here = M[i, k0]
            best = row[k1] if k1 != k0 else -np.inf
            if best > here + 1e-9 and best > 0:
                target = k1
            elif here < -1e-9 and Z[:, k0].sum() > 1:
                target = nxt                         # alone is better than staying
                nxt += 1
            else:
                continue
            M[:, k0] -= WS[:, i]
            M[:, target] += WS[:, i]
            Z[i, k0] = 0
            Z[i, target] = 1
            cur[i] = target
            changed += 1
        lab[:] = cur
        total += changed
        if not changed:
            break
    return total


def merge_moves(lab, WS, hard, top=60):
    """best merge-with-eviction moves, applied one at a time while they gain"""
    applied = 0
    for _ in range(200):
        labs, inv = np.unique(lab, return_inverse=True)
        K = len(labs)
        if K < 2:
            break
        Z = np.zeros((len(lab), K))
        Z[np.arange(len(lab)), inv] = 1
        soft = np.where(hard, 0.0, WS)
        cross = Z.T @ soft @ Z                      # scores between groups ignoring conflicts
        conf = Z.T @ hard.astype(float) @ Z
        np.fill_diagonal(cross, -np.inf)
        cand = np.dstack(np.unravel_index(np.argsort(-cross, axis=None)[: 2 * top], cross.shape))[0]
        best_gain, best = 1e-9, None
        for a, b in cand:
            if a >= b or cross[a, b] <= 0:
                continue
            if conf[a, b] == 0:
                gain, newlab = cross[a, b], None
            else:
                gain, newlab = evict_gain(lab, inv, a, b, WS, hard)
            if gain > best_gain:
                best_gain, best = gain, (a, b, newlab)
        if best is None:
            break
        a, b, newlab = best
        if newlab is None:
            lab[inv == b] = labs[a]
        else:
            lab[:] = newlab
        applied += 1
    return applied


def evict_gain(lab, inv, a, b, WS, hard):
    """merge groups a and b, evicting conflicting pieces with the weakest ties; returns (gain, new labels)"""
    before = objective_part(lab, WS, (inv == a) | (inv == b))
    m = list(np.nonzero((inv == a) | (inv == b))[0])
    out = []
    while True:
        sub = hard[np.ix_(m, m)]
        if not sub.any():
            break
        bad = np.nonzero(sub.any(1))[0]
        tie = np.array([np.where(hard[m[x], m], 0, WS[m[x], m]).sum() for x in bad])
        out.append(m.pop(int(bad[int(np.argmin(tie))])))
    if not m:
        return -np.inf, None
    new = lab.copy()
    keep_label = lab[m[0]]
    new[m] = keep_label
    base = new.max() + 1
    for k, x in enumerate(out):
        new[x] = base + k
    after = WS[np.ix_(m, m)].sum() / 2
    return after - before, new


def objective_part(lab, WS, mask):
    tot = 0.0
    for L in np.unique(lab[mask]):
        m = np.nonzero(lab == L)[0]
        tot += WS[np.ix_(m, m)].sum() / 2
    return tot


class SoftCache:
    """pair cache that keeps the number of shared steps, and features for short overlaps"""

    def __init__(self):
        self.d = {}

    def get(self, a, b):
        k = (a.tid, b.tid) if a.tid < b.tid else (b.tid, a.tid)
        v = self.d.get(k)
        if v is None or v[0] != (a.key, b.key):
            nov = len(a.steps & b.steps) if (a.s <= b.e and b.s <= a.e) else 0
            v = ((a.key, b.key), nov, G.base_feats(a, b) if nov <= PRM["soft"] else None)
            self.d[k] = v
        return v[1], v[2]

    def forget(self, tids):
        tids = set(tids)
        self.d = {k: v for k, v in self.d.items() if k[0] not in tids and k[1] not in tids}


def regroup(T, model, thr, cache, prev=None, fps=30.0, keep=None):
    """as groups.regroup (thr unused: PRM["bias"] plays that role). `keep` (a dict, optional) receives the pieces, scene
    quantile and names of this regrouping, for GroupTracker's attach option"""
    P = [p for p in (G.Piece(t, it, fps) for t, it in T.items() if it) if p.ok]
    n = len(P)
    if not n:
        if keep is not None:
            keep.update(P=[], q=0.6, names={})
        return {}, {}
    hard = np.zeros((n, n), bool)          # never in one group
    ovl = np.zeros((n, n), bool)           # on screen together at all (for the scene quantile)
    idx, F, pen = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            nov, bf = cache.get(P[i], P[j])
            if nov:
                ovl[i, j] = ovl[j, i] = True
            if bf is None:
                hard[i, j] = hard[j, i] = True
            else:
                idx.append((i, j))
                F.append(bf)
                pen.append(PRM["pen"] if nov else 0.0)
    q = G.scene_q(P, ovl)
    p = model.predict_proba(np.array([G.assemble(bf, q) for bf in F], np.float32))[:, 1] if F else np.zeros(0)
    idx = np.array(idx, np.int32).reshape(-1, 2)
    w = (np.array([pc.n for pc in P]) / 30.0) ** PRM["alpha"]
    c = np.clip(p, 1e-4, 1 - 1e-4)
    groups = cc(n, idx, np.log(c / (1 - c)) - PRM["bias"] - np.array(pen), hard, w=w, merges=True)
    W = np.full((n, n), np.nan)
    if len(idx):
        W[idx[:, 0], idx[:, 1]] = p
        W[idx[:, 1], idx[:, 0]] = p
    gid = np.zeros(n, int)
    for g, ms in enumerate(groups):
        gid[ms] = g
    qual = {}
    for g, ms in enumerate(groups):
        for m in ms:
            others = [k for k in ms if k != m and np.isfinite(W[m, k])]
            rest = np.nonzero((gid != g) & np.isfinite(W[m]))[0]
            qual[P[m].tid] = (float(W[m, others].mean()) if others else np.nan,
                              float(W[m, rest].max()) if len(rest) else 0.0)
    names = G.stable_names([[P[m].tid for m in g] for g in groups], prev or {}, {pc.tid: pc.n for pc in P})
    if keep is not None:
        keep.update(P=P, q=q, names=dict(names))
    return names, qual
