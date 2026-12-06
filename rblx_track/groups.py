# This script was written by Claude Opus 5.5.
"""Identity by grouping track pieces. Every pair of pieces (frame-to-frame tracks)
that were never on screen together gets a learned probability of being the same player; the pieces are then grouped all
at once (average linkage, never two pieces on screen together in one group). Redone regularly on everything seen so far;
stable_names() keeps the shown names across regroupings.

A piece is {tid: [(t seconds, [x1, y1, x2, y2], unit look or None), ...]} in time order (looks from the appearance model
used for recognition, DINOv2 fine-tuned on Studio avatars). PairCache keeps the pair features of pieces that did not
change since the last regrouping, so a live update only recomputes pairs involving active pieces."""
import numpy as np

NS = 24          # looks sampled per piece for the pair cues
FEATS = ["cm", "top3", "smean", "q", "cm_q", "top3_q", "lgap", "ldist", "lsize", "ln_a", "ln_b"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class Piece:
    def __init__(self, tid, it, fps=30.0):
        self.tid = tid
        self.s, self.e = it[0][0], it[-1][0]
        self.first, self.last = it[0][1], it[-1][1]
        E = [x[2] for x in it if x[2] is not None]
        self.ok = len(E) >= 3
        if self.ok:
            E = np.asarray(E, np.float32)
            self.mean = unit(E.mean(0))
            self.S = E[np.linspace(0, len(E) - 1, min(NS, len(E))).astype(int)]
        self.steps = {int(round(x[0] * 30)) for x in it}
        self.n = len(it) * 30.0 / fps                 # length counted at 30 frames per second (the training rate)
        self.key = (len(it), len(E))


def overlap(a, b):
    return a.s <= b.e and b.s <= a.e and bool(a.steps & b.steps)


def base_feats(a, b):
    if a.s > b.s:
        a, b = b, a
    S = a.S @ b.S.T
    gap = max(b.s - a.e, 0.0)
    h = max(a.last[3] - a.last[1], 1.0)
    c0 = np.array([(a.last[0] + a.last[2]) / 2, (a.last[1] + a.last[3]) / 2])
    c1 = np.array([(b.first[0] + b.first[2]) / 2, (b.first[1] + b.first[3]) / 2])
    return (float(a.mean @ b.mean), float(np.sort(S.ravel())[-3:].mean()), float(S.mean()), np.log(gap + 0.03),
            np.log1p(min(np.linalg.norm(c1 - c0) / h, 50)), abs(np.log(max(b.first[3] - b.first[1], 1.0) / h)),
            np.log(a.n), np.log(b.n))


def assemble(bf, q):
    cm, top3, sm, lgap, ldist, lsize, na, nb = bf
    return [cm, top3, sm, q, cm - q, top3 - q, lgap, ldist, lsize, na, nb]


class PairCache:
    def __init__(self):
        self.d = {}

    def get(self, a, b):
        k = (a.tid, b.tid) if a.tid < b.tid else (b.tid, a.tid)
        v = self.d.get(k)
        if v is None or v[0] != (a.key, b.key):
            ov = overlap(a, b)
            v = ((a.key, b.key), ov, None if ov else base_feats(a, b))
            self.d[k] = v
        return v[1], v[2]

    def forget(self, tids):
        tids = set(tids)
        self.d = {k: v for k, v in self.d.items() if k[0] not in tids and k[1] not in tids}


def scene_q(P, ovl):
    """95% quantile of the cosine between pieces on screen together (how alike different players look here)"""
    if len(P) < 2:
        return 0.6
    M = np.array([p.mean for p in P])
    S = M @ M.T
    neg = S[ovl & ~np.eye(len(P), dtype=bool)]
    return float(np.quantile(neg[: len(neg)], 0.95)) if len(neg) >= 20 else 0.6


def cluster(n, idx, p, ovl, thr):
    """average linkage with cannot-link (ovl: pieces on screen together); returns a list of groups (lists of indices)
    and the mean pair probability inside each piece's group (NaN when alone) and its best probability to another group"""
    W = np.zeros((n, n))
    for (i, j), v in zip(idx, p):
        W[i, j] = W[j, i] = v
    P0 = W.copy()
    ok = ~ovl
    np.fill_diagonal(ok, False)
    size = np.ones(n)
    alive = np.ones(n, bool)
    members = {i: [i] for i in range(n)}
    while n > 1:
        A = np.where(ok & alive[None] & alive[:, None], W / np.outer(size, size), -1)
        a, b = np.unravel_index(int(np.argmax(A)), A.shape)
        if A[a, b] < thr:
            break
        W[a] += W[b]
        W[:, a] = W[a]
        ok[a] &= ok[b]
        ok[:, a] = ok[a]
        ok[a, a] = False
        size[a] += size[b]
        alive[b] = False
        members[a] += members.pop(b)
    groups = list(members.values())
    inside = np.full(n, np.nan)
    other = np.zeros(n)
    gid = np.zeros(n, int)
    for g, ms in enumerate(groups):
        gid[ms] = g
    for g, ms in enumerate(groups):
        for m in ms:
            if len(ms) > 1:
                inside[m] = float(np.mean([P0[m, k] for k in ms if k != m]))
            rest = [k for k in range(n) if gid[k] != g and not ovl[m, k]]
            other[m] = float(P0[m, rest].max()) if rest else 0.0
    return groups, inside, other


def stable_names(groups_tids, prev, size):
    """each new group takes the earlier name most of its pieces (weighted by length) carried, one group per name;
    groups with no earlier name are named after their oldest piece. Returns tid -> name."""
    from scipy.optimize import linear_sum_assignment
    out = {}
    names = sorted({prev[t] for ts in groups_tids for t in ts if t in prev})
    rename = {}
    if names:
        ni = {nm: k for k, nm in enumerate(names)}
        W = np.zeros((len(groups_tids), len(names)))
        for a, ts in enumerate(groups_tids):
            for t in ts:
                if t in prev:
                    W[a, ni[prev[t]]] += size.get(t, 1)
        for a, b in zip(*linear_sum_assignment(-W)):
            if W[a, b] > 0:
                rename[a] = names[b]
    used = set(rename.values())
    for a, ts in enumerate(groups_tids):
        name = rename.get(a)
        if name is None:
            name = min(ts)
            if name in used:
                name = max(ts) + 10 ** 7
            used.add(name)
        for t in ts:
            out[t] = name
    return out


def regroup(T, model, thr, cache, prev=None, fps=30.0):
    """T: {tid: piece entries}; model: pair classifier (predict_proba); returns (tid -> name, tid -> (inside, other))"""
    P = [p for p in (Piece(t, it, fps) for t, it in T.items() if it) if p.ok]
    n = len(P)
    if not n:
        return {}, {}
    ovl = np.zeros((n, n), bool)
    idx, F = [], []
    for i in range(n):
        for j in range(i + 1, n):
            o, bf = cache.get(P[i], P[j])
            if o:
                ovl[i, j] = ovl[j, i] = True
            else:
                idx.append((i, j))
                F.append(bf)
    q = scene_q(P, ovl)
    p = model.predict_proba(np.array([assemble(bf, q) for bf in F], np.float32))[:, 1] if F else []
    groups, inside, other = cluster(n, idx, p, ovl, thr)
    names = stable_names([[P[m].tid for m in g] for g in groups], prev or {}, {pc.tid: pc.n for pc in P})
    return names, {P[m].tid: (inside[m], other[m]) for m in range(n)}
