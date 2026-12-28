# This script was written by Claude Opus 5.6.
"""Pair bookkeeping of the grouping tracker, used when a config has "exclusive".

Two things live here:

1. PairBank: the regrouping of groups_cc (same features, same pair model, same clustering), but it remembers everything
   about pairs of pieces from one regrouping to the next and only computes what changed. The old code computed all pairs
   again every 0.25 s: 45,000 pairs with 300 remembered pieces, up to 1.1 s in a crowd, and live the next regrouping
   waits three times as long as the last one took, so a wrong ID stayed on screen for seconds.
2. Near: who was on screen together with whom, counted at every step. The old rule ("together for more than 10 steps:
   never the same character") counted the steps two pieces still had in memory, so thinned and forgotten steps were lost
   and a new track had none at all before the next regrouping.

Tried and left out (15 labeled recordings the pair model never saw): forbidding a shared identity after the
first step (or the third) in which two boxes were clearly apart. Only 2% of such pairs are one character, but these are
the ones that matter: a track that jumps to a neighbour for a few steps while its person already has a new track. Live
IDF1 lost 3 to 5 points. A small penalty for every such step changed nothing. The shown IDs are made unique afterwards
instead (GroupTracker._unique).

Without numba the old, slower code does the counting (sklearn, numpy, groups_cc.cc): the same decisions."""
from __future__ import annotations

import numpy as np

from . import groups as G
from . import groups_cc as CC

try:
    from numba import njit
    FAST = True
except Exception:  # noqa: BLE001  (numba missing)
    FAST = False

    def njit(**_k):
        return lambda f: f


# ------------------------------------------------------------------------------------------------ kernels (numba)
@njit(cache=True, nogil=True)
def _forest(F, feat, thr, child, value, root, depth, base):
    """raw score (log-odds) of every row of F: a boosted forest written out flat. Node k goes to child[k] or, when the
    feature is above thr[k], to child[k] + 1; a leaf points to itself and its threshold is infinite"""
    n, m = F.shape[0], root.shape[0]
    out = np.empty(n, np.float64)
    for i in range(n):
        s = base
        for t in range(m):
            k = root[t]
            for _ in range(depth):
                k = child[k] + (1 if F[i, feat[k]] > thr[k] else 0)
            s += value[k]
        out[i] = s
    return out


@njit(cache=True, nogil=True)
def _pair_prob(ii, BF, q, every, stale, skip, P, feat, thr, child, value, root, depth, base):
    """same-player probability of all pairs of the slots ii that are stale (or of all with every), written into P"""
    n, m = len(ii), root.shape[0]
    x = np.empty(11, np.float32)
    done = 0
    for a in range(n):
        i = ii[a]
        for b in range(a + 1, n):
            j = ii[b]
            if skip[i, j] or not (every or stale[i, j]):
                continue
            f = BF[i, j]
            x[0], x[1], x[2], x[3] = f[0], f[1], f[2], q
            x[4], x[5] = np.float64(f[0]) - q, np.float64(f[1]) - q
            x[6], x[7], x[8], x[9], x[10] = f[3], f[4], f[5], f[6], f[7]
            s = base
            for t in range(m):
                k = root[t]
                for _ in range(depth):
                    k = child[k] + (1 if x[feat[k]] > thr[k] else 0)
                s += value[k]
            P[i, j] = P[j, i] = 1.0 / (1.0 + np.exp(-s))
            stale[i, j] = stale[j, i] = False
            done += 1
    return done


@njit(cache=True, nogil=True)
def _top3(sims, ns, nx, slots, NS):
    """per slot: mean of the three highest cosines and mean of all cosines between its looks and the nx looks of one
    piece. sims: (number of slots x NS, nx)"""
    n = len(slots)
    top, mean = np.empty(n, np.float32), np.empty(n, np.float32)
    for a in range(n):
        k = slots[a]
        t1 = t2 = t3 = -np.inf
        s = 0.0
        for r in range(k * NS, k * NS + ns[k]):
            for c in range(nx):
                v = np.float64(sims[r, c])
                s += v
                if v > t3:
                    if v > t1:
                        t1, t2, t3 = v, t1, t2
                    elif v > t2:
                        t2, t3 = v, t2
                    else:
                        t3 = v
        top[a] = (t1 + t2 + t3) / 3.0
        mean[a] = s / (ns[k] * nx)
    return top, mean


@njit(cache=True, nogil=True)
def _greedy(WS):
    """sum-linkage agglomeration, the first loop of groups_cc.cc: always the best positive pair, the first one in reading
    order when two are equal. Keeps the best partner of every group instead of searching the whole table each time"""
    n = WS.shape[0]
    M = WS.copy()
    lab = np.arange(n)
    alive = np.ones(n, np.bool_)
    best, arg = np.empty(n), np.empty(n, np.int64)
    for i in range(n):
        M[i, i] = -np.inf
    for i in range(n):
        b, a = -np.inf, 0
        for j in range(n):
            if M[i, j] > b:
                b, a = M[i, j], j
        best[i], arg[i] = b, a
    while True:
        a, v = -1, 0.0
        for i in range(n):
            if alive[i] and best[i] > v:
                a, v = i, best[i]
        if a < 0:
            break
        b = arg[a]
        for j in range(n):
            M[a, j] += M[b, j]
        for j in range(n):
            M[j, a] = M[a, j]
        M[a, a] = -np.inf
        alive[b] = False
        for i in range(n):
            if lab[i] == b:
                lab[i] = a
        for i in range(n):
            if not alive[i]:
                continue
            if i != a and arg[i] != a and arg[i] != b:
                if M[i, a] > best[i] or (M[i, a] == best[i] and a < arg[i]):
                    best[i], arg[i] = M[i, a], a
                continue
            x, y = -np.inf, 0
            for j in range(n):
                if alive[j] and M[i, j] > x:
                    x, y = M[i, j], j
            best[i], arg[i] = x, y
    return lab


@njit(cache=True, nogil=True)
def _single(lab, WS, perm, sweeps):
    """groups_cc.single_moves: each piece goes where its scores are highest, or alone"""
    n = len(lab)
    total = 0
    for _ in range(sweeps):
        labs = np.unique(lab)
        cur = np.searchsorted(labs, lab)
        nxt = len(labs)
        M = np.zeros((n, nxt + n))
        size = np.zeros(nxt + n, np.int64)
        for i in range(n):
            size[cur[i]] += 1
            for j in range(n):
                M[i, cur[j]] += WS[i, j]
        changed = 0
        for i in perm:
            k0 = cur[i]
            k1 = 0
            for k in range(1, nxt):
                if M[i, k] > M[i, k1]:
                    k1 = k
            here = M[i, k0]
            top = M[i, k1] if k1 != k0 else -np.inf
            if top > here + 1e-9 and top > 0:
                target = k1
            elif here < -1e-9 and size[k0] > 1:
                target = nxt
                nxt += 1
            else:
                continue
            for j in range(n):
                M[j, k0] -= WS[j, i]
                M[j, target] += WS[j, i]
            size[k0] -= 1
            size[target] += 1
            cur[i] = target
            changed += 1
        for i in range(n):
            lab[i] = cur[i]
        total += changed
        if not changed:
            break
    return total


@njit(cache=True, nogil=True)
def _evict(inv, a, b, WS, hard):
    """groups_cc.evict_gain: groups a and b become one, pieces that may not be together leave one by one, the one with the
    weakest ties first. Returns the gain and who left (in order)"""
    n = len(inv)
    m = np.empty(n, np.int64)
    k = 0
    for i in range(n):
        if inv[i] == a or inv[i] == b:
            m[k] = i
            k += 1
    before = 0.0
    for x in range(k):
        for y in range(k):
            if inv[m[x]] == inv[m[y]]:
                before += WS[m[x], m[y]]
    before /= 2
    out = np.empty(k, np.int64)
    n_out = 0
    while True:
        worst, tie_w = -1, np.inf
        for x in range(k):
            bad = False
            tie = 0.0
            for y in range(k):
                if hard[m[x], m[y]]:
                    bad = True
                else:
                    tie += WS[m[x], m[y]]
            if bad and tie < tie_w:
                worst, tie_w = x, tie
        if worst < 0:
            break
        out[n_out] = m[worst]
        n_out += 1
        for y in range(worst, k - 1):
            m[y] = m[y + 1]
        k -= 1
    if k == 0:
        return -np.inf, out[:n_out]
    after = 0.0
    for x in range(k):
        for y in range(k):
            after += WS[m[x], m[y]]
    return after / 2 - before, out[:n_out]


@njit(cache=True, nogil=True)
def _merge(lab, WS, hard, top):
    """groups_cc.merge_moves: the best merge of two groups (with evictions), one at a time while they gain"""
    n = len(lab)
    applied = 0
    for _ in range(200):
        labs = np.unique(lab)
        K = len(labs)
        if K < 2:
            break
        inv = np.searchsorted(labs, lab)
        cross, conf = np.zeros((K, K)), np.zeros((K, K), np.bool_)
        for i in range(n):
            for j in range(n):
                if hard[i, j]:
                    conf[inv[i], inv[j]] = True
                else:
                    cross[inv[i], inv[j]] += WS[i, j]
        c = 0
        for a in range(K):
            for b in range(a + 1, K):
                c += cross[a, b] > 0
        va, ab = np.empty(c), np.empty((c, 2), np.int64)
        c = 0
        for a in range(K):
            for b in range(a + 1, K):
                if cross[a, b] > 0:
                    va[c] = -cross[a, b]
                    ab[c, 0], ab[c, 1] = a, b
                    c += 1
        order = np.argsort(va)[:top]
        best_gain, best_a, best_b, best_conf = 1e-9, -1, -1, False
        best_out = np.empty(0, np.int64)
        for o in order:
            a, b = ab[o, 0], ab[o, 1]
            if not conf[a, b]:
                gain = cross[a, b]
                if gain > best_gain:
                    best_gain, best_a, best_b, best_conf = gain, a, b, False
            else:
                gain, gone = _evict(inv, a, b, WS, hard)
                if gain > best_gain:
                    best_gain, best_a, best_b, best_conf, best_out = gain, a, b, True, gone
        if best_a < 0:
            break
        if not best_conf:
            for i in range(n):
                if inv[i] == best_b:
                    lab[i] = labs[best_a]
        else:
            left = np.zeros(n, np.bool_)
            for x in best_out:
                left[x] = True
            keep_label = -1
            for i in range(n):
                if (inv[i] == best_a or inv[i] == best_b) and not left[i]:
                    if keep_label < 0:
                        keep_label = lab[i]
                    lab[i] = keep_label
            base = lab.max() + 1
            for k in range(len(best_out)):
                lab[best_out[k]] = base + k
        applied += 1
    return applied


@njit(cache=True, nogil=True)
def _swap(lab, WS, hard, most):
    """one piece goes into another group, and the pieces of that group it was on screen with (at most three) leave it, each for
    where it fits best or to be alone: the best such move first, while the sum gains. Two players whose names got crossed
    block each other: no single move can put that right, and a merge only moves whole groups. Returns how many
   """
    n = len(lab)
    labs = np.unique(lab)
    nxt = len(labs)
    cur = np.searchsorted(labs, lab)
    M, C = np.zeros((n, nxt + 4 * most)), np.zeros((n, nxt + 4 * most), np.int64)      # scores to each group, conflicts with it
    deg = np.zeros(n, np.int64)
    foes = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(n):
            if hard[i, j]:
                C[i, cur[j]] += 1
                foes[i, deg[i]] = j
                deg[i] += 1
            else:
                M[i, cur[j]] += WS[i, j]
    out, to, b_out, b_to = np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64)
    applied = 0
    while applied < most:
        best, bi, bg, bk = 1e-9, -1, -1, 0
        for i in range(n):
            a = cur[i]
            for g in range(nxt):
                c = C[i, g]
                if g == a or c == 0 or c > 3:
                    continue
                k = 0
                for x in range(deg[i]):
                    if cur[foes[i, x]] == g:
                        out[k] = foes[i, x]
                        k += 1
                gain = M[i, g] - M[i, a]
                for x in range(k):
                    j = out[x]
                    alt, to[x] = 0.0, -1
                    if k == 1:                       # several: each alone at first, the single moves that follow find their places
                        for q in range(nxt):
                            if q != g and C[j, q] == (1 if q == a else 0) and M[j, q] > alt:
                                alt, to[x] = M[j, q], q
                    gain += alt - M[j, g]
                    for y in range(x):               # both leave: their tie was taken away twice
                        if not hard[j, out[y]]:
                            gain += WS[j, out[y]]
                if gain > best:
                    best, bi, bg, bk = gain, i, g, k
                    b_out[:], b_to[:] = out, to
        if bi < 0:
            break
        for x in range(-1, bk):
            i, t = (bi, bg) if x < 0 else (b_out[x], b_to[x])
            if t < 0:
                t = nxt
                nxt += 1
            for j in range(n):
                if hard[j, i]:
                    C[j, cur[i]] -= 1
                    C[j, t] += 1
                else:
                    M[j, cur[i]] -= WS[j, i]
                    M[j, t] += WS[j, i]
            cur[i] = t
        applied += 1
    for i in range(n):
        lab[i] = cur[i]
    return applied


def flat_forest(model):
    """a scikit-learn HistGradientBoostingClassifier (two classes, numeric features) as flat arrays for the kernels, or
    None when it is something else"""
    try:
        trees = [p[0].nodes for p in model._predictors]
        base = float(np.asarray(model._baseline_prediction).ravel()[0])
        if any(t["is_categorical"].any() for t in trees) or any(len(p) != 1 for p in model._predictors):
            return None
    except Exception:  # noqa: BLE001  (another kind of model)
        return None
    feat, thr, child, value, root, depth = [], [], [], [], [], 0
    for t in trees:
        off, todo, new = len(feat), [0], 0           # nodes in breadth-first order: the two children are neighbours
        root.append(off)
        depth = max(depth, int(t["depth"].max()))
        while new < len(todo):
            nd = t[todo[new]]
            if nd["is_leaf"]:
                feat.append(0), thr.append(np.inf), child.append(off + new), value.append(float(nd["value"]))
            else:
                feat.append(int(nd["feature_idx"])), thr.append(float(nd["num_threshold"]))
                child.append(off + len(todo)), value.append(0.0)
                todo += [int(nd["left"]), int(nd["right"])]
            new += 1
    return (np.array(feat, np.int32), np.array(thr, np.float64), np.array(child, np.int32),
            np.array(value, np.float64), np.array(root, np.int32), int(depth), base)


def cluster(WS, hard, max_rounds=30, swap=False):
    """groups_cc.cc on a ready score table (WS: symmetric, NEG where hard); returns lists of indices, in the same order.
    swap: also try to put crossed pieces right (_swap)"""
    n = len(WS)
    lab = _greedy(WS)
    perm = np.random.RandomState(0).permutation(n)
    for _ in range(max_rounds):
        moved = _single(lab, WS, perm, 20)
        merged = _merge(lab, WS, hard, 60)
        if not moved and not merged and not (swap and _swap(lab, WS, hard, 50)):
            break
    out = {}
    for i, k in enumerate(lab.tolist()):
        out.setdefault(k, []).append(i)
    return list(out.values())


SPARE = 10 ** 7          # added to a piece number when a group needs a name and its own piece numbers are used up


# ------------------------------------------------------------------------------------------------ who was seen with whom
class Near:
    """near.d[a][b] = near.d[b][a] = steps the tracks a and b were on screen together"""

    def __init__(self):
        self.d = {}

    def add(self, ids):
        """one step: the tracks matched in it"""
        ids = [int(i) for i in ids]
        rows = [self.d.setdefault(i, {}) for i in ids]
        for x, (i, di) in enumerate(zip(ids, rows)):
            for j, dj in zip(ids[x + 1:], rows[x + 1:]):
                di[j] = dj[i] = di.get(j, 0) + 1

    def forget(self, t):
        for u in self.d.pop(t, ()):
            self.d[u].pop(t, None)


def stable_names(groups_tids, prev, size, taken=()):
    """groups.stable_names, except that a new name is always a free one: not used by another group (the old spare number
    was not checked, so two groups could get the same) and not the name of a forgotten piece (taken)"""
    from scipy.optimize import linear_sum_assignment
    out, rename = {}, {}
    names = sorted({prev[t] for ts in groups_tids for t in ts if t in prev})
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
            if name in used or name in taken:
                name = max(ts) + SPARE
                while name in used or name in taken:
                    name += SPARE
            used.add(name)
        for t in ts:
            out[t] = name
    return out


# ------------------------------------------------------------------------------------------------ the regrouping
class PairBank:
    """regroup(...) = groups_cc.regroup, remembering pieces and pairs between calls. One caller at a time (the regrouping
    thread of GroupTracker); nothing in here is shared with the frame loop."""

    def __init__(self, model, fps=30.0, soft=10, hyst=0.0, seen=1.0, own=0.0, own_rel=0.0, give=None, swap=False):
        """soft: pieces together on screen for more steps are never one character; hyst: added to the log-odds of two pieces
        that had the same name so far; seen: how much more the pieces on screen now count when a name is given away; own,
        own_rel, give: what a piece that shows a name right now has for free when it comes to keeping it, and when not (see
        _owners); swap: the grouping also puts crossed pieces right (see _swap; only with numba)"""
        self.model, self.fps, self.soft, self.hyst, self.seen = model, fps, int(soft), float(hyst), float(seen)
        self.own, self.own_rel, self.give, self.swap = float(own), float(own_rel), None if give is None else float(give), bool(swap)
        self.forest = flat_forest(model) if FAST else None
        self.reset()

    def reset(self):
        self.slot, self.free, self.cap, self.dim = {}, [], 0, None
        self.q = None                                   # scene quantile the stored probabilities belong to
        self.stats = dict(regroups=0, pieces=0, changed=0, pairs=0)

    # ---------------------------------------------------------------- storage
    def _grow(self, cap):
        old = self.cap
        D, NS = self.dim, G.NS

        def g(name, shape, dtype, fill=0):
            a = np.full(shape, fill, dtype)
            if old:
                b = getattr(self, name)
                a[tuple(slice(0, k) for k in b.shape)] = b
            setattr(self, name, a)
        g("S", (cap, NS, D), np.float32), g("mean", (cap, D), np.float32), g("ns", cap, np.int64)
        g("s", cap, np.float64), g("e", cap, np.float64), g("n", cap, np.float64), g("tid", cap, np.int64, -1)
        g("first", (cap, 4), np.float64), g("last", (cap, 4), np.float64)
        g("BF", (cap, cap, 8), np.float32), g("P", (cap, cap), np.float64), g("stale", (cap, cap), np.bool_, True)
        g("nov", (cap, cap), np.int64)
        self.key = (self.key if old else []) + [None] * (cap - old)
        self.free = list(range(cap - 1, old - 1, -1)) + self.free
        self.cap = cap

    def _drop(self, t):
        """frees the slot of piece t"""
        k = self.slot.pop(t)
        self.key[k], self.tid[k], self.ns[k] = None, -1, 0
        self.S[k] = 0
        self.nov[k] = self.nov[:, k] = 0
        self.free.append(k)

    def _sync(self, T, counts):
        """brings the stored pieces up to date; returns the slots of T's usable pieces, in T's order"""
        for t in [t for t in self.slot if not T.get(t)]:
            self._drop(t)
        changed = []
        for t, it in T.items():
            if not it:
                continue
            key = (len(it), it[0][0], it[-1][0])
            k = self.slot.get(t)
            if k is not None and self.key[k] == key:
                continue
            E = [x[2] for x in it if x[2] is not None]
            if len(E) < 3:                                # no decision before three looks, as groups.Piece
                if k is not None:                         # (thinning can take looks away again)
                    self._drop(t)
                continue
            E = np.asarray(E, np.float32)
            if self.dim is None:
                self.dim = E.shape[1]
            if k is None:
                if not self.free:
                    self._grow(max(64, 2 * self.cap))
                k = self.slot[t] = self.free.pop()
                self.tid[k] = t
            ns = min(G.NS, len(E))
            self.S[k] = 0
            self.S[k, :ns] = E[np.linspace(0, len(E) - 1, ns).astype(int)]
            self.ns[k], self.mean[k] = ns, G.unit(E.mean(0))
            self.s[k], self.e[k] = it[0][0], it[-1][0]
            self.first[k], self.last[k] = it[0][1], it[-1][1]
            self.n[k], self.key[k] = len(it) * 30.0 / self.fps, key
            changed.append(k)
        for t, L in counts.items():
            k = self.slot.get(t)
            if k is None:
                continue
            for u, steps in L:
                j = self.slot.get(u)
                if j is not None:
                    self.nov[k, j] = self.nov[j, k] = steps
        self.stats["changed"] += len(changed)
        if changed:
            us = np.fromiter(self.slot.values(), np.int64, len(self.slot))
            hi = int(us.max()) + 1
            flat = self.S[:hi].reshape(-1, self.dim)
            for k in changed:
                f = self._feats(k, us, flat)
                self.BF[k, us] = f
                self.BF[us, k] = f
                self.stale[k, us] = self.stale[us, k] = True
        return np.array([self.slot[t] for t in T if t in self.slot], np.int64)

    def _feats(self, k, us, flat):
        """groups.base_feats of slot k with the slots us, (len(us), 8)"""
        nx = int(self.ns[k])
        sims = flat @ self.S[k, :nx].T
        if FAST:
            top, mean = _top3(sims, self.ns, nx, us, G.NS)
        else:
            R = sims.reshape(-1, G.NS, nx)[us]
            ok = (np.arange(G.NS)[None] < self.ns[us][:, None])[:, :, None] & np.ones((1, 1, nx), bool)
            top = np.sort(np.where(ok, R, -np.inf).reshape(len(us), -1), 1)[:, -3:].mean(1)
            mean = np.where(ok, R, 0).reshape(len(us), -1).sum(1) / ok.reshape(len(us), -1).sum(1)
        cm = self.mean[us] @ self.mean[k]
        a_is_k = (self.s[k] < self.s[us]) | ((self.s[k] == self.s[us]) & (self.tid[k] < self.tid[us]))
        a_e, b_s = np.where(a_is_k, self.e[k], self.e[us]), np.where(a_is_k, self.s[us], self.s[k])
        a_last = np.where(a_is_k[:, None], self.last[k][None], self.last[us])
        b_first = np.where(a_is_k[:, None], self.first[us], self.first[k][None])
        a_n, b_n = np.where(a_is_k, self.n[k], self.n[us]), np.where(a_is_k, self.n[us], self.n[k])
        return pair_columns(cm, top, mean, a_e, b_s, a_last, b_first, a_n, b_n)

    # ---------------------------------------------------------------- one regrouping
    def _owners(self, WS, L, w, hard, here, tids, prev, shown):
        """the bonus of the pieces that show a name right now: added to their score with the rest of that name's group.
        Without it a number went from one player to another who fits it a little better, while both were in plain view. On labeled
        recordings: with a small lead of the other one it is a coin flip who is right. But a wrong number must be able to go back, so
        there is no bonus when somebody else in view fits the rest of the group better by give or more. L: log-odds of each
        pair, w: weights of the pieces, here: who is on screen. Returns the pieces that got no bonus for that reason"""
        at = {t: i for i, t in enumerate(tids)}
        nm = np.array([prev.get(t, -1 - i) for i, t in enumerate(tids)])
        beaten = set()
        for t, name in shown.items():
            i = at.get(t)
            if i is None:
                continue
            m = np.nonzero((nm == name) & ~hard[i])[0]
            m = m[m != i]
            if not len(m):
                continue
            u = w[m] / w[m].sum()
            r = np.nonzero(here & hard[i])[0]
            r = r[~hard[np.ix_(r, m)].any(1)]
            if self.give is not None and len(r) and float((L[np.ix_(r, m)] @ u).max()) >= max(float(L[i, m] @ u), 0.0) + self.give:
                beaten.add(t)
                continue
            add = (self.own + self.own_rel * max(float(WS[i, m].sum()), 0.0)) * u
            WS[i, m] += add
            WS[m, i] += add
        return beaten

    def regroup(self, T, counts, prev=None, taken=(), keep=None, steady=True, shown=None):
        """T: {piece: entries} of the pieces to group; counts: {piece: [(other piece, steps together)]} for every piece seen
        since the last call; prev: names so far; taken: names of forgotten pieces; keep: receives the state for attaching
        new pieces; steady: use hyst and own; shown: {piece: name} of the pieces that show a name on screen right now.
        Returns (piece -> name, piece -> (mean probability inside its group, best one outside))"""
        ii = self._sync(T, counts)
        n = len(ii)
        self.stats["regroups"] += 1
        self.stats["pieces"] = n
        if not n:
            if keep is not None:
                keep.clear()
            return {}, {}
        ix = np.ix_(ii, ii)
        nov = self.nov[ix]
        off = ~np.eye(n, dtype=bool)
        hard = (nov > self.soft) & off
        neg = self.BF[..., 0][ix][(nov > 0) & off]
        q = float(np.quantile(neg, 0.95)) if len(neg) >= 20 else 0.6
        p = self._probs(ii, q, hard)
        c = np.clip(p, 1e-4, 1 - 1e-4)
        L = np.log(c / (1 - c)) - CC.PRM["bias"] - np.where(nov > 0, CC.PRM["pen"], 0.0)
        tids, L0 = self.tid[ii].tolist(), L
        if self.hyst and prev and steady:
            nm = np.array([prev.get(t, -1 - i) for i, t in enumerate(tids)])
            L = L + self.hyst * (nm[:, None] == nm[None])
        w = (self.n[ii] / 30.0) ** CC.PRM["alpha"]
        WS = L * np.outer(w, w)
        WS[hard] = CC.NEG
        np.fill_diagonal(WS, 0)
        here, beaten = self.e[ii] >= self.e[ii].max() - 0.15, ()
        if shown and prev and steady and (self.own or self.own_rel):
            beaten = self._owners(WS, L0, w, hard, here, tids, prev, shown)
        if FAST:
            groups = cluster(WS, hard, swap=self.swap)
        else:
            a, b = np.nonzero(np.triu(~hard, 1))
            groups = CC.cc(n, np.c_[a, b], WS[a, b], hard, w=None, merges=True)
        gid = np.zeros(n, np.int64)
        for g, ms in enumerate(groups):
            gid[ms] = g
        same = (gid[:, None] == gid[None]) & off
        cnt = same.sum(1)
        inside = np.where(cnt > 0, np.where(same, p, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
        other = np.where((gid[:, None] != gid[None]) & ~hard, p, 0.0).max(1)
        qual = {t: (float(a), float(b)) for t, a, b in zip(tids, inside, other)}
        size = self.n[ii]
        if self.seen != 1.0 and steady:
            on = np.where(here, self.seen, 1.0)
            if shown is not None:
                on[[t not in shown or t in beaten for t in tids]] = 1.0
            size = size * on
        names = stable_names([[tids[m] for m in g] for g in groups], prev or {}, dict(zip(tids, size.tolist())), taken)
        if keep is not None:
            keep.clear()
            keep.update(q=q, names=dict(names), index={t: i for i, t in enumerate(tids)},
                        V=dict(S=self.S[ii], ns=self.ns[ii], mean=self.mean[ii], s=self.s[ii], e=self.e[ii],
                               first=self.first[ii], last=self.last[ii], n=self.n[ii], tid=self.tid[ii],
                               name=np.array([names[t] for t in tids])))
        return names, qual

    def _probs(self, ii, q, hard):
        every = self.q is None or q != self.q
        self.q = q
        if self.forest is not None:
            skip = np.zeros((self.cap, self.cap), np.bool_)
            skip[np.ix_(ii, ii)] = hard
            self.stats["pairs"] += _pair_prob(ii, self.BF, q, every, self.stale, skip, self.P, *self.forest)
        else:
            a, b = np.nonzero(np.triu(~hard, 1))
            i, j = ii[a], ii[b]
            if not every:
                m = self.stale[i, j]
                i, j = i[m], j[m]
            if len(i):
                self.P[i, j] = self.P[j, i] = self.model.predict_proba(with_q(self.BF[i, j], q))[:, 1]
                self.stale[i, j] = self.stale[j, i] = False
                self.stats["pairs"] += len(i)
        return self.P[np.ix_(ii, ii)]

    def score(self, F):
        """same-player probability of the rows of F (features of groups.FEATS)"""
        F = np.asarray(F, np.float32)
        if self.forest is not None:
            return 1.0 / (1.0 + np.exp(-_forest(F, *self.forest)))
        return self.model.predict_proba(F)[:, 1]


def pair_columns(cm, top3, smean, a_e, b_s, a_last, b_first, a_n, b_n):
    """groups.base_feats for many pairs at once; a: the piece that starts first"""
    gap = np.maximum(b_s - a_e, 0.0)
    h = np.maximum(a_last[:, 3] - a_last[:, 1], 1.0)
    dx = (b_first[:, 0] + b_first[:, 2]) / 2 - (a_last[:, 0] + a_last[:, 2]) / 2
    dy = (b_first[:, 1] + b_first[:, 3]) / 2 - (a_last[:, 1] + a_last[:, 3]) / 2
    return np.stack([cm, top3, smean, np.log(gap + 0.03), np.log1p(np.minimum(np.sqrt(dx * dx + dy * dy) / h, 50)),
                     np.abs(np.log(np.maximum(b_first[:, 3] - b_first[:, 1], 1.0) / h)), np.log(a_n), np.log(b_n)],
                    1).astype(np.float32)


def with_q(f, q):
    """groups.assemble for many pairs at once"""
    f = np.asarray(f, np.float32)
    d = f.astype(np.float64)
    return np.stack([d[:, 0], d[:, 1], d[:, 2], np.full(len(d), q), d[:, 0] - q, d[:, 1] - q, d[:, 3], d[:, 4], d[:, 5],
                     d[:, 6], d[:, 7]], 1).astype(np.float32)


def warm_up():
    """compiles (first time) or loads the kernels, so that it does not happen in the first regrouping of a live run"""
    if not FAST:
        return
    rng = np.random.RandomState(0)
    n = 6
    W = rng.randn(n, n)
    W = W + W.T
    np.fill_diagonal(W, 0)
    hard = np.zeros((n, n), np.bool_)
    hard[0, 1] = hard[1, 0] = True
    W[hard] = CC.NEG
    cluster(W, hard, swap=True)
    _swap(np.arange(n), W, hard, 50)
    lab = np.arange(n)
    _single(lab, W, np.arange(n), 1), _merge(lab, W, hard, 60), _evict(np.array([0, 0, 1, 1, 1, 1]), 0, 1, W, hard)
    f = (np.zeros(3, np.int32), np.array([0.0, np.inf, np.inf]), np.array([1, 1, 2], np.int32), np.array([0.0, 1.0, 2.0]),
         np.zeros(1, np.int32), 1, 0.0)
    _forest(np.zeros((2, 11), np.float32), *f)
    _pair_prob(np.arange(3), np.zeros((3, 3, 8), np.float32), 0.5, True, np.ones((3, 3), np.bool_),
               np.zeros((3, 3), np.bool_), np.zeros((3, 3)), *f)
    _top3(np.zeros((2 * G.NS, 3), np.float32), np.array([3, 3]), 3, np.arange(2), G.NS)
