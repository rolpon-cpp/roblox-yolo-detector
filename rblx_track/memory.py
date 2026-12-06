# This script was written by Claude Opus 5.5.
"""Identity memory of Starfish and the lagged grouping of Starfish+,
copied here so the library does not depend on the experiment scripts. All functions work on "tracklets":
{track id: [(t seconds, [x1, y1, x2, y2], unit embedding or None), ...]} in time order.

decide(): the learned join decision, in the order tracks become ready (H seconds old, 3+ embeddings); a new track joins
the most probable earlier identity (not on screen with it, lost at most G_MAX s ago) when p >= thr.
group(): agglomerative merging of identities (sum of size-weighted embeddings), never two identities on screen together;
threshold max(gthr, q quantile of the similarities of identities on screen together)."""
import numpy as np

G_MAX = 60.0
FEATS = ["top3", "mean", "tail", "top3_q", "mean_q", "margin", "lgap", "ldist", "lsize", "ncand", "nhead", "q"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class Info:
    def __init__(self, tid, it, H):
        self.tid = tid
        self.s, self.e = it[0][0], it[-1][0]
        self.first, self.last = it[0][1], it[-1][1]
        E = [x[2] for x in it if x[2] is not None]
        dim = len(E[0]) if E else 512
        self.E = np.array(E, np.float32).reshape(-1, dim)
        self.Et = np.array([x[0] for x in it if x[2] is not None])
        head = self.E[self.Et <= self.s + H]
        if len(head) < 3:
            head = self.E[:3]
        self.head = head
        self.ready = max(self.s + H, float(self.Et[2]) if len(self.Et) >= 3 else self.e)
        self.mean = unit(self.E.mean(0)) if len(self.E) else None


def features(b, ident, q):
    G = np.concatenate([x.E for x in ident])
    if len(G) > 300:
        G = G[np.linspace(0, len(G) - 1, 300).astype(int)]
    lastx = max(ident, key=lambda x: x.e)
    S = b.head @ G.T
    top3 = float(np.sort(S, 1)[:, -3:].mean())
    hm = unit(b.head.mean(0))
    mean = float(hm @ unit(G.mean(0)))
    tail = float(hm @ unit(lastx.E[-5:].mean(0))) if len(lastx.E) else mean
    gap = max(b.s - lastx.e, 0.0)
    h = max(lastx.last[3] - lastx.last[1], 1.0)
    c0 = np.array([(lastx.last[0] + lastx.last[2]) / 2, (lastx.last[1] + lastx.last[3]) / 2])
    c1 = np.array([(b.first[0] + b.first[2]) / 2, (b.first[1] + b.first[3]) / 2])
    dist = np.linalg.norm(c1 - c0) / h
    size = abs(np.log(max(b.first[3] - b.first[1], 1.0) / h))
    return dict(top3=top3, mean=mean, tail=tail, top3_q=top3 - q, mean_q=mean - q, margin=0.0, lgap=np.log(gap + 0.03),
                ldist=np.log1p(min(dist, 50)), lsize=size, ncand=0.0, nhead=float(len(b.head)), q=q)


class Scene:
    """95% quantile of cosines between tracks on screen together, over the tracks decided so far"""

    def __init__(self):
        self.xs, self.neg = [], []

    def add(self, b):
        if b.mean is None or len(b.E) < 3:
            return
        for a in self.xs:
            if a.s <= b.e and b.s <= a.e:
                self.neg.append(float(a.mean @ b.mean))
        self.xs.append(b)

    def q(self):
        return float(np.quantile(self.neg, 0.95)) if len(self.neg) >= 10 else 0.6


def candidates(b, groups, q, g_max=G_MAX):
    out = []
    for I, members in groups.items():
        before = [x for x in members if x.e < b.s and len(x.E)]
        if not before or any(x.s <= b.e and b.s <= x.e for x in members):
            continue
        if b.s - max(x.e for x in before) > g_max:
            continue
        out.append((I, features(b, before, q)))
    if out:
        tops = [f["top3"] for _, f in out]
        for I, f in out:
            others = [t for (J, g), t in zip(out, tops) if J != I]
            f["margin"] = f["top3"] - (max(others) if others else f["top3"] - 0.5)
            f["ncand"] = float(np.log1p(len(out)))
    return out


def decide(T, clf, H, thr, now=None, info=None, known=None, cache=None, g_max=G_MAX):
    """track id -> identity (the founding track's id) for every track in T; returns (mapping, ready time per track).
    info (a dict, optional) receives per track: p (probability of the chosen earlier identity, or the best candidate's
    when a new identity was started), joined (bool), ncand (eligible earlier identities), second (next-best p).
    known (optional, live use): track -> (identity, info entry) already settled; kept as they are, not decided again.
    cache (optional dict): holds the Info of settled tracks between calls."""
    known = known or {}
    infos = {}
    for t, it in T.items():
        if not it:
            continue
        if cache is not None and t in known:
            if t not in cache:
                cache[t] = Info(t, it, H)
            infos[t] = cache[t]
        else:
            infos[t] = Info(t, it, H)
    order = sorted(infos.values(), key=lambda x: x.ready)
    groups, ident, sc = {}, {}, Scene()
    for b in order:
        if b.tid in known:
            I, entry = known[b.tid]
            ident[b.tid] = I
            if info is not None and entry is not None:
                info[b.tid] = entry
            groups.setdefault(I, []).append(b)
            sc.add(b)
            continue
        best, pb, p2, nc = None, 0.0, 0.0, 0
        if len(b.head):
            cand = candidates(b, groups, sc.q(), g_max)
            nc = len(cand)
            if cand:
                p = clf.predict_proba(np.array([[f[k] for k in FEATS] for _, f in cand]))[:, 1]
                o = np.argsort(-p)
                j = int(o[0])
                pb = float(p[j])
                p2 = float(p[o[1]]) if len(o) > 1 else 0.0
                if p[j] >= thr:
                    best = cand[j][0]
        I = best if best is not None else b.tid
        ident[b.tid] = I
        if info is not None:
            info[b.tid] = dict(p=pb, joined=best is not None, ncand=nc, second=p2, nhead=len(b.head))
        groups.setdefault(I, []).append(b)
        sc.add(b)
    return ident, {t: x.ready for t, x in infos.items()}


def group(T, ident, thr, q):
    """merge identities (ident: track -> identity); returns track -> merged identity"""
    groups = {}
    for t in T:
        groups.setdefault(ident.get(t, t), []).append(t)
    keys, WS, occ = [], [], []
    for g, ts in groups.items():
        E = [x[2] * min(1.0, max(x[1][3] - x[1][1], 1.0) / 80.0) for t in ts for x in T[t] if x[2] is not None]
        if len(E) < 3:
            continue
        keys.append(g)
        WS.append(np.sum(E, 0))
        occ.append(set(int(round(x[0] * 30)) for t in ts for x in T[t]))
    out = {t: ident.get(t, t) for t in T}
    n = len(keys)
    if n < 2:
        return out
    WS = np.array(WS, np.float64)
    F = WS / np.linalg.norm(WS, axis=1, keepdims=True)
    OK = np.ones((n, n), bool)
    for a in range(n):
        for b in range(a + 1, n):
            OK[a, b] = OK[b, a] = not (occ[a] & occ[b])
    S = F @ F.T
    if q is not None:
        neg = S[~OK & ~np.eye(n, dtype=bool)]
        thr = max(thr, float(np.quantile(neg, q))) if len(neg) >= 10 else max(thr, 0.9)
    np.fill_diagonal(S, -9)
    alive = np.ones(n, bool)
    members = {a: [keys[a]] for a in range(n)}
    while True:
        Sm = np.where(OK & alive[None] & alive[:, None], S, -9)
        a, b = np.unravel_index(int(np.argmax(Sm)), Sm.shape)
        if Sm[a, b] < thr:
            break
        if keys[b] < keys[a]:
            a, b = b, a
        WS[a] += WS[b]
        alive[b] = False
        members[a] += members.pop(b)
        OK[a] &= OK[b]
        OK[:, a] = OK[a]
        F[a] = WS[a] / np.linalg.norm(WS[a])
        S[a] = F @ F[a]
        S[:, a] = S[a]
        S[a, a] = -9
    top = {}
    for a, gs in members.items():
        root = min(gs)
        for g in gs:
            top[g] = root
    return {t: top.get(g, g) for t, g in out.items()}
