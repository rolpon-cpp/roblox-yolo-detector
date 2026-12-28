# This script was written by Claude Opus 5.5.
"""Identical-avatar check for the grouping tracker: when two track pieces are on screen at
the same time (so they are surely two different characters) and still look EXTREMELY alike, frame after frame, looks
cannot tell them apart. Those pieces, and any later piece with the same look, are marked "temp": each keeps its own
frame-to-frame ID (shown with a temp label) and is left out of the identity memory, so the tracker never tries to
remember which of the identical avatars is which.

Deliberately picky (checked on 24 real clips, 1,262 pairs of pieces seen together that pass the guards):
two DIFFERENT avatars never got above mean 0.72 / q20 0.66 / median 0.69; the only pairs above that were truly
identical things (identical NPC cultists in 99 Nights: mean 0.89, q20 0.69, median 0.81; identical cake props and
identical UI icons: about 0.90 / 0.84 / 0.86). A pair is a twin pair when ALL of these hold:
- on screen together for at least `min_shared` frames with a look for both, both with `min_looks` looks, boxes not
  overlapping (so not two boxes on one character), both at least `min_h` px tall;
- cosine of the two pieces' mean looks >= `mean_thr`, and at the same moment the look cosine is >= `frame_q_thr` in
  all but the lowest 20% of those frames (`frame_q`) and >= `med_thr` at the median.
A later piece is temp when its mean look is at least `member_thr` alike to the mean look of a twin found earlier."""
import numpy as np

# 2026-12-03 second setting (after the Forsaken all-Noob test: real Noob twins in crowds have same-moment medians of
# 0.25 to 0.9 because they hug, overlap and blur): 1 s together, median 0.60, 20% quantile 0.40; the mean-look bar 0.86
# (different real avatars never above 0.72) is what keeps different players apart. First setting: 45 / 0.78 / 0.65.
DEFAULT = dict(min_shared=30, min_looks=30, min_h=40.0, max_iou=0.1, max_iou_frac=0.05, frame_q=0.2,
               frame_q_thr=0.40, med_thr=0.60, mean_thr=0.86, member_thr=0.86, member_min_looks=10)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def piece_view(it):
    """{time key: (box, look)} of the entries with a look, the mean look and the median box height"""
    d = {int(round(t * 1000)): (b, e) for t, b, e in it if e is not None}
    if not d:
        return d, None, 0.0
    E = np.array([v[1] for v in d.values()], np.float64)
    h = float(np.median([v[0][3] - v[0][1] for v in d.values()]))
    return d, _unit(E.mean(0)), h


def pair_stats(va, vb):
    """cues of two pieces seen together: shared frames with looks, same-moment cosines, box overlap"""
    da, ma, ha = va
    db, mb, hb = vb
    ks = sorted(set(da) & set(db))
    if not ks:
        return None
    cos = np.array([float(np.dot(da[k][1], db[k][1])) for k in ks])
    ious = np.array([_iou(da[k][0], db[k][0]) for k in ks])
    return dict(n=len(ks), cos_q=float(np.quantile(cos, DEFAULT["frame_q"])), cos_med=float(np.median(cos)),
                mean_cos=float(np.dot(ma, mb)), iou_med=float(np.median(ious)), iou_frac=float((ious > 0.3).mean()),
                h=min(ha, hb), la=len(da), lb=len(db))


def is_twin(s, prm):
    return (s is not None and s["n"] >= prm["min_shared"] and min(s["la"], s["lb"]) >= prm["min_looks"]
            and s["h"] >= prm["min_h"] and s["iou_med"] <= prm["max_iou"] and s["iou_frac"] <= prm["max_iou_frac"]
            and s["cos_q"] >= prm["frame_q_thr"] and s["cos_med"] >= prm["med_thr"] and s["mean_cos"] >= prm["mean_thr"])


class _View:
    """piece_view of a piece that keeps growing: only the new entries are added (every piece was
    read again from its first entry at every regrouping, which had become half of the regrouping time)"""
    __slots__ = ("n", "first", "last", "d", "sum", "hs", "mean", "h")

    def __init__(self):
        self.n, self.d, self.sum, self.hs, self.mean, self.h = 0, {}, None, {}, None, 0.0
        self.first = self.last = None

    def update(self, it):
        """it: the piece's entries. False when entries this view has read are gone (a thinned piece): make a new view"""
        n = self.n
        if n and (len(it) < n or it[0][0] != self.first or it[n - 1][0] != self.last):
            return False
        if len(it) == n:
            return True
        new = {}
        for t, b, e in it[n:]:
            if e is not None:
                new[int(round(t * 1000))] = (b, e)
        self.n, self.first, self.last = len(it), it[0][0], it[-1][0]
        if not new:
            return True
        if any(k in self.d for k in new):              # two entries within one millisecond: the later one counts
            self.d.update(new)
            self.sum = np.array([v[1] for v in self.d.values()], np.float64).sum(0)
        else:
            self.d.update(new)
            s = np.array([v[1] for v in new.values()], np.float64).sum(0)
            self.sum = s if self.sum is None else self.sum + s
        for k, (b, _) in new.items():
            self.hs[k] = b[3] - b[1]
        self.mean = _unit(self.sum / len(self.d))
        self.h = float(np.median(list(self.hs.values())))
        return True


class TwinFinder:
    """keeps the temp pieces and the looks of the twins found so far, across regroupings"""

    def __init__(self, **prm):
        self.prm = dict(DEFAULT, **prm)
        self.temp = set()          # piece ids marked temp (never undone)
        self.protos = []           # mean looks of twin pieces
        self.pairs = []            # (tid a, tid b, stats) of the twin pairs found
        self._seen = {}            # (a, b) -> (lengths) of pairs already checked, to skip unchanged ones
        self._views = {}           # tid -> _View

    def _view(self, t, it):
        v = self._views.get(t)
        if v is None or not v.update(it):
            v = self._views[t] = _View()
            v.update(it)
        return v

    def update(self, T):
        """T: {tid: [(t, box, look or None), ...]}; returns the set of temp piece ids"""
        prm = self.prm
        for t in [t for t in self._views if not T.get(t) or t in self.temp]:
            del self._views[t]
        self._seen = {k: v for k, v in self._seen.items() if k[0] in T and k[1] in T}
        views = {}
        for t, it in T.items():
            if t in self.temp or not it:
                continue
            v = self._view(t, it)
            if v.mean is not None:
                views[t] = ((v.d, v.mean, v.h), it[0][0], it[-1][0])
        ids = [t for t in sorted(views) if len(views[t][0][0]) >= prm["min_looks"] and views[t][0][2] >= prm["min_h"]]
        if len(ids) > 1:
            # all pairs at once: on screen at overlapping times and alike on average; almost every pair stops here
            M = np.array([views[t][0][1] for t in ids])
            s, e = np.array([views[t][1] for t in ids]), np.array([views[t][2] for t in ids])
            near = (s[:, None] <= e[None]) & (s[None] <= e[:, None]) & (M @ M.T >= prm["mean_thr"] - 1e-9)
            for i, j in np.argwhere(np.triu(near, 1)).tolist():
                a, b = ids[i], ids[j]
                va, vb = views[a][0], views[b][0]
                if float(np.dot(va[1], vb[1])) < prm["mean_thr"]:
                    continue
                key, ln = (a, b), (len(va[0]), len(vb[0]))
                if self._seen.get(key) == ln:
                    continue
                self._seen[key] = ln
                st = pair_stats(va, vb)
                if is_twin(st, prm):
                    self.pairs.append((a, b, st))
                    self.temp.update((a, b))
                    self.protos = [*self.protos, va[1], vb[1]]       # a new list: the frame loop reads it meanwhile
        if self.protos:
            P = np.array(self.protos)
            for t, (v, _, _) in views.items():
                if t not in self.temp and len(v[0]) >= prm["member_min_looks"] and (P @ v[1]).max() >= prm["member_thr"]:
                    self.temp.add(t)
        return set(self.temp)

    def matches(self, it):
        """True when a (new) piece already looks like a known twin (used before the next regrouping)"""
        if not self.protos:
            return False
        v = piece_view(it)
        if v[1] is None or len(v[0]) < self.prm["member_min_looks"]:
            return False
        return float((np.array(self.protos) @ v[1]).max()) >= self.prm["member_thr"]
