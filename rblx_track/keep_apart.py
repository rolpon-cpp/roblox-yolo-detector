# This script was written by Claude Opus 5.5.
"""Fused boxes in video: two characters that had clear boxes of their own a moment ago and
are now covered by one detector box keep their two boxes, moved along with the big one, for at most `hold` steps (1 s).
Runs on the detector's boxes before the tracker sees them, about 30 steps a second, 0.1 ms. It cannot help characters
that are fused from their first appearance. Config key "keep_apart": {} turns it on (settings of KeepApart inside)."""
import numpy as np


def _area(b):
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def _inter(a, b):
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def _iou(a, b):
    i = _inter(a, b)
    return i / np.maximum(_area(a)[:, None] + _area(b)[None] - i, 1e-9)


class KeepApart:
    def __init__(self, shown=0.25, age=10, sure=0.4, miss=6, hold=30, inside=0.7, part=(0.2, 0.8), apart=0.2, fill=0.65, link=0.4):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self.M = np.zeros((0, 4))            # remembered boxes
        self.S = np.zeros((0, 4))            # mean confidence, steps seen on its own, steps missed, steps held apart
        self.n_split = 0

    def reset(self):
        self.M, self.S = np.zeros((0, 4)), np.zeros((0, 4))

    def __call__(self, dets, warp=None, look_only=False):
        """dets (n, 5), warp 2x3 previous -> this frame. Returns (boxes (m, 5), source: index of the detection, or
        -1 - i for a box kept from memory slot i of `self.prev_ids`)"""
        D = np.asarray(dets, float).reshape(-1, 5)
        M, S = self.M, self.S
        if warp is not None and len(M):
            w = np.asarray(warp, float).reshape(-1, 3)[:2]
            p = np.stack([M[:, [0, 1]], M[:, [2, 1]], M[:, [0, 3]], M[:, [2, 3]]], 1) @ w[:, :2].T + w[:, 2]
            M = np.c_[p.min(1), p.max(1)]
        drop, extra, held = np.zeros(len(D), bool), [], {}
        if len(M) >= 2 and len(D):
            U = _iou(M, D[:, :4])
            IN = _inter(M, D[:, :4]) / np.maximum(_area(M), 1e-9)[:, None]
            aM, aD = _area(M), _area(D)
            good = (S[:, 1] >= self.age) & (S[:, 0] >= self.sure) & (S[:, 2] <= self.miss) & (S[:, 3] < self.hold)
            MM = _iou(M, M)
            for j in np.where(D[:, 4] >= self.shown)[0]:
                o = U.copy()
                o[:, j] = 0
                r = aM / max(aD[j], 1e-9)
                k = np.where(good & (IN[:, j] >= self.inside) & (r >= self.part[0]) & (r <= self.part[1])
                             & (o.max(1) < 0.5) & (U[:, j] < 0.7))[0]
                k = [i for i in k if i not in held]
                sel = []
                for i in sorted(k, key=lambda i: -S[i, 1]):
                    if all(MM[i, q] < self.apart for q in sel):
                        sel.append(i)
                if len(sel) < 2:
                    continue
                B = M[sel]
                u = np.r_[B[:, :2].min(0), B[:, 2:].max(0)]
                if _iou(u[None], D[j:j + 1, :4])[0, 0] < self.fill:
                    continue
                s = (D[j, 2:4] - D[j, :2]) / np.maximum(u[2:] - u[:2], 1e-6)      # the pair moves with the big box
                B = np.c_[(B[:, :2] - u[:2]) * s + D[j, :2], (B[:, 2:] - u[:2]) * s + D[j, :2]]
                drop[j] = True
                self.n_split += 1
                for i, b in zip(sel, B):
                    held[i] = b
                    extra.append((i, np.r_[b, min(D[j, 4], S[i, 0])]))
        keep = np.where(~drop)[0]
        if look_only:                        # split, but remember nothing (frames between two matched ones)
            return self._out(D, keep, extra)
        newM, newS, ids, taken = [], [], [], set()
        if len(M) and len(keep):
            U = _iou(M, D[keep, :4])
            for f in np.argsort(-U, axis=None):
                i, a = np.unravel_index(f, U.shape)
                if U[i, a] < self.link:
                    break
                if i in held or i in taken or keep[a] in taken_d(ids):
                    continue
                taken.add(i)
                ids.append((i, keep[a]))
        used = {a for _, a in ids}
        slot = []                                           # (old slot or None, detection or None)
        own = np.ones(len(D), bool)
        if len(D) > 1:
            d = D[:, :4]
            c = _inter(d, d) / np.maximum(np.minimum(_area(d)[:, None], _area(d)[None]), 1e-9)
            np.fill_diagonal(c, 0)
            own = ~((c > 0.6) & (D[:, 4] >= 0.1)[None]).any(1)
        for i, a in ids:
            q = own[a] and D[a, 4] >= self.shown
            newM.append(D[a, :4]); slot.append((i, a))
            newS.append([0.8 * S[i, 0] + 0.2 * D[a, 4], S[i, 1] + 1 if q else max(S[i, 1] - 1, 0), 0, 0])
        for i, b in held.items():
            newM.append(b); newS.append([S[i, 0], S[i, 1], 0, S[i, 3] + 1]); slot.append((i, None))
        for i in range(len(M)):
            if i not in taken and i not in held and S[i, 2] < self.miss:
                newM.append(M[i]); newS.append([S[i, 0], S[i, 1], S[i, 2] + 1, S[i, 3]]); slot.append((i, None))
        for a in keep:
            if a not in used and D[a, 4] >= 0.1:
                newM.append(D[a, :4]); newS.append([D[a, 4], 1, 0, 0]); slot.append((None, a))
        self.M, self.S = np.array(newM, float).reshape(-1, 4), np.array(newS, float).reshape(-1, 4)
        self.slots = slot
        return self._out(D, keep, extra)

    @staticmethod
    def _out(D, keep, extra):
        out = np.concatenate([D[keep], np.array([e for _, e in extra], float).reshape(-1, 5)]).astype(np.float32)
        return out, np.r_[keep, [-1 - i for i, _ in extra]].astype(int)


def taken_d(ids):
    return {a for _, a in ids}
