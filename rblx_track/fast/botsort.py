# This script was written by Claude Fable 5.2.
"""FastBotSort: the BoT-SORT of Ultralytics 8.4.213 as rblx_track.trackers.BotSortLayer runs it (appearance embeddings
and camera warps given from outside), written out for speed.

The same steps in the same order and with the same number types as the library (ultralytics/trackers/byte_tracker.py,
bot_sort.py, utils/matching.py, utils/stracks.py, utils/kalman_filter.py), including its quirks (an unconfirmed track
is moved by the camera warp but not predicted; a track removed in one frame can still be matched in the next). What
differs: the Kalman corrections of all matched tracks are done in one batched call instead of one small call per
track, and boxes are read from stacked arrays instead of through per-track properties. That changes results only in
the last digits (checked by comparing both on recorded detections, frame by frame).

No PyTorch and no Ultralytics import: only numpy and lap (scipy when lap is missing).

update(boxes (N, 5) x1 y1 x2 y2 conf, embs (N, 512) or None, warp 2x3, frame shape) -> rows (M, 8) float64:
x1 y1 x2 y2 track_id score cls detection_index (values rounded to float32, as the library returns them)."""
from __future__ import annotations

import numpy as np

NEW, TRACKED, LOST, REMOVED = 0, 1, 2, 3
_W_POS, _W_VEL = 1.0 / 20, 1.0 / 160
_MOTION = np.eye(8)
for _i in range(4):
    _MOTION[_i, 4 + _i] = 1.0
_EPS32 = np.finfo(np.float32).eps


class _Track:
    __slots__ = ("id", "state", "activated", "mean", "cov", "score", "tlen", "frame", "start", "smooth", "curr",
                 "idx", "tlwh0")

    def __init__(self, tlwh0, score, idx, feat):
        self.id, self.state, self.activated = 0, NEW, False
        self.mean = self.cov = None
        self.score, self.tlen, self.frame, self.start = score, 0, 0, 0
        self.idx, self.tlwh0 = idx, tlwh0
        self.smooth = self.curr = None
        if feat is not None:
            self.feature(feat)

    def feature(self, feat):
        feat = np.asarray(feat, dtype=np.float32)
        norm = np.linalg.norm(feat)
        if norm < 1e-12:
            return
        feat = feat / norm
        if self.smooth is None:
            self.curr, self.smooth = feat, feat.copy()
            return
        smooth = 0.9 * self.smooth + (1 - 0.9) * feat
        self.curr, self.smooth = feat, smooth / np.linalg.norm(smooth)


def _xyxy_tracks(tracks):
    """(K, 4) float32 boxes of tracks, as the library's track.xyxy stacked and cast for the overlap test"""
    out = np.empty((len(tracks), 4), np.float32)
    for i, t in enumerate(tracks):
        if t.mean is None:
            b = t.tlwh0.copy()
            b[2:] += b[:2]
        else:
            b = t.mean[:4].copy()
            b[:2] -= b[2:] / 2
            b[2:] += b[:2]
        out[i] = b
    return out


def _iou_dist(a, b):
    """1 - IoU of float32 boxes (ultralytics.utils.metrics.bbox_ioa with iou=True)"""
    if not len(a) or not len(b):
        return np.ones((len(a), len(b)), np.float32)
    b1_x1, b1_y1, b1_x2, b1_y2 = a.T
    b2_x1, b2_y1, b2_x2, b2_y2 = b.T
    inter = (np.minimum(b1_x2[:, None], b2_x2) - np.maximum(b1_x1[:, None], b2_x1)).clip(0) * (
        np.minimum(b1_y2[:, None], b2_y2) - np.maximum(b1_y1[:, None], b2_y1)).clip(0)
    area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    area = area + ((b1_x2 - b1_x1) * (b1_y2 - b1_y1))[:, None] - inter
    return 1 - inter / (area + 1e-7)


def _emb_dist(tracks, dets):
    tf_ = [t.smooth for t in tracks]
    df_ = [d.curr for d in dets]
    dim = next((len(f) for f in (*tf_, *df_) if f is not None), 0)
    zeros = np.zeros(dim, dtype=np.float32)
    tf = np.asarray([f if f is not None else zeros for f in tf_], dtype=np.float32)
    df = np.asarray([f if f is not None else zeros for f in df_], dtype=np.float32)
    tn = np.linalg.norm(tf, axis=1, keepdims=True)
    dn = np.linalg.norm(df, axis=1, keepdims=True).T
    cost = 1 - tf @ df.T / np.maximum(tn * dn, _EPS32)
    cost = np.maximum(0.0, cost)
    mt = [i for i, f in enumerate(tf_) if f is None]
    md = [j for j, f in enumerate(df_) if f is None]
    if mt:
        cost[mt] = 2.0
    if md:
        cost[:, md] = 2.0
    return cost


def _assign(cost, thresh):
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    try:
        import lap
    except ImportError:                  # as Ultralytics does without lap: scipy, then pairs over the threshold dropped
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        m = [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] <= thresh]
        a, b = {i for i, _ in m}, {j for _, j in m}
        return m, [i for i in range(cost.shape[0]) if i not in a], [j for j in range(cost.shape[1]) if j not in b]
    x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh, return_cost=False)
    return [(i, int(m)) for i, m in enumerate(x) if m >= 0], np.where(x < 0)[0].tolist(), np.where(y < 0)[0].tolist()


class FastBotSort:
    def __init__(self, proximity=0.05, appearance=0.9, buffer=30, high=0.25, new=0.25, low=0.1, match=0.8):
        self.proximity, self.appearance, self.buffer = proximity, appearance, int(buffer)
        self.high, self.new, self.low, self.match = high, new, low, match
        self.reset()

    def reset(self):
        self.tracked, self.lost, self.removed = [], [], []
        self.frame, self.next_id = 0, 0

    # ------------------------------------------------------------------------------------------------ Kalman
    @staticmethod
    def _predict(pool):
        if not pool:
            return
        mean = np.asarray([t.mean for t in pool])
        cov = np.asarray([t.cov for t in pool])
        for i, t in enumerate(pool):
            if t.state != TRACKED:
                mean[i][6] = 0
                mean[i][7] = 0
        std_pos = [_W_POS * mean[:, 2], _W_POS * mean[:, 3], _W_POS * mean[:, 2], _W_POS * mean[:, 3]]
        std_vel = [_W_VEL * mean[:, 2], _W_VEL * mean[:, 3], _W_VEL * mean[:, 2], _W_VEL * mean[:, 3]]
        sqr = np.square(np.r_[std_pos, std_vel]).T
        motion_cov = np.zeros((sqr.shape[0], 8, 8))
        motion_cov[:, range(8), range(8)] = sqr
        mean = np.dot(mean, _MOTION.T)
        left = np.dot(_MOTION, cov).transpose((1, 0, 2))
        cov = np.dot(left, _MOTION.T) + motion_cov
        for i, t in enumerate(pool):
            t.mean, t.cov = mean[i], cov[i]

    @staticmethod
    def _gmc(tracks, H):
        if not tracks:
            return
        mean = np.asarray([t.mean for t in tracks])
        cov = np.asarray([t.cov for t in tracks])
        R = H[:2, :2]
        R8 = np.kron(np.eye(4, dtype=np.float32), R)
        R8[2:4, 2:4] = R8[6:8, 6:8] = np.abs(R)
        mean = np.matmul(R8, mean[..., None])[..., 0]
        mean[:, :2] += H[:2, 2]
        cov = np.matmul(np.matmul(R8, cov), np.ascontiguousarray(R8.T))
        for t, m, c in zip(tracks, mean, cov):
            t.mean, t.cov = m, c

    @staticmethod
    def _correct(tracks, dets):
        """Kalman correction of tracks[i] with the box of dets[i], all in one batch"""
        if not tracks:
            return
        mean = np.asarray([t.mean for t in tracks])
        cov = np.asarray([t.cov for t in tracks])
        meas = np.empty((len(dets), 4), np.float32)
        for i, d in enumerate(dets):
            m = d.tlwh0.copy()                   # a detection's tlwh, then tlwh -> xywh in float32 as the library
            m[:2] += m[2:] / 2
            meas[i] = m
        std = _W_POS * mean[:, [2, 3, 2, 3]]
        pcov = cov[:, :4, :4].copy()
        ii = np.arange(4)
        pcov[:, ii, ii] += np.square(std)
        gain = np.linalg.solve(pcov, cov[:, :, :4].transpose(0, 2, 1)).transpose(0, 2, 1)       # (K, 8, 4)
        innov = meas - mean[:, :4]
        new_mean = mean + np.matmul(gain, innov[..., None])[..., 0]
        new_cov = cov - np.matmul(np.matmul(gain, pcov), gain.transpose(0, 2, 1))
        for i, t in enumerate(tracks):
            t.mean, t.cov = new_mean[i], new_cov[i]

    @staticmethod
    def _initiate(t):
        m = t.tlwh0.copy()
        m[:2] += m[2:] / 2
        m = np.asarray(m, dtype=np.float64)
        t.mean = np.r_[m, np.zeros_like(m)]
        std = [2 * _W_POS * m[2], 2 * _W_POS * m[3], 2 * _W_POS * m[2], 2 * _W_POS * m[3],
               10 * _W_VEL * m[2], 10 * _W_VEL * m[3], 10 * _W_VEL * m[2], 10 * _W_VEL * m[3]]
        t.cov = np.diag(np.square(std))

    # ------------------------------------------------------------------------------------------------ matching
    def _dists(self, tracks, dets, det_xyxy):
        d = _iou_dist(_xyxy_tracks(tracks), det_xyxy)
        if not d.size:
            return d
        mask = d > (1 - self.proximity)
        scores = np.array([x.score for x in dets])
        d = 1 - (1 - d) * scores[None].repeat(d.shape[0], axis=0)
        emb = _emb_dist(tracks, dets) / 2.0
        emb[emb > (1 - self.appearance)] = 1.0
        emb[mask] = 1.0
        return np.minimum(d, emb)

    def _apply(self, pairs, activated, refind):
        """pairs: [(track, detection)] matched in one stage"""
        if not pairs:
            return
        f = self.frame
        for t, d in pairs:
            if d.curr is not None:
                t.feature(d.curr)
        self._correct([t for t, _ in pairs], [d for _, d in pairs])
        for t, d in pairs:
            if t.state == TRACKED:
                t.tlen += 1
                activated.append(t)
            else:
                t.tlen = 0
                refind.append(t)
            t.frame, t.state, t.activated, t.score, t.idx = f, TRACKED, True, d.score, d.idx

    # ------------------------------------------------------------------------------------------------ one frame
    def update(self, boxes, embs, warp, shape=None):
        self.frame += 1
        f = self.frame
        d32 = np.asarray(boxes, np.float32).reshape(-1, 5)
        d = d32.astype(np.float64)                        # the library sees the float32 values as float64
        n = len(d)
        feats = embs if (embs is not None and len(embs) and n) else None
        xywh = np.empty((n, 4))
        xywh[:, 0] = (d[:, 0] + d[:, 2]) / 2
        xywh[:, 1] = (d[:, 1] + d[:, 3]) / 2
        xywh[:, 2] = d[:, 2] - d[:, 0]
        xywh[:, 3] = d[:, 3] - d[:, 1]
        conf = d[:, 4]
        valid = (xywh[:, 2] > 0) & (xywh[:, 3] > 0)
        hi = np.flatnonzero(valid & (conf >= self.high))
        lo = np.flatnonzero(valid & (conf > self.low) & (conf < self.high))
        tlwh = np.empty((n, 4), np.float32)
        tlwh[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        tlwh[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        tlwh[:, 2:] = xywh[:, 2:]
        dets = [_Track(tlwh[i], conf[i], i, None if feats is None else feats[i]) for i in hi]
        dets2 = [_Track(tlwh[i], conf[i], i, None if feats is None else feats[i]) for i in lo]
        dxy = tlwh[hi].copy()
        dxy[:, 2:] += dxy[:, :2]
        dxy2 = tlwh[lo].copy()
        dxy2[:, 2:] += dxy2[:, :2]

        activated, refind, lost, removed = [], [], [], []
        unconfirmed = [t for t in self.tracked if not t.activated]
        tracked = [t for t in self.tracked if t.activated]
        ids = {t.id for t in tracked}
        pool = tracked + [t for t in self.lost if t.id not in ids]
        self._predict(pool)
        H = np.eye(2, 3) if warp is None else np.asarray(warp)
        self._gmc(pool, H)
        self._gmc(unconfirmed, H)

        # first association: every track in the pool against the confident detections
        m, u_track, u_det = _assign(self._dists(pool, dets, dxy), self.match)
        self._apply([(pool[a], dets[b]) for a, b in m], activated, refind)

        # second association: still-tracked leftovers against the weak detections, overlap only
        rest = [pool[i] for i in u_track if pool[i].state == TRACKED]
        if rest and dets2:
            m, u2, _ = _assign(_iou_dist(_xyxy_tracks(rest), dxy2), 0.5)
            self._apply([(rest[a], dets2[b]) for a, b in m], activated, refind)
        else:
            u2 = list(range(len(rest)))
        for i in u2:
            rest[i].state = LOST
            lost.append(rest[i])

        # unconfirmed tracks (seen once) against the confident detections that are left
        left = [dets[i] for i in u_det]
        lxy = dxy[u_det] if len(u_det) else np.zeros((0, 4), np.float32)
        if unconfirmed:
            m, u_unc, u_left = _assign(self._dists(unconfirmed, left, lxy), 0.7)
            pairs = [(unconfirmed[a], left[b]) for a, b in m]
            for t, _ in pairs:
                t.state = TRACKED                 # the library calls update() on them: counted as a tracked match
            self._apply(pairs, activated, refind)
            for i in u_unc:
                unconfirmed[i].state = REMOVED
                removed.append(unconfirmed[i])
        else:
            u_left = list(range(len(left)))

        for i in u_left:
            t = left[i]
            if t.score < self.new:
                continue
            self.next_id += 1
            t.id = self.next_id
            self._initiate(t)
            t.tlen, t.state, t.frame, t.start = 0, TRACKED, f, f
            if f == 1:
                t.activated = True
            activated.append(t)

        for t in self.lost:
            if f - t.frame > self.buffer:
                t.state = REMOVED
                removed.append(t)

        # the library's merge_track_pools, step by step
        cur = [t for t in self.tracked if t.state == TRACKED]
        for extra in (activated, refind):
            ids = {t.id for t in cur}
            cur = cur + [t for t in extra if t.id not in ids]
        ids = {t.id for t in cur}
        lst = [t for t in self.lost if t.id not in ids]
        lst.extend(lost)
        ids = {t.id for t in self.removed}
        lst = [t for t in lst if t.id not in ids]
        if cur and lst:
            pd = _iou_dist(_xyxy_tracks(cur), _xyxy_tracks(lst))
            da, db = set(), set()
            for p, q in zip(*np.where(pd < 0.15)):
                if cur[p].frame - cur[p].start > lst[q].frame - lst[q].start:
                    db.add(q)
                else:
                    da.add(p)
            cur = [t for i, t in enumerate(cur) if i not in da]
            lst = [t for i, t in enumerate(lst) if i not in db]
        self.tracked, self.lost = cur, lst
        self.removed.extend(removed)
        if len(self.removed) > 1000:
            self.removed = self.removed[-1000:]

        out = [t for t in self.tracked if t.activated]
        rows = np.empty((len(out), 8), np.float32)
        for i, t in enumerate(out):
            b = t.mean[:4].copy()
            b[:2] -= b[2:] / 2
            b[2:] += b[:2]
            rows[i, :4] = b
            rows[i, 4], rows[i, 5], rows[i, 6], rows[i, 7] = t.id, t.score, 0.0, t.idx
        return rows.astype(np.float64)
