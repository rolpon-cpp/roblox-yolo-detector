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

still (None: off, exactly the library's matches): the camera correction moves every track along
with the world. The player's own character stands still on the screen while the camera turns, so in a fast turn its track
was looked for a body width or more beside it and broke, again and again. With still={} (or a dict of STILL overrides) each
track learns from its own matches whether it moves with the world or stays on the screen, and a track left without a match
is looked for once more at the other of the two places.
alike (None: off): a track goes only to a detection that looks like it. Overlap alone was enough before, so the
track of somebody who had gone behind another player went over to whoever came out, and after a cut (or a switch to the
next player while spectating) the track in the middle of the screen went on with somebody else. A new track costs little:
the identity layer compares it with everybody.

The next four, each None: off.
far: somebody who moves further than his own box between two steps overlaps nothing, so his track ended and the next one
ended after a single step as well: a jumping, falling or thrown player had no track at all while he moved. A track that had
a match a moment ago is looked for once more by its look, within a few box heights.
sway: when the camera jerks and its estimate misses it, everybody lands beside his own box at once, small people first, and in
a crowd on somebody else's. When most people are not where they should be, one movement is looked for that explains them
together, and corrects the estimate; the same is tried once more with whoever is left over in the end.
first: a new track is reported in the step it begins when its detection is clear (score of at least first), marked by a 1 in
the cls column. The library holds it back until it has been seen twice.
cut: update(..., cut=True) says that the picture jumped to another view: no camera movement then, and however well the boxes
overlap, a track does not go on with a detection of an entirely different look (appearance distance over cut).

update(boxes (N, 5) x1 y1 x2 y2 conf, embs (N, 512) or None, warp 2x3, frame shape, cut) -> rows (M, 8) float64:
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
                 "idx", "tlwh0", "fix", "alt", "last")

    def __init__(self, tlwh0, score, idx, feat):
        self.id, self.state, self.activated = 0, NEW, False
        self.mean = self.cov = None
        self.score, self.tlen, self.frame, self.start = score, 0, 0, 0
        self.idx, self.tlwh0 = idx, tlwh0
        self.smooth = self.curr = None
        self.fix, self.alt = 0.0, None           # still: -1 moves with the world .. 1 stays on the screen; the other place
        self.last = tlwh0                        # still: the box of the last match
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


class _Alt:
    """still: the state a track would have at the other place, since its last match"""
    __slots__ = ("mean", "cov", "state")

    def __init__(self, t):
        self.mean, self.cov, self.state = t.mean, t.cov, t.state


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


def _look_dist(a, b):
    """1 - cosine of the looks of two tracks (0: one has none, nothing to go by)"""
    return 0.0 if a.smooth is None or b.smooth is None else 1.0 - float(a.smooth @ b.smooth)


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
    # shift: camera correction (in box widths) from which a match says something about the kind of track. on: from which
    # value of .fix a track counts as standing on the screen. iou, look: least overlap and largest appearance distance
    # (1 - cosine; motion blur changes it a lot, 9 of 10 other people are further away) of a match at the other place. age:
    # the track was matched at most this many steps ago
    STILL = dict(shift=0.1, on=0.3, iou=0.5, look=0.65, age=10)
    # largest appearance distance (1 - cosine) between a track and its detection. lost: for a lost track (in the second search
    # of "still" its own, wider limit counts: there the box must also overlap by half). seen: for a track that had a match in
    # the last step, unless the box hardly moved (overlap 0.7 or more: effects change the look of a character too)
    ALIKE = dict(lost=0.3, seen=0.9)
    # look: largest appearance distance. reach: how far away, in box heights for each step since the last match, counted from
    # where the track was last, or from where it was expected if that is nearer. size: largest ratio of the box heights.
    # score: least score of the detection. age: the last match was at most this many steps ago
    FAR = dict(look=0.3, reach=1.5, size=1.5, score=0.5, age=2)
    # look, size, score: as above. reach: longest movement searched for, as a share of the largest distance on the screen.
    # tol: how exactly a track must fit the common movement, in its box heights; bend: and in shares of the movement (people
    # at another distance move a little more or less). least: this many tracks must agree, and this share of those left over.
    # ask: so many tracks propose a movement
    SWAY = dict(look=0.4, size=1.4, score=0.35, reach=0.3, tol=0.4, bend=0.12, least=2, share=0.5, ask=8)

    def __init__(self, proximity=0.05, appearance=0.9, buffer=30, high=0.25, new=0.25, low=0.1, match=0.8, still=None,
                 alike=None, far=None, sway=None, first=None, cut=None):
        self.proximity, self.appearance, self.buffer = proximity, appearance, int(buffer)
        self.high, self.new, self.low, self.match = high, new, low, match
        self.still, self.alike = self._settings("still", still), self._settings("alike", alike)
        self.far, self.sway = self._settings("far", far), self._settings("sway", sway)
        self.first = None if first is None else float(first)
        self.cut = None if cut is None else float(cut)
        self.counts = dict(second=0, far=0, sway=0, jerk=0, cuts=0)      # matches made by each extra search; steps with one
        self.reset()

    def _settings(self, name, given):
        """None/False: off; a dict (may be empty) of overrides of the class's settings: on"""
        given = given if isinstance(given, dict) else ({} if given else None)
        if given is None:
            return None
        std = getattr(self, name.upper())
        if set(given) - set(std):
            raise ValueError(f"unknown {name} settings {sorted(set(given) - set(std))}")
        return dict(std, **given)

    def reset(self):
        self.tracked, self.lost, self.removed = [], [], []
        self.frame, self.next_id, self._cut, self.wide = 0, 0, False, 0.0
        self._H, self._move = np.eye(2, 3), np.zeros(2)       # this step's camera movement, and what _jerk added to it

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

    def _both(self, tracks, H):
        """still: like _gmc, but the state at the other place is kept too. A track that stands on the screen (.fix) is
        looked for where it was, any other one where the world went"""
        for t in tracks:
            if t.alt is None:
                t.alt = _Alt(t)
        self._gmc([t.alt if t.fix > self.still["on"] else t for t in tracks], H)

    def _vote(self, t, d):
        """still: did the match d lie where the world went, or where the track stood on the screen?"""
        t.last = d.tlwh0
        if t.alt is None:
            return
        world, screen = (t.alt, t) if t.fix > self.still["on"] else (t, t.alt)
        t.alt = None
        c = d.tlwh0[:2] + d.tlwh0[2:] / 2
        far = float(np.hypot(*(world.mean[:2] - screen.mean[:2])))
        if far > self.still["shift"] * float(d.tlwh0[2]):
            v = (float(np.hypot(*(world.mean[:2] - c))) - float(np.hypot(*(screen.mean[:2] - c)))) / far
            t.fix = 0.7 * t.fix + 0.3 * v

    def _by_look(self, tracks, dets, activated, refind):
        """far: the tracks left over against the clear detections left over, by look and distance. Returns the indices of the
        tracks and of the detections that stay without a match"""
        f, q = self.frame, self.far
        a = [i for i, t in enumerate(tracks) if f - t.frame <= q["age"] and t.smooth is not None]
        b = [j for j, d in enumerate(dets) if d.score >= q["score"] and d.curr is not None]
        if not a or not b:
            return list(range(len(tracks))), list(range(len(dets)))
        T, D = [tracks[i] for i in a], [dets[j] for j in b]
        last, box = np.array([t.last for t in T], np.float64), np.array([d.tlwh0 for d in D], np.float64)
        c, goal = box[:, :2] + box[:, 2:] / 2, np.array([t.mean[:2] for t in T])
        way = np.minimum(np.linalg.norm(c[None] - (last[:, :2] + last[:, 2:] / 2)[:, None], axis=2),
                         np.linalg.norm(c[None] - goal[:, None], axis=2)) / np.maximum(last[:, 3:4], 1.0)
        steps = np.array([f - t.frame for t in T], np.float64)[:, None]
        look = _emb_dist(T, D)
        bad = ~(look <= q["look"]) | (way > q["reach"] * steps) \
            | (np.abs(np.log(np.maximum(box[None, :, 3], 1.0) / np.maximum(last[:, 3:4], 1.0))) > np.log(q["size"]))
        cost = look + 0.05 * way                 # the look decides, of two alike the nearer one
        cost[bad] = 1e3                          # the limit is just over the dearest good pair: one right pair and nobody for the
        m, _, _ = _assign(cost, q["look"] + 0.05 * q["reach"] * q["age"] + 0.05)          # other is better than two bad ones
        self._jump([(T[k], D[j]) for k, j in m], activated, refind)
        self.counts["far"] += len(m)
        gone, used = {a[k] for k, _ in m}, {b[j] for _, j in m}
        return [i for i in range(len(tracks)) if i not in gone], [j for j in range(len(dets)) if j not in used]

    def _anew(self, t, d, speed=True):
        """track t was found at d, away from where it was expected: its old state says only where it is not. Its speed is what it
        moved on the screen since its last match, or beside the camera, whichever is less"""
        n, a, c = self.frame - t.frame, t.last[:2] + t.last[2:] / 2, d.tlwh0[:2] + d.tlwh0[2:] / 2
        v = c - a
        if n == 1:
            w = c - (self._H[:, :2] @ a + self._H[:, 2] + self._move)
            v = w if w @ w < v @ v else v
        t.tlwh0, t.alt = d.tlwh0, None
        self._initiate(t)
        if speed:
            t.mean[4:6] = v / n

    def _jump(self, pairs, activated, refind, speed=True):
        for t, d in pairs:
            self._anew(t, d, speed)
            if not t.activated:
                t.state = TRACKED
        self._apply(pairs, activated, refind)

    def _vote_move(self, T, D, start, h, stay=None):
        """the movement on the screen that takes most of the tracks T from start (their middles, h: their heights) to a detection
        in D that looks like them. Returns (movement, how far off each pair is then, 1 = just too far, looks), or None. stay: where
        they were last on the screen. With it the answer is also None when the camera estimate explains the people well enough:
        they are at start, or still at stay (the own character and pictures in menus do not move with the world)"""
        q, need = self.sway, min(len(T), len(D))
        if need < q["least"]:
            return None
        box, h = np.array([d.tlwh0 for d in D], np.float64), np.maximum(h, 1.0)[:, None]
        c = box[:, :2] + box[:, 2:] / 2
        move = c[None] - start[:, None]
        look, way = _emb_dist(T, D), np.linalg.norm(move, axis=2)
        like = (look <= q["look"]) & (np.abs(np.log(np.maximum(box[None, :, 3], 1.0) / h)) <= np.log(q["size"]))
        there = 0
        if stay is not None:
            near = like & (np.minimum(way, np.linalg.norm(c[None] - stay[:, None], axis=2)) < q["tol"] * h)
            there = min(near.any(1).sum(), near.any(0).sum())
            if there >= q["share"] * need:
                return None
        ok = like & (way <= q["reach"] * self.wide)
        i, j = np.nonzero(ok)                    # the possible pairs, track by track
        if len(i) < q["least"]:
            return None
        n = ok.sum(1)                            # the tracks with the fewest possible detections propose their movements: in a crowd
        few = np.argsort(np.where(n > 0, n, len(D) + 1), kind="stable")[:q["ask"]]        # of people who look the same all pairs
        p = np.flatnonzero(np.isin(i, few))                                               # would be tens of thousands
        if len(p) > 200:
            p = p[np.argsort(look[i[p], j[p]], kind="stable")[:200]]
        m = move[i, j].astype(np.float32)
        v = m[p]
        tol = (q["tol"] * h[i, 0]).astype(np.float32)[None] + np.float32(q["bend"]) * np.hypot(v[:, 0], v[:, 1])[:, None]
        off = np.hypot(m[None, :, 0] - v[:, None, 0], m[None, :, 1] - v[:, None, 1]) / tol             # (proposal, possible pair)
        o = np.argsort(j, kind="stable")
        by_track = np.minimum.reduceat(off, np.flatnonzero(np.r_[True, i[1:] != i[:-1]]), axis=1)
        by_det = np.minimum.reduceat(off[:, o], np.flatnonzero(np.r_[True, j[o][1:] != j[o][:-1]]), axis=1)
        fit = np.maximum(1.0 - by_track, 0.0)
        votes = np.minimum((fit > 0).sum(1), (by_det < 1.0).sum(1))
        best = int(np.argmax(votes + fit.sum(1) / (len(T) + 1.0)))
        if votes[best] < max(q["least"], q["share"] * need, 0 if stay is None else there + 2):
            return None
        far = np.full(ok.shape, 9.0)
        far[i, j] = off[best]
        return v[best].astype(np.float64), far, look

    def _jerk(self, tracks, dets):
        """sway: the camera moved more than its estimate says, and everybody with it: moves the places where the tracks are
        expected in the world"""
        T = [t for t in tracks if self.frame - t.frame == 1 and t.smooth is not None]
        D = [d for d in dets if d.score >= self.sway["score"] and d.curr is not None]
        if min(len(T), len(D)) < self.sway["least"]:
            return
        world = [t.alt if t.alt is not None and t.fix > self.still["on"] else t for t in T]
        at = np.array([w.mean[:4] for w in world])
        last = np.array([t.last for t in T], np.float64)
        got = self._vote_move(T, D, at[:, :2], at[:, 3], last[:, :2] + last[:, 2:] / 2)
        if got is None:
            return
        self.counts["jerk"] += 1
        self._move = got[0]
        for t in tracks:
            w = t.alt if t.alt is not None and t.fix > self.still["on"] else t
            w.mean = w.mean.copy()
            w.mean[:2] += got[0]

    def _together(self, tracks, dets, activated, refind):
        """sway: one movement on the screen that explains several of the tracks left over at once. Returns the indices of the
        tracks and of the detections that stay without a match"""
        f, q = self.frame, self.sway
        a = [i for i, t in enumerate(tracks) if f - t.frame == 1 and t.smooth is not None]
        b = [j for j, d in enumerate(dets) if d.score >= q["score"] and d.curr is not None]
        every = list(range(len(tracks))), list(range(len(dets)))
        if min(len(a), len(b)) < q["least"]:
            return every
        T, D = [tracks[i] for i in a], [dets[j] for j in b]
        last = np.array([t.last for t in T], np.float64)
        got = self._vote_move(T, D, last[:, :2] + last[:, 2:] / 2, last[:, 3])
        if got is None:
            return every
        _, off, look = got
        cost = off + look
        cost[~(off < 1.0)] = 1e3
        m, _, _ = _assign(cost, 1.1 + q["look"])
        if len(m) < q["least"]:
            return every
        self._jump([(T[k], D[n]) for k, n in m], activated, refind, speed=False)                 # the camera moved, not they
        self.counts["sway"] += len(m)
        gone, used = {a[k] for k, _ in m}, {b[n] for _, n in m}
        return [k for k in range(len(tracks)) if k not in gone], [n for n in range(len(dets)) if n not in used]

    def _second(self, tracks, dets, det_xyxy, activated, refind):
        """still: the tracks left over against the good detections left over, at the other place or where the last box was.
        Returns the indices of the tracks and of the detections that stay without a match"""
        f, st = self.frame, self.still
        a = [i for i, t in enumerate(tracks) if t.alt is not None and f - t.frame <= st["age"]]
        if not a or not len(dets):
            return list(range(len(tracks))), list(range(len(dets)))
        last = np.array([tracks[i].last for i in a], np.float32)
        last[:, 2:] += last[:, :2]
        cost = np.minimum(_iou_dist(_xyxy_tracks([tracks[i].alt for i in a]), det_xyxy), _iou_dist(last, det_xyxy))
        cost[_emb_dist([tracks[i] for i in a], dets) > (min(st["look"], self.cut) if self._cut else st["look"])] = 1.0
        m, _, _ = _assign(cost, 1.0 - st["iou"])
        pairs = [(tracks[a[k]], dets[j]) for k, j in m]
        for t, d in pairs:
            alt = t.alt
            self._vote(t, d)
            t.mean, t.cov = alt.mean, alt.cov
        self._apply(pairs, activated, refind)
        self.counts["second"] += len(pairs)
        gone, used = {a[k] for k, _ in m}, {j for _, j in m}
        return [i for i in range(len(tracks)) if i not in gone], [j for j in range(len(dets)) if j not in used]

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
        mask, apart = d > (1 - self.proximity), d > 0.3
        scores = np.array([x.score for x in dets])
        d = 1 - (1 - d) * scores[None].repeat(d.shape[0], axis=0)
        emb = _emb_dist(tracks, dets) / 2.0
        other_view = emb > self.cut / 2.0 if self._cut else None
        if self.alike is not None:
            lost = np.array([t.state == LOST for t in tracks])[:, None]
            other = np.where(lost, emb > self.alike["lost"] / 2.0, apart & (emb > self.alike["seen"] / 2.0))
            other &= emb < 0.9999                # 1 (distance 2): no embedding, nothing to go by
        emb[emb > (1 - self.appearance)] = 1.0
        emb[mask] = 1.0
        if self.alike is not None:
            d[other] = 1.0
        if other_view is not None:               # somebody else may stand there now
            d[other_view] = emb[other_view] = 1.0
        return np.minimum(d, emb)

    def _apply(self, pairs, activated, refind):
        """pairs: [(track, detection)] matched in one stage"""
        if not pairs:
            return
        f = self.frame
        for t, d in pairs:
            if d.curr is not None:
                t.feature(d.curr)
            if self.still is not None:
                self._vote(t, d)
            t.last = d.tlwh0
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
    def update(self, boxes, embs, warp, shape=None, cut=False):
        self.frame += 1
        f = self.frame
        jump = bool(cut) and self.cut is not None
        self._cut, self._move = jump and embs is not None and len(embs) > 0, np.zeros(2)
        self.wide = max(shape[:2]) if shape is not None else max(self.wide, float(np.max(boxes[:, 2])) if len(boxes) else 0.0)
        if jump:
            warp = None
            self.counts["cuts"] += 1
        d32 = np.asarray(boxes, np.float32).reshape(-1, 5)
        d = d32.astype(np.float64)                        # the library sees the float32 values as float64
        n = len(d)
        feats = embs if (embs is not None and len(embs) and n) else None
        if feats is not None and not np.isfinite(np.sum(feats)):     # a broken embedding would stay in its track for good
            feats = np.where(np.isfinite(feats).all(1)[:, None], feats, 0)                       # zeros: no look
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
        if self.still is not None:
            for t in pool:
                if t.alt is not None:
                    t.alt.state = t.state
            self._predict([t.alt for t in pool if t.alt is not None])
        H = self._H = np.eye(2, 3) if warp is None else np.asarray(warp)
        if self.still is None:
            self._gmc(pool, H)
            self._gmc(unconfirmed, H)
        else:
            self._both(pool, H)
            self._both(unconfirmed, H)

        if self.sway is not None:                # after a cut as well: if everybody moved together, it was a fast turn
            self._jerk(pool + unconfirmed, dets)

        # first association: every track in the pool against the confident detections
        m, u_track, u_det = _assign(self._dists(pool, dets, dxy), self.match)
        self._apply([(pool[a], dets[b]) for a, b in m], activated, refind)

        if self.still is not None and u_track and u_det:
            a, b = self._second([pool[i] for i in u_track], [dets[j] for j in u_det], dxy[u_det], activated, refind)
            u_track, u_det = [u_track[i] for i in a], [u_det[j] for j in b]

        # second association: still-tracked leftovers against the weak detections, overlap only
        rest = [pool[i] for i in u_track if pool[i].state == TRACKED]
        if rest and dets2:
            cost = _iou_dist(_xyxy_tracks(rest), dxy2)
            if self._cut:
                cost[_emb_dist(rest, dets2) > self.cut] = 1.0
            m, u2, _ = _assign(cost, 0.5)
            self._apply([(rest[a], dets2[b]) for a, b in m], activated, refind)
        else:
            u2 = list(range(len(rest)))

        # unconfirmed tracks (seen once) against the confident detections that are left
        left = [dets[i] for i in u_det]
        lxy = dxy[u_det] if len(u_det) else np.zeros((0, 4), np.float32)
        u_unc = []
        if unconfirmed:
            m, u_unc, u_left = _assign(self._dists(unconfirmed, left, lxy), 0.7)
            pairs = [(unconfirmed[a], left[b]) for a, b in m]
            for t, _ in pairs:
                t.state = TRACKED                 # the library calls update() on them: counted as a tracked match
            self._apply(pairs, activated, refind)
            if self.still is not None and u_unc and u_left:
                a, b = self._second([unconfirmed[i] for i in u_unc], [left[j] for j in u_left], lxy[u_left], activated, refind)
                u_unc, u_left = [u_unc[i] for i in a], [u_left[j] for j in b]
        else:
            u_left = list(range(len(left)))

        # whoever is still missing: not where he was expected, but not gone either
        gone, single = [rest[i] for i in u2], [unconfirmed[i] for i in u_unc]
        for on, search in ((self.sway, self._together), (self.far, self._by_look)):
            if on is None or not u_left:
                continue
            also = [pool[i] for i in u_track if pool[i].state == LOST]
            some = gone + also + single
            if some:
                a, b = search(some, [left[j] for j in u_left], activated, refind)
                a, u_left = set(a), [u_left[j] for j in b]
                gone, single = [t for i, t in enumerate(gone) if i in a], [t for i, t in enumerate(single) if i + len(gone) + len(also) in a]
        for t in gone:
            t.state = LOST
            lost.append(t)
        for t in single:
            t.state = REMOVED
            removed.append(t)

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
                if self.alike is not None and _look_dist(cur[p], lst[q]) > self.alike["lost"]:
                    continue                         # not a double of the lost track: somebody else at its place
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

        out = [t for t in self.tracked if t.activated or (self.first is not None and t.start == f and t.score >= self.first)]
        rows = np.empty((len(out), 8), np.float32)
        for i, t in enumerate(out):
            b = t.mean[:4].copy()
            b[:2] -= b[2:] / 2
            b[2:] += b[:2]
            rows[i, :4] = b
            rows[i, 4], rows[i, 5], rows[i, 6], rows[i, 7] = t.id, t.score, 0.0 if t.activated else 1.0, t.idx
        return rows.astype(np.float64)
