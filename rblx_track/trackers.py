# This script was written by Claude Opus 5.5.
"""Registered trackers.

botsort  : Ultralytics BoT-SORT fed with our detections, appearance embeddings and camera warps (layer 1 alone).
memory   : BoT-SORT + an identity memory with a learned decision (an earlier tracker; kept for reference, no config
           or classifier ships with it).
groups   : the grouping tracker, Starfish+ (configs/starfish_plus.json and configs/starfish_plus_fast.json): identities
           by grouping all track pieces with a learned same-player probability and DINOv2 recognition looks.

How the memory runs live: BoT-SORT runs every frame. Every `every` seconds the memory decisions (and the grouping) are
redone on everything seen so far, which is what the offline tests scored. Between two such updates a track keeps the
identity it got at the last update; a track that started since then shows its own new number (settled = False)."""
from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from . import memory as MEM
from .core import BaseTracker, FrameInput, Tracks, register


def iou(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None] - inter, 1e-9)


class BotSortLayer:
    """BoT-SORT (Ultralytics) with appearance embeddings and camera warps given from outside"""

    def __init__(self, proximity=0.05, appearance=0.9, buffer=30, high=0.25, new=0.25):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import ROOT
        cfg = yaml.safe_load((ROOT / "cfg" / "trackers" / "botsort.yaml").read_text(encoding="utf-8"))
        cfg.update({"with_reid": False, "proximity_thresh": proximity, "appearance_thresh": appearance,
                    "track_buffer": buffer, "track_high_thresh": high, "new_track_thresh": new})
        self.tr = BOTSORT(SimpleNamespace(**cfg))
        self.tr.args.with_reid = True
        self.tr.encoder = lambda feats, _dets: [f for f in feats]
        self._warp = np.eye(2, 3)
        self.tr.gmc = SimpleNamespace(method="given", apply=lambda _i, _d: self._warp, reset_params=lambda: None)
        self._dummy = np.zeros((1, 1, 3), np.uint8)

    def update(self, x: FrameInput):
        from ultralytics.engine.results import Boxes
        d = np.asarray(x.boxes, np.float32).reshape(-1, 5)
        e = x.embs
        if e is None or not len(e):
            e = np.zeros((len(d), 512), np.float32)
        self._warp = np.eye(2, 3) if x.warp is None else np.asarray(x.warp)
        shape = x.image.shape[:2] if x.image is not None else (1080, 1920)
        data = np.c_[d[:, :5], np.zeros(len(d))] if len(d) else np.zeros((0, 6), np.float32)
        out = self.tr.update(Boxes(data, shape), self._dummy, feats=e if len(d) else None)
        return np.asarray(out, np.float64).reshape(-1, 8)       # x1 y1 x2 y2 id score cls idx


@register("botsort")
class BotSortTracker(BaseTracker):
    needs = ("embs", "warp")

    def __init__(self, botsort=None, fps=30, **cfg):
        super().__init__(**cfg)
        self.bs_cfg, self.fps = botsort or {}, fps
        self.reset()

    def reset(self):
        self.l1 = BotSortLayer(**self.bs_cfg)
        self.frames = []

    def update(self, x):
        o = self.l1.update(x)
        tr = Tracks(o[:, 4].astype(int), o[:, :4], o[:, 5], o[:, 4].astype(int), np.ones(len(o), bool), x.step, x.t)
        self.frames.append(tr)
        return tr

    def history(self, delay=None):
        return list(self.frames)


def _thin(it, max_samples):
    """a very long track's samples cut to about max_samples: the first and last ones are kept, in between only samples
    whose time step (at 30 per second) is a multiple of a power of two. The steps are the same for every track, so two
    tracks on screen together keep shared steps (the "never the same player" rule needs them)."""
    keep = max_samples // 3
    head, mid, tail = it[:keep // 2], it[keep // 2:-keep], it[-keep:]
    s = 2
    while True:
        m = [e for e in mid if int(round(e[0] * 30)) % s == 0]
        if len(head) + len(m) + len(tail) <= max_samples or s >= 4096:
            return head + m + tail
        s *= 2


@register("memory")
class MemoryTracker(BaseTracker):
    needs = ("embs", "warp")

    def __init__(self, classifier, H=None, thr=None, botsort=None, fps=30, every=5.0, weak_filter=None, centre=False,
                 centre_min=20, group=None, detector_boxes=False, memory_s=600.0, background=False,
                 hide_undecided=False, id_conf_model=None, switch_after=1, settle_s=None, max_samples=None,
                 max_tracks=None, g_max=None, **cfg):
        super().__init__(**cfg)
        # long live runs (2026-11-29): without these the update time grows without limit (3 s after 6 minutes)
        self.settle_s = settle_s          # tracks ended this many seconds ago keep their decision (None: redo all)
        self.max_samples = int(max_samples) if max_samples else None    # older samples of a very long track are thinned to stay near this many
        self.max_tracks = int(max_tracks) if max_tracks else None      # most tracks compared at once
        self.g_max = float(g_max) if g_max else MEM.G_MAX                # longest absence a player can return from
        p = Path(classifier)
        with open(p, "rb") as f:
            z = pickle.load(f)
        self.clf = z["clf"]
        self.H = H if H is not None else z["H"]
        self.thr = thr if thr is not None else z["thr"]
        self.bs_cfg, self.fps, self.every = botsort or {}, fps, every
        self.weak = weak_filter          # {"min_steps": 30, "min_conf": 0.5} or None
        self.centre, self.centre_min = centre, centre_min
        self.group_cfg = group           # {"thr": 0.5, "q": 0.95} or None
        self.det_boxes = detector_boxes
        self.memory_s = memory_s
        self.background = background     # True: the periodic update runs in a thread (live use; results not exactly repeatable)
        self._job = None
        self.hide_undecided = hide_undecided   # True: a new track is shown only once the memory has decided who it is
        self.switch_after = int(switch_after)  # a shown ID changes only after the new one held for this many updates
        self.conf_model = None                 # calibrated ID confidence
        if id_conf_model:
            with open(id_conf_model, "rb") as f:
                self.conf_model = pickle.load(f)["model"]
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        if self._job is not None:
            self._job.join()
        self._job = None
        self.l1 = BotSortLayer(**self.bs_cfg)
        self.T = {}                 # track -> [(t, box, emb)]
        self.conf = {}              # track -> [scores]
        self.frozen = {}            # track -> identity, tracks past memory_s (no longer re-decided)
        self.esum, self.en = None, 0
        self.ident = {}             # track -> identity (latest update)
        self.ready = {}
        self.info = {}              # track -> decision details of the latest update (memory.decide)
        self.grouped = set()        # tracks whose identity came from the grouping step
        self.looks = {}             # track -> (own, other, tracks in identity) from the latest update
        self.start = {}             # track -> first time seen
        self.shown = {}             # track -> [shown identity, candidate identity, updates the candidate held]
        self.n_refresh = 0
        self.next_t = self.every
        self.snaps = []             # (time of the update, mapping)
        self.frames = []            # per frame: (step, t, raw ids, kalman boxes, detector boxes, conf)
        self.decided = {}           # track -> identity before grouping (settled tracks keep it)
        self.infos = {}             # settled track -> memory.Info
        self.last_update_s = 0.0    # how long the last update took

    def _weak(self, tid):
        if not self.weak:
            return False
        c = self.conf.get(tid, [])
        return len(c) < self.weak["min_steps"] and float(np.mean(c)) < self.weak["min_conf"]

    def _centred(self, e):
        if not self.centre:
            return e
        e = np.asarray(e, np.float64)
        self.esum = e.copy() if self.esum is None else self.esum + e
        self.en += 1
        v = e - self.esum / self.en if self.en >= self.centre_min else e
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    def _forget(self, t):
        """the track keeps its identity but is no longer compared with or re-decided"""
        self.frozen[t] = self.ident.get(t, t)
        del self.T[t]
        self.decided.pop(t, None)
        self.infos.pop(t, None)

    def _refresh(self, now, final=False):
        """redo the memory decisions (and grouping) on everything seen so far"""
        if self.memory_s:
            for t, it in list(self.T.items()):
                if it[-1][0] < now - self.memory_s:
                    self._forget(t)
        if self.max_tracks:             # crowds: forget the ones gone the longest (weak tracks cost nothing here)
            strong = [t for t in self.T if not self._weak(t)]
            for t in sorted(strong, key=lambda t: self.T[t][-1][0])[:max(len(strong) - self.max_tracks, 0)]:
                self._forget(t)
        if self.max_samples:
            for t, it in list(self.T.items()):
                if len(it) > self.max_samples:
                    self.T[t] = _thin(it, self.max_samples)
        Tv = {t: list(it) for t, it in self.T.items() if not self._weak(t)}
        frozen = dict(self.frozen)
        known = {}
        if self.settle_s is not None and not final:
            known = {t: (self.decided[t], self.info.get(t)) for t, it in Tv.items()
                     if t in self.decided and now - it[-1][0] > self.settle_s}

        def work():
            import time
            t0 = time.perf_counter()
            info = {}
            ident, ready = MEM.decide(Tv, self.clf, self.H, self.thr, info=info, known=known,
                                      cache=self.infos, g_max=self.g_max) if Tv else ({}, {})
            self.decided = dict(ident)
            grouped = set()
            if self.group_cfg:
                pre = dict(ident)
                ident = MEM.group(Tv, ident, self.group_cfg["thr"], self.group_cfg["q"])
                grouped = {t for t in ident if ident[t] != pre.get(t, t)}
            ident.update(frozen)
            looks = self._looks(Tv, ident)
            self.ident, self.ready, self.info, self.grouped, self.looks = ident, ready, info, grouped, looks
            self.n_refresh += 1
            self.snaps.append((now if not final else float("inf"), dict(ident)))
            self.last_update_s = time.perf_counter() - t0

        if self.background and not final:
            import threading
            self._job = threading.Thread(target=work, daemon=True)
            self._job.start()
        else:
            if self._job is not None:
                self._job.join()
            work()

    # ---------------------------------------------------------------- per frame
    def update(self, x: FrameInput) -> Tracks:
        o = self.l1.update(x)
        d = np.asarray(x.boxes, np.float32).reshape(-1, 5)
        embs = x.embs
        raw, kal, conf = o[:, 4].astype(int), o[:, :4], o[:, 5]
        di = o[:, 7].astype(int)        # the detection BoT-SORT matched to each track (index into x.boxes)
        detb = kal.copy()
        for i in np.argsort(raw):
            j, emb = di[i], None
            if 0 <= j < len(d):
                detb[i] = d[j, :4]
                if embs is not None and len(embs) > j and np.linalg.norm(embs[j]) > 0:
                    emb = self._centred(embs[j] / np.linalg.norm(embs[j]))
            self.T.setdefault(int(raw[i]), []).append((x.t, kal[i].tolist(), emb))
            self.conf.setdefault(int(raw[i]), []).append(float(conf[i]))
        for r in raw:
            self.start.setdefault(int(r), x.t)
        self.frames.append((x.step, x.t, raw, kal, detb, conf))
        if self.every and x.t >= self.next_t - 1e-9 and (self._job is None or not self._job.is_alive()):
            self._refresh(x.t)
            # live, if updates ever get slow: leave at least three times their length between them
            self.next_t = x.t + (max(self.every, 3 * self.last_update_s) if self.background else self.every)
        show = np.array([not self._weak(int(r)) and (not self.hide_undecided or int(r) in self.ident) for r in raw], bool)
        ids = np.array([self._display(int(r)) for r in raw], int)
        settled = np.array([int(r) in self.ident and self.ready.get(int(r), 0) <= x.t for r in raw], bool)
        b = detb if self.det_boxes else kal
        q = self.id_confidence(raw, x.t)
        held = np.array([int(I) != self.ident.get(int(r), int(r)) for I, r in zip(ids, raw)], bool)
        q[held] = 1.0 - q[held]       # shown ID kept while the memory now prefers another: at most 1 - P(new one right)
        return Tracks(ids[show], b[show], conf[show], raw[show], settled[show], x.step, x.t, q[show])

    @staticmethod
    def _looks(Tv, ident):
        """per track: cosine of its last 10 looks to the rest of its identity (own), to the most alike other identity
        (other), and how many tracks its identity has"""
        last, total = {}, {}
        for t, it in Tv.items():
            E = [x[2] for x in it if x[2] is not None]
            if E:
                E = np.array(E, np.float64)
                last[t] = E[-10:].mean(0)
                total[t] = (E.sum(0), len(E))
        by = {}
        for t in total:
            by.setdefault(ident.get(t, t), []).append(t)
        sums = {I: (sum(total[t][0] for t in ts), sum(total[t][1] for t in ts)) for I, ts in by.items()}
        out = {}
        for t, v in last.items():
            I = ident.get(t, t)
            u = v / (np.linalg.norm(v) + 1e-9)
            s_, n_ = sums[I]
            rest = s_ - total[t][0]
            own = float(u @ (rest / (np.linalg.norm(rest) + 1e-9))) if n_ > total[t][1] else np.nan
            oth = [float(u @ (sv / (np.linalg.norm(sv) + 1e-9))) for J, (sv, _) in sums.items() if J != I]
            out[t] = (own, max(oth) if oth else np.nan, float(len(by[I])))
        return out

    def _display(self, r):
        """shown identity of track r: the latest decision, but a change is shown only after it held for switch_after
        updates in a row (1 = show every change at once)"""
        new = self.ident.get(r, r)
        st = self.shown.get(r)
        if st is None or self.switch_after <= 1:
            self.shown[r] = [new, new, self.n_refresh]
            return new
        if new == st[0]:
            st[1], st[2] = new, self.n_refresh
            return new
        if new != st[1]:
            st[1], st[2] = new, self.n_refresh
        if self.n_refresh - st[2] + 1 >= self.switch_after:
            st[0] = new
        return st[0]

    CONF_FEATS = ["decided", "joined", "p", "second", "ncand", "nhead", "age", "grouped", "ready", "raw_conf",
                  "look_own", "look_other", "look_margin", "id_tracks"]

    def conf_features(self, raw, t):
        """per track: the cues the ID confidence is computed from (see CONF_FEATS)"""
        rows = []
        for r in raw:
            r = int(r)
            inf = self.info.get(r)
            dec = r in self.ident and inf is not None
            p = inf["p"] if dec else 0.0
            joined = bool(inf["joined"]) if dec else False
            rows.append([float(dec), float(joined), p, inf["second"] if dec else 0.0, inf["ncand"] if dec else 0.0,
                         inf["nhead"] if dec else 0.0, t - self.start.get(r, t), float(r in self.grouped),
                         float(self.ready.get(r, 1e9) <= t), (p if joined else 1.0 - p) if dec else np.nan]
                        + self._look_feats(r))
        return np.array(rows, np.float64).reshape(-1, len(self.CONF_FEATS))

    def _look_feats(self, r):
        own, oth, n = self.looks.get(r, (np.nan, np.nan, np.nan))
        return [own, oth, own - oth if not (np.isnan(own) or np.isnan(oth)) else np.nan, n]

    def id_confidence(self, raw, t):
        if self.conf_model is None or not len(raw):
            return np.full(len(raw), np.nan)
        return self.conf_model.predict_proba(self.conf_features(raw, t))[:, 1]

    def finish(self):
        """call at the end of a stream: one last update on everything (history() then has the final labels)"""
        t = self.frames[-1][1] if self.frames else 0.0
        self._refresh(t, final=True)

    def history(self, delay=None):
        """per-frame output relabelled as known `delay` s later (None: as known at the end; call finish() first).
        The weak-track filter uses what is known at the end."""
        if not self.snaps or self.snaps[-1][0] != float("inf"):
            self.finish()
        times = [s[0] for s in self.snaps]
        out = []
        for step, t, raw, kal, detb, conf in self.frames:
            if delay is None:
                mp = self.snaps[-1][1]
            else:
                k = int(np.searchsorted(times, t + delay - 1e-9))
                mp = self.snaps[min(k, len(self.snaps) - 1)][1]
            show = np.array([not self._weak(int(r)) for r in raw], bool)
            ids = np.array([mp.get(int(r), int(r)) for r in raw], int)
            b = detb if self.det_boxes else kal
            out.append(Tracks(ids[show], b[show], conf[show], raw[show], np.ones(int(show.sum()), bool), step, t))
        return out


class Scores:
    """the detector scores of one track as count and sum. They were kept as a list that grew
    as long as the track was seen, and its mean was taken again at every step"""
    __slots__ = ("n", "s")

    def __init__(self):
        self.n, self.s = 0, 0.0

    def append(self, v):
        self.n += 1
        self.s += v

    def __len__(self):
        return self.n

    def mean(self):
        return self.s / self.n if self.n else float("nan")


@register("groups")
class GroupTracker(BaseTracker):
    """BoT-SORT for frame-to-frame tracking, then identities by grouping all track pieces
    seen so far (groups.py): a learned same-player probability for every pair of pieces never on screen together, and
    average-linkage grouping with stable names, redone every `every` seconds. Recognition uses `looks` (a second
    appearance model, DINOv2 fine-tuned on Studio avatars) when the pipeline provides them, else `embs`.
    id_conf without id_conf_model is the mean same-player probability between the track and the rest of its group
    (alone: 1 - the best probability to any other group), not calibrated; with id_conf_model (as in the starfish_plus
    configs) a calibrated probability that the shown ID is right. With decision "cc", thr is not used (groups_cc.PRM
    "bias" plays its role). background=True (live use) regroups in a thread, so live labels depend on machine speed (the
    final labels of history() only slightly, through name carry-over)."""
    needs = ("embs", "warp", "looks")
    # soft: tracks on screen together for more steps are never one character (groups_cc.PRM["soft"] counted the steps still
    # in memory, here every step counts). nested: a second box of an ID is left out when this share of the smaller one is
    # covered. hyst: how much a pair of tracks that had the same ID so far is preferred in the live regroupings (log-odds).
    # seen: how much more the tracks on screen count when an ID is given to one of several groups. again: a new track that
    # resembled nobody at its third look is compared again at every further look, not only at the next regrouping. hyst,
    # seen and again were chosen on 15 labeled recordings the pair model never saw
    # Off in here, on in the 120 fps config (starfish_plus_120): as_shown: a regrouping starts from the IDs that
    # were on screen, and seen counts only for tracks that show an ID. own, own_rel, give, swap: see
    # pairs.PairBank. early: evidence needed to give a known ID at the first, second, third look (a guess: it gives way to
    # the owner who was missed for at most 10 steps)
    EXCLUSIVE = dict(soft=10, nested=0.5, hyst=0.5, seen=5.0, again=True,
                     as_shown=False, own=0.0, own_rel=0.0, give=None, swap=False, early=None)

    def __init__(self, pair_model, thr=0.1, botsort=None, fps=30, every=1.0, weak_filter=None, centre=True,
                 centre_min=20, detector_boxes=True, background=False, hide_undecided=True, memory_s=600.0,
                 max_tracks=300, max_samples=900, looks_from="looks", id_conf_model=None, decision="average",
                 attach=False, attach_at=3, twins=None, history_s=None, forget_short=None, exclusive=None, **cfg):
        # exclusive: one shown ID, one box. When two
        # tracks on screen have the same identity, the one that showed it last keeps it and the other goes on with its
        # earlier ID or gets a temp number (or is left out when it is a second box on the same body). A new track is compared
        # with everybody on screen, not only with those known at the last regrouping, and the regrouping remembers its
        # pairs (pairs.py), so it takes a fifth of the time. Decision "cc" only. None/False: off (as before); a dict (may
        # be empty) of EXCLUSIVE overrides: on.
        ex = exclusive if isinstance(exclusive, dict) else ({} if exclusive else None)
        if ex is not None and decision != "cc":
            raise ValueError('"exclusive" needs decision "cc"')
        if ex is not None and set(ex) - set(self.EXCLUSIVE):
            raise ValueError(f"unknown exclusive settings {sorted(set(ex) - set(self.EXCLUSIVE))}")
        self.excl = None if ex is None else dict(self.EXCLUSIVE, **ex)
        # forget_short: when more than max_tracks pieces are remembered, pieces shorter than min_s that ended more than
        # grace_s ago are forgotten first (oldest first), before the oldest-first rule. In long crowded scenes flickers
        # on background shapes otherwise push real characters out of memory. None/False: off; a dict of
        # {"min_s", "grace_s"} (may be empty): on.
        fs = forget_short if isinstance(forget_short, dict) else ({} if forget_short else None)
        self.forget_short = None if fs is None else (float(fs.get("min_s", 1.0)), float(fs.get("grace_s", 5.0)))
        super().__init__(**cfg)
        # history_s: keep per-frame output and label snapshots only this many seconds back (live use without a final
        # relabelling; memory stays flat). None: keep everything (history() then covers the whole run).
        self.history_s = history_s
        # twins: identical avatars seen together are marked temp and left
        # out of the identity memory (twins.py). None/False: off; a dict (may be empty) of twins.DEFAULT overrides: on.
        self.twin_cfg = twins if isinstance(twins, dict) else ({} if twins else None)
        self.decision = decision          # "average" (groups.regroup) or "cc" (groups_cc)
        # attach ("cc" decision only): between full regroupings, a
        # new piece is decided on its own as soon as it has `attach_at` looks, against the groups of the last
        # regrouping (cc score summed per group; joins the best group if positive, else stays hidden). The next full
        # regrouping overrides it. Final labels are unchanged.
        self.attach, self.attach_at = bool(attach) and decision == "cc", int(attach_at)
        self.looks_from = looks_from      # "looks" (second model; frames without looks add none) or "embs"
        self.conf_model = None            # calibrated ID confidence
        if id_conf_model:
            with open(id_conf_model, "rb") as f:
                self.conf_model = pickle.load(f)["model"]
        with open(pair_model, "rb") as f:
            z = pickle.load(f)
        self.model = z["model"]
        self.thr = thr if thr is not None else z["thr"]
        self.bs_cfg, self.fps, self.every = botsort or {}, fps, every
        self.weak, self.centre, self.centre_min = weak_filter, centre, centre_min
        self.det_boxes, self.background, self.hide_undecided = detector_boxes, background, hide_undecided
        self.memory_s, self.max_tracks, self.max_samples = memory_s, int(max_tracks), int(max_samples)
        self._job = None
        if self.excl is not None:
            from . import pairs
            pairs.warm_up()
        self.reset()

    def reset(self):
        from . import groups as G
        if self._job is not None:
            self._job.join()
        self._job = None
        self.l1 = self._make_l1()
        self.T, self.conf, self.frozen = {}, {}, {}
        self.old = deque()       # (time, track) of the forgotten tracks, for history_s
        self.esum, self.en = None, 0
        self.names, self.qual = {}, {}
        if self.decision == "cc":
            from . import groups_cc
            self.cache = groups_cc.SoftCache()
        else:
            self.cache = G.PairCache()
        self.snaps, self.frames = [], []
        self.next_t, self.last_update_s = self.every, 0.0
        self.state = None        # attach: pieces / scene quantile / names of the last regrouping
        self.prov = {}           # attach: provisional names of pieces decided since then (guarded by _lock)
        import threading
        self._lock = threading.Lock()
        self._error = None       # an exception of the background regrouping, raised on the next update
        self.tried = {}          # attach: raw id -> look count at its attach attempt
        self.fit = {}            # attach: raw id -> evidence of the provisional name it got
        self.fresh = {}          # early: raw id -> (ID, when, evidence) of the tracks shown in their very first step
        self.guess = set()       # early: tracks that got their ID at the first or second look, not yet looked at by a regrouping
        from . import twins as TW
        self.twin = TW.TwinFinder(**self.twin_cfg) if self.twin_cfg is not None else None
        self.twin_tried = set()  # twins: new pieces already checked against the known twin looks
        self.near = self.bank = None
        if self.excl is not None:
            from . import pairs
            ex = self.excl
            self.near = pairs.Near()                     # who was on screen with whom
            self.bank = pairs.PairBank(self.model, self.fps, ex["soft"], ex["hyst"], ex["seen"], ex["own"], ex["own_rel"],
                                       ex["give"], ex["swap"])
        self.touched = set()     # tracks seen since the last regrouping began
        self.held = {}           # track -> (the ID it showed last, when)
        self.n_shown = 0         # steps with something to show, the clock of self.held
        self.lost = {}           # track -> the ID it had to leave to another box, until the next regrouping
        self.lost_of = None      # the names (of one regrouping) self.lost belongs to
        self.counts = dict(other=0, dropped=0)   # live view: boxes shown with another ID than theirs, second boxes left out

    def _make_l1(self):
        """the frame-to-frame layer; rblx_track.fast overrides it to feed in matches made elsewhere"""
        return BotSortLayer(**self.bs_cfg)

    def _weak(self, tid):
        if not self.weak:
            return False
        c = self.conf.get(tid)
        return bool(c) and len(c) < self.weak["min_steps"] and self._mean_conf(c) < self.weak["min_conf"]

    @staticmethod
    def _mean_conf(c):
        return c.mean() if isinstance(c, Scores) else float(np.mean(c))

    def _attach_exclusive(self, r, names, prov, bar=None, busy=(), it=None):
        """_attach_one with what was really seen on screen: the steps together with everybody are counted up to this very
        step. (_attach_one compares with the pieces as they were at the last regrouping. A track that began after it had
        no shared step with anybody, so it could take the ID of the player standing beside it: half of all shared IDs.)
        bar: also decide on a piece with one or two looks, when the evidence is at least this and nobody in busy has the name.
        it: the entries of a track that is not remembered yet"""
        from . import groups as G
        from . import groups_cc as GC
        from . import pairs
        st, it = self.state, it or self.T.get(r)
        if not it:
            return None
        pc = G.Piece(r, it, self.fps)
        if not pc.ok:
            E = [x[2] for x in it if x[2] is not None]
            if bar is None or not st or not E:
                return None
            pc.S = np.asarray(E, np.float32)
            pc.mean = G.unit(pc.S.mean(0))
        if not st:                                 # nobody is known yet
            return r
        V, index, PR = st["V"], st["index"], GC.PRM
        use, pen, never = np.ones(len(V["n"]), bool), np.zeros(len(V["n"])), set()
        for u, n in self.near.d.get(r, {}).items():
            i, hard = index.get(u), n > self.excl["soft"]
            if hard:
                nm = names.get(u, prov.get(u))
                if nm is not None:
                    never.add(nm)                  # names this track cannot have
            if i is not None:
                use[i] = not hard
                pen[i] = PR["pen"]
        if r in index:
            use[index[r]] = False
        ii = np.nonzero(use)[0]
        if not len(ii):
            return r
        nx = len(pc.S)
        S = pc.S.astype(np.float32)
        sims = (V["S"] @ S.T)[ii]                  # (pieces, looks, looks of the new one); V["S"][ii] first copied all looks
        ok = (np.arange(G.NS)[None] < V["ns"][ii][:, None])[:, :, None] & np.ones((1, 1, nx), bool)
        top3 = np.sort(np.where(ok, sims, -np.inf).reshape(len(ii), -1), axis=1)[:, -3:].mean(1)
        smean = np.where(ok, sims, 0).reshape(len(ii), -1).sum(1) / ok.reshape(len(ii), -1).sum(1)
        cm = V["mean"][ii] @ pc.mean.astype(np.float32)
        a = pc.s <= V["s"][ii]                     # the new one began first (only when it stayed undecided for long)
        first, last = np.asarray(pc.first, np.float64)[None], np.asarray(pc.last, np.float64)[None]
        F = pairs.pair_columns(cm, top3, smean, np.where(a, pc.e, V["e"][ii]), np.where(a, V["s"][ii], pc.s),
                               np.where(a[:, None], last, V["last"][ii]), np.where(a[:, None], V["first"][ii], first),
                               np.where(a, pc.n, V["n"][ii]), np.where(a, V["n"][ii], pc.n))
        c = np.clip(self.bank.score(pairs.with_q(F, st["q"])), 1e-4, 1 - 1e-4)
        s = np.log(c / (1 - c)) - PR["bias"] - pen[ii]
        tot = {}
        for nm, v in zip(V["name"][ii].tolist(), (pc.n / 30.0) ** PR["alpha"] * (V["n"][ii] / 30.0) ** PR["alpha"] * s):
            tot[nm] = tot.get(nm, 0.0) + v
        best = max(((v, k) for k, v in tot.items() if v > max(bar or 0.0, 0.0) and k not in never), default=None)
        if best is None or best[1] in busy:        # looks most like somebody in view: his second box or a look-alike. The second
            return r                               # best name would be a guess, the third look decides
        self.fit[r] = best[0]
        return best[1]

    def _unique(self, raw, ids, boxes, first, other=None):
        """one ID, one box. ids: the identities of the tracks raw, shown at the same step; first(track, name): sort key, the
        track with the largest one keeps a name that several have. A box that lies in or on that one is a second box of
        the same character and is left out. Any other gets other(track) if that ID is free, else a temp number. Returns
        (ids, boxes to show, the ones that did not get their identity)"""
        show, own = np.ones(len(ids), bool), np.zeros(len(ids), bool)
        used = set(ids.tolist())
        if len(used) == len(ids):
            return ids, show, own
        ids, by = ids.copy(), {}
        for k, i in enumerate(ids.tolist()):
            by.setdefault(i, []).append(k)
        for nm, ks in by.items():
            if len(ks) < 2:
                continue
            ks.sort(key=lambda k: first(int(raw[k]), nm), reverse=True)
            kept = [ks[0]]
            for k in ks[1:]:
                b, B = boxes[k], boxes[kept]
                w = np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0])
                h = np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1])
                area = np.minimum((b[2] - b[0]) * (b[3] - b[1]), (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))
                if (np.clip(w, 0, None) * np.clip(h, 0, None) >= self.excl["nested"] * np.maximum(area, 1e-6)).any():
                    show[k] = False
                else:
                    ids[k], own[k] = self._spare(int(raw[k]), used, other), True
                    kept.append(k)
        return ids, show, own

    @staticmethod
    def _spare(r, used, other=None):
        """an ID for track r while its own is on another box: other(r) if nobody has it, else its temp number"""
        from .core import TEMP_BASE
        i = other(r) if other is not None else None
        if i is None or i in used:
            i = TEMP_BASE + r
        used.add(i)
        return i

    def _unique_now(self, raw, ids, boxes, names):
        """_unique for the live view. Who showed the ID last keeps it, else the longer track (labeled recordings: right in
        75% of the cases; the longer track alone 69%). The other one goes on with the ID it showed before, or gets a temp
        number, and does not get the disputed ID before the next regrouping (another dict of names) has looked at the
        two: nothing flickers while one of them is missed for a step"""
        if names is not self.lost_of:
            self.lost, self.lost_of = {}, names
        self.n_shown += 1

        def other(r):
            return self.held[r][0] if r in self.held else None

        self.guess -= names.keys()
        early = self.excl["early"]

        def first(r, nm):                          # a guess gives way to the owner who was missed for a moment (10 steps)
            i, step = self.held.get(r, (None, 0))
            own = r not in self.guess and i == nm and self.n_shown - step <= 10
            return own, step if i == nm else 0, len(self.T.get(r, ())), self.fit.get(r, 0.0) if early else 0.0, -r
        gone = np.array([self.lost.get(int(r)) == int(i) for r, i in zip(raw, ids)], bool)
        if gone.any():
            ids, used = ids.copy(), set(ids.tolist())
            for k in np.nonzero(gone)[0]:
                ids[k] = self._spare(int(raw[k]), used, other)
        out, show, own = self._unique(raw, ids, boxes, first, other)
        for k in np.nonzero(own)[0]:
            self.lost[int(raw[k])] = int(ids[k])
        for r, i in zip(raw[show].tolist(), out[show].tolist()):
            self.held[r] = (i, self.n_shown)
        own |= gone
        self.counts["other"] += int((own & show).sum())
        self.counts["dropped"] += int((~show).sum())
        return out, show, own

    def _shown_now(self, now):
        """{track: ID} of the tracks that had a box with an ID in the last step with any"""
        return {r: i for r, (i, step) in self.held.items() if step == self.n_shown and r in self.T and self.T[r][-1][0] >= now - 0.1}

    def _attach_one(self, r):
        """attach option: the group a new piece joins (its own id if none), from the last regrouping's pieces"""
        from . import groups as G
        from . import groups_cc as GC
        st = self.state
        it = self.T.get(r)
        if st is None or not it or not st["P"]:
            return None
        pc = G.Piece(r, it, self.fps)
        if not pc.ok:
            return None
        if "_vec" not in st:                       # stacked arrays, built once per regrouping
            P = st["P"]
            S = np.zeros((len(P), G.NS, P[0].mean.shape[0]), np.float32)
            m = np.zeros((len(P), G.NS), bool)
            for i, p in enumerate(P):
                S[i, :len(p.S)] = p.S
                m[i, :len(p.S)] = True
            st["_vec"] = dict(S=S, m=m, mean=np.array([p.mean for p in P], np.float32),
                              s=np.array([p.s for p in P]), e=np.array([p.e for p in P]),
                              first=np.array([p.first for p in P], np.float64),
                              last=np.array([p.last for p in P], np.float64), n=np.array([p.n for p in P]),
                              tid=np.array([p.tid for p in P]),
                              name=np.array([st["names"].get(p.tid, p.tid) for p in P]))
        V, PR = st["_vec"], GC.PRM
        keep = V["tid"] != r
        tov = (pc.s <= V["e"]) & (V["s"] <= pc.e) & keep
        nov = np.zeros(len(keep), int)
        for i in np.nonzero(tov)[0]:
            nov[i] = len(pc.steps & st["P"][i].steps)
        hard = nov > PR["soft"]                    # on screen together too long: never the same player
        use = keep & ~hard
        hard_names = set(V["name"][hard & keep].tolist())
        if not use.any():
            return r
        ii = np.nonzero(use)[0]
        # pair features as groups.base_feats + assemble, for all pieces at once (a = the piece that starts first)
        sims = np.einsum("nkd,jd->nkj", V["S"][ii], pc.S.astype(np.float32))
        mk = V["m"][ii][:, :, None] & np.ones((1, 1, len(pc.S)), bool)
        top3 = np.sort(np.where(mk, sims, -np.inf).reshape(len(ii), -1), axis=1)[:, -3:].mean(1)
        smean = np.where(mk, sims, 0).reshape(len(ii), -1).sum(1) / mk.reshape(len(ii), -1).sum(1)
        cm = V["mean"][ii] @ pc.mean.astype(np.float32)
        a_is_pc = pc.s <= V["s"][ii]
        a_e = np.where(a_is_pc, pc.e, V["e"][ii])
        b_s = np.where(a_is_pc, V["s"][ii], pc.s)
        a_last = np.where(a_is_pc[:, None], np.asarray(pc.last, np.float64)[None], V["last"][ii])
        b_first = np.where(a_is_pc[:, None], V["first"][ii], np.asarray(pc.first, np.float64)[None])
        a_n = np.where(a_is_pc, pc.n, V["n"][ii])
        b_n = np.where(a_is_pc, V["n"][ii], pc.n)
        gap = np.maximum(b_s - a_e, 0.0)
        h = np.maximum(a_last[:, 3] - a_last[:, 1], 1.0)
        c0 = np.c_[(a_last[:, 0] + a_last[:, 2]) / 2, (a_last[:, 1] + a_last[:, 3]) / 2]
        c1 = np.c_[(b_first[:, 0] + b_first[:, 2]) / 2, (b_first[:, 1] + b_first[:, 3]) / 2]
        ldist = np.log1p(np.minimum(np.linalg.norm(c1 - c0, axis=1) / h, 50))
        lsize = np.abs(np.log(np.maximum(b_first[:, 3] - b_first[:, 1], 1.0) / h))
        q = st["q"]
        F = np.c_[cm, top3, smean, np.full(len(ii), q), cm - q, top3 - q, np.log(gap + 0.03), ldist, lsize,
                  np.log(a_n), np.log(b_n)].astype(np.float32)
        c = np.clip(self.model.predict_proba(F)[:, 1], 1e-4, 1 - 1e-4)
        s = np.log(c / (1 - c)) - PR["bias"] - np.where(nov[ii] > 0, PR["pen"], 0.0)
        contrib = (pc.n / 30.0) ** PR["alpha"] * (V["n"][ii] / 30.0) ** PR["alpha"] * s
        tot = {}
        for nm, v in zip(V["name"][ii].tolist(), contrib):
            tot[nm] = tot.get(nm, 0.0) + v
        best = [(v, k) for k, v in tot.items() if k not in hard_names and v > 0]
        return max(best)[1] if best else r

    def _centred(self, e, count=True):
        e = np.asarray(e, np.float64)
        e = e / (np.linalg.norm(e) + 1e-9)
        if not self.centre:
            return e.astype(np.float32)
        if count:
            self.esum = e.copy() if self.esum is None else self.esum + e
            self.en += 1
        v = e - self.esum / self.en if self.en >= self.centre_min else e
        return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)

    def _refresh(self, now, final=False):
        from . import groups as G
        gone = []
        for t, it in list(self.T.items()):
            if self.memory_s and it[-1][0] < now - self.memory_s:
                gone.append(t)
        strong = [t for t in self.T if not self._weak(t) and t not in gone]
        if len(strong) > self.max_tracks and self.forget_short:
            min_s, grace_s = self.forget_short
            short = [t for t in strong if len(self.T[t]) < min_s * self.fps and self.T[t][-1][0] < now - grace_s]
            drop = sorted(short, key=lambda t: self.T[t][-1][0])[:len(strong) - self.max_tracks]
            gone += drop
            drop = set(drop)
            strong = [t for t in strong if t not in drop]
        if len(strong) > self.max_tracks:
            gone += sorted(strong, key=lambda t: self.T[t][-1][0])[:len(strong) - self.max_tracks]
        for t in gone:
            self.frozen[t] = self.names.get(t, t)
            if self.history_s:
                self.old.append((now, t))
            del self.T[t]
            if self.near is not None:
                self.near.forget(t)
                self.touched.discard(t)
                self.held.pop(t, None)
        if gone:
            self.cache.forget(gone)
        # live (history_s): a forgotten track that no kept frame shows any more needs no name either. They were kept for
        # good, and every label snapshot held a copy of them all: 1 to 3 GB after ten hours
        while self.old and self.old[0][0] < now - self.history_s - 15.0:
            t = self.old.popleft()[1]
            for d in (self.frozen, self.conf, self.tried, self.fit):
                d.pop(t, None)
            self.twin_tried.discard(t)
            self.guess.discard(t)
        if self.near is not None:                  # weak tracks that ended do not count for anybody any more
            for t in [t for t in self.near.d if self._weak(t) and self.T[t][-1][0] < now - 5.0]:
                self.near.forget(t)
        for t, it in list(self.T.items()):
            if len(it) > self.max_samples:
                self.T[t] = _thin(it, self.max_samples)
        Tv = {t: list(it) for t, it in self.T.items() if not self._weak(t)}
        seen = taken = None
        if self.near is not None:                  # a copy for the thread: the frame loop goes on counting
            seen = {t: [(u, n) for u, n in self.near.d.get(t, {}).items() if u in Tv] for t in self.touched if t in Tv}
            self.touched, taken = set(), set(self.frozen.values())
        prev = dict(self.names)
        from .core import TEMP_BASE
        with self._lock:
            prov = dict(self.prov)
        for t, nm in prov.items():                  # attach: provisional names count for name stability
            if nm < TEMP_BASE:                       # (a provisional temp name never passes to a group)
                prev.setdefault(t, nm)
        shown = None
        if self.near is not None and self.excl["as_shown"]:
            shown = {t: nm for t, nm in self._shown_now(now).items() if nm < TEMP_BASE}
            prev.update(shown)                       # what the user saw counts, not what the track was called inside

        def work():
            try:
                _work()
            except BaseException as e:            # noqa: BLE001  (shown on the main thread, not lost in the thread)
                self._error = e

        def _work():
            import time
            from .core import TEMP_BASE
            t0 = time.perf_counter()
            temp = self.twin.update(Tv) & set(Tv) if self.twin is not None else set()
            Tg = {t: it for t, it in Tv.items() if t not in temp} if temp else Tv
            if self.decision == "cc":
                from . import groups_cc
                st = {} if self.attach else None
                if self.bank is not None:
                    names, qual = self.bank.regroup(Tg, seen, prev, taken, keep=st, steady=not final, shown=shown)
                else:
                    names, qual = groups_cc.regroup(Tg, self.model, self.thr, self.cache, prev, self.fps, keep=st)
            else:
                st = None
                names, qual = G.regroup(Tg, self.model, self.thr, self.cache, prev, self.fps)
            names.update({t: TEMP_BASE + t for t in temp})
            names.update(self.frozen)
            self.names, self.qual = names, qual
            self.state = st or None
            with self._lock:
                self.prov = {t: v for t, v in self.prov.items() if t not in names}
            with self._lock:
                self.snaps.append((now if not final else float("inf"), names))
            self.last_update_s = time.perf_counter() - t0

        if self.background and not final:
            import threading
            self._job = threading.Thread(target=work, daemon=True)
            self._job.start()
        else:
            if self._job is not None:
                self._job.join()
            work()

    def update(self, x: FrameInput) -> Tracks:
        if self._error is not None:
            err, self._error = self._error, None
            raise RuntimeError("the background regrouping failed") from err
        o = self.l1.update(x)
        d = np.asarray(x.boxes, np.float32).reshape(-1, 5)
        looks = x.looks if self.looks_from == "looks" else x.embs
        o, glimpse = o[o[:, 6] != 1], o[o[:, 6] == 1]      # tracks in their very first step (botsort.py, first)
        raw, kal, conf = o[:, 4].astype(int), o[:, :4], o[:, 5]
        di = o[:, 7].astype(int)        # the detection BoT-SORT matched to each track (index into x.boxes); the
        detb = kal.copy()               # best-overlap match used before could give two overlapping tracks one sample
        for i in np.argsort(raw):
            look, j = None, di[i]
            if 0 <= j < len(d):
                detb[i] = d[j, :4]
                if looks is not None and len(looks) > j and np.linalg.norm(looks[j]) > 0:
                    look = self._centred(looks[j])
            self.T.setdefault(int(raw[i]), []).append((x.t, kal[i].tolist(), look))
            r = int(raw[i])
            if r not in self.conf:
                self.conf[r] = Scores()
            self.conf[r].append(float(conf[i]))
        if self.near is not None and len(raw):
            self.near.add(raw)
            self.touched.update(raw.tolist())
        self.frames.append((x.step, x.t, raw, kal, detb, conf))
        if self.history_s and self.frames[0][1] < x.t - self.history_s - 10.0:     # trimmed every 10 s
            cut = x.t - self.history_s
            self.frames = [f for f in self.frames if f[1] >= cut]
            with self._lock:
                old = [sn for sn in self.snaps if sn[0] < cut]
                self.snaps = old[-1:] + [sn for sn in self.snaps if sn[0] >= cut]
        if self.every and x.t >= self.next_t - 1e-9 and (self._job is None or not self._job.is_alive()):
            self._refresh(x.t)
            self.next_t = x.t + (max(self.every, 3 * self.last_update_s) if self.background else self.every)
        names = base = self.names                          # read once: the thread may bring new ones at any moment
        if self.fresh:                                     # recognized at the first glimpse and still there
            with self._lock:
                for r in raw.tolist():
                    if r in self.fresh:
                        nm, step, self.fit[r] = self.fresh[r]
                        self.held[r] = (nm, step)
                        if r not in names:
                            self.prov[r] = nm
                            self.guess.add(r)
            self.fresh = {}
        if self.twin is not None and self.twin.protos:      # a new piece with a known twin look: temp at once
            from .core import TEMP_BASE
            for r in raw:
                r = int(r)
                if r in names or r in self.twin_tried or self._weak(r):
                    continue
                if sum(1 for e in self.T[r] if e[2] is not None) >= self.twin.prm["member_min_looks"]:
                    self.twin_tried.add(r)
                    if self.twin.matches(self.T[r]):
                        with self._lock:
                            self.prov[r] = TEMP_BASE + r
        busy = set()
        if self.attach:
            again = self.excl is not None and self.excl["again"]
            early = (self.excl["early"] if self.excl is not None else None) or ()
            with self._lock:
                prov = dict(self.prov)
            if early:                                      # the IDs of everybody on screen
                busy = {names.get(r, prov.get(r)) for r in raw.tolist()} | {self.held[r][0] for r in raw.tolist() if r in self.held}
            for r in raw:
                r = int(r)
                last = self.tried.get(r, 0)
                if r in names or r in prov or self._weak(r) or (last >= self.attach_at and not again):
                    continue
                nl = sum(1 for e in self.T[r] if e[2] is not None)
                bar = early[nl] if 0 < nl < min(len(early), self.attach_at) else None
                if (nl >= self.attach_at or bar is not None) and nl > last:
                    self.tried[r] = nl
                    if self.near is None:
                        nm = self._attach_one(r)
                    else:
                        nm = self._attach_exclusive(r, names, prov, bar, busy if bar is not None else ())
                        if (again or bar is not None) and nm == r:
                            nm = None                      # nobody known: ask again at the next look
                        if nm is not None:
                            prov[r] = nm                   # the next new track of this step must know it
                            busy.add(nm)
                            if bar is not None:
                                self.guess.add(r)
                    if nm is not None:
                        with self._lock:
                            self.prov[r] = nm
            with self._lock:
                prov = dict(self.prov)
            if prov:
                names = dict(names)
                for r, nm in prov.items():
                    if r not in names and nm != r:
                        names[r] = nm
        show = np.array([not self._weak(int(r)) and (not self.hide_undecided or int(r) in names) for r in raw], bool)
        ids = np.array([names.get(int(r), int(r)) for r in raw], int)
        settled = np.array([int(r) in (base if self.excl is not None and self.excl["early"] else names) for r in raw], bool)
        own = np.zeros(len(raw), bool)
        wait = ~show & np.array([not self._weak(int(r)) for r in raw], bool)       # somebody is there, but who?
        if self.near is not None and show.any():
            k = np.nonzero(show)[0]
            ids[k], keep, own[k] = self._unique_now(raw[k], ids[k], detb[k], base)
            show[k[~keep]] = False
            settled &= ~own
        if self.conf_model is not None and len(raw):
            q = self.conf_model.predict_proba(self.conf_features(raw, x.t))[:, 1]
        else:
            q = np.array([self._conf_of(int(r)) for r in raw], np.float64)
        if len(ids):
            from .core import TEMP_BASE
            q[(ids >= TEMP_BASE) | own] = np.nan            # temp: no remembered identity to be right or wrong about
        b = detb if self.det_boxes else kal
        out = Tracks(ids[show], b[show], conf[show], raw[show], settled[show], x.step, x.t, q[show],
                     waiting=np.c_[b[wait], conf[wait], raw[wait]].reshape(-1, 6))
        return self._glimpsed(out, glimpse, d, looks, names, busy) if len(glimpse) else out

    def _glimpsed(self, out, rows, d, looks, names, busy):
        """tracks in their very first step: whoever is clearly recognized is shown at once, if nobody on screen has that ID. The
        glimpse is not remembered (people come into view cut off or half hidden) and half of these tracks end right here"""
        early, found = self.excl["early"] if self.attach and self.excl is not None else None, []
        for k, row in enumerate(rows):
            r, j = int(row[4]), int(row[7])
            if not early or looks is None or not 0 <= j < min(len(d), len(looks)) or not np.linalg.norm(looks[j]) > 0:
                continue
            nm = self._attach_exclusive(r, names, {}, early[0], busy, [(out.t, row[:4].tolist(), self._centred(looks[j], count=False))])
            if nm is not None and nm != r:
                found.append((self.fit.pop(r), -k, nm))
        used, at = set(out.ids.tolist()), {}
        for v, k, nm in sorted(found, reverse=True):       # two with one name: the clearer one
            if nm not in used:
                used.add(nm)
                at[-k] = (nm, v)
        b = np.array([d[int(x[7]), :4] if self.det_boxes and 0 <= int(x[7]) < len(d) else x[:4] for x in rows], np.float64)
        show = np.array([k in at for k in range(len(rows))])
        if show.any() and not len(out):
            self.n_shown += 1
        self.fresh = {int(rows[k, 4]): (nm, self.n_shown, v) for k, (nm, v) in at.items()}
        w = np.c_[b, rows[:, 5], rows[:, 4]][~show]
        return Tracks(np.r_[out.ids, [at[k][0] for k in sorted(at)]].astype(np.int64), np.r_[out.boxes, b[show]], np.r_[out.conf, rows[show, 5]],
                      np.r_[out.raw, rows[show, 4]].astype(np.int64), np.r_[out.settled, np.zeros(show.sum(), bool)].astype(bool), out.step, out.t,
                      np.r_[out.id_conf, np.full(show.sum(), np.nan)], waiting=np.r_[out.waiting, w])

    CONF_FEATS = ["inside", "other", "alone", "group_pieces", "age", "piece_s", "raw_conf", "grouped"]

    def conf_features(self, raw, t):
        size = {}
        for v in self.names.values():
            size[v] = size.get(v, 0) + 1
        rows = []
        for r in raw:
            r = int(r)
            inside, other = self.qual.get(r, (np.nan, np.nan))
            it = self.T.get(r, [])
            c = self.conf.get(r)
            rows.append([inside, other, float(np.isnan(inside)), float(size.get(self.names.get(r, r), 0)),
                         t - it[0][0] if it else 0.0, it[-1][0] - it[0][0] if it else 0.0,
                         self._mean_conf(c) if c else 0.0, float(r in self.names)])
        return np.array(rows, np.float64).reshape(-1, len(self.CONF_FEATS))

    def _conf_of(self, r):
        inside, other = self.qual.get(r, (np.nan, np.nan))
        if np.isnan(other):
            return np.nan
        return float(inside) if not np.isnan(inside) else float(1.0 - other)

    def finish(self):
        t = self.frames[-1][1] if self.frames else 0.0
        self._refresh(t, final=True)

    def history(self, delay=None):
        if not self.snaps or self.snaps[-1][0] != float("inf"):
            self.finish()
        times = [s[0] for s in self.snaps]
        out = []
        for step, t, raw, kal, detb, conf in self.frames:
            mp = self.snaps[-1][1] if delay is None else \
                self.snaps[min(int(np.searchsorted(times, t + delay - 1e-9)), len(self.snaps) - 1)][1]
            show = np.array([not self._weak(int(r)) for r in raw], bool)
            ids = np.array([mp.get(int(r), int(r)) for r in raw], int)
            if self.near is not None and show.any():
                k = np.nonzero(show)[0]
                ids[k], keep, _ = self._unique(raw[k], ids[k], detb[k], lambda r, nm: (len(self.conf.get(r, ())), -r))
                show[k[~keep]] = False
            b = detb if self.det_boxes else kal
            out.append(Tracks(ids[show], b[show], conf[show], raw[show], np.ones(int(show.sum()), bool), step, t))
        return out