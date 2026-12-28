# This script was written by Claude Fable 5.2.
"""FastPipeline: Starfish+ at 120 frames a second.

    from rblx_track.fast import FastPipeline
    pipe = FastPipeline()                       # configs\\starfish_plus_120.json
    pipe.warmup((1440, 2560, 4))                # optional: record the GPU graphs before the first live frame
    tracks = pipe(frame, t=seconds)             # one frame (BGR or BGRA uint8), in order; a rblx_track.core.Tracks
    pipe.close()

What runs on EVERY frame, in this process: upload and the detector (GPU, one recorded call).
Two ways to run the rest, chosen by the config's "match_rate":
  match_rate 30 (two-rate mode): 30 times a second the frame also gets the appearance model, the camera estimate,
    BoT-SORT and the look model, and is the identity layer's sample: exactly what the tracker was tuned on, so its
    decisions are those of today's tracker. The frames in between are linked to the last matched frame by box
    overlap, so every frame has fresh boxes with the ids carried along.
  match_rate null: the appearance model, the camera estimate and BoT-SORT run on every frame (frame-counted settings
    scaled to the rate); the look model and the identity samples stay at id_rate (30) a second.
The identity layer lives in its own process; its newest labels (raw track -> identity) are applied to every frame.
Nothing in the frame loop waits for it.

sync=True puts the identity layer inside the loop with its regrouping done on the spot: repeatable, for tests.
history=True keeps everything for history() (final labels); live use leaves it off so memory stays flat."""
from __future__ import annotations

import time

import numpy as np

from ..core import Tracks, load_config
from .camera import jumped, make_camera
from .gpu import GpuFrontend

PARTS = ("start", "camera", "detect", "embed", "match", "labels")


def engine_paths(cfg, icfg):
    """the config's engine settings with model paths made absolute (relative ones are taken from the repository
    folder). The three default engines are built for this GPU on first use, with the same builders as
    TrackerPipeline (once, a few minutes). An engine named in the config must already exist."""
    from pathlib import Path
    from . import gpu
    from .. import components as C
    eng = dict(cfg.get("engines") or {})
    for k in ("detector", "reid", "look"):
        if isinstance(eng.get(k), str) and not Path(eng[k]).is_absolute():
            eng[k] = str(C.REPO / eng[k])
    det = eng.setdefault("detector", gpu.DET_ENGINE)
    reid = eng.setdefault("reid", gpu.REID_ENGINE)
    look = eng.setdefault("look", gpu.LOOK_ENGINE)
    if det == gpu.DET_ENGINE and not Path(det).exists():
        h, w = (icfg.get("pipeline") or {}).get("detector", {}).get("engine_imgsz", (864, 1536))
        C.export_engine(C.DEFAULT_DETECTOR, (h, w), Path(det).parent)
    if reid == gpu.REID_ENGINE and not Path(reid).exists():
        C.TrtReID(engine_dir=Path(reid).parent)
    if look == gpu.LOOK_ENGINE and not Path(look).exists():
        le = (icfg.get("pipeline") or {}).get("look_encoder") or {}
        C.DinoLooks(le.get("checkpoint", "models/tracking/rblx-looks.pt"), engine=look)
    for k in ("detector", "reid", "look"):
        if eng.get(k) and not Path(eng[k]).exists():
            raise FileNotFoundError(f"{k} engine {eng[k]} not found (an engine named in the config is not built here)")
    return eng


class FastPipeline:
    def __init__(self, config="starfish_plus_120", rate=None, sync=False, history=False, camera=None,
                 frontend=None, matcher=None, identity_overrides=None, wait=None, **overrides):
        cfg = load_config(config)
        cfg.update(overrides)
        if cfg.get("class") != "fast":
            raise ValueError(f"{config} is not a fast config (class {cfg.get('class')!r}); use TrackerPipeline for it")
        self.cfg = cfg
        self.rate = float(rate or cfg.get("rate", 120))
        icfg = load_config(cfg["identity"])
        # identity_set: identity settings of this pipeline on top of the "identity" config, so that the 30 a second path,
        # which reads the same config, stays as it was
        identity_set = dict(cfg.get("identity_set") or {}, **(identity_overrides or {}))
        icfg.update(identity_set)
        bs = dict(icfg.get("botsort") or {})
        # match_rate (two-rate mode): BoT-SORT, the appearance model, the camera estimate and the identity samples run
        # this many times a second (30: exactly the rate the tracker was tuned at); the frames in between get the
        # detector and are linked to the last matched frame by box overlap (_link). None: BoT-SORT on every frame.
        self.match_rate = cfg.get("match_rate") or None
        if self.match_rate:
            self.match_rate = min(float(self.match_rate), self.rate)
            self.k = max(1, int(round(self.rate / self.match_rate)))
            self.id_fps = self.rate / self.k
            bs["buffer"] = int(round(bs.get("buffer", 30) * self.id_fps / float(icfg.get("fps", 30))))
        else:
            self.k = max(1, int(round(self.rate / float(cfg.get("id_rate", 30)))))
            self.id_fps = self.rate / self.k
            bs["buffer"] = int(round(bs.get("buffer", 30) * self.rate / float(icfg.get("fps", 30))))
        self.answer_wait = float(cfg.get("answer_wait_ms") or 0.0) / 1000.0
        self.link_iou, self.link_conf = float(cfg.get("link_iou", 0.3)), float(cfg.get("link_conf", 0.1))
        self._prev_rows = np.zeros((0, 8))
        if (matcher or cfg.get("matcher") or "fast") == "fast":
            for k in ("still", "alike", "far", "sway", "first", "cut"):      # rules the library does not have (botsort.py)
                if cfg.get(k) is not None:
                    bs[k] = cfg[k]
        if matcher is None:
            from .match import make_matcher
            matcher = make_matcher(cfg.get("matcher"), **bs)
        elif isinstance(matcher, str):
            from .match import make_matcher
            matcher = make_matcher(matcher, **bs)
        self.matcher = matcher
        eng = engine_paths(cfg, icfg) if frontend is None else {}
        if wait is not None:
            eng["wait"] = wait               # "block" (default) or "poll", see gpu._wait_block / _wait_poll
        self.fe = frontend or GpuFrontend(**eng)
        self.camera = make_camera(camera if camera is not None else cfg.get("camera"))
        self.det_boxes = bool(icfg.get("detector_boxes", True))
        self.apart = None                    # keep_apart.py: one box over two tracked characters is split again
        if cfg.get("keep_apart") is not None:
            from ..keep_apart import KeepApart
            self.apart = KeepApart(**cfg["keep_apart"])
        io = dict(identity_set, fps=self.id_fps)
        io["history_s"] = None if history else cfg.get("history_s", 60.0)
        self.sync = sync
        if sync:
            from .identity import IdentityCore
            self.identity = IdentityCore(cfg["identity"], **dict(io, background=False))
        else:
            from .identity import IdentityWorker
            self.identity = IdentityWorker(cfg["identity"], threads=cfg.get("worker_threads", 1), **io)
        self.step = 0
        self._next_sample = 0.0      # time of the next identity sample
        self.samples = 0
        self.labels = {}             # raw track id -> (identity, settled, id confidence), from the newest answer
        self.left_out = set()        # tracks without a label on purpose: second box of a shown character, faint ones
        self.label_step = -1
        self._pending = None         # the sample whose looks are still being computed
        self._look_use = None        # which detections of that sample got a look (None: all)
        self.timing = {p: 0.0 for p in PARTS}
        self.frames = 0
        self.ms = []                 # whole-call time of every frame, milliseconds
        self.slow = []               # frames over 8.33 ms: (step, matched frame?, boxes, ms of total, start, camera,
        self.gc_ms = [0.0, 0.0]      # detect, embed, match, labels), the first 2000. gc_ms: Python's own memory
        self._gc_t = 0.0             # clean-up inside frames, [total, worst] in ms

    # ---------------------------------------------------------------------------------------------------- set-up
    def warmup(self, shape):
        """record every GPU graph for frames of this (H, W, C) and run the processor parts once"""
        self.fe.warmup(tuple(shape))
        z = np.zeros(tuple(shape), np.uint8)
        self.fe.detect(z)
        if getattr(self.camera, "needs_frame", False):
            self.camera(z)
        else:
            g, sc = self.fe.gray()
            self.camera(g, sc)
        self.camera.reset()
        self.fe.embed(np.array([[0, 0, 64, 128]], np.float32))
        from .gpu import _nms                # compiled on first use (about 0.3 s): do it now
        _nms(np.array([[0, 0, 4, 4], [1, 1, 5, 5]], np.float32), np.array([0.9, 0.8], np.float32), np.float32(0.5))
        b = np.array([[10, 10, 60, 120, 0.9], [200, 50, 260, 170, 0.8]], np.float32)
        for _ in range(3):                   # first calls of the matcher import and build things
            self.matcher.update(b, np.zeros((2, 512), np.float32), np.eye(2, 3), tuple(shape))
        self.matcher.reset()
        # Everything loaded so far lives for the whole run: take it out of Python's memory clean-up, so that a full
        # clean-up inside a frame stays short.
        import gc
        gc.collect()
        gc.freeze()
        if self._gc not in gc.callbacks:
            gc.callbacks.append(self._gc)

    def slots(self):
        """a FrameSlots for handing frames over from a capture thread without an extra copy (see gpu.FrameSlots)"""
        from .gpu import FrameSlots
        return FrameSlots(self.fe)

    def reset(self):
        if self.apart is not None:
            self.apart.reset()
        self._flush(wait=True)
        self.matcher.reset()
        self.camera.reset()
        self.identity.reset()
        self.step, self.labels, self.label_step, self._pending = 0, {}, -1, None
        self._next_sample, self.samples, self.left_out = 0.0, 0, set()
        self._prev_rows = np.zeros((0, 8))

    # ---------------------------------------------------------------------------------------------------- one frame
    def _flush(self, wait):
        """hand the pending sample to the identity layer once its looks are ready (wait=True: wait for them)"""
        if self._pending is None or not (wait or self.fe.looks_ready()):
            return
        step, t, rows, boxes = self._pending
        self._pending = None
        looks = self.fe.looks()
        if self._look_use is not None:           # looks were made for the usable detections only: zeros for the rest
            full = np.zeros((len(boxes), looks.shape[1] if looks.ndim == 2 and looks.shape[1] else 512), np.float32)
            full[self._look_use] = looks
            looks = full
        if self.sync:
            self._apply(step, self.identity.update(step, t, rows, boxes, looks))
        else:
            self.identity.send(step, t, rows, boxes, looks)

    def _apply(self, step, lab):
        raw, ids, settled, q = lab[:4]
        self.labels = {int(r): (int(i), bool(s), float(c)) for r, i, s, c in zip(raw, ids, settled, q)}
        self.left_out = set(np.asarray(lab[4]).tolist()) if len(lab) > 4 else set()
        self.label_step = step

    def __call__(self, frame, t=None) -> Tracks:
        tm = self.timing
        t0 = time.perf_counter()
        step = self.step
        t = step / self.rate if t is None else t
        fe = self.fe
        # identity samples go by time (id_rate a second), so a live source that runs slower or drops frames still
        # feeds the identity layer at the rate it was tuned for; on a steady 120 a second this is every 4th frame
        sample = t >= self._next_sample - 1e-6
        if sample:
            gap = 1.0 / self.id_fps
            # the next point of the same time grid after t (a long pause skips points, it does not move the grid)
            self._next_sample += gap * max(1, int(np.ceil((t - self._next_sample) / gap + 0.5)))
            self.samples += 1
        self._flush(wait=True)               # the previous sample's looks: finished long ago, and the frame buffer
        if self.match_rate and not sample:   # they read from is about to be overwritten
            return self._between(frame, step, t, t0)
        fe.start(frame)
        t1 = time.perf_counter()
        if getattr(self.camera, "needs_frame", False):
            warp = self.camera(frame)        # an old, slow estimate that reads the full frame (comparisons only)
        else:
            g, sc = fe.gray()
            warp = self.camera(g, sc)        # processor work while the GPU runs the detector
        t2 = time.perf_counter()
        boxes = fe.boxes()
        if self.apart is not None:
            boxes = self.apart(boxes, warp)[0]
        t3 = time.perf_counter()
        # Detections at or under the matcher's lowest score are never matched to a track, so neither their appearance
        # embedding nor their look is ever read: leave them out (a crowded frame has many; frames with about 30
        # detections were the only ones over 8.33 ms). Results are unchanged.
        low = getattr(self.matcher, "low", None)
        use = None if low is None else boxes[:, 4] > low
        if use is None or use.all():
            use = None
            embs = fe.embed(boxes[:, :4])
            if sample:
                fe.start_looks(boxes[:, :4])     # in the background; collected by _flush
        else:
            embs = np.zeros((len(boxes), 512), np.float32)
            embs[use] = fe.embed(boxes[use, :4])
            if sample:
                fe.start_looks(boxes[use, :4])
        self._look_use = use
        t4 = time.perf_counter()
        more = {}
        if getattr(self.matcher, "cut", None) is not None:
            more["cut"] = jumped(self.camera)
        rows = self.matcher.update(boxes, embs, warp, frame.shape, **more)
        t5 = time.perf_counter()
        if sample:
            self._pending = (step, t, rows, boxes)
            # answer_wait: this frame waits for its own looks and then, until answer_wait ms after it started, for
            # the identity process's answer, so its labels are shown on this frame and not on a later one (without
            # it live IDF1 on the 30 fps test clips was about 0.03 lower than the old pipeline's). The
            # answer normally takes 1 to 2 ms; when the identity process is busy the frame goes on without it.
            self._flush(wait=self.sync or bool(self.answer_wait))
        if not self.sync:
            if sample and self.answer_wait:
                new = self.identity.poll(until=t0 + self.answer_wait, step=step)
            else:
                new = self.identity.poll()
            if new is not None:
                self._apply(*new)
        out = self._tracks(rows, boxes, step, t)
        if self.match_rate:                  # what the frames in between are linked to: the boxes as shown
            self._prev_rows = rows.copy()
            if self.det_boxes and len(boxes) and len(rows):
                di = rows[:, 7].astype(np.int64)
                ok = (di >= 0) & (di < len(boxes))
                self._prev_rows[ok, :4] = boxes[di[ok], :4]
        t6 = time.perf_counter()
        tm["start"] += t1 - t0
        tm["camera"] += t2 - t1
        tm["detect"] += t3 - t2
        tm["embed"] += t4 - t3
        tm["match"] += t5 - t4
        tm["labels"] += t6 - t5
        self.frames += 1
        self.ms.append((t6 - t0) * 1000)
        if t6 - t0 > 0.00833 and len(self.slow) < 2000:
            self.slow.append((step, True, len(boxes)) + tuple(round((b - a) * 1000, 2) for a, b in
                                                              ((t0, t6), (t0, t1), (t1, t2), (t2, t3), (t3, t4),
                                                               (t4, t5), (t5, t6))))
        self.step += 1
        return out

    def _gc(self, phase, info):
        """times Python's memory clean-up (a full one can take tens of ms when a program keeps many objects)"""
        if phase == "start":
            self._gc_t = time.perf_counter()
        else:
            d = (time.perf_counter() - self._gc_t) * 1000
            self.gc_ms[0] += d
            self.gc_ms[1] = max(self.gc_ms[1], d)

    def _between(self, frame, step, t, t0):
        """a frame between two matched frames (two-rate mode): detector only, then each track of the previous frame
        takes the detection that overlaps it most (strongest overlaps first, at least link_iou). A track without
        such a detection keeps its last box until the next matched frame (at most a few frames later)."""
        tm, fe = self.timing, self.fe
        fe.start(frame, gray=False)
        t1 = time.perf_counter()
        boxes = fe.boxes()
        if self.apart is not None:
            boxes = self.apart(boxes, look_only=True)[0]
        t3 = time.perf_counter()
        rows = self._link(self._prev_rows, boxes)
        self._prev_rows = rows
        t5 = time.perf_counter()
        if not self.sync:
            new = self.identity.poll()
            if new is not None:
                self._apply(*new)
        out = self._tracks(rows, boxes[:0], step, t)
        t6 = time.perf_counter()
        tm["start"] += t1 - t0
        tm["detect"] += t3 - t1
        tm["match"] += t5 - t3
        tm["labels"] += t6 - t5
        self.frames += 1
        self.ms.append((t6 - t0) * 1000)
        if t6 - t0 > 0.00833 and len(self.slow) < 2000:
            self.slow.append((step, False, len(boxes)) + tuple(round((b - a) * 1000, 2) for a, b in
                                                               ((t0, t6), (t0, t1), (t1, t1), (t1, t3), (t3, t3),
                                                                (t3, t5), (t5, t6))))
        self.step += 1
        return out

    def _link(self, prev, boxes):
        if not len(prev):
            return prev
        rows = prev.copy()
        rows[:, 7] = -1
        d = boxes[boxes[:, 4] >= self.link_conf] if len(boxes) else boxes
        if not len(d):
            return rows
        a, b = prev[:, :4], d[:, :4].astype(np.float64)
        iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
        ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        area = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None]
        iou = inter / np.maximum(area - inter, 1e-9)
        used_t, used_d = np.zeros(len(a), bool), np.zeros(len(b), bool)
        for flat in np.argsort(-iou, axis=None):
            i, j = divmod(int(flat), iou.shape[1])
            if iou[i, j] < self.link_iou:
                break
            if used_t[i] or used_d[j]:
                continue
            used_t[i] = used_d[j] = True
            rows[i, :4] = b[j]
            rows[i, 5] = d[j, 4]
        return rows

    def _tracks(self, rows, boxes, step, t):
        n = len(rows)
        if not n:
            return Tracks.empty(step, t)
        lab = self.labels
        raw = rows[:, 4].astype(np.int64)
        got = [lab.get(int(r)) for r in raw]
        show = np.array([x is not None for x in got], bool)
        b = rows[:, :4].copy()
        if self.det_boxes and len(boxes):
            di = rows[:, 7].astype(np.int64)
            ok = (di >= 0) & (di < len(boxes))
            b[ok] = boxes[di[ok], :4]
        # tracks that nobody could put a name to yet: somebody is there (Tracks.waiting), the ID follows
        wait = np.array([x is None and int(r) not in self.left_out for x, r in zip(got, raw)], bool)
        w = np.c_[b[wait], rows[wait, 5], raw[wait]]
        if not show.any():
            out = Tracks.empty(step, t)
            out.waiting = w
            return out
        got = [x for x in got if x is not None]
        return Tracks(np.array([x[0] for x in got], np.int64), b[show], rows[show, 5], raw[show],
                      np.array([x[1] for x in got], bool), step, t, np.array([x[2] for x in got], np.float64), waiting=w)

    # ---------------------------------------------------------------------------------------------------- after
    def finish(self):
        """send what is still pending and wait for the identity layer to catch up"""
        self._flush(wait=True)
        if not self.sync:
            new = self.identity.drain()
            if new is not None:
                self._apply(*new)

    def history(self, delay=None):
        """[(step, ids, boxes, conf)] for every identity sample with the labels as known `delay` seconds later (None:
        at the end). Needs history=True."""
        self.finish()
        return self.identity.history(delay)

    def speed(self):
        n = max(self.frames, 1)
        out = {k: round(v / n * 1000, 2) for k, v in self.timing.items()}
        if self.ms:
            a = np.array(self.ms)
            out.update(mean=round(float(a.mean()), 2), p50=round(float(np.median(a)), 2),
                       p95=round(float(np.percentile(a, 95)), 2), p99=round(float(np.percentile(a, 99)), 2),
                       max=round(float(a.max()), 1), over_8ms=round(float((a > 8.33).mean()) * 100, 2))
        out["frames"] = self.frames
        out["gc_ms_total"], out["gc_ms_worst"] = round(self.gc_ms[0], 1), round(self.gc_ms[1], 1)
        if self.slow:                        # what the frames over 8.33 ms spent their time on (their mean)
            a = np.array([r[3:] for r in self.slow])
            out["slow"] = dict(frames=len(self.slow), matched=int(sum(1 for r in self.slow if r[1])),
                               boxes=round(float(np.mean([r[2] for r in self.slow])), 1),
                               **{k: round(float(v), 2) for k, v in zip(
                                   ("ms", "start", "camera", "detect", "embed", "match", "labels"), a.mean(0))})
        return out

    def identity_stats(self):
        return self.identity.stats()

    def close(self):
        import gc
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)
        try:
            self.identity.close()
        finally:
            self.fe.close()
