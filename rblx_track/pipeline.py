# This script was written by Claude Opus 5.5.
"""TrackerPipeline: detector + appearance encoder + camera motion + a tracker, one call per frame.

    from rblx_track import TrackerPipeline
    pipe = TrackerPipeline("starfish_plus")
    for tracks, image in pipe.run_video("clip.mp4"):
        ...                                    # tracks.ids, tracks.boxes, tracks.settled
    final = pipe.tracker.history(delay=5.0)    # labels as known 5 s later (what the tests score)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .components import DEFAULT_DETECTOR, CameraMotion, FastReID, RobloxReID, YoloDetector
from .core import BaseTracker, FrameInput, Tracks, label_of, make_tracker


class TrackerPipeline:
    def __init__(self, tracker="starfish_plus", detector=None, encoder=None, camera=None, fps=30, parallel=False,
                 **tracker_overrides):
        """parallel: camera motion runs in a thread while the detector works (its mask then uses the previous frame's
        boxes); the "fast" profile turns it on. A tracker config may name its own parts in "pipeline"."""
        self.tracker: BaseTracker = make_tracker(tracker, **tracker_overrides) if isinstance(tracker, str) else tracker
        needs = self.tracker.needs
        prof = getattr(self.tracker, "cfg", {}).get("pipeline") or {}
        if detector is None and prof.get("detector"):
            dc = dict(prof["detector"])
            kind = dc.pop("kind", "yolo")       # "eagle" / "yolo+eagle": with the max-accuracy detector, offline only
            gpu = dc.pop("gpu", False)          # prepare frames on the GPU (needs an engine)
            if dc.get("engine_imgsz"):
                from .components import export_engine
                dc["path"] = export_engine(dc.get("path") or DEFAULT_DETECTOR, tuple(dc["engine_imgsz"]))
                dc["imgsz"] = tuple(dc.pop("engine_imgsz"))
            if kind == "eagle":
                from .components import EagleDetector
                detector = EagleDetector(**dc)
            elif kind == "yolo+eagle":                    # Orca + Eagle's extra characters (offline Starfish+)
                from .components import YoloPlusEagle
                detector = YoloPlusEagle(**dc)
            elif gpu:
                from .components import GpuYoloDetector
                detector = GpuYoloDetector(**dc)
            else:
                detector = YoloDetector(**dc)
        if encoder is None and "embs" in needs and prof.get("encoder") in ("fast", "trt"):
            from .components import TrtReID
            encoder = TrtReID() if prof["encoder"] == "trt" else FastReID()
        if camera is None and "warp" in needs and prof.get("camera_width"):
            camera = CameraMotion(width=prof["camera_width"])
        parallel = parallel or bool(prof.get("parallel"))
        self.detector = detector or YoloDetector()
        self.encoder = encoder if encoder is not None else (RobloxReID() if "embs" in needs else None)
        self.camera = camera if camera is not None else (CameraMotion() if "warp" in needs else None)
        if hasattr(self.detector, "shared") and hasattr(self.encoder, "source"):
            self.encoder.source = self.detector          # one upload per frame for both
        self.looker, self.look_every = None, 1           # recognition looks (grouping tracker)
        if "looks" in needs and prof.get("look_encoder"):
            from .components import DinoLooks
            lc = dict(prof["look_encoder"])
            self.look_every = int(lc.pop("every", 1))
            self.looker = DinoLooks(**lc)
            if hasattr(self.detector, "shared"):
                self.looker.source = self.detector
        self.fps, self.step = fps, 0
        self.parallel, self._pool, self._prev = parallel, None, np.zeros((0, 5), np.float32)
        if parallel:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(1)
        self.timing = {"detect": 0.0, "embed": 0.0, "camera": 0.0, "track": 0.0, "frames": 0}

    def reset(self):
        self.tracker.reset()
        if hasattr(self.detector, "reset"):
            self.detector.reset()
        self._prev = np.zeros((0, 5), np.float32)
        if self.camera is not None:
            self.camera.reset()
        self.step = 0

    def __call__(self, image, t=None) -> Tracks:
        """one frame (BGR numpy array), in order. t: time in seconds (default step / fps, i.e. frames at the tracker
        rate); live capture that cannot keep up passes the real time instead"""
        tm = self.timing
        t0 = time.perf_counter()
        job = self._pool.submit(self.camera, image, self._prev) if self.parallel and self.camera is not None else None
        boxes = self.detector(image)
        t1 = time.perf_counter()
        embs = self.encoder(image, boxes[:, :4]) if self.encoder is not None else None
        looks = None
        if self.looker is not None and self.step % self.look_every == 0:
            looks = self.looker(image, boxes[:, :4])
        t2 = time.perf_counter()
        if job is not None:
            warp = job.result()
            self._prev = boxes
        else:
            warp = self.camera(image, boxes) if self.camera is not None else None
        t3 = time.perf_counter()
        out = self.tracker.update(FrameInput(boxes=boxes, embs=embs, warp=warp, image=image, looks=looks, step=self.step,
                                             t=self.step / self.fps if t is None else t))
        t4 = time.perf_counter()
        tm["detect"] += t1 - t0
        tm["embed"] += t2 - t1
        tm["camera"] += t3 - t2
        tm["track"] += t4 - t3
        tm["frames"] += 1
        self.step += 1
        return out

    def run_video(self, path, start_s=0.0, end_s=None, video_fps=None):
        """yields (Tracks, image) for a video file; frames are taken at about the tracker rate (every round(video fps /
        fps)th) and stamped with their real time in the video (seconds since start_s)"""
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("tracker fps must be positive and finite")
        if video_fps is not None and (not np.isfinite(video_fps) or video_fps <= 0):
            raise ValueError("video_fps must be positive and finite")
        if not np.isfinite(start_s) or start_s < 0 or (
                end_s is not None and (not np.isfinite(end_s) or end_s < start_s)):
            raise ValueError("expected finite times with 0 <= start_s <= end_s")
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"cannot open video: {path}")
            vfps = video_fps or cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(vfps) or vfps <= 0:
                vfps = 30.0
            every = max(1, round(vfps / self.fps))
            n = n0 = int(start_s * vfps)
            if n0 and not cap.set(cv2.CAP_PROP_POS_FRAMES, n0):
                raise OSError(f"cannot seek to frame {n0}: {path}")
            last = int(end_s * vfps) if end_s is not None else None
            while last is None or n < last:
                if not cap.grab():
                    break
                n += 1
                if (n - 1 - n0) % every:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    break
                yield self(img, t=(n - 1 - n0) / vfps), img
        finally:
            cap.release()
        if hasattr(self.tracker, "finish"):
            self.tracker.finish()

    def speed(self):
        n = max(self.timing["frames"], 1)
        return {k: round(v / n * 1000, 1) for k, v in self.timing.items() if k != "frames"} | {"frames": self.timing["frames"]}


def colour_of(i):
    rng = np.random.default_rng(int(i) * 7919 + 17)
    return tuple(int(v) for v in rng.integers(60, 256, 3))


def draw(image, tracks: Tracks, thickness=2):
    """boxes with identity numbers; dashed-looking thin box while the identity is not settled"""
    img = image.copy()
    for i, b, s in zip(tracks.ids, tracks.boxes, tracks.settled):
        c = colour_of(i)
        x1, y1, x2, y2 = (int(round(v)) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, thickness if s else 1)
        label = label_of(i) + ("" if s else "?")         # "temp <n>" for identical-avatar pieces (twins.py)
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - h - 6), (x1 + w + 4, y1), c, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img
