# This script was written by Claude Opus 5.5.
# VideoDetector (2026-12-07, experiment): fast Eagle for the frames of one video, given in order. Every key_every-th
# frame (and the first) runs the full FastDetector config. The frames in between run a lighter pass that uses the
# previous frame's boxes:
#   - tile views run only on tiles that held the centre of a previous box at confidence tile_thr or more
#     (tiles="prev"), or not at all (tiles="none"); whole-frame views always run,
#   - zoom crops are placed on the previous frame's boxes (zoom_from="prev"), so they run in the same GPU batch as the
#     stage-1 views and everything is fused once; zoom_from="current" keeps the usual second round,
#   - box tightening runs on the fused boxes as usual.
# Call reset() before a new video (predict_video does it for you). A frame with a different size forces a full pass.
# Defaults: a full pass every 10th frame, no tiles in between. On our video test clips (10 frames per second) this
# was about 30% faster than FastDetector("fastest") per frame, at slightly lower accuracy (see the README).
#
#     from eagle import VideoDetector
#     det = VideoDetector()                                   # or VideoDetector("fastest"), key_every=30, ...
#     for n, t, d in det.predict_video("clip.mp4", fps=10):   # frame number, seconds, Detections
#         print(n, t, len(d.above(0.4)))

import time

import cv2
import numpy as np
import torch

from .fast import FastDetector, Frame
from .fusion import wbf
from .pipeline import Detections, _read_image
from .views import parse_view


class VideoDetector(FastDetector):
    def __init__(self, config=None, key_every=10, tiles="none", tile_thr=0.1, zoom_from="prev", yolo_tiles="none",
                 light_members=None, **kw):
        super().__init__(config, **kw)
        assert tiles in ("prev", "none", "all") and zoom_from in ("prev", "current")
        assert yolo_tiles in ("prev", "none", "all")
        self.key_every, self.tiles, self.tile_thr = int(key_every), tiles, float(tile_thr)
        self.zoom_from, self.yolo_tiles = zoom_from, yolo_tiles
        self.light_members = None if light_members is None else {tuple(m) for m in light_members}
        self.reset()

    def reset(self):
        self.prev = None
        self.n = 0
        self.last_key = False

    def predict(self, image, return_debug=False):
        img = _read_image(image)
        key = (self.prev is None or self.prev[2] != img.shape[:2]
               or (self.key_every > 0 and self.n % self.key_every == 0))
        det = super().predict(img) if key else self._light(img)
        self.prev = (det.boxes, det.conf, img.shape[:2])
        self.n += 1
        self.last_key = key
        return det

    def predict_video(self, source, fps=10.0, start=0.0, end=None):
        """Runs on a video file (or anything cv2.VideoCapture opens) and yields (frame number, time in seconds,
        Detections) for frames sampled at about `fps` per second (None = every frame), from `start` to `end`
        seconds. Calls reset() first. key_every counts the sampled frames, so fps=10 with key_every=10 gives a full
        pass once per second."""
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive and finite, or None")
        if not np.isfinite(start) or start < 0 or (
                end is not None and (not np.isfinite(end) or end < start)):
            raise ValueError("expected finite times with 0 <= start <= end")
        cap = cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened():
                raise FileNotFoundError(f"cannot open video {source}")
            vfps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(vfps) or vfps <= 0:
                vfps = 30.0
            step = 1 if fps is None else max(1, round(vfps / fps))
            n = first = int(round(start * vfps))
            if n and not cap.set(cv2.CAP_PROP_POS_FRAMES, n):
                raise OSError(f"cannot seek to frame {n}: {source}")
            self.reset()
            while end is None or n / vfps <= end:
                if (n - first) % step:
                    if not cap.grab():
                        break
                else:
                    ok, img = cap.read()
                    if not ok:
                        break
                    yield n, n / vfps, self.predict(img)
                n += 1
        finally:
            cap.release()

    def _tile_mode(self, name):
        return self.tiles if self.model(name).kind == "rfdetr" else self.yolo_tiles

    @torch.inference_mode()
    def _light(self, img):
        h, w = img.shape[:2]
        s1, z, r = self.cfg["stage1"], self.cfg.get("zoom", {}), self.cfg.get("refine", {})
        pb, pc = self.prev[0], self.prev[1]
        t0 = time.perf_counter()
        frame = Frame(img, self.device)
        seen = pb[pc >= self.tile_thr]
        cx, cy = (seen[:, 0] + seen[:, 2]) / 2, (seen[:, 1] + seen[:, 3]) / 2
        jobs, ntile, total = [], 0, 0
        for key, name, size, regions, flip in self.stage1_jobs(w, h):
            if self.light_members is not None and key not in self.light_members:
                continue
            kind = parse_view(key[1])[0]
            if kind in ("tiles", "tflip"):
                total += len(regions)
                mode = self._tile_mode(name)
                if mode == "none":
                    continue
                if mode == "prev":
                    regions = [q for q in regions if ((cx >= q[0]) & (cx <= q[2]) & (cy >= q[1]) & (cy <= q[3])).any()]
                    if not regions:
                        continue
                ntile += len(regions)
            jobs.append((key, name, size, regions, flip))
        zjobs, nz = [], 0
        if z.get("enabled") and self.zoom_from == "prev":
            zreg = self.zoom_regions(pb, pc, w, h)
            nz = len(zreg)
            zjobs = self.zoom_jobs(zreg) if zreg else []
        views = self.run_jobs(frame, jobs + zjobs)
        zkeys = {j[0] for j in zjobs}
        mems = self.stage1_members({k: v for k, v in views.items() if k not in zkeys})
        zmems = self.zoom_members({k: v for k, v in views.items() if k in zkeys})
        boxes, conf, _ = wbf(mems + zmems, w, h, z.get("iou_thr", s1["iou_thr"]) if zmems else s1["iou_thr"],
                             max_det=self.cfg.get("max_det", 300))
        t1 = time.perf_counter()
        if z.get("enabled") and self.zoom_from == "current":
            zreg = self.zoom_regions(boxes, conf, w, h)
            nz = len(zreg)
            zm = self.zoom_members(self.run_jobs(frame, self.zoom_jobs(zreg))) if zreg else []
            if zm:
                boxes, conf, _ = wbf(mems + zm, w, h, z.get("iou_thr", s1["iou_thr"]), max_det=self.cfg.get("max_det", 300))
        t2 = time.perf_counter()
        nr = 0
        if r.get("enabled"):
            idx = self.refine_targets(boxes, conf)
            nr = len(idx)
            if nr:
                rj, regions = self.refine_jobs(boxes, idx, w, h)
                rv = self.run_jobs(frame, rj)
                rviews = {}
                for key, v in rv.items():
                    keep = ~v["edge"]
                    rviews[key] = [(v["boxes"][keep & (v["region_idx"] == j)], v["conf"][keep & (v["region_idx"] == j)])
                                   for j in range(len(regions))]
                boxes = self.apply_refine(boxes, idx, rviews)
        t3 = time.perf_counter()
        self.times = dict(stage1=t1 - t0, fuse1=0.0, zoom=t2 - t1, refine=t3 - t2, total=t3 - t0, zoom_regions=nz,
                          refine_boxes=nr, tiles_run=ntile, tiles_total=total)
        return Detections(boxes, conf, w, h)
