# This script was written by Claude Fable 5.2.
"""Camera motion for the 120 pipeline.

The old estimates are far too slow for 8.3 ms frames: BoT-SORT's own (Ultralytics GMC, 1000 corners at 640 x 360) takes
about 7 ms of processor time a frame, a full-frame HUD-free one about 19 ms.

GridCamera: Lucas-Kanade flow of a fixed grid of points on a small grey frame (made on the GPU by the front end, so the
full frame is never touched on the processor), then the same model fit as GMC (rotation + zoom + shift by RANSAC).
The grid keeps away from the HUD margins and from the screen centre where the player's own character stands,
because points that stay put on screen would outvote the world. Points on flat areas (sky, walls) are
dropped by Lucas-Kanade's own texture test. About 1 ms, spent while the GPU runs the detector.

Every camera here is called as camera(grey small frame, scale) -> 2x3 warp from the previous frame in FULL frame
pixels (scale = full frame width / small frame width)."""
from __future__ import annotations

import numpy as np


class GridCamera:
    X0, X1, Y0, Y1 = 0.125, 0.79, 0.11, 0.89        # grid area as shares of the frame: no HUD margins
    CX, CY, HX, HY = 0.5, 0.55, 0.115, 0.28         # skipped box around the own character (centre +- half size)

    def __init__(self, step=22, win=21, levels=3, min_points=12, min_eig=1e-3, hud_free=True, threads=None):
        import cv2
        self.cv2 = cv2
        self.step, self.win, self.levels, self.min_points = step, (win, win), levels, min_points
        self.min_eig, self.hud_free = min_eig, hud_free
        self.crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
        if threads is not None:
            cv2.setNumThreads(threads)
        self.reset()

    def reset(self):
        self.prev = self.pts = self.shape = None
        self.used = 0                # points the last estimate was fitted on (0 = no estimate)

    def _grid(self, w, h):
        if self.hud_free:
            ys, xs = np.mgrid[self.Y0 * h:self.Y1 * h:self.step, self.X0 * w:self.X1 * w:self.step]
        else:
            ys, xs = np.mgrid[self.step / 2:h:self.step, self.step / 2:w:self.step]
        p = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
        if self.hud_free:
            skip = (np.abs(p[:, 0] - self.CX * w) < self.HX * w) & (np.abs(p[:, 1] - self.CY * h) < self.HY * h)
            p = p[~skip]
        return np.ascontiguousarray(p.reshape(-1, 1, 2))

    def __call__(self, gray, scale=1.0):
        cv2 = self.cv2
        H = np.eye(2, 3)
        self.used = 0
        if self.shape != gray.shape:
            self.pts, self.shape, self.prev = self._grid(gray.shape[1], gray.shape[0]), gray.shape, None
        if self.prev is not None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, winSize=self.win,
                                                 maxLevel=self.levels, criteria=self.crit,
                                                 minEigThreshold=self.min_eig)
            ok = st.ravel() == 1
            if int(ok.sum()) >= self.min_points:
                M, inl = cv2.estimateAffinePartial2D(self.pts[ok], p1[ok], method=cv2.RANSAC)
                if M is not None:
                    H = M
                    H[:, 2] *= scale
                    self.used = int(inl.sum()) if inl is not None else int(ok.sum())
        self.prev = gray.copy()          # the grey frame is a buffer the front end overwrites with the next frame
        return H


class CornerCamera:
    """The old estimate's method (Ultralytics GMC "sparseOptFlow": up to 1000 corners of the previous frame followed
    into this one by Lucas-Kanade, then rotation + zoom + shift by RANSAC) on the small grey frame, with its work
    split so that a frame only pays for the flow: the corners of a frame are found by a helper thread right after
    that frame (about 4 ms of one core, during the frames in between), and are ready when the next estimate needs
    them. Results are the same as doing it all at once. The tracker's settings were tuned with this method; on the
    30 fps test clips it scores about 0.01 live IDF1 above GridCamera.
    hud_free=True looks for corners only where GridCamera puts its grid (no HUD margins, not on the own character)."""

    def __init__(self, max_corners=1000, quality=0.01, min_distance=1, block=3, hud_free=False, threads=None):
        import cv2
        from concurrent.futures import ThreadPoolExecutor
        self.cv2 = cv2
        self.fp = dict(maxCorners=int(max_corners), qualityLevel=quality, minDistance=min_distance, blockSize=block,
                       useHarrisDetector=False, k=0.04)
        self.hud_free = hud_free
        if threads is not None:
            cv2.setNumThreads(threads)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="camera corners")
        self.reset()

    def reset(self):
        job = getattr(self, "job", None)
        if job is not None:
            job.result()
        self.prev = self.job = self.mask = None
        self.used = self.tried = 0

    def _mask(self, shape):
        if not self.hud_free:
            return None
        h, w = shape
        G = GridCamera
        m = np.zeros((h, w), np.uint8)
        m[int(G.Y0 * h):int(G.Y1 * h), int(G.X0 * w):int(G.X1 * w)] = 255
        m[int((G.CY - G.HY) * h):int((G.CY + G.HY) * h), int((G.CX - G.HX) * w):int((G.CX + G.HX) * w)] = 0
        return m

    def __call__(self, gray, scale=1.0):
        cv2 = self.cv2
        H = np.eye(2, 3)
        self.used = self.tried = 0
        if self.prev is not None and self.prev.shape != gray.shape:
            self.reset()
        if self.prev is not None:
            pts = self.job.result()              # the previous frame's corners (found long ago)
            if pts is not None and len(pts):
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None)
                ok = st.ravel() == 1
                self.tried = len(ok)
                if int(ok.sum()) > 4:
                    M, inl = cv2.estimateAffinePartial2D(pts[ok], p1[ok], method=cv2.RANSAC)
                    if M is not None:
                        H = M
                        H[:, 2] *= scale
                        self.used = int(inl.sum()) if inl is not None else int(ok.sum())
        elif self.hud_free:
            self.mask = self._mask(gray.shape)
        self.prev = gray.copy()                  # the grey frame is a buffer the front end overwrites
        self.job = self.pool.submit(cv2.goodFeaturesToTrack, self.prev, mask=self.mask, **self.fp)
        return H


class LibraryCamera:
    """the old estimate (rblx_track.components.CameraMotion = Ultralytics GMC) on the small grey frame: slow, for
    comparisons only"""

    def __init__(self):
        from ultralytics.trackers.utils.gmc import GMC
        self.gmc = GMC(method="sparseOptFlow", downscale=1)

    def reset(self):
        self.gmc.reset_params()

    def __call__(self, gray, scale=1.0):
        H = self.gmc.apply(gray[..., None], None)
        H = np.array(H, np.float64)
        H[:, 2] *= scale
        return H


class OldCamera:
    """exactly the old pipeline's estimate (rblx_track.components.CameraMotion at 640 wide) on the full frame: about
    7 ms a frame, for equivalence checks against the old pipeline only"""
    needs_frame = True

    def __init__(self, width=640):
        from ..components import CameraMotion
        self.cm = CameraMotion(width=width)
        self._none = np.zeros((0, 5), np.float32)

    def reset(self):
        self.cm.reset()

    def __call__(self, frame, scale=1.0):
        return self.cm(frame, self._none)


def jumped(camera):
    """did the picture jump to another view (a cut, spectating the next player, the camera going through a wall)? There were
    points to follow, but hardly any of them agree on a movement: under 6% (ten cuts of a training video: 2 to 5%, a character
    that flashes red when it is hit 36% and more). Not sure by itself: a flash over the whole picture does the same. Cuts
    between similar pictures (8 to 22%) are missed. Only CornerCamera counts the points it looked for: with another camera
    never."""
    tried, used = getattr(camera, "tried", None), getattr(camera, "used", 0)
    return tried is not None and bool(tried >= 30 and used < max(5, 0.06 * tried))


class NoCamera:
    def reset(self):
        pass

    def __call__(self, gray, scale=1.0):
        return np.eye(2, 3)


def make_camera(spec):
    """spec: None / "grid" / {"kind": "grid", ...settings} / "library" / "none" / an object with the same call"""
    if spec is None:
        return GridCamera()
    if isinstance(spec, str):
        spec = {"kind": spec}
    if isinstance(spec, dict):
        spec = dict(spec)
        kind = spec.pop("kind", "grid")
        return {"grid": GridCamera, "corners": CornerCamera, "library": LibraryCamera, "old": OldCamera, "none": NoCamera}[kind](**spec)
    return spec
