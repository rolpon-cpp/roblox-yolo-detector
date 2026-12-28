# This script was written by Claude Fable 5.2.
"""Frame-to-frame matching for the 120 pipeline.

make_matcher(None or "fast"): FastBotSort (botsort.py), the default: the same matches as the library, faster, no PyTorch.
make_matcher("library"): the BoT-SORT of Ultralytics exactly as the old pipeline runs it
(rblx_track.trackers.BotSortLayer), the fallback and the reference for checks.
Another matcher needs the same two methods (update, reset).

update(boxes (N, 5), embs (N, 512), warp 2x3, frame shape) -> rows (M, 8): x1 y1 x2 y2 track_id score cls
detection_index, one row per track matched in this frame. One more keyword (cut, see botsort.py) only comes when the
config turns it on."""
from __future__ import annotations

from ..core import FrameInput


class _Shape:
    def __init__(self, shape):
        self.shape = shape


class LibraryMatcher:
    def __init__(self, **botsort):
        self.cfg = botsort
        self.reset()

    def reset(self):
        from ..trackers import BotSortLayer
        self.layer = BotSortLayer(**self.cfg)

    def update(self, boxes, embs, warp, shape, **_):
        return self.layer.update(FrameInput(boxes=boxes, embs=embs, warp=warp, image=_Shape(shape), step=0, t=0.0))


def make_matcher(spec=None, **botsort):
    if spec in (None, "fast"):
        from .botsort import FastBotSort
        return FastBotSort(**botsort)
    if spec == "library":
        return LibraryMatcher(**botsort)
    raise ValueError(f"unknown matcher {spec!r}")
