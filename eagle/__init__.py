# This script was written by Claude Opus 5.5.
"""eagle: the most accurate Roblox character detector in this repository (a multi-model ensemble).

    from eagle import Eagle
    det = Eagle()                       # config.json: models, views, zoom and box tightening (PyTorch, seconds per frame)
    d = det.predict("frame.png")        # Detections: boxes (x1, y1, x2, y2 pixels), conf, sorted high to low
    d.above(0.4).boxes

    from eagle import FastDetector      # the same pipeline as TensorRT FP16 engines, a fraction of a second per frame
    det = FastDetector()                # fast_config.json; FastDetector("fastest"), FastDetector("full") = config.json

    from eagle import VideoDetector     # the frames of one video in order: a full pass every 10th frame
    for n, t, d in VideoDetector().predict_video("clip.mp4", fps=10):
        ...
"""
from .pipeline import Detections, MaxDetector

Eagle = MaxDetector

__all__ = ["Eagle", "MaxDetector", "Detections", "FastDetector", "VideoDetector"]


def __getattr__(name):
    # FastDetector and VideoDetector need TensorRT, so they are only imported when asked for
    if name == "FastDetector":
        from .fast import FastDetector
        return FastDetector
    if name == "VideoDetector":
        from .video import VideoDetector
        return VideoDetector
    raise AttributeError(name)
