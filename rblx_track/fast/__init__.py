# This script was written by Claude Fable 5.2.
"""The 120 pipeline: the same tracker as starfish_plus_fast, rebuilt to track 120 frames a second.
See docs/TRACKER_API.md ("120 frames a second").

    from rblx_track.fast import FastPipeline
    pipe = FastPipeline()            # configs\\starfish_plus_120.json
    tracks = pipe(frame, t=seconds)
"""
from .clip import run_clip  # noqa: F401
from .gpu import GpuFrontend  # noqa: F401
from .pipeline import FastPipeline  # noqa: F401
