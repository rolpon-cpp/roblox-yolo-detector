# This script was written by Claude Opus 5.5.
"""rblx_track: Roblox character trackers behind one interface.

    from rblx_track import TrackerPipeline, draw
    pipe = TrackerPipeline("starfish_plus")         # or "starfish_plus_fast", "botsort", or a config path
    tracks = pipe(frame_bgr)                        # one frame: tracks.ids, tracks.boxes, tracks.settled
    list_trackers()                                 # names you can pass

A new tracker: subclass BaseTracker, decorate with @register("name"), add configs/name.json with "class": "name".
"""
from . import trackers  # noqa: F401  (registers the built-in trackers)
from .core import BaseTracker, FrameInput, Tracks, list_trackers, load_config, make_tracker, register
from .pipeline import TrackerPipeline, draw

__all__ = ["BaseTracker", "FrameInput", "Tracks", "TrackerPipeline", "draw", "list_trackers", "load_config",
           "make_tracker", "register"]
__version__ = "1.0.0"
