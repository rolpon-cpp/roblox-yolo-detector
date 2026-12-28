# Tracker API (Starfish+)

How to call the tracker from Python. For how it works and how well it scores, see the
[README](../README.md#-tracking). For Eagle, the detector some tracker modes use, see the [Eagle API](EAGLE_API.md).

Run your code from the repository root (or add the repository folder to `sys.path`), so that `rblx_track` and the
models in `models/` are found.

## Which mode to use

A mode is a config file in `rblx_track/configs/`. Pass its name to `TrackerPipeline`.

| Mode | Detector | Use it for | Speed (RTX 5080, 1280x720 video) |
|---|---|---|---|
| `starfish_plus_120` | Orca, TensorRT FP16 | live use at up to 120 frames a second, through `rblx_track.fast.FastPipeline` (below) | 120 fps live at 1440p, about 3 ms a frame |
| `starfish_plus_fast` | Orca, TensorRT FP16 | live use (screen capture, bots) | 54 to 75 fps |
| `starfish_plus` | Orca, PyTorch | video files; the default | about 21 fps |
| `starfish_plus_eagle_orca` | Orca plus Eagle's extra characters | offline runs that should find more characters | about 3 to 8 fps |
| `starfish_plus_eagle` | Eagle alone | experiments only (tracks worse) | about 3 to 8 fps |
| `botsort` | Orca, PyTorch | a baseline: frame-to-frame tracking without recognizing returning players | not measured |

### What each mode does

The four modes below run the same tracker with the same settings. They differ only in the detector and in how the parts
run on the GPU. `starfish_plus_120` builds on the same models and grouping and adds rules of its own, see
[Live at 120 frames a second](#live-at-120-frames-a-second-rblx_trackfast).

- **`starfish_plus`**: the reference version.
  - Orca (YOLO26s at 1536 px) finds the characters in every frame.
  - The Roblox appearance model and the DINOv2 recognition model describe each box.
  - The camera motion between frames is measured with sparse optical flow.
  - Everything runs in PyTorch, so no TensorRT is needed.
- **`starfish_plus_fast`**: the same tracker, rebuilt for speed. It gives the same IDs within noise.
  - Orca, the appearance model and the recognition model run as TensorRT FP16 engines. They are built for your GPU on
    first use, in `models/tracking/engines/` (a few minutes, once).
  - Each frame is uploaded to the GPU once. Resizing, padding and box filtering (NMS) happen there, and the
    appearance models cut their crops from the same uploaded frame.
  - Camera motion is measured on a 640 px copy of the frame, in a thread that runs while the detector works.
- **`starfish_plus_eagle_orca`**: `starfish_plus` with a second detector.
  - Eagle runs in video mode: a full pass every 10th frame and lighter passes in between (see
    [`VideoDetector`](EAGLE_API.md#videodetector)).
  - Eagle's boxes at confidence 0.5 or more that overlap no Orca box are added to Orca's boxes. So Eagle only adds
    characters Orca missed (`rblx_track.components.YoloPlusEagle`).
  - On the test recordings it scores about the same as `starfish_plus` (mean IDF1 83.4 against 82.7, within noise),
    at about a quarter of the speed.
  - The first run builds Eagle's engines in `models/eagle/engines/` (about a minute each).
- **`starfish_plus_eagle`**: Eagle's boxes alone (mean IDF1 76.1). Eagle finds many extra weak boxes. They split
  players into more, shorter pieces than the grouping step was trained on, so identities suffer. Kept for experiments.
- **`botsort`**: [BoT-SORT](https://github.com/NirAharon/BoT-SORT) fed with Orca's boxes, the Roblox appearance model
  and the camera motion. A player who leaves the screen for more than a second, or is hidden that long, comes back
  under a new ID.

### How Starfish+ tracks

1. **Follow:** BoT-SORT links boxes from frame to frame into pieces. Short, weak pieces (under 1 s with mean
   confidence under 0.5) are dropped.
2. **Recognize:** a small learned model rates every pair of pieces that were never on screen together. How likely are
   they the same player?
3. **Group:** every 0.25 s, all pieces seen so far are grouped into players (correlation clustering, which can also
   undo an earlier mistake). A new piece joins a player as soon as it has three looks.
4. **Twins:** characters that look identical while on screen together get temporary IDs instead of wrong ones.

## Quick start

```python
import cv2
from rblx_track import TrackerPipeline, draw

pipe = TrackerPipeline("starfish_plus")
for tracks, frame in pipe.run_video("gameplay.mp4"):
    for t in tracks:                               # one dict per character
        print(t["id"], t["box"], t["id_conf"])
    cv2.imshow("Starfish+", draw(frame, tracks))
    if cv2.waitKey(1) == ord("q"):
        break

final = pipe.tracker.history(None)                 # every frame relabelled with hindsight
```

Live frames (for example screen capture):

```python
pipe = TrackerPipeline("starfish_plus_fast")
while True:
    frame = grab_frame()                           # your capture, a BGR numpy array
    tracks = pipe(frame, t=seconds_since_start)    # pass the real time when you cannot keep 30 fps
```

## Live and final labels

- **Live labels** are what `pipe(frame)` returns at each moment.
  - A new character is held back (shown with "?" by `draw`) for a fraction of a second, until it is placed.
  - An ID can still change when the next grouping learns more.
- **Final labels** are the same frames relabelled with everything learned later:
  - `pipe.tracker.history(None)`: as known at the end of the run;
  - `pipe.tracker.history(delay=5.0)`: as known 5 s after each frame.

Final labels are better (the README's scores show both). Use live labels when you must act now, and final labels for
offline work such as pre-labelling.

## `TrackerPipeline`

```python
from rblx_track import TrackerPipeline
TrackerPipeline(tracker="starfish_plus", detector=None, encoder=None, camera=None, fps=30, parallel=False,
                **tracker_overrides)
```

Detector, appearance models, camera motion and tracker in one call per frame.

| Argument | Meaning |
|---|---|
| `tracker` | a mode name, a path to a config JSON, or a tracker object |
| `detector` | any callable `image -> (N, 5)` array of x1, y1, x2, y2, conf in pixels. Default: the one the config names, else Orca |
| `encoder` | any callable `(image, boxes) -> (N, D)` appearance embeddings. Default: the Roblox appearance model |
| `camera` | any callable `(image, boxes) -> 2x3` camera-motion matrix from the previous frame. Default: sparse optical flow |
| `fps` | the rate the tracker was tuned at. Keep 30 |
| `parallel` | measure camera motion in a thread while the detector runs (on in `starfish_plus_fast`) |
| `**tracker_overrides` | any config value, for example `background=False` |

| Method or field | Does |
|---|---|
| `pipe(image, t=None)` | tracks one BGR frame and returns `Tracks`. Frames must come in order. `t` is the time in seconds; the default is frame number / 30 |
| `pipe.run_video(path, start_s=0.0, end_s=None, video_fps=None)` | yields `(Tracks, image)` for a video file. It takes about 30 frames per second whatever the video's rate, and stamps each with its real time |
| `pipe.reset()` | forget everything, before a new video |
| `pipe.speed()` | milliseconds per frame for each part (`detect`, `embed`, `camera`, `track`) |
| `pipe.tracker` | the tracker: `history(delay)` for final labels |
| `pipe.detector` | the detector object |

## `Tracks`

What every frame returns.

| Field | Type | Meaning |
|---|---|---|
| `ids` | int array (n,) | the identity shown now |
| `boxes` | float array (n, 4) | x1, y1, x2, y2 in pixels |
| `conf` | float array (n,) | detector confidence |
| `raw` | int array (n,) | the frame-to-frame (BoT-SORT) track underneath |
| `settled` | bool array (n,) | `False` while the identity may still change |
| `id_conf` | float array (n,) | estimated chance that the shown ID is right (NaN for `botsort`) |
| `temp` | bool array (n,) | an identical-avatar piece with a temporary ID (label "temp n"), not remembered |
| `step`, `t` | int, float | frame number and time in seconds |
| `waiting` | float array (k, 6) | x1, y1, x2, y2, confidence, raw track number of characters that are followed but have no ID yet. Filled by `FastPipeline`, else empty |

- `len(tracks)` is the number of characters with an ID. Characters in `waiting` are not counted and not iterated.
- Iterating gives one dict per character, with the keys `id`, `box`, `conf`, `raw`, `settled`, `id_conf`, `temp`
  and `label`.
- `tracks.to_row()` gives a JSON-ready dict: `{"step", "t", "tracks": [[id, x1, y1, x2, y2, conf, id_conf], ...]}`.

## Other functions

| Function | Does |
|---|---|
| `draw(image, tracks, thickness=2)` | a copy of the BGR image with each box and its ID drawn; a thin box with "?" while not settled |
| `list_trackers()` | the mode names you can pass |
| `load_config(name_or_path)` | a mode's config as a dict |
| `make_tracker(name_or_path, **overrides)` | the tracker alone, without detector or appearance models (for your own pipeline) |

A tracker made with `make_tracker` takes `FrameInput(boxes, step, t, embs, warp, image, looks)` in
`tracker.update(...)` and returns `Tracks`.

## Config options (`starfish_plus*`)

The JSON files in `rblx_track/configs/`. Any key can also be overridden as a keyword of `TrackerPipeline` or
`make_tracker`.

| Key | Meaning |
|---|---|
| `class` | the tracker class: `groups` (Starfish+) or `botsort` |
| `pair_model` | the learned same-player model |
| `botsort` | BoT-SORT settings: `proximity`, `appearance`, `buffer` (frames a lost track is kept) |
| `every` | seconds between groupings (0.25) |
| `background` | group in a background thread (live use). `False` makes runs repeatable |
| `weak_filter` | drop pieces shorter than `min_steps` frames with mean confidence under `min_conf` |
| `centre` | centre the appearance embeddings on the running mean of the video |
| `detector_boxes` | report the detector's box instead of the motion model's |
| `hide_undecided` | hold back a new piece until it is placed |
| `id_conf_model` | the calibration behind `id_conf` |
| `memory_s` | how far back (seconds) a returning player can be recognized (600) |
| `max_tracks`, `max_samples` | caps that keep the grouping fast on long runs |
| `history_s` | keep the per-frame output only this many seconds (long live runs without final labels). `None`: keep everything |
| `decision`, `attach`, `attach_at` | the grouping method (`cc`) and early placement of new pieces (after 3 looks) |
| `twins` | identical-avatar check; `{}` = on with defaults, `null` = off |
| `exclusive` | one shown ID, one box, and steadier IDs; `null` (default) = off, `{}` = the basic rules. On in `starfish_plus_120`, see [below](#identity-and-matching-rules). Needs `decision` `cc` |
| `pipeline` | the parts: `detector`, `encoder`, `camera_width`, `parallel`, `look_encoder` (below) |

`pipeline.detector`:

| Key | Meaning |
|---|---|
| `kind` | `"yolo"` (default), `"eagle"` or `"yolo+eagle"` |
| `path`, `imgsz`, `conf` | YOLO weights, input size, lowest confidence kept (0.05) |
| `engine_imgsz`, `gpu` | build a TensorRT engine at this (height, width) and prepare frames on the GPU (`starfish_plus_fast`) |
| `config`, `video`, `key_every` | for `"eagle"`: Eagle's setting (`fast`, `fastest`, `full`), video mode, full pass every n frames |
| `eagle`, `yolo`, `extra_conf`, `extra_iou` | for `"yolo+eagle"`: settings of each detector, and the confidence and overlap limit for Eagle's added boxes |

## Parts (`rblx_track.components`)

Each part can be built and passed to `TrackerPipeline` yourself.

| Class | What it is |
|---|---|
| `YoloDetector(path, imgsz=1536, conf=0.05, half=True)` | a YOLO `.pt` or `.engine` through Ultralytics |
| `GpuYoloDetector(path, imgsz=(864, 1536))` | a YOLO TensorRT engine with the frame prepared on the GPU |
| `EagleDetector(config="fast", video=True, key_every=10, conf=0.05)` | Eagle (`FastDetector`, or `VideoDetector` with `video=True`). Call `reset()` before a new video |
| `YoloPlusEagle(yolo=None, eagle=None, extra_conf=0.5, extra_iou=0.3)` | Orca's boxes plus Eagle's extra characters. `last` holds Eagle's own boxes of the last frame |
| `MaxDetectorAdapter(config=None, min_conf=0.05, half=True)` | the original Eagle in PyTorch (slow) |
| `RobloxReID`, `FastReID`, `TrtReID` | the Roblox appearance model: PyTorch, PyTorch half precision, TensorRT |
| `DinoLooks(checkpoint, engine=None)` | the DINOv2 recognition model |
| `CameraMotion(width=None)` | camera motion between frames (sparse optical flow); `width` shrinks the frame first |
| `export_engine(pt, imgsz)` | builds a TensorRT engine of a YOLO model, kept in `models/tracking/engines/` |

## Live at 120 frames a second (`rblx_track.fast`)

`FastPipeline` runs the models and the identity grouping of `starfish_plus_fast` with code built for live frames, plus
[rules](#identity-and-matching-rules) that keep the shown IDs unique and steadier. Use it instead of `TrackerPipeline` for screen capture and bots.

```python
from rblx_track.fast import FastPipeline

pipe = FastPipeline("starfish_plus_120", rate=120)   # rate: frames a second you will feed it
pipe.warmup((1440, 2560, 4))                         # optional: record the GPU work for this frame size
tracks = pipe(frame, t=seconds)                      # BGR or BGRA uint8, frames in order, t = capture time
pipe.close()                                         # stops the identity process
```

`tracks` is a [`Tracks`](#tracks) object: `ids`, `boxes`, `conf`, `id_conf` and `settled` per character, and `waiting` for
characters that have no ID yet.

How it is fast:

- Each TensorRT engine run is recorded once as a CUDA graph and replayed with one call. On Windows launching an engine
  layer by layer costs more processor time than the GPU needs to run it.
- One GPU kernel prepares the frame for the detector and another cuts the crops for the appearance models.
- Every frame gets the detector and fresh boxes. `match_rate` times a second (30, the rate the tracker was tuned at)
  a frame also gets the appearance model, the camera estimate, BoT-SORT and the recognition model, and is a sample
  for the identity grouping. The frames in between keep their IDs by box overlap with the last matched frame.
- The identity grouping runs in its own process, so a long regrouping in a crowded scene never freezes the boxes.
- The camera estimate runs on a small grey copy of the frame made on the GPU, away from the HUD and the player's own
  character.

Options and methods:

| | |
|---|---|
| `FastPipeline(config, rate=None, sync=False, history=False, camera=None)` | `rate`: frames a second (default: the config's 120). `sync=True`: the identity grouping runs inside the call (repeatable, for tests). `history=True`: keep everything for `history()` |
| `pipe.slots()` | a `FrameSlots` for handing frames over from a capture thread without an extra copy (see `examples/track_live.py`) |
| `pipe.history(delay=None)` | final labels, as for `TrackerPipeline` (needs `history=True`) |
| `pipe.speed()` | time per frame and per part, and the frames that took over 8.3 ms |
| `pipe.identity_stats()` | pieces remembered, last regrouping time, how far the labels are behind |
| `rblx_track.fast.run_clip(config, video, start, end, video_fps, rate, paced=True)` | runs a video stretch as live frames and returns the tracks and speed figures (a speed check without the game) |

Config options of `starfish_plus_120`: `identity` (the config whose tracker settings are used), `rate`, `match_rate`
(null: BoT-SORT on every frame, which scored lower), `answer_wait_ms` (how long a matched frame waits for its own
identity answer), `camera` (`{"kind": "corners"}` or the cheaper `{"kind": "grid"}`), and `engines`: add `detector`,
`reid` or `look` with a path to a TensorRT engine to swap a model. The detector engine must take `images` 1x3xHxW and
give `output0` 1x5xA (a one-class YOLO with external NMS using the pinned exporter defaults); the appearance and recognition engines take
`images` Nx3xhxw and give Nx512.

### Identity and matching rules

On in `starfish_plus_120`. The other modes do not use them.

`identity_set` holds settings placed on top of the `identity` config, here `exclusive`:

| Key of `exclusive` | Meaning |
|---|---|
| (always) | an ID is never on two boxes at once. Whoever showed it last keeps it, the other box goes on with its earlier ID or gets a temporary one. A second box on the same body is left out |
| `soft` | characters seen together for more steps than this (10) are never the same player |
| `nested` | a second box counts as lying on the same body when this share of the smaller one is covered (0.5) |
| `hyst`, `seen` | how much a regrouping prefers the names given so far, and those now on screen |
| `again` | compare a new character again at every further look, not only at the next regrouping |
| `as_shown` | a regrouping starts from the IDs that were really on screen |
| `own`, `own_rel` | a visible character keeps its ID unless the evidence for a change is better by `own` plus this share of its own evidence |
| `give` | that no longer holds when somebody else in view fits the ID better by this much (log-odds), so that a wrong ID can go back |
| `swap` | two players whose IDs got crossed are put right in one move |
| `early` | evidence needed to show a known ID at the first, second and third look |

Matching rules, each `null` = off:

| Key | Meaning |
|---|---|
| `still` | learns which characters stay on the screen while the camera turns (the player's own) |
| `alike` | a track does not go on with a detection that looks like somebody else |
| `far` | finds characters again that moved further than their own box in one step |
| `sway` | finds the common movement when the camera jerks |
| `first` | a new track is reported at once when its detection has at least this confidence (0.5) |
| `cut` | after a jump to another view, a track ends when the look differs by more than this (0.7). Needs the `corners` camera |
| `keep_apart` | two characters covered by one box keep two boxes for up to a second; `{}` = on |

For the earlier behaviour:

```python
pipe = FastPipeline("starfish_plus_120", still=None, alike=None, far=None, sway=None, first=None, cut=None,
                    keep_apart=None, identity_overrides={"exclusive": None})
```

## Video timing and errors

Call `pipe.reset()` between independent recordings. It clears prior detections, camera history and tracker state. Timing totals remain cumulative. The first sampled frame is `int(start_s * video_fps)` and has timestamp zero. Sampling continues from that frame with an integer stride. The end frame is exclusive. Pass positive finite rates and nonnegative times. If video metadata lacks a usable frame rate, the fallback is 30 fps. Supply `video_fps` to override it.

An unreadable file or failed seek raises an exception. If the live identity worker exits, the next submission raises an error and stops adding frames to the queue. A monitor capture error or failed writer also stops the video example. Use a separate output filename and keep the recording dimensions fixed. The live window overlay can resize and drops stale buffers when dimensions change. Its `--overlay-fps` must be positive.

## Script

```bash
python examples/track_video.py --source gameplay.mp4 --out tracked.mp4                            # starfish_plus
python examples/track_video.py --source gameplay.mp4 --tracker starfish_plus_eagle_orca --out tracked.mp4
python examples/track_video.py --source screen --show                                            # starfish_plus_fast; q to stop
python examples/track_live.py                                                                    # starfish_plus_120 overlay; F6 to stop
```

It saves the drawn video and the IDs of every frame. Video files default to `starfish_plus`, and the screen to
`starfish_plus_fast` (capped at 30 fps). Run `python examples/track_video.py --help` for all options.

## Limits

- Tuned at 30 frames per second. `run_video` and the screen mode keep that rate; `FastPipeline` tracks more frames
  but does its matching and identity work 30 times a second.
- One video at a time per pipeline: call `pipe.reset()` before the next one.
- TensorRT engines are tied to your GPU and TensorRT version.
- The final labels need the whole run in memory. For hours of live use, set `history_s`.
