# Eagle API

How to call Eagle, the most accurate detector in this repository, from Python. For what Eagle is and how well it
scores, see the [README](../README.md#eagle-details).

Run your code from the repository root (or add the repository folder to `sys.path`), so that `eagle` and the weights
in `models/` are found.

## Which class to use

| Class | Use it for | Seconds per 2560x1440 image (RTX 5080, median) |
|---|---|---|
| `Eagle()` | the original ensemble in PyTorch | 5.7 (2.8 with `half=True`) |
| `FastDetector("full")` | the original's boxes, as TensorRT FP16 engines | 0.81 |
| `FastDetector()` | images: the default choice | 0.34 |
| `FastDetector("fastest")` | images, when time matters more than the last bit of accuracy | 0.24 |
| `VideoDetector()` | the frames of one video, in order | about 30% under `"fastest"` on video frames |

All of them return the same `Detections` object. Accuracy of each setting: see the [README](../README.md#eagle-details).

### What each setting does

Every setting runs the same three stages. They differ in how many passes each stage makes and how the passes run.

1. **Models x views:** several detectors look at the image in different ways: the whole frame at some size, the
   mirrored frame, or a grid of overlapping tiles (2x2, 3x3, 4x4) so small characters are seen larger. All boxes are
   merged by weighted box fusion, where a view only counts for or against a box if it could see that spot.
2. **Zoom:** likely characters (confidence 0.3 or more) are cut out with surroundings 4 times their height and
   predicted again closer up. These close-ups are fused in as extra views.
3. **Box tightening:** each box (confidence 0.1 or more) is predicted again in a crop twice its size. Where the
   close-up box agrees (IoU 0.8 or more), the box moves halfway toward it.

| Setting | Stage 1 | Zoom | Tightening | Public test set mAP50-95 |
|---|---|---|---|---|
| `Eagle()` | 14 members from five models (four RF-DETR, one YOLO), 59 passes, PyTorch | up to 20 crops, 8 passes each (four RF-DETR models, plain and mirrored) at 1536 px | one RF-DETR model, plain and mirrored, at 1536 px | 81.2 |
| `FastDetector("full")` | the same as `Eagle()` | the same | the same | 81.1 |
| `FastDetector()` ("fast") | 7 members, 26 passes | up to 10 crops, 4 passes each at 1536 px | the same model at 1024 px | 81.0 |
| `FastDetector("fastest")` | as "fast", but 3x3 tiles run only where a whole-frame box has its centre | as "fast" | as "fast" | 80.9 |
| `VideoDetector()` | "fast" every 10th frame; in between, the whole-frame views only | on the previous frame's boxes, in the same GPU batch | as "fast" | (video only) |

- **`Eagle()`**: the original, in PyTorch. Each crop is cut on the CPU and run on its own.
- **`"full"`**: the original's settings, made fast by how they run, not by doing less:
  - every RF-DETR pass is a TensorRT FP16 engine (about 3 times faster per pass);
  - the frame is uploaded to the GPU once, and every crop is cut and resized there;
  - crops that use the same model and size run together in batches.

  Its boxes match the original's within half-precision noise.
- **`"fast"`** (the default): the "full" engine with fewer passes. Members, zoom and tightening sizes were chosen on
  tuning images (never the test sets) by accuracy gained per millisecond. It is the best trade-off for images.
- **`"fastest"`**: "fast" plus tile skipping.
  - The whole-frame passes run first.
  - The 3x3 tile passes then run only on tiles that hold the centre of a whole-frame box at confidence 0.1 or more,
    typically 6 of 18 tiles.
  - A skipped tile does not vote against any box.
  - It loses the few characters that only the tiles find, such as very small or partly hidden ones.
- **`VideoDetector()`**: for the frames of one video, in order.
  - Every 10th frame gets a full "fast" pass.
  - The frames in between reuse the previous frame's boxes to place the zoom crops, so all their passes fit in one
    GPU batch, and they skip the tiles.
  - On held-out gameplay clips it scored 0.6 points under "fastest" frame by frame, about a third faster.

`FastDetector` and `VideoDetector` need a CUDA GPU, TensorRT (for example `pip install tensorrt-cu12`) and
`onnxconverter-common`. The first use of each model and input size builds a TensorRT engine in `models/eagle/engines/`
(about a minute each, 11 engines for the fast setting, about 0.8 GB). Engines are tied to your GPU and TensorRT version.

## Quick start

```python
import cv2
from eagle import FastDetector

det = FastDetector()                     # engines are built on first use
d = det.predict("screenshot.png")        # a path or a BGR numpy array (as from cv2.imread)
sure = d.above(0.4)
for (x1, y1, x2, y2), conf in zip(sure.boxes, sure.conf):
    print(round(x1), round(y1), round(x2), round(y2), round(float(conf), 2))

img = cv2.imread("screenshot.png")
cv2.imwrite("drawn.jpg", d.draw(img, thr=0.4))
with open("screenshot.txt", "w") as f:
    f.write("\n".join(sure.to_yolo_lines()) + "\n")   # a YOLO label file
```

Video:

```python
from eagle import VideoDetector

det = VideoDetector()
for n, t, d in det.predict_video("clip.mp4", fps=10):     # frame number, seconds, Detections
    print(n, round(t, 1), len(d.above(0.4)))
```

## `Detections`

What every `predict` returns.

| Field | Type | Meaning |
|---|---|---|
| `boxes` | `np.ndarray` (n, 4), float32 | x1, y1, x2, y2 in pixels of the input image |
| `conf` | `np.ndarray` (n,), float32 | confidence, sorted high to low |
| `width`, `height` | int | size of the input image |

`predict` returns every box down to very low confidence (0.001 and up), which is what mAP needs. For use, cut with
`above()`: 0.4 is a good default; use 0.2 to 0.3 when a missed character costs more than an extra box.

| Method | Returns |
|---|---|
| `len(d)` | number of boxes |
| `d.above(thr)` | a new `Detections` with the boxes at confidence `thr` or more |
| `d.to_yolo_lines(with_conf=False)` | YOLO label lines `"0 cx cy w h"` (normalized), boxes clipped to the image and boxes under 1 px dropped. `with_conf=True` adds the confidence as a sixth column, for review tools only: Ultralytics training rejects six-column labels. It does not cut by confidence, so call `above()` first |
| `d.draw(img, thr=0.5, color=(0, 220, 255))` | a copy of the BGR image `img` with every box at `thr` or more and its confidence drawn |

## `Eagle` (`MaxDetector`)

```python
Eagle(config=None, device="cuda:0", root=<repository folder>, half=False)
```

| Argument | Meaning |
|---|---|
| `config` | `None` = `eagle/config.json`; a path to a config JSON; or a config dict |
| `device` | torch device, for example `"cuda:0"` or `"cuda:1"` |
| `root` | folder that relative model paths in the config are resolved against |
| `half` | run the RF-DETR members in half precision: about 2x faster, the same boxes within noise |

- `predict(image, return_debug=False)`: `image` is a path or a BGR array. Returns `Detections`, or
  `(Detections, debug)` with `return_debug=True`. `debug` holds `"stage1": (boxes, conf)` and, with zoom on,
  `"zoom": (boxes, conf, regions)`.
- Models load on first use.

## `FastDetector`

```python
from eagle import FastDetector
FastDetector(config=None, device="cuda:0", root=<repository folder>, engine_dir=None)
```

The same three stages as `Eagle`, with the RF-DETR passes as TensorRT FP16 engines and all cropping and resizing on
the GPU.

| Argument | Meaning |
|---|---|
| `config` | `None` or `"fast"` = `eagle/fast_config.json`; `"fastest"` = `eagle/fastest_config.json` (tiles only where a whole-frame pass found something); `"full"` = `eagle/config.json` (the original's settings); or a path or dict |
| `device` | CUDA device. With an index (`"cuda:1"`) it becomes the current device, because TensorRT runs there |
| `engine_dir` | where engines are kept; default `models/eagle/engines` |

- `predict(image, return_debug=False)`: as in `Eagle`.
- `warmup()`: loads (or builds) every engine the config uses and runs each once. Call it before timing anything.
- `times`: a dict filled by each `predict`:
  - `stage1`, `fuse1`, `zoom`, `refine`, `total`: seconds per stage;
  - `zoom_regions`: number of zoom crops;
  - `refine_boxes`: number of boxes tightened;
  - `tiles_run`, `tiles_total`: tile crops run and tile crops in the config.

Time grows with the number of characters, because zoom and tightening run once per character.

## `VideoDetector`

```python
from eagle import VideoDetector
VideoDetector(config=None, key_every=10, tiles="none", tile_thr=0.1, zoom_from="prev", yolo_tiles="none",
              light_members=None, **kw)       # kw: device, root, engine_dir, passed on to FastDetector
```

A `FastDetector` for the frames of one video, given in order:
- Every `key_every`-th frame (and the first, and any frame whose size changed) gets a full pass.
- The frames in between get a light pass, built from the previous frame's boxes:
  - the whole-frame views of the config;
  - tile views, depending on `tiles`;
  - zoom crops placed on the previous frame's boxes, run in the same GPU batch and fused once;
  - box tightening as usual.

| Argument | Meaning |
|---|---|
| `config` | as in `FastDetector`; used for the full passes and for the views of the light passes |
| `key_every` | a full pass every this many frames (counted in frames given to `predict`) |
| `tiles` | RF-DETR tile views on light frames: `"none"`; `"prev"` = only tiles holding the centre of a previous box at `tile_thr` or more; `"all"` |
| `yolo_tiles` | the same for the YOLO member's tiles |
| `tile_thr` | confidence a previous box needs to keep its tile (with `"prev"`) |
| `zoom_from` | `"prev"` = zoom crops on the previous frame's boxes (one GPU round); `"current"` = on this frame's boxes (a second round, as in `FastDetector`) |
| `light_members` | optional list of `(model, view)` pairs: only these stage-1 members run on light frames |

- `predict_video(source, fps=10.0, start=0.0, end=None)`: opens a video file (anything `cv2.VideoCapture` opens) and
  yields `(frame number, time in seconds, Detections)`.
  - Use a positive finite `fps` or `None` for every frame. The fallback for missing or invalid source rate metadata is 30 fps. Start and end times are nonnegative seconds. A frame at exactly `end` is included.
  - An unreadable image, a failed seek or a failed TensorRT operation raises an exception. For folder prediction, use distinct filename stems so two inputs cannot write the same label file.
  - `start` and `end` are in seconds.
  - It calls `reset()` itself.
  - `key_every` counts the frames it takes, so `fps=10` with `key_every=10` gives one full pass per second.
- `predict(image)`: one frame. Feed the frames of one video in order.
- `reset()`: forget the previous frame. Call it before each new video when you call `predict` yourself.
- `last_key`: `True` if the last `predict` ran a full pass.
- `times`: as in `FastDetector`.

Frames you read yourself:

```python
import cv2
from eagle import VideoDetector

det = VideoDetector("fastest", key_every=30)
det.reset()
cap = cv2.VideoCapture("clip.mp4")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    d = det.predict(frame)
```

Do not share one `VideoDetector` between two videos at the same time: it keeps the previous frame's boxes.

## Eagle inside the tracker

The offline tracker config `starfish_plus_eagle_orca` uses Orca's boxes plus Eagle's confident boxes (0.5+) where Orca has none
(`rblx_track.components.YoloPlusEagle`, Eagle in video mode). Eagle alone (`EagleDetector`, config
`kind: "eagle"`, config `starfish_plus_eagle`) tracked worse, because its extra weak boxes split players into more
pieces than the grouping step was trained on. On the test recordings the union scores about the same as Orca alone
(within noise), so the default `starfish_plus` stays on Orca.

```python
from rblx_track import TrackerPipeline
pipe = TrackerPipeline("starfish_plus_eagle_orca", background=False)    # offline: Orca + Eagle, several minutes per minute of video
for tracks, frame in pipe.run_video("gameplay.mp4"):
    pass
final = pipe.tracker.history(None)
```

`starfish_plus_fast` (Orca, TensorRT) is the real-time version, and `starfish_plus` the one with Orca boxes alone in
PyTorch (about 5 times faster).

## Config files

JSON, in `eagle/`:
- `config.json`: the original Eagle;
- `fast_config.json`;
- `fastest_config.json`.

A config dict with the same keys can be passed instead of a path.

```json
{
  "models": {"giraffe": {"path": "models/rblx-rfdetr-giraffe.pth"},
             "yolo_2048": {"path": "models/eagle/rblx-yolo-2048.pt", "imgsz": 2048}},
  "stage1": {"members": [{"model": "giraffe", "view": "full@1536", "weight": 1.0, "coord_weight": 1.0}],
             "iou_thr": 0.8, "skip": 0.02, "topk": 300, "min_tile_side": 0, "conf_power": {},
             "skip_empty_tiles": {"thr": 0.1}},
  "max_det": 300,
  "zoom": {"enabled": true, "lo": 0.3, "hi": 1.0, "max_regions": 10, "ctx": 4.0, "min_frac": 0.25,
           "views": [["giraffe", false, 1536]], "iou_thr": 0.8, "skip": 0.02, "weight": 1.0, "coord_weight": 1.0},
  "refine": {"enabled": true, "min_conf": 0.1, "max_boxes": 60, "ctx": 2.0, "min_frac": 0.1, "alpha": 0.5,
             "min_iou": 0.8, "views": [["giraffe", false, 1024], ["giraffe", true, 1024]]}
}
```

### `models`

Name to `path` (`.pth` = RF-DETR, `.pt` = YOLO) and optional `imgsz` (YOLO input size).

### `stage1` (models x views, merged by weighted box fusion)

- `members`: each runs one `model` on one `view`.
  - `full@S`: the whole frame at S px.
  - `flip@S`: the mirrored frame.
  - `tiles<g>@S`: g x g overlapping tiles.
  - `tflip<g>@S`: tiles of the mirrored frame.
  - A member's `weight` scales its vote, and `coord_weight` its pull on box positions.
- `iou_thr`: fusion IoU.
- `skip`: boxes under this confidence are dropped per view.
- `topk`: boxes kept per view.
- `min_tile_side`: tile views are skipped on images smaller than this.
- `conf_power`: per-model exponent on confidences.
- `skip_empty_tiles` (`FastDetector` only): run RF-DETR tiles only where a whole-frame box at `thr` or more has its
  centre.

### `zoom` (crops around likely characters, predicted again closer up)

- Boxes with confidence between `lo` and `hi` get a crop, at most `max_regions` of them.
- The crop is `ctx` times the box height, and at least `min_frac` of the frame height.
- `views`: a list of `[model, mirrored, input size]`. `config.json` uses `models`, `flip` and `size` instead.

### `refine` (box tightening)

- Each box at `min_conf` or more (at most `max_boxes`) is predicted again in a crop `ctx` times its size.
- Where the close-up box overlaps at IoU `min_iou` or more, the box moves `alpha` of the way toward it.
- `views`: as in zoom.

## Script

```bash
python examples/eagle_predict.py --source screenshots/ --out eagle_out --draw            # the original Eagle
python examples/eagle_predict.py --source screenshots/ --out eagle_out --fast fastest    # TensorRT: fast, fastest or full
```

It writes these files:
- `labels/`: 5-column YOLO labels at `--label-conf` (default 0.4) or more, clipped, ready for training.
- `labels_conf/` (with `--save-conf`): a sixth confidence column, down to `--min-conf`.
- `drawn/` (with `--draw`): images with the boxes drawn.
