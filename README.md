<div align="center">
  <p>
    <a href="https://github.com/rolpon-cpp/roblox-yolo-detector">
      <img width="100%" src="assets/roblox_yolo_bg.png" alt="Roblox YOLO banner"></a>
  </p>

<h1 align="center">Roblox YOLO</h1>

<div>
    <a href="https://docs.ultralytics.com/models/yolo26/"><img src="https://img.shields.io/badge/YOLO-26-blue" alt="YOLO26"></a>
    <a href="https://docs.ultralytics.com/tasks/detect/"><img src="https://img.shields.io/badge/task-detection%20%2B%20tracking-green" alt="Detection and tracking"></a>
    <a href="#-models"><img src="https://img.shields.io/badge/mAP50--95-up%20to%2081%25-brightgreen" alt="mAP50-95 up to 81%"></a>
    <a href="#-tracking"><img src="https://img.shields.io/badge/tracking%20IDF1-77%25-brightgreen" alt="Tracking IDF1 77%"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-lightgrey" alt="License AGPL-3.0"></a>
    <br>
    <a href="https://github.com/roboflow/rf-detr"><img src="https://img.shields.io/badge/RF--DETR-Small-6706CE" alt="RF-DETR Small"></a>
    <a href="https://developer.nvidia.com/tensorrt"><img src="https://img.shields.io/badge/TensorRT-FP16-76B900?logo=nvidia&logoColor=white" alt="TensorRT FP16"></a>
    <a href="https://universe.roboflow.com/rolpon/roblox-yolo26-dataset"><img src="https://img.shields.io/badge/Roboflow-dataset-6706CE?logo=roboflow&logoColor=white" alt="Dataset on Roboflow"></a>
    <a href="https://universe.roboflow.com/rolpon/roblox-public-200img-set"><img src="https://img.shields.io/badge/Roboflow-test%20set-6706CE?logo=roboflow&logoColor=white" alt="Test set on Roboflow"></a>
    <a href="https://github.com/rolpon-cpp/roblox-yolo-detector"><img src="https://img.shields.io/github/stars/rolpon-cpp/roblox-yolo-detector?logo=github" alt="GitHub stars"></a>
</div>
</div>
<br>

Roblox YOLO finds and follows [Roblox](https://www.roblox.com/) characters in screenshots, videos and live gameplay. It has three parts:

- **Four detectors** that find every character in a frame: three built on [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) and one on [RF-DETR](https://github.com/roboflow/rf-detr), from a 1.5 ms nano model to the most accurate single model.
- **Eagle**, an ensemble of five detectors for maximum accuracy (about 81% mAP50-95 on the test set). As TensorRT engines it takes 0.24 to 0.8 s per frame (5.7 s in PyTorch), so it is meant for labeling and offline work.
- **Starfish+**, a tracker that gives every character an ID and keeps it while they move, overlap, and leave the screen and come back. It runs in real time on a modern NVIDIA GPU.

Every model predicts one class, `character`: player avatars, NPCs, custom rigs and dead characters. The training data covers gameplay from several hundred Roblox games. The YOLO models run in [PyTorch](https://pytorch.org/) or as [ONNX](https://onnx.ai/) and [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) exports.

<p align="center">
  <img width="100%" src="assets/tracking-demo.webp" alt="Starfish+ tracking three custom avatars that move, overlap and come back, each keeping its ID">
  <br><sub>Starfish+ on a held-out recording: each character keeps its ID while they cross, overlap and leave the view.</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/Rolpon/roblox-yolo-detector"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Try%20it%20online-Hugging%20Face%20Space-FFD21E" alt="Try it online on Hugging Face"></a>
</p>

Try the detectors without installing anything: drop a screenshot into the [online demo](https://huggingface.co/spaces/Rolpon/roblox-yolo-detector). It runs in your browser, so your image never leaves your computer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-dark.png">
  <img width="100%" src="assets/performance.png" alt="mAP50-95 against time per frame for Cheetah, Rabbit, Orca, Giraffe and Eagle, with TensorRT FP16 and PyTorch FP32">
</picture>

**Contents:** [What you can build](#-what-you-can-build) · [Documentation](#-documentation) · [Models](#-models) · [Tracking](#-tracking) · [Training](#-training) · [Labeling specification](#-labeling-specification) · [Limitations](#-limitations) · [License](#-license)

## 🎮 What you can build

- **Game AI:** give NPCs or agents in your own experience or in Roblox Studio eyes, so they can find, follow or avoid characters and tell them apart.
- **Video analysis:** count players, follow each character through a clip, or find the busiest moments in hours of gameplay.
- **Dataset labeling:** pre-label new Roblox screenshots and only fix the mistakes, instead of drawing every box by hand ([how the training data was labeled](https://www.youtube.com/watch?v=3P5Tr6R4R_I)).
- **Fun projects:** [Bad Apple, but it's Roblox screenshots](https://www.youtube.com/watch?v=IgFRKvPhpbA) rebuilds the music video out of thousands of tiny screenshots from the training data.

## 📄 Documentation

[Start here with a fresh installation](docs/SETUP.md). The guide includes a CPU example using an included image, GPU setup, and checks for common failures.

Installation and usage are below. For training, validation, prediction and export in depth, see the [Ultralytics Docs](https://docs.ultralytics.com/) and the [RF-DETR documentation](https://rfdetr.roboflow.com/).

<details open>
<summary>Install</summary>

Clone the repository and install the requirements in a [**Python>=3.10**](https://www.python.org/) environment with [**PyTorch**](https://pytorch.org/get-started/locally/). For GPU inference, install a CUDA build of PyTorch first, using the [PyTorch install selector](https://pytorch.org/get-started/locally/).

[![Ultralytics on PyPI](https://img.shields.io/pypi/v/ultralytics?logo=pypi&logoColor=white&label=ultralytics)](https://pypi.org/project/ultralytics/) [![rfdetr on PyPI](https://img.shields.io/pypi/v/rfdetr?logo=pypi&logoColor=white&label=rfdetr)](https://pypi.org/project/rfdetr/) [![Python versions](https://img.shields.io/pypi/pyversions/ultralytics?logo=python&logoColor=gold)](https://pypi.org/project/ultralytics/)

```bash
git clone https://github.com/rolpon-cpp/roblox-yolo-detector
cd roblox-yolo-detector
pip install -r requirements.txt
```

Giraffe and Eagle also need the [`rfdetr`](https://pypi.org/project/rfdetr/) package. Fast Eagle, the TensorRT tracker profiles and the real-time overlays need the [TensorRT](https://developer.nvidia.com/tensorrt) Python package that matches the CUDA version of your PyTorch build (for example `tensorrt-cu12` for CUDA 12), fast Eagle also needs `onnxconverter-common`, and the live tracker at 120 frames a second also needs [CuPy](https://cupy.dev/) for the same CUDA version:

```bash
pip install rfdetr==1.11.2
pip install tensorrt-cu12
pip install onnxconverter-common
pip install "cupy-cuda12x[ctk]"
```

Check that everything is in place (each missing part is named with the command that fixes it; `--build` also builds the tracker's TensorRT engines for your GPU and times the live tracker):

```bash
python check_setup.py
python check_setup.py --build
```

For other ways to install the frameworks, see the Ultralytics [Quickstart Guide](https://docs.ultralytics.com/quickstart/) and the [RF-DETR repository](https://github.com/roboflow/rf-detr).

</details>

<details open>
<summary>Usage</summary>

### CLI

Run a YOLO model from the command line with the `yolo` command:

```bash
yolo predict model=models/rblx-yolo-orca.pt source=screenshot.png conf=0.5
```

Each model file stores its input size, so `imgsz` is not needed. See the [CLI Docs](https://docs.ultralytics.com/usage/cli/) for more options.

### Python

The YOLO models load with the Ultralytics [Python API](https://docs.ultralytics.com/usage/python/) and accept the same [configuration arguments](https://docs.ultralytics.com/usage/cfg/) as the CLI:

```python
from ultralytics import YOLO

model = YOLO("models/rblx-yolo-orca.pt")
results = model("screenshot.png", conf=0.5)

for box in results[0].boxes:
    print(box.xyxy[0].tolist(), box.conf.item())

results[0].show()  # display the image with its boxes
```

See [Predict mode](https://docs.ultralytics.com/modes/predict/) for videos, folders and streams.

<details><summary>Giraffe (RF-DETR)</summary>

```python
from PIL import Image
from rfdetr import RFDETR

model = RFDETR.from_checkpoint("models/rblx-rfdetr-giraffe.pth")
detections = model.predict(Image.open("screenshot.png"), threshold=0.5)

for box, conf in zip(detections.xyxy, detections.confidence):
    print(box.tolist(), float(conf))
```

`predict` returns [supervision](https://supervision.roboflow.com/) `Detections`. Pass a path that includes a folder, as above, or an absolute path: a bare file name is looked up in RF-DETR's download cache instead.

</details>

<details><summary>Eagle (maximum accuracy)</summary>

```python
from eagle import Eagle

det = Eagle(half=True)                 # half=True runs the RF-DETR members in half precision, about 2x faster on a GPU
d = det.predict("screenshot.png")      # a path or a BGR image array
sure = d.above(0.4)                    # boxes at confidence 0.4 or more

for box, conf in zip(sure.boxes, sure.conf):
    print(box.tolist(), float(conf))  # x1, y1, x2, y2 in pixels
```

Run it from the repository root, so that it finds the weights in `models/`. For a whole folder, with label files and drawn copies:

```bash
python examples/eagle_predict.py --source screenshots/ --out eagle_out --draw --half
```

Eagle loads five models at once and needs a CUDA GPU to be practical.

**Fast Eagle** runs the same pipeline as TensorRT FP16 engines, in a fraction of a second per frame. The engines are built for your GPU on first use (about a minute each, in `models/eagle/engines/`):

```python
from eagle import FastDetector, VideoDetector

det = FastDetector()                  # "fastest" skips empty tiles; "full" keeps the original settings
d = det.predict("screenshot.png")

for n, t, d in VideoDetector().predict_video("gameplay.mp4", fps=10):   # video frames in order
    print(n, round(t, 1), len(d.above(0.4)))
```

```bash
python examples/eagle_predict.py --source screenshots/ --out eagle_out --fast
```

Every setting (what `fast`, `fastest`, `full` and video mode each do), class, argument and config option is described in the [Eagle API](docs/EAGLE_API.md).

</details>

<details><summary>Tracking (Starfish+)</summary>

```python
import cv2
from rblx_track import TrackerPipeline, draw

pipe = TrackerPipeline("starfish_plus_fast")      # "starfish_plus" runs without TensorRT

for tracks, frame in pipe.run_video("gameplay.mp4"):
    for t in tracks:                              # one dict per character
        print(t["id"], t["box"], t["id_conf"])    # ID, x1 y1 x2 y2 in pixels, chance the ID is right
    cv2.imshow("Starfish+", draw(frame, tracks))
    if cv2.waitKey(1) == ord("q"):
        break

final = pipe.tracker.history(None)                # every frame relabelled with hindsight
```

Run it from the repository root, or add the repository folder to `sys.path`. For live frames, call `pipe(frame)` once per frame instead of `run_video`. The ready-made script tracks a video file or the screen, and saves the drawn video and the IDs of every frame:

```bash
python examples/track_video.py --source gameplay.mp4 --out tracked.mp4
python examples/track_video.py --source screen --tracker starfish_plus_fast --show   # press q to stop
```

The first run of `starfish_plus_fast` builds TensorRT engines for your GPU in `models/tracking/engines/`, and the first run of `starfish_plus_eagle_orca` builds Eagle's engines in `models/eagle/engines/`; each takes a few minutes once. Video files default to `starfish_plus`, the screen to `starfish_plus_fast`. See [Tracking](#-tracking) for how it works and how well. Every mode (what `starfish_plus`, `starfish_plus_fast` and the Eagle modes each do), class and option is described in the [Tracker API](docs/TRACKER_API.md).

</details>

<details><summary>Live tracking at 120 frames a second</summary>

[`examples/track_live.py`](examples/track_live.py) draws every character's box and ID over the Roblox window, up to 120 frames a second. It runs Starfish+ through `rblx_track.fast.FastPipeline` (config `starfish_plus_120`): about 3 ms a frame at 1440p on an RTX 5080, with the identity grouping in its own process so it never freezes the boxes. It needs Windows, an NVIDIA GPU, TensorRT and CuPy.

```bash
python examples/track_live.py                 # start Roblox first; F6 quits
python examples/track_live.py --bench 30      # 30 s speed check: time per frame, skipped frames
```

The first run builds the TensorRT engines for your GPU (a few minutes, once). In your own code:

```python
from rblx_track.fast import FastPipeline

pipe = FastPipeline()                         # configs/starfish_plus_120.json
pipe.warmup((1440, 2560, 4))                  # optional: prepare the GPU for this frame size
tracks = pipe(frame, t=seconds)               # BGR or BGRA uint8 frames, in order
print(tracks.ids, tracks.boxes, tracks.id_conf)
pipe.close()
```

See [Live at 120 frames a second](docs/TRACKER_API.md#live-at-120-frames-a-second-rblx_trackfast) for how it works and its options.

</details>

<details><summary>Export</summary>

Export the YOLO models to [ONNX](https://docs.ultralytics.com/integrations/onnx/) or [TensorRT](https://docs.ultralytics.com/integrations/tensorrt/) with [Export mode](https://docs.ultralytics.com/modes/export/). Use a fixed 16:9 input that matches the model, so a 16:9 frame fills it without padding:

| Model | Export `imgsz` |
|---|---|
| Cheetah | `[576, 1024]` |
| Rabbit | `[736, 1280]` |
| Orca | `[864, 1536]` |

```python
from ultralytics import YOLO

model = YOLO("models/rblx-yolo-orca.pt")
model.export(format="onnx", imgsz=[864, 1536])
model.export(format="engine", quantize="fp16", dynamic=False, batch=1, imgsz=[864, 1536])
```

TensorRT engines must be built on the GPU that will run them. Giraffe exports with RF-DETR's own `model.export()`; see the [RF-DETR documentation](https://rfdetr.roboflow.com/).

</details>

<details><summary>Real-time overlay (TensorRT only)</summary>

[`examples/real_time_inference.py`](examples/real_time_inference.py) draws live boxes over the Roblox window, without IDs (for boxes with IDs, use [`examples/track_live.py`](examples/track_live.py) above). It captures the game window with [windows-capture](https://pypi.org/project/windows-capture/), runs a TensorRT engine with resizing and [non-maximum suppression](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) on the GPU, follows characters with [ByteTrack](https://arxiv.org/abs/2110.06864), and draws the boxes on a transparent, click-through [pygame-ce](https://pyga.me/) window.

> [!IMPORTANT]
> The real-time overlay only works with **TensorRT engines**. It does not load `.pt` or `.pth` files and does not support Giraffe. It needs Windows, an NVIDIA GPU and the TensorRT Python package.

1. Build the engine (the example uses Cheetah by default):

   ```bash
   yolo export model=models/rblx-yolo-cheetah.pt format=engine quantize=fp16 batch=1 imgsz=576,1024
   ```

2. Start Roblox, then run the example from the repository root:

   ```bash
   python examples/real_time_inference.py
   ```

3. Stop it with Ctrl+C in the console. To use Rabbit or Orca, export it with its `imgsz` from the table above and change `ENGINE` at the top of the script.

</details>

</details>

## ✨ Models

<p align="center">
  <img width="100%" src="assets/detections.jpg" alt="Orca detections on nine test screenshots from different Roblox games">
  <br><sub>Orca on held-out test screenshots: shooters, a crowded lobby, dark corridors, far-away players, unusual avatars and a busy UI.</sub>
</p>

There are four single models, from the fastest (Cheetah) to the most accurate (Giraffe), plus Eagle, which combines five models for the best accuracy:

- **Orca** is the recommended model when an NVIDIA GPU is available, and the one the tracker uses.
- **Rabbit** and **Cheetah** are for lower-end hardware.
- **Giraffe** is the most accurate single model, for about four to seven times Orca's time per frame.
- **Eagle** adds about eight more points of mAP on top of Giraffe, but needs 0.24 to 0.8 s per frame as TensorRT engines (several seconds in PyTorch).

<table align="center">
<tr>
<td align="center" width="20%"><img src="assets/cheetah.png" alt="Cheetah" width="150"/><br/><b>59.3</b><br/><sub>mAP50-95</sub><br/><sub>1.6 ms per frame</sub></td>
<td align="center" width="20%"><img src="assets/rabbit.png" alt="Rabbit" width="150"/><br/><b>61.9</b><br/><sub>mAP50-95</sub><br/><sub>1.5 ms per frame</sub></td>
<td align="center" width="20%"><img src="assets/orca.png" alt="Orca" width="150"/><br/><b>71.6</b><br/><sub>mAP50-95</sub><br/><sub>2.2 ms per frame</sub></td>
<td align="center" width="20%"><img src="assets/giraffe.png" alt="Giraffe" width="150"/><br/><b>72.7</b><br/><sub>mAP50-95</sub><br/><sub>9.3 ms per frame</sub></td>
<td align="center" width="20%"><img src="assets/eagle.png" alt="Eagle" width="150"/><br/><b>81.2</b><br/><sub>mAP50-95</sub><br/><sub>0.24 to 0.8 s per frame</sub></td>
</tr>
</table>

<p align="center"><sub>mAP50-95 on the held-out test set; time per frame on an RTX 5080 as TensorRT FP16 (Eagle: several engines, see below).</sub></p>

<details open><summary>Detection (Roblox test set)</summary>

See the [Detection Docs](https://docs.ultralytics.com/tasks/detect/) for usage examples. All five detect one class, `character`.

| Model | Architecture | size<br><sup>(pixels)</sup> | mAP<sup>test<br>50-95</sup> | mAP<sup>test<br>50</sup> | Speed<br><sup>RTX 5080 PyTorch FP32<br>(ms)</sup> | Speed<br><sup>RTX 5080 TensorRT FP16<br>(ms)</sup> | params<br><sup>(M)</sup> | FLOPs<br><sup>(B)</sup> |
|---|---|---|---|---|---|---|---|---|
| [Cheetah](models/rblx-yolo-cheetah.pt) | [YOLO26n](https://docs.ultralytics.com/models/yolo26/) | 1024 | 59.3 | 78.4 | 5.3 | 1.6 | 2.5 | 8.3 |
| [Rabbit](models/rblx-yolo-rabbit.pt) | [YOLO26n](https://docs.ultralytics.com/models/yolo26/) | 1280 | 61.9 | 79.9 | 5.6 | 1.5 | 2.5 | 13.6 |
| [Orca](models/rblx-yolo-orca.pt) | [YOLO26s](https://docs.ultralytics.com/models/yolo26/) | 1536 | 71.6 | 87.9 | 9.5 | 2.2 | 9.9 | 74.5 |
| [Giraffe](models/rblx-rfdetr-giraffe.pth) | [RF-DETR Small](https://github.com/roboflow/rf-detr) | 1536 | 72.7 | 90.0 | 62.4 | 9.3 | 34.9 | 431.4 |
| [Eagle](#eagle-details) | Ensemble: 4 RF-DETR and 1 YOLO26s | 1408 to 2304 | 81.2 | 92.1 | 5,739 (2,772 with `half=True`) | not exported | not applicable | not applicable |

- **mAP<sup>test</sup>** values are single-model, single-scale results on a held-out test set of 200 screenshots at 2560x1440, with 506 labeled characters and 32 images without characters. No test images, and no training images of the same scenes, were used in training. See [YOLO Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/) for what the metrics mean.
- YOLO scores come from [`yolo val`](https://docs.ultralytics.com/modes/val/) at each model's input size, for example `yolo val model=models/rblx-yolo-orca.pt data=test.yaml`. `yolo val` cannot load RF-DETR, so Giraffe's predictions were scored with the same matching code; on Orca this method reads within 0.1 of `yolo val`. The [public test set](https://universe.roboflow.com/rolpon/roblox-public-200img-set) holds 199 of the 200 images, so a rerun differs slightly.
- **Speed** is measured on an NVIDIA RTX 5080 at batch 1 with 2560x1440 frames. PyTorch FP32 times are end to end (resizing, network and decoding). TensorRT FP16 times cover the network only, and FP16 engines score within 0.2 mAP of the PyTorch models. The two nano engines are limited by launch overhead on this GPU, so their times are equal within measurement noise. The updated Orca (December 2026) has the same architecture and input size as the previous one, so its speed is unchanged.
- **params** and **FLOPs** are counted for each released file at its input size: 16:9 for YOLO (for example 1536x864) and 1536x1536 for Giraffe, which resizes every frame to a square. Giraffe's weights are stored in half precision to stay under GitHub's file size limit; on the test set it scores the same as the full-precision model.

</details>

<details><summary id="eagle-details">Eagle (maximum accuracy, offline)</summary>

Eagle is not one network. It runs five models (four RF-DETR models and one YOLO26s, in [`models/eagle/`](models/eagle) and [`models/`](models)) on many versions of each frame: the whole frame at several sizes, the mirrored frame, and grids of zoomed-in tiles, 59 model passes in all. Then it:

1. **Merges** all boxes with a weighted box fusion. A view only counts against a box if it could see that box (a tile cannot see a box outside it).
2. **Zooms in** again on the most likely characters and fuses the close-up results in.
3. **Tightens** each confident box with a close-up look, which moves its edges toward the close-up box.

The settings are in [`eagle/config.json`](eagle/config.json) and the code is in [`eagle/`](eagle).

| Stage | mAP<sup>test<br>50-95</sup> |
|---|---|
| Giraffe alone | 72.7 |
| Eagle, models and views only | 79.9 |
| + zoom | 80.8 |
| + box tightening (final) | 81.2 |

- The final row was measured again from this repository: the code in `eagle/`, the released weights, Ultralytics 8.4.213, all 200 test images, and boxes down to confidence 0.001. It gives **81.2** mAP50-95 and 92.1 mAP50, and 81.1 with `half=True`. The first three rows come from earlier development runs.
- **Read the number as about 81, slightly optimistic.** The box tightening stage was kept after a check on this same test set (it added about 0.4 points); the other settings were tuned on a separate set of 416 images that no member trained on. Without tightening, Eagle scores about 80.8.
- A perfect detector would not score 100 here: two people drawing the same boxes differ by a few pixels, and a noise model fitted to a second blind labeling puts the ceiling near 91 on this test set.
- **Speed:** a median of 5.7 s per 2560x1440 frame on an RTX 5080 in full precision, and 2.8 s with `half=True` (means 6.5 s and 3.1 s: frames with many characters take longer, because each one is zoomed on and tightened). Fast Eagle (below) brings this to 0.24 to 0.81 s. Eagle is for labeling, dataset building and offline analysis, not real time.
- Confidences are averages over many views, so they run lower than a single model's. Use 0.4 as a default cutoff, and a lower one (0.2 to 0.3) when missing a small or faint character costs more than an extra box.
- **Fast Eagle** (`eagle.FastDetector`): the same models and stages as TensorRT FP16 engines, with the frame cut, resized and batched on the GPU. Measured from this repository on the same 200 test images:

  | Setting | mAP<sup>test<br>50-95</sup> | Seconds per 2560x1440 frame (median, RTX 5080) |
  |---|---|---|
  | `Eagle()` | 81.2 | 5.7 (2.8 with `half=True`) |
  | `FastDetector("full")`: the original settings | 81.1 | 0.81 |
  | `FastDetector()`: 7 of the 14 members, fewer zoom passes, tightening in 1024 px crops | 81.0 | 0.34 |
  | `FastDetector("fastest")`: also skips tiles where the whole-frame passes found nothing | 80.9 | 0.24 |

  Paired against `Eagle()` on the same images, all three are within noise (-0.1 to -0.3 points). On a second, larger test set the fast settings lose a little more, about 0.7 to 1.0 points.
- **Video mode** (`eagle.VideoDetector`): for the frames of a video in order, a full fast pass every 10th frame, and in between only the whole-frame passes with zoom crops placed on the previous frame's boxes. On our test recordings (10 frames per second) it was about 30% faster than `"fastest"` per frame, at about 0.6 points lower AP50-95.
- Eagle does not use Orca, so the Orca update does not change it. The weights of its RF-DETR members are stored in half precision, like Giraffe's, to stay under GitHub's file size limit.

</details>

<details><summary>Accuracy by character size</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/size-ap-dark.png">
  <img width="100%" src="assets/size-ap.png" alt="AP50-95 by character size for Cheetah, Rabbit, Orca, Giraffe and Eagle">
</picture>

Size is the longest side of a character's bounding box at 1536 input. Values are AP50-95 (%), scored from `model.predict` output.

| Size | under 16 px | 16 to 32 px | 32 to 64 px | 64 to 128 px | 128 px and up |
|---|---|---|---|---|---|
| Characters in the test set | 44 | 51 | 72 | 149 | 190 |
| Cheetah | 6.9 | 13.8 | 41.9 | 65.3 | 79.6 |
| Rabbit | 7.2 | 26.9 | 53.6 | 67.7 | 80.6 |
| Orca | 22.7 | 46.3 | 69.0 | 77.0 | 85.3 |
| Giraffe | 17.4 | 39.6 | 62.1 | 80.3 | 88.2 |
| Eagle | 41.7 | 50.2 | 78.7 | 87.5 | 90.6 |

Of the single models, Orca finds small and mid-size characters best, and Giraffe leads for characters of 64 px and larger, which make up most of the test set. Eagle is ahead of all of them at every size.

</details>

<details><summary>The five models on one frame</summary>

<img width="100%" src="assets/compare.jpg" alt="Cheetah, Rabbit, Orca, Giraffe and Eagle on the same test frame with far-away characters">

A held-out test frame with far-away characters, at confidence 0.4. The nano models miss some of the smallest players. Orca finds all nine, while Giraffe and Eagle each miss one of the tiniest, so a bigger model is not better on every single frame.

</details>

<details><summary>Accuracy at lower input sizes</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/input-size-dark.png">
  <img width="100%" src="assets/input-size.png" alt="mAP50-95 at input widths from 640 to 1536 for the four models">
</picture>

mAP50-95 (%) when the frame is shrunk to a smaller input, without retraining. Eagle is not included: it already runs each model at several fixed sizes. YOLO inputs are 16:9 (for example 1024x576); Giraffe's are square.

| Input width | 1536 | 1280 | 1024 | 768 | 640 |
|---|---|---|---|---|---|
| Cheetah | 63.9 | 62.0 | 58.4 | 55.0 | 50.4 |
| Rabbit | 63.9 | 61.9 | 58.0 | 52.3 | 48.7 |
| Orca | 70.9 | 68.4 | 65.2 | 59.4 | 55.8 |
| Giraffe | 72.7 | 70.0 | 67.8 | 60.2 | 55.0 |

Measured with `model.predict`, which reads up to about 1 point below `yolo val` (Cheetah at 1024: 58.4 here, 59.3 with `yolo val`). Cheetah and Rabbit score about the same at 1024 and above, and Cheetah holds up better below 1024. Below 1024, most of the loss comes from characters under 64 px. For the updated Orca, this table and the size table give the previous Orca's published values plus the measured difference between the two models, so all rows stay comparable.

</details>

## 🧭 Tracking

**Starfish+** gives every character an ID and keeps it while they move, overlap, and leave the screen and come back. It needs no name tags and no setup per game. The code is the [`rblx_track`](rblx_track) package and its models are in [`models/tracking/`](models/tracking).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tracking-dark.png">
  <img width="100%" src="assets/tracking.png" alt="IDF1 of BoT-SORT with the Roblox appearance model and of Starfish+ with live and final labels on two sets of held-out recordings">
</picture>

<details><summary>How it works</summary>

1. **Detect:** Orca finds the characters in each frame.
2. **Follow:** [BoT-SORT](https://github.com/NirAharon/BoT-SORT) links the boxes from frame to frame. It uses the camera's motion and an appearance model fine-tuned on hundreds of avatars rendered in Roblox Studio. The result is short track pieces that end whenever a character is hidden or leaves the view.
3. **Recognize:** a second appearance model ([DINOv2](https://github.com/facebookresearch/dinov2)-small, also fine-tuned on Studio avatars) describes how each piece looks. A small learned model then rates every pair of pieces that were never on screen together: how likely are they the same player? It weighs their looks, how alike the other characters in the scene are, the time gap, the distance and the size.
4. **Group:** every 0.25 s, all pieces seen so far are grouped into players with correlation clustering, which can also undo an earlier mistake. A new piece joins a player as soon as it has three looks.
5. **Twins:** characters that look identical while on screen together (for example a round where everyone wears the default avatar) cannot be told apart by looks. They get temporary IDs instead of wrong ones.

</details>

<details><summary>Live and final labels</summary>

- **Live labels** are what the tracker shows at each moment. A new character is shown with "?" for a fraction of a second until it is placed, and an ID can still change when the next grouping learns more.
- **Final labels** are the same frames relabelled with everything learned later: `pipe.tracker.history(None)` for the whole run, or `history(delay=5.0)` for labels as known 5 s after each frame.

</details>

### Scores

| Test recordings | BoT-SORT + Roblox appearance model | Starfish+, live labels | Starfish+, final labels |
|---|---|---|---|
| Set 1: 8 clips, 1280x720, 7 min, 58 players | 43.2 | 75.5 | 76.7 |
| Set 2: 4 clips, 2560x1440, 6 min, 41 players | 40.7 | 71.9 | 76.8 |

- The values are [IDF1](https://arxiv.org/abs/1609.01775) (%): the share of boxes that carry the right player's ID. Every player was named by hand over the whole clip, so a player who comes back under a new ID counts as a mistake for the rest of the clip.
- The recordings come from several games and were never used for training. Settings were chosen on other clips and on hand-checked YouTube gameplay. Both sets were scored several times during development, so read the numbers as slightly optimistic.
- The baseline uses the same detector and the same frame-to-frame tracker, so the gap shows what recognizing returning players adds.
- The table uses Orca boxes. `starfish_plus_eagle_orca` adds Eagle's confident boxes (0.5+) where Orca has none, which finds characters Orca misses, but tracks about as well: run end to end from the videos, its mean per-clip final IDF1 over both sets is 83.4 against 82.7 with Orca alone (live labels 80.3 against 79.7), within noise, at about a quarter of the speed. Eagle's boxes alone (`starfish_plus_eagle`) tracked worse (76.1): its extra weak boxes split players into more pieces than the grouping step was trained on.
- `starfish_plus_120` has had extra rules for unique and steadier IDs since late December 2026. It has not been scored again on the recordings in this table. On a deliberately hard Roblox Studio video with exact ground truth (30 seconds on each of 10 maps), its IDF1 went from 31.0 to 33.7 with live labels and from 37.3 to 40.6 with final labels. On 36 minutes of unlabeled gameplay, steps in which one ID was on two boxes went from 2,464 to 0.
- How hard a clip is varies a lot. On single clips run from this repository, a calm clip with 10 players scores 86, while a crowded 14-player fight scores 54.

<details><summary>Speed</summary>

| Setup | What runs | 1280x720 video | 2560x1440 video |
|---|---|---|---|
| `starfish_plus_120` | live use: Starfish+ through `rblx_track.fast` (recorded CUDA graphs, identity grouping in its own process), with extra rules for steadier IDs | | 120 fps, about 3 ms a frame |
| `starfish_plus_fast` | TensorRT FP16 engines, frames prepared on the GPU, camera motion in a parallel thread | 54 to 75 fps | about 54 fps |
| `starfish_plus` | PyTorch, no TensorRT needed | about 21 fps | not measured |
| `starfish_plus_eagle_orca` | offline: Orca plus Eagle as TensorRT FP16 engines (video mode, a full pass every 10th frame) | about 3 to 8 fps | about 4 fps |

Measured end to end on an RTX 5080 with a Ryzen 9 9900X, decoding the video included. `starfish_plus_fast` and `starfish_plus` give the same IDs within noise. The tracker was tuned at 30 frames per second: `run_video` picks frames at that rate, and the screen mode of `track_video.py` is capped at 30 by default. When the game runs on the same GPU, expect lower numbers.

`starfish_plus_120` was measured on live 2560x1440 frames at 120 frames a second: 2.9 ms a frame on average, the slowest 6.6 ms, none over the 8.3 ms a frame has at 120. With the game running on the same PC it took about 3.3 ms a frame and the game kept its frame rate. In very crowded scenes (about 30 characters) about 1% of frames take longer than 8.3 ms. Every frame gets the detector and fresh boxes; 30 times a second, the rate the tracker was tuned at, a frame also gets the matching and identity work, and the frames in between keep their IDs by box overlap. On a slower GPU, expect fewer frames a second: the detector alone takes 1.3 ms of GPU time a frame on an RTX 5080.

</details>

<details><summary>Files</summary>

| Path | Contents |
|---|---|
| [`rblx_track/`](rblx_track) | `TrackerPipeline` (detector, appearance models, camera motion and tracker in one call per frame), the trackers and `draw` |
| [`rblx_track/configs/`](rblx_track/configs) | `starfish_plus`, `starfish_plus_fast` (real time), `starfish_plus_eagle_orca` and `starfish_plus_eagle` (offline, with Eagle), and `botsort` (the baseline above) |
| [`models/tracking/`](models/tracking) | the two appearance models, the same-player model and the ID confidence calibration |
| [`examples/track_video.py`](examples/track_video.py) | tracks a video file or the screen, saves the drawn video and the IDs of every frame |
| [`rblx_track/fast/`](rblx_track/fast) | `FastPipeline`: the tracker for live use at 120 frames a second (config `starfish_plus_120`) |
| [`examples/track_live.py`](examples/track_live.py) | live overlay with IDs over the Roblox window, up to 120 frames a second |

Each track carries `id_conf`, the estimated chance that its shown ID is right. Any part can be swapped: `TrackerPipeline(detector=..., encoder=..., camera=...)` accepts any callable with the same inputs and outputs, and `rblx_track.components.EagleDetector()` (Eagle alone) or `YoloPlusEagle()` (what `starfish_plus_eagle_orca` uses) put Eagle in as the detector for offline runs.

</details>

## 📚 Training

<details><summary>Training pipeline</summary>

1. **Collect.** Gameplay frames come from public videos and screenshots. They are screened automatically for non-gameplay and inappropriate content, then reviewed by eye before use. Synthetic frames are rendered in Roblox Studio with many maps, camera angles and avatars.
2. **Hand-label.** A core set is labeled by hand following the [Labeling Specification](#-labeling-specification). Each box is checked for tightness, not only for presence.
3. **Auto-label.** More frames are labeled by a stronger offline ensemble (the one released as [Eagle](#eagle-details)). Only high-confidence boxes are kept, and a sample is checked by eye.
4. **Train.** YOLO26 (nano and small) and RF-DETR (Small) start from COCO weights and train at high input resolution (1536). Optimizer and learning rate are set explicitly in every run.
5. **Average.** Released weights average the checkpoints of one training run over a window of epochs. The window is chosen on a validation set that is separate from the test set.
6. **Evaluate.** Models are scored on the held-out test set by mAP50-95, mAP50 and recall, overall and by character size. Speed is measured on an RTX 5080 at batch 1.
7. **Export.** Real-time use goes through a TensorRT FP16 engine, built for one fixed input size.

The tracker's appearance models were fine-tuned on avatar sequences rendered in Roblox Studio, where every character's identity is known. Its same-player model was fitted on a few tuning clips and hand-checked YouTube gameplay, never on the test recordings.

</details>

<details><summary>Dataset at a glance</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dataset-dark.png">
  <img width="100%" src="assets/dataset.png" alt="Character size distribution, where characters appear in the frame, and the average colour inside each labeled box">
</picture>

Most characters are 32 to 256 px tall at the model's input size, and they cluster in the middle of the screen, where third-person cameras put the player. About a quarter of all boxes are grayish on average: dark scenes, black outfits and gray maps.

The hand-labeled dataset and the test set are available on Roboflow:

- Dataset: https://universe.roboflow.com/rolpon/roblox-yolo26-dataset
- Test set: https://universe.roboflow.com/rolpon/roblox-public-200img-set

Some images were removed from the published datasets because they contained private information, so they are slightly smaller than the sets used here: the dataset has about 5,600 images (about 6,000 before), and the test set has 199 images (200 before). The results in [Models](#-models) were measured on the original 200-image test set.

Example fine-tuning command (see [Train mode](https://docs.ultralytics.com/modes/train/)):

```python
from ultralytics import YOLO

model = YOLO("models/rblx-yolo-orca.pt")
model.train(data="data.yaml", imgsz=1536, epochs=25, batch=5, optimizer="MuSGD", lr0=0.002, lrf=0.1)
```

Set `optimizer` explicitly: the `auto` setting picks different optimizers depending on dataset size. Giraffe can be fine-tuned with RF-DETR's training API; see the [RF-DETR documentation](https://rfdetr.roboflow.com/).

</details>

<details><summary>Development log</summary>

| When | Milestone |
|---|---|
| Aug 2026 | Repository created with the first YOLO models. |
| Sep 2026 | First public release: nano and small YOLO models, with real-time and export examples. |
| Sep to Oct 2026 | Training moved to a larger, deduplicated dataset with a session-grouped validation split, so validation scores stop rewarding memorized scenes. |
| Oct 2026 | Checkpoint averaging adopted for every release. It gave the largest reliable gain per unit of effort. |
| Oct 2026 | RF-DETR added as a fourth model (Giraffe), the most accurate single model in the lineup. |
| Oct 2026 | The ensemble behind Eagle built from the best models, tiles, zoom and box tightening: 80.8% mAP50-95 on the test set in the first version, 81.2% in the current one. |
| Oct 2026 | Automatic labels from the stronger ensemble added as training data; the gains were confirmed on the held-out test set. |
| Oct 2026 | TensorRT FP16 deployment measured for every model. Accuracy loss from FP16 was below 0.2 mAP50-95. |
| Late Oct 2026 | Orca retrained on the larger dataset and re-published. |
| Nov 2026 | Additional test set adopted for model comparisons. |
| Nov 2026 | Synthetic training frames generated in Roblox Studio tested: a small gain when mixed with real data, none on their own. |
| Nov 2026 | Eagle released: five models in one detector, about 81% mAP50-95 on the test set, 5.7 s per frame (2.8 s in half precision), for labeling and offline use. |
| Nov 2026 | Online demo on Hugging Face: Orca, Rabbit and Cheetah run in the browser with ONNX Runtime Web. |
| Nov 2026 | Tracking research: appearance models trained on Roblox Studio avatar sequences, and test recordings with every player named by hand. |
| Dec 2026 | Orca updated to the version trained with Roblox Studio frames mixed in: from 70.2 to 71.6 mAP50-95, at the same size and speed. |
| Dec 2026 | Starfish+ tracker released, with its models, a tracking script and a live screen mode. |
| Dec 2026 | Fast Eagle: the same ensemble as TensorRT FP16 engines, 0.24 to 0.81 s per frame instead of 5.7 s at about the same accuracy, plus a video mode. An offline tracker config adds Eagle's boxes for characters Orca misses. |
| Dec 2026 | Live tracking at 120 frames a second (`starfish_plus_120`, `examples/track_live.py`): about 3 ms a frame instead of 12, with the same IDs. The tracker's memory now forgets sub-second pieces first in long crowded sessions. The detection overlay sends only changed parts of its window and no longer takes the keyboard focus. |
| Dec 2026 | `starfish_plus_120` updated: an ID is never on two boxes at once, IDs change less often, and characters are followed through fast movement and camera jerks. New: `Tracks.waiting`, the characters that have no ID yet. |

</details>

## 📝 Labeling Specification

- Each character receives one bounding box enclosing all visible pixels. Name tags are excluded.
- Boxes include attached items such as wings, weapons and accessories. Particle effects are excluded.
- Overlapping characters receive separate boxes where possible.
- Player characters, NPCs, custom rigs and dead characters are labeled as characters.
- Menu renders, leaderboard statues, paintings, drawings and real people are not labeled.
- Images that are not Roblox gameplay are treated as background.

## 🚧 Limitations

<img width="100%" src="assets/failures.jpg" alt="Four Orca mistakes on test screenshots: a leaderboard statue boxed by mistake, and missed characters in the dark, in a vehicle and under 16 px">

**Detection**

- Characters smaller than 16 px at the model input size are often missed.
- Recall is lower in dark scenes and for overlapping or partly visible characters.
- Leaderboard statues and character figures in game menus cause most false positives.
- The training data is desktop gameplay. Accuracy on mobile layouts has not been measured.
- Giraffe needs about four to seven times Orca's time per frame. For real-time use, run it as a TensorRT FP16 engine.
- Eagle needs 0.24 to 0.8 s per frame even as TensorRT engines (several seconds in PyTorch), so it is not real time. It makes the same main errors as the single models: leaderboard statues, dark scenes and very small characters.

**Tracking**

- Crowded fights with many similar-looking players are the hardest case: IDs swap more often there.
- Live labels can still change: a new character first shows "?", and the next grouping may move a piece to another player.
- The scores come from about 13 minutes of test recordings in a handful of games. Other games, camera styles and frame rates may score differently.
- Players dressed identically get temporary IDs, and only after they have been seen together for a while.
- The tracker needs a CUDA GPU. The fast setup needs TensorRT, and its engines are built once per GPU. The 120 frames a second figures are from an RTX 5080: a slower GPU that also draws the game will track fewer frames a second.

## 🤝 Contribute

Bug reports, feature requests and example images are welcome through [GitHub Issues](https://github.com/rolpon-cpp/roblox-yolo-detector/issues). Issues and pull requests related to aim assistance will not be accepted (see [Disclaimers](#-disclaimers)).

## 📜 License

This project is licensed under [AGPL-3.0](LICENSE), consistent with the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework, which also provides BoT-SORT and the base of the tracker's first appearance model. Giraffe and the Eagle members are fine-tuned from [RF-DETR](https://github.com/roboflow/rf-detr), and the tracker's recognition model from [DINOv2](https://github.com/facebookresearch/dinov2); both are released under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). The models are provided without warranty.

## 📢 Disclaimers

This project is not affiliated with or endorsed by Roblox Corporation. Roblox is a trademark of Roblox Corporation. Dataset images are screenshots of Roblox gameplay and remain the property of their respective owners.

This project was made for fun and for learning: it explores object detection, tracking and dataset building on a game with a distinctive art style. It is provided as is, without warranty, and the author is not responsible for how the models or code are used. It is not intended for cheating: using it for aim assistance or other automated input in live servers violates the [Roblox Terms of Use](https://en.help.roblox.com/hc/en-us/articles/115004647846-Roblox-Terms-of-Use) and can lead to account termination, and issues or pull requests about such use will not be accepted. Good places to use it are recorded gameplay, Roblox Studio and your own experiences.

[Claude](https://www.anthropic.com/claude) (Anthropic) assisted with model development, the tracker and documentation. All manual labels and the player names of the tracking test recordings were created or reviewed by the author.

## 📞 Contact

For bug reports and feature requests, open a [GitHub Issue](https://github.com/rolpon-cpp/roblox-yolo-detector/issues). For questions about the frameworks, see the [Ultralytics Docs](https://docs.ultralytics.com/), the [Ultralytics Community Forums](https://community.ultralytics.com/) and the [RF-DETR repository](https://github.com/roboflow/rf-detr).
