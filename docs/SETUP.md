# From a fresh checkout to your first detection

Start with one included screenshot. This works on a CPU. Tracking needs an NVIDIA GPU. The two window overlays also need Windows.

## 1. Make an environment

Install Git and 64-bit Python. The commands below use Python 3.14 on Windows in PowerShell. Run all commands from the checkout after cloning. On Linux use `python3 -m venv .venv` and `source .venv/bin/activate` instead of the two Windows environment commands.

```powershell
git clone https://github.com/rolpon-cpp/roblox-yolo-detector.git
cd roblox-yolo-detector
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If activation is disabled, use `.\.venv\Scripts\python.exe` wherever these steps say `python`. Model files are included. Load checkpoints and pickle files only from a source you trust.

## 2. Detect on a CPU

For the screenshot alone, install the following packages. If you plan to track, first install the CUDA builds of torch and torchvision using the [PyTorch selector](https://pytorch.org/get-started/locally/) in this environment, then install Ultralytics.

```powershell
python -m pip install torch torchvision ultralytics==8.4.213
python -c "from ultralytics import YOLO; r=YOLO('models/rblx-yolo-orca.pt').predict('assets/examples/crowd.jpg',device='cpu',imgsz=1536,conf=0.4,verbose=False)[0]; print(len(r.boxes)); r.save(filename='crowd-result.jpg')"
```

Open `crowd-result.jpg`. You should see boxes over avatars. The number printed is the count above the chosen confidence threshold. A second run replaces this output. If loading fails, confirm you are in the folder containing `models` and that the checkpoint is a complete binary file.

## 3. Choose a workflow

For the remaining steps use a CUDA installation. Check it first.

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
python -m pip install -r requirements.txt
```

If the first value is false, fix the driver or PyTorch installation before continuing. Keep the pins in requirements.txt. The tracker uses Ultralytics internals and saved scikit-learn objects.

| Goal | Extra packages and command |
|---|---|
| Track a recording | Place a short video at `clip.mp4`. Run `python examples/track_video.py --source clip.mp4 --out tracked.mp4`. Expect a video and two JSONL files. |
| Use Giraffe or the original Eagle ensemble | Install `python -m pip install rfdetr==1.11.2`. For Eagle run `python examples/eagle_predict.py --source assets/examples --out eagle-results --draw`. Inspect `labels` and `drawn`. |
| Run Fast Eagle | Add TensorRT and `onnxconverter-common`. Add `--fast fastest` to the Eagle command. |
| Track a window on Windows | Add TensorRT and CuPy, run the checks below, then run `python examples/track_live.py` with the game open. For a Studio test window add `--exe RobloxStudioBeta.exe`. F6 stops it. |
| Draw detections without IDs | Follow the overlay export instructions in the [README](../README.md). This example needs a separate Cheetah engine. |

Match the TensorRT and CuPy packages to the CUDA major version reported by torch. For CUDA 13 use the commands below. For CUDA 12 substitute `tensorrt-cu12` and `cupy-cuda12x[ctk]`.

```powershell
python -m pip install tensorrt-cu13 "cupy-cuda13x[ctk]" onnxconverter-common
python check_setup.py
python check_setup.py --build
```

The checks cover the full tracker environment, so a CPU installation will report missing GPU features. Building can take several minutes. Engines are specific to the GPU and TensorRT installation. After changing either, move the generated engine directories under `models/tracking` and `models/eagle` aside and rebuild. Keep the original model files.

## 4. Check your outputs

The tracker writes `tracked.live.jsonl` with the displayed IDs and `tracked.final.jsonl` with labels after the configured delay (five seconds by default). Use a new output path for each clip. If video writing fails, check the directory permissions, codec support and free space. Keep the capture dimensions fixed when saving a video.

For CPU regression checks with the full Python requirements installed, run `python -m unittest discover -s tests`. The checks use simulated failures and temporary output files. They do not build engines or capture your desktop.

See the [tracker API](TRACKER_API.md) and [Eagle API](EAGLE_API.md) for configuration, input formats and return values.
