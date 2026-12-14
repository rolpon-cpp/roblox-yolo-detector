# This script was written by Claude Opus 5.5.
"""Checks that this computer can run the models, the tracker and the live overlays, and says what to install if not.

    python check_setup.py            # checks only (a few seconds)
    python check_setup.py --build    # also builds the tracker's TensorRT engines for your GPU (a few minutes, once)
                                     # and times the 120 frames a second tracker on blank frames

Nothing is installed or changed (except the engines with --build, in models/tracking/engines/).
"""
import importlib
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

PINNED = {"ultralytics": "8.4.213", "scikit-learn": "1.9.1"}
results = []          # (level, what, detail, fix): level "ok", "warn" or "fail"


def report(level, what, detail="", fix=""):
    results.append((level, what, detail, fix))
    mark = {"ok": "  OK  ", "warn": " WARN ", "fail": " FAIL "}[level]
    print(f"[{mark}] {what}" + (f": {detail}" if detail else ""))
    if fix and level != "ok":
        print(f"         fix: {fix}")


def version_of(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:  # noqa: BLE001
        return None


def try_import(name):
    try:
        return importlib.import_module(name), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def main():
    build = "--build" in sys.argv[1:]
    windows = sys.platform == "win32"
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}\n")

    # ---------------------------------------------------------------- Python and PyTorch
    if sys.version_info < (3, 10):
        report("fail", "Python version", platform.python_version(), "use Python 3.10 or newer")
    else:
        report("ok", "Python version", platform.python_version())

    torch, err = try_import("torch")
    cuda_major = None
    if torch is None:
        report("fail", "PyTorch", err, "install a CUDA build of PyTorch: https://pytorch.org/get-started/locally/")
    elif not torch.cuda.is_available():
        report("fail", "PyTorch CUDA", f"torch {torch.__version__} sees no CUDA GPU",
               "install the CUDA build of PyTorch (not the CPU one) and an up-to-date NVIDIA driver")
    else:
        cuda_major = int(torch.version.cuda.split(".")[0])
        name = torch.cuda.get_device_name(0)
        cc = ".".join(map(str, torch.cuda.get_device_capability(0)))
        free, total = torch.cuda.mem_get_info()
        report("ok", "PyTorch CUDA", f"torch {torch.__version__}, CUDA {torch.version.cuda}, {name} "
                                     f"(compute {cc}, {total / 1e9:.0f} GB, {free / 1e9:.1f} GB free)")
        if total < 6e9:
            report("warn", "GPU memory", f"{total / 1e9:.0f} GB", "the tracker and Eagle may not fit; close other GPU programs")

    # ---------------------------------------------------------------- pinned packages
    for dist, want in PINNED.items():
        have = version_of(dist)
        if have is None:
            report("fail", dist, "not installed", "pip install -r requirements.txt")
        elif have != want:
            report("fail", dist, f"{have} installed, the tracker needs exactly {want}",
                   f"pip install {dist}=={want}  (the tracker's saved models and BoT-SORT code depend on it)")
        else:
            report("ok", dist, have)

    for mod, dist, fix in [("numpy", "numpy", "pip install -r requirements.txt"),
                           ("scipy", "scipy", "pip install -r requirements.txt"),
                           ("transformers", "transformers", "pip install -r requirements.txt"),
                           ("onnx2torch", "onnx2torch", "pip install -r requirements.txt"),
                           ("cv2", "opencv-python", "pip install -r requirements.txt")]:
        m, err = try_import(mod)
        report("ok" if m else "fail", dist, version_of(dist) or "" if m else err, fix)

    # ---------------------------------------------------------------- TensorRT
    trt, err = try_import("tensorrt")
    cu = f"cu{cuda_major}" if cuda_major else "cu12"
    if trt is None:
        report("fail", "TensorRT (fast tracker, fast Eagle, overlays)", err, f"pip install tensorrt-{cu}")
    else:
        trt_cu = next((d[-4:] for d in ("tensorrt-cu12", "tensorrt-cu13") if version_of(d)), None)
        if cuda_major and trt_cu and trt_cu != cu:
            report("warn", "TensorRT", f"{trt.__version__} built for {trt_cu}, PyTorch uses {cu}",
                   f"pip install tensorrt-{cu}  (matching CUDA versions avoid load errors)")
        else:
            report("ok", "TensorRT", trt.__version__)

    # ---------------------------------------------------------------- the 120 frames a second tracker
    cp, err = try_import("cupy")
    if cp is None:
        report("fail", "CuPy (120 frames a second tracker)", err, f'pip install "cupy-cuda{cuda_major or 12}x[ctk]"')
    else:
        try:
            k = cp.RawKernel(r'extern "C" __global__ void f(float* x) { x[threadIdx.x] += 1.0f; }', "f")
            x = cp.zeros(32, cp.float32)
            k((1,), (32,), (x,))
            ok = float(x.sum()) == 32.0
            report("ok" if ok else "fail", "CuPy", f"{cp.__version__}, GPU kernels compile and run",
                   f'pip install "cupy-cuda{cuda_major or 12}x[ctk]"')
        except Exception as e:  # noqa: BLE001
            report("fail", "CuPy kernels", f"{type(e).__name__}: {str(e)[:120]}",
                   f'pip install "cupy-cuda{cuda_major or 12}x[ctk]"  (brings the CUDA compiler library)')
    for mod, dist in [("numba", "numba"), ("lap", "lap"), ("threadpoolctl", "threadpoolctl")]:
        m, err = try_import(mod)
        if m:
            report("ok", dist, version_of(dist) or "")
        elif mod == "lap":
            report("warn", "lap", "missing: scipy is used instead (slightly slower)", "pip install lap")
        else:
            report("fail", dist, err, f"pip install {dist}")

    # ---------------------------------------------------------------- live overlays (Windows)
    if windows:
        for mod, dist in [("win32gui", "pywin32"), ("windows_capture", "windows-capture"), ("pygame", "pygame-ce"),
                          ("psutil", "psutil")]:
            m, err = try_import(mod)
            report("ok" if m else "fail", f"{dist} (live overlays)", version_of(dist) or "" if m else err,
                   f"pip install {dist}")
        names = set()
        try:
            import psutil
            names = {(p.info["name"] or "").lower() for p in psutil.process_iter(["name"])}
        except Exception:  # noqa: BLE001
            pass
        if "robloxplayerbeta.exe" in names:
            report("ok", "Roblox", "running (RobloxPlayerBeta.exe)")
        else:
            report("warn", "Roblox", "RobloxPlayerBeta.exe is not running now",
                   "start Roblox before the overlays; another program name can be passed with --exe NAME")
    else:
        report("warn", "Live overlays", "Windows only; video files and your own frames still work")

    # ---------------------------------------------------------------- model files
    needed = ["models/rblx-yolo-orca.pt", "models/tracking/rblx-reid.pt", "models/tracking/rblx-reid.onnx",
              "models/tracking/yolo26n-reid.onnx", "models/tracking/rblx-looks.pt", "models/tracking/rblx-pairs.pkl",
              "models/tracking/rblx-idconf.pkl"]
    missing = [p for p in needed if not (REPO / p).exists() or (REPO / p).stat().st_size < 1000]
    report("fail" if missing else "ok", "Tracker model files", ", ".join(missing) if missing else "all present",
           "clone the full repository (git clone, not a partial download)")
    if not missing:
        try:
            import pickle
            with open(REPO / "models/tracking/rblx-pairs.pkl", "rb") as f:
                pickle.load(f)
            report("ok", "Tracker models load")
        except Exception as e:  # noqa: BLE001
            report("fail", "Tracker models load", f"{type(e).__name__}: {str(e)[:120]}",
                   f"pip install scikit-learn=={PINNED['scikit-learn']}")

    eng = REPO / "models/tracking/engines"
    names = ["rblx-yolo-orca_864x1536.engine", "rblx-reid_fp16.engine", "rblx-looks_fp16.engine"]
    built = [n for n in names if (eng / n).exists()]
    if len(built) == len(names):
        report("ok", "TensorRT engines", "built (if you changed GPU or TensorRT, delete models/tracking/engines)")
    else:
        report("warn", "TensorRT engines", f"{len(built)} of 3 built", "python check_setup.py --build  (or they "
                                                                       "are built on the tracker's first run)")

    # ---------------------------------------------------------------- build and time
    if build and not any(r[0] == "fail" for r in results):
        print("\nBuilding engines if needed and timing the 120 frames a second tracker (blank frames, no game)...")
        try:
            import numpy as np
            from rblx_track.fast import FastPipeline
            pipe = FastPipeline("starfish_plus_120")
            pipe.warmup((1440, 2560, 4))
            f = np.zeros((1440, 2560, 4), np.uint8)
            ms = []
            for i in range(600):
                t0 = time.perf_counter()
                pipe(f, t=i / 120)
                ms.append((time.perf_counter() - t0) * 1000)
            pipe.close()
            ms = np.array(ms[60:])
            level = "ok" if np.percentile(ms, 99) < 8.33 else "warn"
            report(level, "Tracker speed", f"{ms.mean():.1f} ms a frame, 99% under {np.percentile(ms, 99):.1f} ms "
                                           "(blank 1440p frames; real scenes and the game add to this)",
                   "under 8.3 ms keeps up with 120 frames a second; else use --fps 60 with examples/track_live.py")
        except Exception as e:  # noqa: BLE001
            report("fail", "Tracker test run", f"{type(e).__name__}: {str(e)[:200]}")

    fails = sum(r[0] == "fail" for r in results)
    warns = sum(r[0] == "warn" for r in results)
    print(f"\n{fails} problem(s), {warns} warning(s).",
          "Everything needed is in place." if not fails else "Fix the FAIL lines above, then run this again.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
