# This script was written by Claude Sonnet 5.5.
# Runs Eagle (the max-accuracy ensemble in ../eagle) on images and writes YOLO label files (class cx cy w h,
# boxes at --label-conf or more, clipped to the image, ready for training), optionally label files with every box
# and its confidence (--save-conf), and, with --draw, copies of the images with the boxes drawn on them.
# The original Eagle takes seconds per image; --fast runs the same pipeline as TensorRT FP16 engines (a fraction of a
# second; the engines are built on first use, about a minute each). Use it for labeling and offline work.
#
# Usage, from the repository root:
#   python examples/eagle_predict.py --source screenshot.png --out eagle_out --draw
#   python examples/eagle_predict.py --source folder_of_images --out eagle_out --thr 0.4 --half
#   python examples/eagle_predict.py --source folder_of_images --out eagle_out --fast fastest

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eagle import Eagle  # noqa: E402

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description="Run Eagle, the max-accuracy ensemble, on images (slow by design).")
    ap.add_argument("--source", required=True, help="an image or a folder of images")
    ap.add_argument("--out", required=True, help="output folder (labels/ and drawn/ are created inside)")
    ap.add_argument("--thr", type=float, default=0.4, help="confidence for printed and drawn boxes (default 0.4)")
    ap.add_argument("--label-conf", type=float, default=0.4,
                    help="lowest confidence written to labels/ (5 columns, ready for training; default 0.4)")
    ap.add_argument("--save-conf", action="store_true",
                    help="also write labels_conf/ with a sixth confidence column, down to --min-conf")
    ap.add_argument("--min-conf", type=float, default=0.001, help="lowest confidence written to labels_conf/")
    ap.add_argument("--half", action="store_true", help="run the RF-DETR members in half precision (about 2x faster)")
    ap.add_argument("--fast", nargs="?", const="fast", default=None, choices=["fast", "fastest", "full"],
                    help="TensorRT FP16 version: fast (default), fastest, or full (the original settings)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--draw", action="store_true", help="also save images with the boxes drawn")
    a = ap.parse_args()

    src = Path(a.source)
    paths = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    out = Path(a.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    if a.save_conf:
        (out / "labels_conf").mkdir(exist_ok=True)
    if a.draw:
        (out / "drawn").mkdir(exist_ok=True)

    if a.fast:
        from eagle import FastDetector
        det = FastDetector(a.fast, device=a.device)
    else:
        det = Eagle(device=a.device, half=a.half)
    if not paths:
        ap.error("no supported image files found")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        ap.error("duplicate image stems would overwrite labels")
    t0 = time.time()
    for k, p in enumerate(paths):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot decode image: {p}")
        d = det.predict(img)
        lines = d.above(a.label_conf).to_yolo_lines()
        (out / "labels" / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if a.save_conf:
            lines = d.above(a.min_conf).to_yolo_lines(with_conf=True)
            (out / "labels_conf" / (p.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if a.draw:
            target = out / "drawn" / (p.stem + ".jpg")
            if not cv2.imwrite(str(target), d.draw(img, a.thr)):
                raise OSError(f"cannot write image: {target}")
        sure = d.above(a.thr)
        print(f"{k + 1}/{len(paths)} {p.name}: {len(sure)} boxes at {a.thr}+ "
              f"({(time.time() - t0) / (k + 1):.1f} s per image)", flush=True)
        for box, c in zip(sure.boxes, sure.conf):
            print("   ", [round(float(v), 1) for v in box], round(float(c), 3))


if __name__ == "__main__":
    main()
