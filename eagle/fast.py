# This script was written by Claude Fable 5.2.
# FastDetector: the same three stages as MaxDetector (models x views, zoom, box tightening) with the heavy parts moved
# to the GPU:
#   - every RF-DETR member runs as a TensorRT FP16 engine (one engine per model and input size, built on first use
#     into models/eagle/engines; about 1 minute each, GPU-specific),
#   - the frame is uploaded and normalised once; crops, mirroring and resizing happen on the GPU,
#   - all crops of all views that share a model and input size go through the engine in batches, and the boxes of a
#     whole stage come back to the CPU in one transfer.
# With config.json ("full") it gives MaxDetector's boxes up to half-precision noise in about 0.8 s per 1440p
# frame (RTX 5080). fast_config.json (the default here) keeps 7 of the 14 stage-1 members, 4 of the 8 zoom views and
# tightens boxes in 1024 px crops: about 0.35 s, public test set mAP50-95 0.809 against 0.812 (within noise).
# YOLO members still go through Ultralytics (half precision).
# Engines need TensorRT 11 (FP16 comes from a cast ONNX graph: rfdetr's exporter helper + onnxconverter-common).

import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .fusion import wbf
from .pipeline import _read_image, ROOT, Detections, MaxDetector, _resolve
from .views import EDGE_TOL, crop_region, flip_region, grid_regions, parse_view, unflip

MIN_CONF = 0.001
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ENGINE_DIR = ROOT / "models" / "eagle" / "engines"
FAST_CONFIG = Path(__file__).resolve().parent / "fast_config.json"
FULL_CONFIG = Path(__file__).resolve().parent / "config.json"
FASTEST_CONFIG = Path(__file__).resolve().parent / "fastest_config.json"   # fast + empty-tile skipping (2026-12-07)


def default_batch(size):
    """Largest batch an engine of this input size is built for."""
    return 8 if size <= 1100 else 4 if size <= 1600 else 2


def build_engine(weights, size, max_batch, out):
    """RF-DETR checkpoint -> ONNX at size x size (dynamic batch) -> FP16 graph -> TensorRT engine at `out`."""
    import os

    import tensorrt as trt
    from rfdetr import RFDETR
    from rfdetr.export._tensorrt.exporter import _cast_onnx_to_fp16  # rfdetr 1.11.2 helper (private)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f"_tmp_{out.stem}"
    m = RFDETR.from_checkpoint(str(weights), device="cuda")
    p = Path(m.export(output_dir=str(tmp), shape=(size, size), dynamic_batch=True, format="onnx", verbose=False))
    onnx_path = p if p.is_file() else next(tmp.rglob("*.onnx"))
    del m
    torch.cuda.empty_cache()
    f16 = _cast_onnx_to_fp16(str(onnx_path), dynamic_batch=True)
    lg = trt.Logger(trt.Logger.ERROR)
    b = trt.Builder(lg)
    net = b.create_network(0)
    par = trt.OnnxParser(net, lg)
    ok = par.parse_from_file(f16)
    if not ok:
        raise RuntimeError("TensorRT could not parse the ONNX graph: " + "; ".join(str(par.get_error(i)) for i in range(par.num_errors)))
    c = b.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 << 30)
    pr = b.create_optimization_profile()
    pr.set_shape(net.get_input(0).name, (1, 3, size, size), (max_batch, 3, size, size), (max_batch, 3, size, size))
    c.add_optimization_profile(pr)
    ser = b.build_serialized_network(net, c)
    if ser is None:
        raise RuntimeError(f"TensorRT engine build failed for {weights} at {size}")
    part = out.with_suffix(".part")
    part.write_bytes(bytes(ser))
    os.replace(part, out)
    del par, net, b, ser
    try:
        os.remove(f16)
    except OSError:
        pass
    shutil.rmtree(tmp, ignore_errors=True)
    return out


class TrtRfdetr:
    """One RF-DETR checkpoint; an engine per input size, loaded (or built) on first use."""
    kind = "rfdetr"

    def __init__(self, weights, engine_dir=ENGINE_DIR, device="cuda", batch=None):
        self.weights = Path(weights)
        self.dir = Path(engine_dir)
        self.device = device
        self.batch = batch or {}
        self._eng = {}

    def engine(self, size):
        if size not in self._eng:
            import tensorrt as trt
            B = int(self.batch.get(str(size), default_batch(size)))
            path = self.dir / f"{self.weights.stem}_{size}_b{B}_fp16.engine"
            if not path.exists():
                print(f"[eagle] building {path.name} (about a minute)", flush=True)
                build_engine(self.weights, size, B, path)
            eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
            if eng is None:
                raise RuntimeError(f"cannot load {path}, rebuild it for this GPU and TensorRT version")
            ctx = eng.create_execution_context()
            names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
            inp = [n for n in names if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
            shp = {n: tuple(eng.get_tensor_shape(n)) for n in names}
            box_name = [n for n in names if n != inp and shp[n][-1] == 4][0]
            log_name = [n for n in names if n not in (inp, box_name)][0]
            x = torch.empty((B, 3, size, size), device=self.device)
            ob = torch.empty((B,) + shp[box_name][1:], device=self.device)
            ol = torch.empty((B,) + shp[log_name][1:], device=self.device)
            ctx.set_tensor_address(inp, x.data_ptr())
            ctx.set_tensor_address(box_name, ob.data_ptr())
            ctx.set_tensor_address(log_name, ol.data_ptr())
            self._eng[size] = dict(eng=eng, ctx=ctx, inp=inp, x=x, boxes=ob, logits=ol, B=B)
        return self._eng[size]

    def run(self, size, n):
        """Runs the engine on the first n images of its input buffer; returns (boxes cxcywh 0..1, logits) views."""
        e = self.engine(size)
        if not e["ctx"].set_input_shape(e["inp"], (n, 3, size, size)):
            raise RuntimeError(f"TensorRT rejected batch {n} at size {size}")
        if not e["ctx"].execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return e["boxes"][:n], e["logits"][:n]


def _decode(boxes, logits, wh, num_select=300):
    """RF-DETR's own post-processing on the GPU: top query/class pairs by sigmoid score, boxes in crop pixels."""
    n, q, c = logits.shape
    prob = logits.sigmoid().view(n, -1)
    idx = torch.argsort(prob, dim=1, descending=True, stable=True)[:, :min(num_select, q * c)]
    sc = prob.gather(1, idx)
    qi = (idx // c).unsqueeze(-1).expand(-1, -1, 4)
    cx, cy, bw, bh = boxes.unbind(-1)
    b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1).gather(1, qi)
    scale = torch.cat([wh, wh], 1)[:, None, :]
    return (b * scale).clamp_min(0.0).minimum(scale), sc


class Frame:
    """A BGR frame on the GPU: RGB, 0..1, normalised; the mirrored copy is made when first needed."""

    def __init__(self, img, device="cuda"):
        self.img = img
        self.h, self.w = img.shape[:2]
        t = torch.from_numpy(np.ascontiguousarray(img)).to(device)
        f = t.permute(2, 0, 1).flip(0).float().div_(255.0)
        mean = torch.tensor(MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(STD, device=device).view(3, 1, 1)
        self.t = f.sub_(mean).div_(std)
        self._flip = None
        self._img_flip = None

    @property
    def flipped(self):
        if self._flip is None:
            self._flip = self.t.flip(2)
        return self._flip

    @property
    def img_flipped(self):
        if self._img_flip is None:
            self._img_flip = np.ascontiguousarray(self.img[:, ::-1])
        return self._img_flip


class FastDetector(MaxDetector):
    """config: None or "fast" = fast_config.json (about 0.35 s per 1440p frame on an RTX 5080), "full" =
    config.json (the original members and settings, about 0.8 s, same boxes as MaxDetector), "fastest" =
    fastest_config.json (fast + empty-tile skipping, about 0.24 s, slightly less accurate than "fast"), or a path / dict."""

    def __init__(self, config=None, device="cuda:0", root=ROOT, engine_dir=None):
        if config is None or config == "fast":
            config = FAST_CONFIG
        elif config == "full":
            config = FULL_CONFIG
        elif config == "fastest":
            config = FASTEST_CONFIG
        super().__init__(config, device, root)
        if torch.device(device).type == "cuda" and torch.device(device).index is not None:
            torch.cuda.set_device(torch.device(device))  # TensorRT runs on the current device
        self.engine_dir = Path(engine_dir or self.cfg.get("engine_dir") or ENGINE_DIR)
        if not self.engine_dir.is_absolute():
            self.engine_dir = Path(root) / self.engine_dir
        self.times = {}

    # ---- models -------------------------------------------------------------------------------------------------
    def model(self, name):
        if name not in self._models:
            spec = self.cfg["models"][name]
            path = _resolve(spec["path"], self.root)
            if str(path).lower().endswith(".pth"):
                self._models[name] = TrtRfdetr(path, self.engine_dir, device=self.device, batch=spec.get("batch"))
            else:
                from .models import YoloModel
                m = YoloModel(path, imgsz=spec.get("imgsz") or 1536, device=self.device)
                m.half = True
                self._models[name] = m
        return self._models[name]

    def warmup(self, sizes=None):
        """Loads (or builds) every engine the config uses and runs each once."""
        need = set()
        for m in self.cfg["stage1"]["members"]:
            need.add((m["model"], parse_view(m["view"])[2]))
        for st in ("zoom", "refine"):
            s = self.cfg.get(st, {})
            if s.get("enabled"):
                need |= ({(n, int(size)) for n, _, size in s["views"]} if s.get("views")
                         else {(n, s["size"]) for n in s["models"]})
        for name, size in sorted(need):
            mod = self.model(name)
            if mod.kind == "rfdetr":
                e = mod.engine(size)
                e["x"].zero_()
                mod.run(size, 1)
        torch.cuda.synchronize()

    # ---- running crops ------------------------------------------------------------------------------------------
    def run_jobs(self, frame, jobs):
        """jobs: list of (key, model name, size, regions in frame pixels, flip). Returns {key: view result} in the
        format of views.predict_regions. RF-DETR crops are batched per (model, size) on the GPU."""
        w, h = frame.w, frame.h
        groups, out, regs_of = {}, {}, {}
        for ji, (key, name, size, regions, flip) in enumerate(jobs):
            regs = [flip_region(r, w) for r in regions] if flip else list(regions)
            regs_of[ji] = regs
            mod = self.model(name)
            if mod.kind != "rfdetr":
                out[key] = self._yolo_view(mod, frame, regions, size, flip)
                continue
            g = groups.setdefault((name, size), [])
            g += [(ji, ri) for ri in range(len(regs))]
        pend = []
        for (name, size), items in groups.items():
            mod = self.model(name)
            e = mod.engine(size)
            B = e["B"]
            for s in range(0, len(items), B):
                chunk = items[s:s + B]
                wh = []
                for k, (ji, ri) in enumerate(chunk):
                    x1, y1, x2, y2 = regs_of[ji][ri]
                    src = frame.flipped if jobs[ji][4] else frame.t
                    e["x"][k:k + 1] = F.interpolate(src[None, :, y1:y2, x1:x2], size=(size, size), mode="bilinear",
                                                    align_corners=False)
                    wh.append((x2 - x1, y2 - y1))
                ob, ol = mod.run(size, len(chunk))
                b, c = _decode(ob, ol, torch.tensor(wh, device=ob.device, dtype=ob.dtype))
                pend.append((chunk, b, c))
        if pend:
            allb = torch.cat([p[1] for p in pend]).cpu().numpy()
            allc = torch.cat([p[2] for p in pend]).cpu().numpy()
            per = {}
            i = 0
            for chunk, _, _ in pend:
                for ji, ri in chunk:
                    k = allc[i] > MIN_CONF
                    per[(ji, ri)] = (allb[i][k], allc[i][k])
                    i += 1
            for ji, (key, name, size, regions, flip) in enumerate(jobs):
                if key in out:
                    continue
                out[key] = _view_result([per[(ji, ri)] for ri in range(len(regions))], regs_of[ji], regions, w, h, flip)
        return out

    def _yolo_view(self, mod, frame, regions, size, flip):
        # Ultralytics path on CPU crops; half precision on the GPU
        w = frame.w
        src = frame.img_flipped if flip else frame.img
        regs = [flip_region(r, w) for r in regions] if flip else list(regions)
        outs = []
        crops = [src[y1:y2, x1:x2] for (x1, y1, x2, y2) in regs]
        for s in range(0, len(crops), mod.batch):
            rs = mod.model.predict(crops[s:s + mod.batch], imgsz=size or mod.imgsz, conf=MIN_CONF, iou=0.7, max_det=300,
                                   verbose=False, device=mod.device, half=True)
            outs += [(r.boxes.xyxy.float().cpu().numpy().astype(np.float32),
                      r.boxes.conf.float().cpu().numpy().astype(np.float32)) for r in rs]
        return _view_result(outs, regs, regions, w, frame.h, flip)

    # ---- stages -------------------------------------------------------------------------------------------------
    def stage1_jobs(self, w, h, members=None):
        s1 = self.cfg["stage1"]
        pairs = members if members is not None else [(m["model"], m["view"]) for m in s1["members"]]
        jobs = []
        for name, view in pairs:
            kind, g, size = parse_view(view)
            if kind in ("tiles", "tflip") and max(h, w) < s1.get("min_tile_side", 0):
                continue
            regions = [(0, 0, w, h)] if kind in ("full", "flip") else grid_regions(w, h, g)
            jobs.append(((name, view), name, size, regions, kind in ("flip", "tflip")))
        return jobs

    def stage1_run(self, frame):
        """Runs the stage-1 views. With stage1.skip_empty_tiles = {"thr": t} (added by Claude Opus 5.5), the
        whole-frame and mirrored views run first, and each RF-DETR tile view then runs only on the tiles that contain
        the centre of a whole-frame box at confidence t or more. A skipped tile does not count against any box (fusion
        only lets a view vote where it looked), and a tile view with no tile left is left out. Returns (views,
        (tile crops run, tile crops in the config))."""
        jobs = self.stage1_jobs(frame.w, frame.h)
        sk = self.cfg["stage1"].get("skip_empty_tiles")
        is_tile = lambda j: parse_view(j[0][1])[0] in ("tiles", "tflip") and self.model(j[1]).kind == "rfdetr"
        total = sum(len(j[3]) for j in jobs if is_tile(j))
        if not sk:
            return self.run_jobs(frame, jobs), (total, total)
        views = self.run_jobs(frame, [j for j in jobs if not is_tile(j)])
        seen = [v["boxes"][v["conf"] >= sk["thr"]] for (name, view), v in views.items()
                if parse_view(view)[0] in ("full", "flip")]
        seen = np.concatenate(seen) if seen else np.zeros((0, 4), np.float32)
        cx, cy = (seen[:, 0] + seen[:, 2]) / 2, (seen[:, 1] + seen[:, 3]) / 2
        rest = []
        for key, name, size, regions, flip in (j for j in jobs if is_tile(j)):
            kept = [r for r in regions if ((cx >= r[0]) & (cx <= r[2]) & (cy >= r[1]) & (cy <= r[3])).any()]
            if kept:
                rest.append((key, name, size, kept, flip))
        if rest:
            views.update(self.run_jobs(frame, rest))
        return views, (sum(len(j[3]) for j in rest), total)

    def zoom_jobs(self, regions):
        z = self.cfg["zoom"]
        if z.get("views"):   # explicit list of [model, mirrored, crop size]: sizes and mirroring chosen per model
            return [((name, bool(fl), int(size)), name, int(size), regions, bool(fl)) for name, fl, size in z["views"]]
        jobs = []
        for name in z["models"]:
            jobs.append(((name, "zoom"), name, z["size"], regions, False))
            if z.get("flip"):
                jobs.append(((name, "zoomflip"), name, z["size"], regions, True))
        return jobs

    def refine_jobs(self, boxes, idx, w, h):
        r = self.cfg["refine"]
        regions = [crop_region(boxes[i], w, h, r["ctx"], r["min_frac"]) for i in idx]
        if r.get("views"):
            return [((name, bool(fl), int(size)), name, int(size), regions, bool(fl)) for name, fl, size in r["views"]], regions
        jobs = []
        for name in r["models"]:
            for fl in ([False, True] if r.get("flip") else [False]):
                jobs.append(((name, fl), name, r["size"], regions, fl))
        return jobs, regions

    @torch.inference_mode()
    def predict(self, image, return_debug=False):
        """image: path or BGR array. Returns Detections like MaxDetector.predict; self.times holds the stage times."""
        img = _read_image(image)
        h, w = img.shape[:2]
        s1 = self.cfg["stage1"]
        t0 = time.perf_counter()
        frame = Frame(img, self.device)
        views, ntile = self.stage1_run(frame)
        t1 = time.perf_counter()
        mems = self.stage1_members(views)
        boxes, conf, _ = wbf(mems, w, h, s1["iou_thr"], max_det=self.cfg.get("max_det", 300))
        t2 = time.perf_counter()
        dbg = dict(stage1=(boxes, conf))
        z = self.cfg.get("zoom", {})
        nz = nr = 0
        if z.get("enabled"):
            regions = self.zoom_regions(boxes, conf, w, h)
            nz = len(regions)
            zmems = self.zoom_members(self.run_jobs(frame, self.zoom_jobs(regions))) if regions else []
            if zmems:
                boxes, conf, _ = wbf(mems + zmems, w, h, z.get("iou_thr", s1["iou_thr"]),
                                     max_det=self.cfg.get("max_det", 300))
            dbg["zoom"] = (boxes, conf, regions)
        t3 = time.perf_counter()
        r = self.cfg.get("refine", {})
        if r.get("enabled"):
            idx = self.refine_targets(boxes, conf)
            nr = len(idx)
            if nr:
                jobs, regions = self.refine_jobs(boxes, idx, w, h)
                rv = self.run_jobs(frame, jobs)
                rviews = {}
                for key, v in rv.items():
                    keep = ~v["edge"]
                    rviews[key] = [(v["boxes"][keep & (v["region_idx"] == j)], v["conf"][keep & (v["region_idx"] == j)])
                                   for j in range(len(regions))]
                boxes = self.apply_refine(boxes, idx, rviews)
        t4 = time.perf_counter()
        self.times = dict(stage1=t1 - t0, fuse1=t2 - t1, zoom=t3 - t2, refine=t4 - t3, total=t4 - t0, zoom_regions=nz,
                          refine_boxes=nr, tiles_run=ntile[0], tiles_total=ntile[1])
        det = Detections(boxes, conf, w, h)
        return (det, dbg) if return_debug else det


def _view_result(outs, regs, regions, w, h, flip):
    """Same bookkeeping as views.predict_regions, from per-crop (boxes in crop pixels, conf)."""
    B, C, E, R = [], [], [], []
    for j, ((x1, y1, x2, y2), (b, c)) in enumerate(zip(regs, outs)):
        inner = np.zeros(len(b), bool)
        if x1 > 0:
            inner |= b[:, 0] <= EDGE_TOL
        if y1 > 0:
            inner |= b[:, 1] <= EDGE_TOL
        if x2 < w:
            inner |= b[:, 2] >= (x2 - x1) - EDGE_TOL
        if y2 < h:
            inner |= b[:, 3] >= (y2 - y1) - EDGE_TOL
        B.append(b + np.array([x1, y1, x1, y1], np.float32))
        C.append(c)
        E.append(inner)
        R.append(np.full(len(b), j, np.int32))
    b = np.concatenate(B) if B else np.zeros((0, 4), np.float32)
    if flip:
        b = unflip(b, w)
    return dict(boxes=b.astype(np.float32), conf=np.concatenate(C).astype(np.float32) if C else np.zeros(0, np.float32),
                edge=np.concatenate(E) if E else np.zeros(0, bool),
                region_idx=np.concatenate(R) if R else np.zeros(0, np.int32),
                regions=np.array(regions, np.float32).reshape(-1, 4))
