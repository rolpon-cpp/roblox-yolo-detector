# This script was written by Claude Opus 5.5.
"""Building blocks the pipeline feeds a tracker with: a detector, an appearance encoder and camera-motion estimation.
Each is a small class with one call, so another model can be swapped in (any object with the same call works).

YoloDetector(path)(image)          -> (N, 5) x1 y1 x2 y2 conf
MaxDetectorAdapter()(image)        -> the same from Eagle (slow, offline use)
RobloxReID(checkpoint)(image, xyxy) -> (N, 512) unit embeddings (zeros for an empty crop)
DinoLooks(checkpoint)(image, xyxy) -> (N, 512) recognition looks for the grouping tracker
CameraMotion()(image, boxes)       -> 2x3 warp from the previous frame (sparse optical flow, as in BoT-SORT)"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"
TRACK_MODELS = MODELS / "tracking"
ENGINES = TRACK_MODELS / "engines"          # TensorRT engines, built on first use for the GPU in use (not in git)
DEFAULT_DETECTOR = str(MODELS / "rblx-yolo-orca.pt")
DEFAULT_REID = str(TRACK_MODELS / "rblx-reid.pt")
REID_BASE = str(TRACK_MODELS / "yolo26n-reid.onnx")
REID_ONNX = str(TRACK_MODELS / "rblx-reid.onnx")


def export_engine(pt=DEFAULT_DETECTOR, imgsz=(864, 1536), out_dir=ENGINES):
    """TensorRT FP16 engine of a YOLO model for a fixed input (height, width); built for THIS GPU (rebuild on another)"""
    import shutil
    from ultralytics import YOLO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(pt).stem}_{imgsz[0]}x{imgsz[1]}"
    eng = out / f"{stem}.engine"
    if eng.exists():
        return str(eng)
    print(f"Building the TensorRT engine {eng.name} for this GPU (once, a few minutes)...", flush=True)
    src = out / f"{stem}.pt"
    shutil.copy2(pt, src)                  # export writes next to the model: keep models/ untouched
    path = YOLO(str(src)).export(format="engine", half=True, imgsz=list(imgsz), batch=1, verbose=False)
    return str(path)


class YoloDetector:
    """a YOLO .pt or TensorRT .engine (then imgsz must be the engine's (height, width))"""

    def __init__(self, path=DEFAULT_DETECTOR, imgsz=1536, conf=0.05, half=True, device=None):
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf, self.half, self.device = YOLO(path), imgsz, conf, half, device

    def __call__(self, image):
        if image is None or (isinstance(image, np.ndarray) and not image.size):
            raise ValueError("YOLO needs a nonempty image")
        r = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, quantize=16 if self.half else None,
                               device=self.device, verbose=False)[0]     # quantize=16: FP16 (half= is deprecated)
        return np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()].astype(np.float32).reshape(-1, 5)


class EagleDetector:
    """Eagle, the max-accuracy detector (the eagle package in this repository), as a tracker detector for OFFLINE use
    (Claude Opus 5.5): starfish_plus_eagle uses it alone, starfish_plus_eagle_orca through YoloPlusEagle.
    video=True: eagle.VideoDetector (a full fast pass every key_every frames, lighter passes in between; call
    reset() before a new video); video=False: FastDetector on every frame. config: "fast", "fastest", "full" or a path.
    Returns (N, 5) x1, y1, x2, y2, conf at conf or more, like YoloDetector. `last` keeps the latest output.
    Speed: about 0.1 to 0.4 s per frame (RTX 5080), so a minute of 30 fps video takes several minutes."""

    def __init__(self, config="fast", video=True, key_every=10, conf=0.05, device="cuda:0", **kw):
        import sys
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        if video:
            from eagle import VideoDetector
            self.det = VideoDetector(config, key_every=key_every, device=device, **kw)
        else:
            from eagle import FastDetector
            self.det = FastDetector(config, device=device)
        self.det.warmup()
        self.conf = conf
        self.last = np.zeros((0, 5), np.float32)

    def reset(self):
        self.last = np.zeros((0, 5), np.float32)
        if hasattr(self.det, "reset"):
            self.det.reset()

    def __call__(self, image):
        if image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        d = self.det.predict(np.ascontiguousarray(image))
        k = d.conf >= self.conf
        self.last = np.c_[d.boxes[k], d.conf[k]].astype(np.float32).reshape(-1, 5)
        return self.last


class YoloPlusEagle:
    """the starfish_plus_eagle_orca detector: Orca's boxes plus Eagle's boxes at extra_conf or more that overlap no Orca box
    (IoU under extra_iou), so Eagle only adds characters Orca missed. Eagle alone tracked worse than Orca alone (its
    extra weak boxes break the grouping, whose pair model was fitted on Orca pieces); this union scores about the same
    as Orca alone (within noise) and finds characters Orca misses. `last` keeps Eagle's own boxes of the latest frame, `last_yolo` Orca's."""

    def __init__(self, yolo=None, eagle=None, extra_conf=0.5, extra_iou=0.3):
        self.yolo = YoloDetector(**(yolo or {}))
        self.eagle = EagleDetector(**(eagle or {}))
        self.extra_conf, self.extra_iou = extra_conf, extra_iou
        self.last = self.last_yolo = np.zeros((0, 5), np.float32)

    def reset(self):
        self.eagle.reset()
        self.last = self.last_yolo = np.zeros((0, 5), np.float32)

    def __call__(self, image):
        b = self.yolo(image)
        e = self.eagle(image)
        self.last, self.last_yolo = self.eagle.last, b
        if not len(e):
            return b
        m = box_iou(b[:, :4], e[:, :4]).max(0) if len(b) else np.zeros(len(e))
        keep = (e[:, 4] >= self.extra_conf) & (m < self.extra_iou)
        return np.r_[b, e[keep]].astype(np.float32).reshape(-1, 5)


def box_iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None] - inter, 1e-9)


class GpuYoloDetector:
    """a YOLO TensorRT engine with the frame prepared on the GPU: the frame is uploaded
    once, resized and padded there (the same letterbox as Ultralytics, which does it on the CPU) and the boxes are
    filtered with GPU NMS. Takes BGR or BGRA frames. The uploaded frame is kept in `shared` for the appearance model."""

    def __init__(self, path, imgsz=(864, 1536), conf=0.05, iou=0.5, max_det=300, device="cuda"):  # 0.5 = Ultralytics
        import struct
        from pathlib import Path
        import tensorrt as trt
        import torch
        raw = Path(path).read_bytes()
        n = struct.unpack("<i", raw[:4])[0]                     # Ultralytics engines start with a metadata block
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(raw[4 + n:])
        if self.engine is None:
            raise RuntimeError("cannot load TensorRT engine, rebuild it for this GPU and TensorRT version")
        self.ctx = self.engine.create_execution_context()
        _, _, self.h, self.w = self.engine.get_tensor_shape("images")
        if (self.h, self.w) != tuple(imgsz):
            raise ValueError(f"engine is {self.h}x{self.w}, config says {imgsz}")
        self.x = torch.empty(tuple(self.engine.get_tensor_shape("images")), device=device)
        self.o = torch.empty(tuple(self.engine.get_tensor_shape("output0")), device=device)
        self.ctx.set_tensor_address("images", self.x.data_ptr())
        self.ctx.set_tensor_address("output0", self.o.data_ptr())
        if self.o.dim() != 3 or self.o.shape[1] != 5:
            raise ValueError(f"engine output is {tuple(self.o.shape)}; expected (1, 5, anchors) from a one-class YOLO "
                             "exported with external NMS")
        self.conf, self.iou, self.max_det, self.device = conf, iou, max_det, device
        self.shared = (None, None)       # (the image object, its GPU tensor 1x3xHxW RGB 0..1)

    def __call__(self, image):
        import torch
        import torch.nn.functional as F
        from torchvision.ops import nms
        H, W = image.shape[:2]
        with torch.no_grad():
            t = torch.from_numpy(image).to(self.device, non_blocking=True)
            full = t[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            self.shared = (image, full)
            r = min(self.h / H, self.w / W)
            nw, nh = int(round(W * r)), int(round(H * r))
            left, top = int(round((self.w - nw) / 2 - 0.1)), int(round((self.h - nh) / 2 - 0.1))
            small = full if (nh, nw) == (H, W) else F.interpolate(full, size=(nh, nw), mode="bilinear",
                                                                  align_corners=False)
            self.x.fill_(114 / 255)
            self.x[:, :, top:top + nh, left:left + nw] = small
            if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            o = self.o[0]                                       # 5 x anchors: centre x, y, width, height, score
            o = o[:, o[4] > self.conf]
            if not o.shape[1]:
                return np.zeros((0, 5), np.float32)
            b = torch.cat([(o[:2] - o[2:4] / 2), (o[:2] + o[2:4] / 2)]).T
            s = o[4]
            keep = nms(b, s, self.iou)[:self.max_det]
            b = (b[keep] - torch.tensor([left, top, left, top], device=self.device)) / r
            b[:, 0::2] = b[:, 0::2].clamp(0, W)
            b[:, 1::2] = b[:, 1::2].clamp(0, H)
            return torch.cat([b, s[keep, None]], 1).cpu().numpy().astype(np.float32)


class MaxDetectorAdapter:
    """Eagle (about 3 to 6 s per frame): for offline runs where accuracy matters more than speed"""

    def __init__(self, config=None, min_conf=0.05, half=True):
        import sys
        sys.path.insert(0, str(REPO))
        from eagle import Eagle
        self.det, self.min_conf = Eagle(config, half=half), min_conf

    def __call__(self, image):
        d = self.det.predict(image).above(self.min_conf)
        return np.c_[np.asarray(d.boxes, np.float32).reshape(-1, 4), np.asarray(d.conf, np.float32)].reshape(-1, 5)


def _load_reid_net(base_onnx):
    """yolo26n-reid as a PyTorch module: onnx2torch with an older-converter fallback"""
    import onnx
    import onnx2torch.converter as conv
    import torch
    from onnx2torch import convert
    from onnx2torch.node_converters import registry as reg

    if not getattr(conv, "_rblx_patched", False):
        orig = conv.get_converter

        def get_with_fallback(operation_type, version, domain=""):
            try:
                return orig(operation_type, version, domain)
            except NotImplementedError:
                older = [d.version for d in reg._CONVERTER_REGISTRY if d.operation_type == operation_type
                         and d.domain == domain and d.version < version]
                if not older:
                    raise
                return reg._CONVERTER_REGISTRY[reg.OperationDescription(domain, operation_type, max(older))]

        conv.get_converter = get_with_fallback
        conv._rblx_patched = True
        if reg.OperationDescription("", "GlobalMaxPool", 1) not in reg._CONVERTER_REGISTRY:
            @reg.add_converter(operation_type="GlobalMaxPool", version=1)
            def _gmp(node, graph):
                from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node
                return OperationConverterResult(torch_module=torch.nn.AdaptiveMaxPool2d(1),
                                                onnx_mapping=onnx_mapping_from_node(node=node))

    class ReIDNet(torch.nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, x):
            return torch.nn.functional.normalize(self.core(x), dim=1)

    m = onnx.utils.Extractor(onnx.load(base_onnx)).extract_model(
        ["images"], ["/model.11/bottleneck/BatchNormalization_output_0"])
    return ReIDNet(convert(m))


class RobloxReID:
    """the Studio-trained appearance model s1 (or any checkpoint of the same network); crops resized to 224 x 224"""

    def __init__(self, checkpoint=DEFAULT_REID, base_onnx=REID_BASE, device="cuda"):
        import torch
        net = _load_reid_net(base_onnx)
        net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.net, self.device = net.to(device).eval(), device

    def __call__(self, image, xyxy):
        import torch
        import torch.nn.functional as F
        from ultralytics.trackers.utils.reid import ReID
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        if not len(xyxy):
            return np.zeros((0, 512), np.float32)
        xywh = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2, xyxy[:, 2] - xyxy[:, 0],
                     xyxy[:, 3] - xyxy[:, 1]]
        crops = ReID._crop_detections(image, xywh)
        out = np.zeros((len(crops), 512), np.float32)
        valid = [i for i, c in enumerate(crops) if c.size]
        if not valid:
            return out
        x = torch.empty(len(valid), 3, 224, 224)
        for k, i in enumerate(valid):
            t = torch.from_numpy(np.ascontiguousarray(crops[i][..., ::-1])).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            x[k] = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)[0]
        with torch.no_grad():
            out[valid] = self.net(x.to(self.device)).cpu().numpy()
        return out


class FastReID(RobloxReID):
    """the same appearance model, faster: the frame goes to the GPU once and all crops are cut and resized there in one
    call (roi_align, same 1.02 x box + 10 px crop as Ultralytics), half precision"""

    source = None        # a GpuYoloDetector whose uploaded frame can be reused

    def __init__(self, checkpoint=DEFAULT_REID, base_onnx=REID_BASE, device="cuda", half=True):
        super().__init__(checkpoint, base_onnx, device)
        self.half = half
        if half:
            self.net = self.net.half()

    def __call__(self, image, xyxy):
        import torch
        from torchvision.ops import roi_align
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        if not len(xyxy):
            return np.zeros((0, 512), np.float32)
        H, W = image.shape[:2]
        c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        wh = (xyxy[:, 2:] - xyxy[:, :2]) * 1.02 + 10
        b = np.c_[c - wh / 2, c + wh / 2].astype(np.int64)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        out = np.zeros((len(b), 512), np.float32)
        if not ok.any():
            return out
        with torch.no_grad():
            kept = self.source.shared if self.source is not None else (None, None)
            if kept[0] is image:                                # the GPU detector uploaded this frame already
                img = kept[1]
            else:
                img = torch.from_numpy(image).to(self.device, non_blocking=True)
                img = img[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            rois = torch.tensor(np.c_[np.zeros(ok.sum()), b[ok]], dtype=torch.float32, device=self.device)
            x = roi_align(img, rois, output_size=(224, 224), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            if self.half:
                x = x.half()
            out[ok] = self.net(x).float().cpu().numpy()
        return out


class TrtReID(FastReID):
    """FastReID with the network as a TensorRT FP16 engine (built once for this GPU from the ONNX of the checkpoint, batch up to 16 per call)"""

    def __init__(self, checkpoint=DEFAULT_REID, base_onnx=REID_BASE, device="cuda", engine_dir=ENGINES,
                 onnx_file=REID_ONNX):
        import tensorrt as trt
        import torch
        super().__init__(checkpoint, base_onnx, device, half=False)
        out = Path(engine_dir)
        out.mkdir(parents=True, exist_ok=True)
        eng = out / f"{Path(checkpoint).stem}_fp16.engine"
        if not eng.exists():
            # the ONNX of the same weights (checked: cosine 0.999999 to the checkpoint)
            print(f"Building the TensorRT engine {eng.name} for this GPU (once)...", flush=True)
            from ultralytics.utils.export.engine import onnx2engine
            onnx2engine(str(onnx_file), str(eng), quantize=16, dynamic=True, shape=(16, 3, 224, 224))
        self.trt = trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(eng.read_bytes())
        if self.engine is None:
            raise RuntimeError("cannot load TensorRT engine, rebuild it for this GPU and TensorRT version")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outn = next(n for n in names if n != self.inp)
        self.in_half = self.engine.get_tensor_dtype(self.inp) == trt.DataType.HALF
        self.out_half = self.engine.get_tensor_dtype(self.outn) == trt.DataType.HALF
        self.stream = torch.cuda.Stream()
        self.net = self._run

    def _run(self, x):
        import torch
        n = x.shape[0]
        outs = []
        for k in range(0, n, 16):
            xb = x[k:k + 16].contiguous()
            xb = xb.half() if self.in_half else xb.float()
            if not self.ctx.set_input_shape(self.inp, tuple(xb.shape)):
                raise RuntimeError("TensorRT rejected input shape")
            o = torch.empty((xb.shape[0], 512), dtype=torch.float16 if self.out_half else torch.float32, device=x.device)
            self.ctx.set_tensor_address(self.inp, xb.data_ptr())
            self.ctx.set_tensor_address(self.outn, o.data_ptr())
            cur = torch.cuda.current_stream()
            if not self.ctx.execute_async_v3(cur.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            outs.append(o.float())
        e = torch.cat(outs)
        return torch.nn.functional.normalize(e, dim=1)


class DinoLooks:
    """recognition looks for the grouping tracker: DINOv2-small fine-tuned on Roblox Studio avatars. Crops are cut on
    the GPU (box x 1.02 + 10 px, 224 tall x 112 wide) and run in bfloat16, or through a TensorRT FP16 engine when
    `engine` is given (built from the checkpoint on first use if the file does not exist yet). Reuses the frame the GPU
    detector uploaded (`source`)."""

    source = None

    def __init__(self, checkpoint, device="cuda", batch=32, engine=None):
        import torch
        self.device, self.batch, self.engine = device, batch, None
        net = self._load(self._path(checkpoint)).to(device).eval()
        if engine:
            engine = Path(self._path(engine))
            if not engine.exists():
                self._build_engine(net, engine)
            import tensorrt as trt
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(engine.read_bytes())
            if self.engine is None:
                raise RuntimeError("cannot load TensorRT engine, rebuild it for this GPU and TensorRT version")
            self.ctx = self.engine.create_execution_context()
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
            self.outn = next(n for n in names if n != self.inp)
            self.in_half = self.engine.get_tensor_dtype(self.inp) == trt.DataType.HALF
            self.out_half = self.engine.get_tensor_dtype(self.outn) == trt.DataType.HALF
            self.net = self._run
            del net
            torch.cuda.empty_cache()
            return
        self.net = net

    @staticmethod
    def _path(p):
        p = Path(p)
        return p if p.is_absolute() else REPO / p

    @staticmethod
    def _load(checkpoint):
        """backbone + head from the checkpoint; the DINOv2 config is stored in it, so nothing is downloaded"""
        import torch
        from transformers import Dinov2Config, Dinov2Model
        ck = torch.load(checkpoint, map_location="cpu")

        class Net(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.backbone = Dinov2Model(Dinov2Config(**config))
                w = self.backbone.config.hidden_size
                self.head = torch.nn.Linear(2 * w, 512)
                self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            def forward(self, x):
                h = self.backbone(pixel_values=(x - self.mean) / self.std).last_hidden_state
                return torch.nn.functional.normalize(self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)), dim=1)

        net = Net(ck["config"])
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
        return net

    @staticmethod
    def _build_engine(net, engine):
        """ONNX export (input N x 3 x 224 x 112, RGB 0..1) and a TensorRT FP16 engine with batch up to 32"""
        import torch
        from ultralytics.utils.export.engine import onnx2engine
        print(f"Building the TensorRT engine {engine.name} for this GPU (once, a few minutes)...", flush=True)
        engine.parent.mkdir(parents=True, exist_ok=True)
        onnx_path = engine.with_suffix(".onnx")
        x = torch.rand(4, 3, 224, 112, device=next(net.parameters()).device)
        torch.onnx.export(net.float(), (x,), str(onnx_path), input_names=["images"], output_names=["looks"],
                          dynamic_axes={"images": {0: "batch"}, "looks": {0: "batch"}}, opset_version=18, dynamo=False)
        onnx2engine(str(onnx_path), str(engine), quantize=16, dynamic=True, shape=(32, 3, 224, 112))

    def _run(self, x):
        import torch
        x = (x.half() if self.in_half else x.float()).contiguous()
        if not self.ctx.set_input_shape(self.inp, tuple(x.shape)):
            raise RuntimeError("TensorRT rejected input shape")
        o = torch.empty((x.shape[0], 512), dtype=torch.float16 if self.out_half else torch.float32, device=x.device)
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.outn, o.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return torch.nn.functional.normalize(o.float(), dim=1)

    def __call__(self, image, xyxy):
        import torch
        from torchvision.ops import roi_align
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        if not len(xyxy):
            return np.zeros((0, 512), np.float32)
        H, W = image.shape[:2]
        c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        wh = (xyxy[:, 2:] - xyxy[:, :2]) * 1.02 + 10
        b = np.c_[c - wh / 2, c + wh / 2]
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        with torch.no_grad():
            kept = self.source.shared if self.source is not None else (None, None)
            if kept[0] is image:
                img = kept[1]
            else:
                img = torch.from_numpy(np.ascontiguousarray(image[..., :3])).to(self.device)
                img = img[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            rois = torch.tensor(np.c_[np.zeros(len(b)), b], dtype=torch.float32, device=self.device)
            x = roi_align(img, rois, output_size=(224, 112), spatial_scale=1.0, sampling_ratio=2, aligned=True)
            out = []
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.engine is None):
                for k in range(0, len(x), self.batch):
                    out.append(self.net(x[k:k + self.batch]).float())
            return torch.cat(out).cpu().numpy()


class CameraMotion:
    """BoT-SORT's global motion compensation; boxes of confident detections are masked out"""

    def __init__(self, method="sparseOptFlow", min_conf=0.25, width=None):
        """width: work on a frame about this wide (e.g. 640; None = half the frame, as BoT-SORT does)"""
        from ultralytics.trackers.utils.gmc import GMC
        self.method, self.width = method, width
        self.gmc, self.min_conf = GMC(method=method), min_conf

    def __call__(self, image, boxes):
        if self.width:
            ds = max(1, int(round(image.shape[1] / self.width)))
            if ds != self.gmc.downscale:
                self.gmc.downscale = ds
        if image.shape[2] == 4:          # BGRA frame: turn grey here, which GMC then takes as it is
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)[..., None]
        b = np.asarray(boxes, np.float32).reshape(-1, 5)
        return self.gmc.apply(image, b[b[:, 4] >= self.min_conf, :4])

    def reset(self):
        self.gmc.reset_params()
