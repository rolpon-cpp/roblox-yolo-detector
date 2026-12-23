# This script was written by Claude Fable 5.2.
"""GPU front end of the 120 pipeline: detector, appearance model and look model with almost no processor
time per frame.

Why it is fast. On Windows each layer of a TensorRT engine costs about 9 microseconds of processor time to launch, and
the detector has 219 layers, the appearance model 151, the look model 142. The old pipeline was waiting for those
launches (2.0 + 0.9 + 0.8 ms a frame), not for the GPU. Here every engine run is recorded once as a CUDA graph together
with the kernels around it and replayed with ONE call (0.01 ms). The frame is prepared by one kernel instead of about
ten PyTorch calls, the crops by one kernel, and the box filtering runs on the processor on the few hundred candidates.
PyTorch is not used.

Same results as the old parts (rblx_track.components GpuYoloDetector, TrtReID, DinoLooks): the same engines, the same
letterbox and resize arithmetic, the same crop sampling as torchvision's roi_align, the same box filtering rule.

    fe = GpuFrontend()                      # engines of the starfish_plus_fast config
    fe.start(frame)                         # upload + detector start (returns at once)
    boxes = fe.boxes()                      # (N, 5) x1 y1 x2 y2 conf, waits for the detector
    embs = fe.embed(boxes[:, :4])           # (N, 512) appearance, for frame-to-frame matching
    fe.start_looks(boxes[:, :4])            # look model in the background ...
    looks = fe.looks()                      # ... (N, 512), collected later (or at once)

Swapping a model: build its engine with the same inputs and outputs and pass the path (detector: "images" 1x3xHxW ->
"output0" 1x5xA from a one-class YOLO exported with external NMS; appearance and look: "images" Nx3xhxw -> Nx512)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

ENGINES = Path(__file__).resolve().parents[2] / "models" / "tracking" / "engines"   # built on first use (pipeline.py)
DET_ENGINE = str(ENGINES / "rblx-yolo-orca_864x1536.engine")
REID_ENGINE = str(ENGINES / "rblx-reid_fp16.engine")
LOOK_ENGINE = str(ENGINES / "rblx-looks_fp16.engine")

_SRC = r"""
extern "C" __global__
void letterbox(const unsigned char* src, float* dst, int H, int W, int C, int oh, int ow, int top, int left,
               int nh, int nw)
{
    // BGR(A) uint8 HxWxC -> RGB float 0..1, 3 x oh x ow, resized to nh x nw (bilinear, as torch F.interpolate with
    // align_corners=False) and padded with 114/255
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= ow || oy >= oh) return;
    const int plane = oh * ow;
    const int o = oy * ow + ox;
    const int x = ox - left, y = oy - top;
    if (x < 0 || x >= nw || y < 0 || y >= nh) {
        const float pad = 114.0f / 255.0f;
        dst[o] = pad; dst[plane + o] = pad; dst[2 * plane + o] = pad;
        return;
    }
    // each pixel is divided by 255 first and then blended, in the order PyTorch does it, so the detector input is
    // bit for bit the old one (the half-precision detector turns a last-digit difference into box jitter)
    float b, g, r;
    if (nh == H && nw == W) {
        const unsigned char* p = src + ((size_t)y * W + x) * C;
        b = (float)p[0] / 255.0f; g = (float)p[1] / 255.0f; r = (float)p[2] / 255.0f;
    } else {
        const float ry = (float)H / (float)nh, rx = (float)W / (float)nw;
        float fy = ry * ((float)y + 0.5f) - 0.5f;
        float fx = rx * ((float)x + 0.5f) - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fx < 0.0f) fx = 0.0f;
        const int y0 = (int)fy, x0 = (int)fx;
        const int y1 = y0 + (y0 < H - 1 ? 1 : 0), x1 = x0 + (x0 < W - 1 ? 1 : 0);
        const float ly = fy - (float)y0, lx = fx - (float)x0;
        const float hy = 1.0f - ly, hx = 1.0f - lx;
        const unsigned char* p00 = src + ((size_t)y0 * W + x0) * C;
        const unsigned char* p01 = src + ((size_t)y0 * W + x1) * C;
        const unsigned char* p10 = src + ((size_t)y1 * W + x0) * C;
        const unsigned char* p11 = src + ((size_t)y1 * W + x1) * C;
        #define TAP(c) (hy * (hx * ((float)p00[c] / 255.0f) + lx * ((float)p01[c] / 255.0f)) + \
                        ly * (hx * ((float)p10[c] / 255.0f) + lx * ((float)p11[c] / 255.0f)))
        b = TAP(0); g = TAP(1); r = TAP(2);
        #undef TAP
    }
    dst[o] = r; dst[plane + o] = g; dst[2 * plane + o] = b;
}

extern "C" __global__
void gray(const unsigned char* src, unsigned char* dst, int W, int C, int gh, int gw, int ds)
{
    // small grey frame for the camera-motion estimate: every ds x ds block of the BGR(A) frame averaged
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gw || y >= gh) return;
    float acc = 0.0f;
    for (int j = 0; j < ds; j++) {
        const unsigned char* p = src + ((size_t)(y * ds + j) * W + (size_t)x * ds) * C;
        for (int i = 0; i < ds; i++, p += C) acc += 0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2];
    }
    dst[y * gw + x] = (unsigned char)(acc / (float)(ds * ds) + 0.5f);
}

extern "C" __global__
void crops(const unsigned char* src, const float* rois, float* dst, int H, int W, int C, int n, int ph, int pw)
{
    // n boxes (x1, y1, x2, y2 pixels) cut from the BGR(A) frame and resized to ph x pw, RGB float 0..1: the sampling
    // of torchvision.ops.roi_align(aligned=True, sampling_ratio=2, spatial_scale=1)
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * ph * pw) return;
    const int px = (int)(idx % pw);
    const int py = (int)((idx / pw) % ph);
    const int k = (int)(idx / ((long long)pw * ph));
    const float* q = rois + 4 * k;
    const float sw = q[0] - 0.5f, sh = q[1] - 0.5f;
    const float bw = ((q[2] - 0.5f) - sw) / (float)pw, bh = ((q[3] - 0.5f) - sh) / (float)ph;
    float ab = 0.0f, ag = 0.0f, ar = 0.0f;
    for (int iy = 0; iy < 2; iy++) {
        float y = sh + (float)py * bh + ((float)iy + 0.5f) * bh / 2.0f;
        for (int ix = 0; ix < 2; ix++) {
            float x = sw + (float)px * bw + ((float)ix + 0.5f) * bw / 2.0f;
            float yy = y;
            if (yy < -1.0f || yy > (float)H || x < -1.0f || x > (float)W) continue;
            if (yy <= 0.0f) yy = 0.0f;
            if (x <= 0.0f) x = 0.0f;
            int yl = (int)yy, xl = (int)x, yh, xh;
            if (yl >= H - 1) { yh = yl = H - 1; yy = (float)yl; } else { yh = yl + 1; }
            if (xl >= W - 1) { xh = xl = W - 1; x = (float)xl; } else { xh = xl + 1; }
            const float ly = yy - (float)yl, lx = x - (float)xl, hy = 1.0f - ly, hx = 1.0f - lx;
            const float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
            const unsigned char* p1 = src + ((size_t)yl * W + xl) * C;
            const unsigned char* p2 = src + ((size_t)yl * W + xh) * C;
            const unsigned char* p3 = src + ((size_t)yh * W + xl) * C;
            const unsigned char* p4 = src + ((size_t)yh * W + xh) * C;
            ab += w1 * p1[0] + w2 * p2[0] + w3 * p3[0] + w4 * p4[0];
            ag += w1 * p1[1] + w2 * p2[1] + w3 * p3[1] + w4 * p4[1];
            ar += w1 * p1[2] + w2 * p2[2] + w3 * p3[2] + w4 * p4[2];
        }
    }
    const float s = 1.0f / (4.0f * 255.0f);
    const size_t plane = (size_t)ph * pw;
    float* d = dst + (size_t)k * 3 * plane + (size_t)py * pw + px;
    d[0] = ar * s; d[plane] = ag * s; d[2 * plane] = ab * s;
}
"""


def _nms_py(b, s, thr):
    """greedy box filtering in float32, strongest first (the rule of torchvision.ops.nms); returns kept indices"""
    order = np.argsort(-s, kind="stable")
    n = len(order)
    dead = np.zeros(n, np.bool_)
    keep = []
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    for a in range(n):
        if dead[a]:
            continue
        i = order[a]
        keep.append(i)
        for c in range(a + 1, n):
            if dead[c]:
                continue
            j = order[c]
            w = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
            h = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            if w <= 0 or h <= 0:
                continue
            inter = np.float32(w * h)
            if inter / (area[i] + area[j] - inter) > thr:
                dead[c] = True
    return np.array(keep, np.int64)


try:
    from numba import njit
    _nms = njit(cache=True)(_nms_py)
except Exception:  # noqa: BLE001  (numba missing: the plain version is correct, only slower)
    _nms = _nms_py


def _wait_poll(x):
    """wait for a stream or an event by polling: the thread never sleeps, but it keeps Python's interpreter lock, so
    other threads of the process only get in at Python's switch interval. For a process whose only busy thread is
    the tracker."""
    while not x.done:
        pass


def _wait_block(x):
    """wait inside CUDA (cudaStreamSynchronize / cudaEventSynchronize): the interpreter lock is free meanwhile, so a
    capture or drawing thread of the same process can run. The default."""
    x.synchronize()


def _pinned(shape, dtype):
    import cupy as cp
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    mem = cp.cuda.alloc_pinned_memory(max(n, 1))
    return np.frombuffer(mem, dtype, int(np.prod(shape))).reshape(shape), mem


_LOGGER = None


def _load_engine(path):
    import tensorrt as trt
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.ERROR)
    raw = Path(path).read_bytes()
    if raw[:1] != b"f" and raw[4:5] == b"{":          # Ultralytics engines start with a metadata block
        n = struct.unpack("<i", raw[:4])[0]
        raw = raw[4 + n:]
    eng = trt.Runtime(_LOGGER).deserialize_cuda_engine(raw)
    if eng is None:
        raise RuntimeError(f"cannot load the TensorRT engine {path} (built for another GPU or TensorRT version? "
                           "delete it and let the old pipeline rebuild it)")
    return eng


class _Graph:
    """a recorded CUDA graph: fn(stream) is run once normally (TensorRT wants that), then once while recording"""

    def __init__(self, stream, fn):
        fn(stream)
        stream.synchronize()
        stream.begin_capture()
        try:
            fn(stream)
        finally:
            self.g = stream.end_capture()
        self.stream = stream

    def launch(self):
        self.g.launch(self.stream)


class _Crops:
    """one engine that takes N crops (appearance or look model), for a fixed N: its own execution context, the crop
    kernel, the engine and the download recorded as one graph"""

    def __init__(self, fe, eng, n, size, stream):
        import cupy as cp
        import tensorrt as trt
        self.n, self.size, self.stream = n, size, stream
        self.ctx = eng.create_execution_context()
        names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]
        inp = next(x for x in names if eng.get_tensor_mode(x) == trt.TensorIOMode.INPUT)
        outn = next(x for x in names if x != inp)
        self.ctx.set_input_shape(inp, (n, 3) + tuple(size))
        self.d_rois = cp.zeros((n, 4), cp.float32)
        self.d_in = cp.zeros((n, 3) + tuple(size), cp.float32)
        self.d_out = cp.zeros(tuple(self.ctx.get_tensor_shape(outn)), cp.float32)
        self.h_rois, self._m1 = _pinned((n, 4), np.float32)
        self.h_out, self._m2 = _pinned(tuple(self.d_out.shape), np.float32)
        self.h_rois[:] = 0
        self.ctx.set_tensor_address(inp, self.d_in.data.ptr)
        self.ctx.set_tensor_address(outn, self.d_out.data.ptr)
        H, W, C = fe.shape
        total = n * size[0] * size[1]
        args = (fe.d_frame, self.d_rois, self.d_in, np.int32(H), np.int32(W), np.int32(C), np.int32(n),
                np.int32(size[0]), np.int32(size[1]))
        rt = cp.cuda.runtime

        def run(s):
            rt.memcpyAsync(self.d_rois.data.ptr, self.h_rois.ctypes.data, self.h_rois.nbytes, 1, s.ptr)
            with s:
                fe.k_crops(((total + 255) // 256,), (256,), args)
            if not self.ctx.execute_async_v3(s.ptr):
                raise RuntimeError("TensorRT could not run the crop engine")
            rt.memcpyAsync(self.h_out.ctypes.data, self.d_out.data.ptr, self.h_out.nbytes, 2, s.ptr)

        self.graph = _Graph(stream, run)


class GpuFrontend:
    def __init__(self, detector=DET_ENGINE, reid=REID_ENGINE, look=LOOK_ENGINE, conf=0.05, iou=0.5, max_det=300,
                 reid_size=(224, 224), look_size=(224, 112), buckets=(4, 8, 16), look_buckets=(4, 8, 16, 32),
                 gray_width=640, device=0, wait="block", frame_buffers=3):
        import cupy as cp
        self.cp = cp
        cp.cuda.Device(device).use()
        mod = cp.RawModule(code=_SRC)
        self.k_letterbox, self.k_crops = mod.get_function("letterbox"), mod.get_function("crops")
        self.k_gray, self.gray_width = mod.get_function("gray"), gray_width
        self._wait = {"block": _wait_block, "poll": _wait_poll}[wait]
        self.n_buffers = max(2, int(frame_buffers))
        self.e_det = _load_engine(detector)
        self.e_reid = _load_engine(reid) if reid else None
        self.e_look = _load_engine(look) if look else None
        _, _, self.h, self.w = self.e_det.get_tensor_shape("images")
        oshape = tuple(self.e_det.get_tensor_shape("output0"))
        if len(oshape) != 3 or oshape[1] != 5:
            raise ValueError(f"detector engine output is {oshape}; expected (1, 5, anchors) from a one-class YOLO "
                             "exported with external NMS")
        self.conf, self.iou, self.max_det = conf, np.float32(iou), max_det
        self.reid_size, self.look_size = tuple(reid_size), tuple(look_size)
        self.buckets, self.look_buckets = tuple(sorted(buckets)), tuple(sorted(look_buckets))
        self.s_main = cp.cuda.Stream(non_blocking=True)
        self.s_look = cp.cuda.Stream(non_blocking=True)
        self.ctx_det = self.e_det.create_execution_context()
        self.d_in = cp.zeros((1, 3, self.h, self.w), cp.float32)
        self.d_out = cp.zeros(oshape, cp.float32)
        self.h_out, self._m_out = _pinned(oshape, np.float32)
        self.ctx_det.set_tensor_address("images", self.d_in.data.ptr)
        self.ctx_det.set_tensor_address("output0", self.d_out.data.ptr)
        self.shape = None            # (H, W, C) of the frames the graphs were recorded for
        self.d_frame = None
        self._reid, self._look = {}, {}
        self._look_job = None        # (crop set list, counts) of the look model run still in flight
        self._busy = False

    # ------------------------------------------------------------------ set-up per frame size
    def _setup(self, shape):
        cp = self.cp
        self.s_main.synchronize()
        self.s_look.synchronize()
        H, W, C = shape
        if C not in (3, 4):
            raise ValueError(f"frames must be BGR or BGRA, got {shape}")
        self.shape = (H, W, C)
        self.d_frame = cp.zeros((H, W, C), cp.uint8)
        r = min(self.h / H, self.w / W)
        nw, nh = int(round(W * r)), int(round(H * r))
        left, top = int(round((self.w - nw) / 2 - 0.1)), int(round((self.h - nh) / 2 - 0.1))
        self.geom = (r, left, top)
        args = (self.d_frame, self.d_in, np.int32(H), np.int32(W), np.int32(C), np.int32(self.h), np.int32(self.w),
                np.int32(top), np.int32(left), np.int32(nh), np.int32(nw))
        grid = ((self.w + 15) // 16, (self.h + 15) // 16)
        rt = cp.cuda.runtime

        def run(s):
            with s:
                self.k_letterbox(grid, (16, 16), args)
            if not self.ctx_det.execute_async_v3(s.ptr):
                raise RuntimeError("TensorRT could not run the detector engine")
            rt.memcpyAsync(self.h_out.ctypes.data, self.d_out.data.ptr, self.h_out.nbytes, 2, s.ptr)

        self.g_det = _Graph(self.s_main, run)
        self._reid, self._look = {}, {}
        ds = max(1, int(round(W / self.gray_width))) if self.gray_width else 1
        gh, gw = H // ds, W // ds
        self.gray_scale = float(ds)
        self.d_gray = cp.zeros((gh, gw), cp.uint8)
        self.h_gray, self._m_gray = _pinned((gh, gw), np.uint8)
        self._gray_args = (self.d_frame, self.d_gray, np.int32(W), np.int32(C), np.int32(gh), np.int32(gw),
                           np.int32(ds))
        self._gray_grid = ((gw + 15) // 16, (gh + 15) // 16)
        self.e_gray = cp.cuda.Event(block=False, disable_timing=True)
        # page-locked host buffers for frames (see buffer() and FrameSlots)
        self.h_frames = [_pinned((H, W, C), np.uint8) for _ in range(self.n_buffers)]
        self._last = self.n_buffers - 1

    def warmup(self, shape):
        """record every graph for frames of this (H, W, C) now, so that no first use falls into a live frame"""
        if tuple(shape) != self.shape:
            self._setup(tuple(shape))
        for n in self.buckets:
            self._set(self._reid, self.e_reid, n, self.reid_size, self.s_main)
        for n in self.look_buckets:
            self._set(self._look, self.e_look, n, self.look_size, self.s_look)

    def _set(self, store, eng, n, size, stream):
        if eng is None:
            return None
        if n not in store:
            store[n] = _Crops(self, eng, n, size, stream)
        return store[n]

    # ------------------------------------------------------------------ detector
    def buffer(self, shape):
        """a page-locked array (H, W, C) uint8 to write the next frame into; pass it to start() afterwards. The one
        returned is never the one handed to start() last. Filling such a buffer directly (a capture callback, a
        decoder) saves a copy of the frame: uploads must come from page-locked memory, and a frame in ordinary memory
        is first copied into one of these (about 1 ms at 1440p). With a capture thread use FrameSlots instead."""
        if tuple(shape) != self.shape:
            self._setup(tuple(shape))
        return self.h_frames[(self._last + 1) % self.n_buffers][0]

    def start(self, frame, gray=True):
        """upload the frame (uint8 HxWx3 BGR or HxWx4 BGRA) and start the detector; returns at once.
        gray: also make the small grey frame for the camera-motion estimate (read it with gray()).
        Uploading straight from ordinary memory is avoided on purpose: with freshly allocated frames the driver has to
        lock new pages every time, and that stalled later GPU calls for 30 to 70 ms."""
        if frame.shape != self.shape:
            self._setup(frame.shape)
        k = next((i for i, h in enumerate(self.h_frames) if frame is h[0]), -1)
        if k < 0:
            k = (self._last + 1) % self.n_buffers
            np.copyto(self.h_frames[k][0], frame)
        self._last = k
        src = self.h_frames[k][0]
        rt, s = self.cp.cuda.runtime, self.s_main
        self._wait(self.s_look)              # the look model of the previous frame still reads the old frame
        rt.memcpyAsync(self.d_frame.data.ptr, src.ctypes.data, src.nbytes, 1, s.ptr)
        if gray:
            with s:
                self.k_gray(self._gray_grid, (16, 16), self._gray_args)
            rt.memcpyAsync(self.h_gray.ctypes.data, self.d_gray.data.ptr, self.h_gray.nbytes, 2, s.ptr)
            self.e_gray.record(s)            # the grey frame is ready here, long before the detector
        self.g_det.launch()
        self._busy = True

    def gray(self):
        """(small grey frame uint8, full width / small width) of the frame given to start(); the array is reused by
        the next frame, so copy it to keep it"""
        self._wait(self.e_gray)
        return self.h_gray, self.gray_scale

    def boxes(self):
        """(N, 5) x1 y1 x2 y2 conf in frame pixels, strongest first: waits for the detector started by start()"""
        self._wait(self.s_main)
        self._busy = False
        o = self.h_out[0]
        idx = np.flatnonzero(o[4] > self.conf)
        if not len(idx):
            return np.zeros((0, 5), np.float32)
        c = o[:, idx]
        half_w, half_h = c[2] / 2, c[3] / 2
        b = np.stack([c[0] - half_w, c[1] - half_h, c[0] + half_w, c[1] + half_h], 1)
        s = np.ascontiguousarray(c[4])
        keep = _nms(b, s, self.iou)[:self.max_det]
        r, left, top = self.geom
        H, W, _ = self.shape
        b = (b[keep] - np.array([left, top, left, top], np.float32)) / np.float32(r)
        b[:, 0::2] = b[:, 0::2].clip(0, W)
        b[:, 1::2] = b[:, 1::2].clip(0, H)
        return np.concatenate([b, s[keep, None]], 1).astype(np.float32)

    def detect(self, frame):
        self.start(frame)
        return self.boxes()

    # ------------------------------------------------------------------ appearance and looks
    def _chunks(self, store, eng, buckets, size, stream, rois):
        """rois (K, 4) split into engine runs: yields (crop set with its boxes filled in, count), one at a time (two
        runs of one size share buffers, so finish one before asking for the next)"""
        k = 0
        while k < len(rois):
            left = len(rois) - k
            n = next((b for b in buckets if b >= left), buckets[-1])
            cs = self._set(store, eng, n, size, stream)
            m = min(left, n)
            cs.h_rois[:m] = rois[k:k + m]
            k += m
            yield cs, m

    @staticmethod
    def _unit(e):
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)

    def embed(self, xyxy):
        """(N, 512) unit appearance embeddings of the boxes in the frame given to start() (zeros for an empty crop);
        the old TrtReID: box x 1.02 + 10 px, whole pixels, 224 x 224"""
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        out = np.zeros((len(xyxy), 512), np.float32)
        if not len(xyxy) or self.e_reid is None:
            return out
        H, W, _ = self.shape
        c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        wh = (xyxy[:, 2:] - xyxy[:, :2]) * 1.02 + 10
        b = np.c_[c - wh / 2, c + wh / 2].astype(np.int64)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        ok = np.flatnonzero((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]))
        if not len(ok):
            return out
        res = []
        for cs, m in self._chunks(self._reid, self.e_reid, self.buckets, self.reid_size, self.s_main,
                                  b[ok].astype(np.float32)):
            cs.graph.launch()
            self._wait(self.s_main)
            res.append(cs.h_out[:m].copy())
        out[ok] = self._unit(np.concatenate(res))
        return out

    def start_looks(self, xyxy):
        """start the look model on the boxes of the current frame (box x 1.02 + 10 px, 224 x 112); collect with looks()"""
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        if self._look_job is not None:
            self.looks()
        if not len(xyxy) or self.e_look is None:
            self._look_job = ([], len(xyxy))
            return
        H, W, _ = self.shape
        c = (xyxy[:, :2] + xyxy[:, 2:]) / 2
        wh = (xyxy[:, 2:] - xyxy[:, :2]) * 1.02 + 10
        b = np.c_[c - wh / 2, c + wh / 2]
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
        rois = b.astype(np.float32)
        if len(rois) > self.look_buckets[-1]:       # more boxes than one run takes: do the runs one by one now
            res = []
            for cs, m in self._chunks(self._look, self.e_look, self.look_buckets, self.look_size, self.s_look, rois):
                cs.graph.launch()
                self._wait(self.s_look)
                res.append(cs.h_out[:m].copy())
            self._look_job = (self._unit(np.concatenate(res)), len(xyxy))
            return
        cs, m = next(self._chunks(self._look, self.e_look, self.look_buckets, self.look_size, self.s_look, rois))
        cs.graph.launch()
        self._look_job = ([(cs, m)], len(xyxy))

    def looks_ready(self):
        """True when looks() will not wait"""
        return self._look_job is None or not isinstance(self._look_job[0], list) or not self._look_job[0] \
            or self.s_look.done

    def looks(self):
        """(N, 512) unit looks of the boxes given to start_looks(); waits for the look model if it is still running"""
        job, self._look_job = self._look_job, None
        if job is None:
            return None
        plan, n = job
        if isinstance(plan, np.ndarray):
            return plan
        if not plan:
            return np.zeros((n, 512), np.float32)
        self._wait(self.s_look)
        cs, m = plan[0]
        return self._unit(cs.h_out[:m].astype(np.float32))

    def close(self):
        self.s_main.synchronize()
        self.s_look.synchronize()


class FrameSlots:
    """Hand-over of frames from a capture thread to the tracker thread without an extra copy (triple buffering on the
    front end's page-locked buffers).

        slots = FrameSlots(frontend)
        capture thread:  slots.write(frame_view, t)       # copies the frame into a free page-locked buffer
        tracker thread:  got = slots.take()               # (buffer, t) of the newest frame, or None
                         pipe(got[0], t=...)              # the front end uploads straight from that buffer

    write() never touches the buffer the tracker holds or the newest unread one. A frame of another size than the
    front end is set up for (first frame, window resized) is kept as an ordinary copy; the tracker's next call sets
    the front end up for it."""

    def __init__(self, frontend):
        import threading
        self.fe = frontend
        self.lock = threading.Lock()
        self.latest = None           # (index or array, t) of the newest unread frame
        self.in_use = -1             # index the tracker holds
        self.written = self.taken = 0

    def write(self, frame, t):
        fe = self.fe
        with self.lock:
            # During a resize the announced shape can change before the buffers are replaced.
            bufs = getattr(fe, "h_frames", None)
            if bufs and bufs[0][0].shape != frame.shape:
                bufs = None
            busy = {self.in_use, self.latest[0] if self.latest is not None and isinstance(self.latest[0], int) else -1}
        if not bufs:
            item = (frame.copy(), t, None)
        else:
            k = next(i for i in range(len(bufs)) if i not in busy)
            np.copyto(bufs[k][0], frame)     # `bufs` keeps the buffers alive even if the front end is set up anew
            item = (k, t, bufs)
        with self.lock:
            if item[2] is not None and fe.h_frames is not bufs:
                return                       # the front end was set up for another size meanwhile: drop this frame
            self.latest = item
            self.written += 1

    def take(self):
        with self.lock:
            if self.latest is None:
                return None
            k, t, bufs = self.latest
            self.latest = None
            if bufs is not None and self.fe.h_frames is not bufs:
                return None                  # written just before the front end was set up for another size
            self.taken += 1
            if isinstance(k, int):
                self.in_use = k
                return bufs[k][0], t
            self.in_use = -1
            return k, t
