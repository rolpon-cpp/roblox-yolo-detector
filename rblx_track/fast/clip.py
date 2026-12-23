# This script was written by Claude Fable 5.2.
"""Run the 120 pipeline over a stretch of a video file, for scoring and speed checks.

run_clip(config, video, start_frame, end_frame, video_fps, rate, paced, sync) -> dict with
  live / final: rows [{"f": video frame, "t": [[id, x1, y1, x2, y2, conf], ...]}] 
  steps, wall, rate, ms_mean / ms_p50 / ms_p95 / ms_p99 / ms_max, over_8ms (% of frames), dropped (paced only), parts

paced=False: every `video fps / rate`th frame is tracked, as fast as the tracker goes (no frame is ever dropped).
paced=True: live conditions. Frames "arrive" at `rate` a second on the wall clock (decoded ahead by a thread); when the
tracker is still busy the frames that arrived meanwhile are dropped and counted, exactly as a screen capture would."""
from __future__ import annotations

import queue
import threading
import time

import numpy as np


def _reader(video, start_frame, end_frame, every, q, stop, bgra=False):
    def send(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    cap = None
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {video}")
        n = int(start_frame)
        if n and not cap.set(cv2.CAP_PROP_POS_FRAMES, n):
            raise OSError(f"cannot seek to frame {n}: {video}")
        while n < end_frame and not stop.is_set():
            if not cap.grab():
                break
            n += 1
            if (n - 1 - start_frame) % every:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            if bgra:                         # as a screen capture delivers frames
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            send((n - 1, img))
    except Exception as exc:
        send(exc)
    else:
        send(None)
    finally:
        if cap is not None:
            cap.release()


def _rows(items):
    return [{"f": int(f), "t": [[int(a)] + [float(v) for v in b] + [float(c)] for a, b, c in zip(ids, boxes, conf)]}
            for f, ids, boxes, conf in items]


def run_clip(config, video, start_frame, end_frame, video_fps, rate=None, paced=False, sync=False, camera=None,
             matcher=None, bgra=False, **overrides):
    from .pipeline import FastPipeline
    if not np.isfinite(video_fps) or video_fps <= 0 or (
            rate is not None and (not np.isfinite(rate) or rate <= 0)):
        raise ValueError("video_fps and rate must be positive and finite")
    rate = float(rate or min(video_fps, 120.0))
    every = max(1, int(round(video_fps / rate)))
    rate = video_fps / every
    pipe = FastPipeline(config, rate=rate, sync=sync, history=True, camera=camera, matcher=matcher, **overrides)
    q = queue.Queue(maxsize=48)
    stop = threading.Event()
    th = threading.Thread(target=_reader, args=(video, start_frame, end_frame, every, q, stop, bgra), daemon=True)
    th.start()
    live, lat = [], []
    dropped = stalls = 0
    first = True
    t_begin = time.perf_counter()
    clock0 = None                    # wall time at which frame 0 "arrived" (paced)
    n_seen = 0                       # frames taken from the reader (tracked or dropped)
    try:
        item = q.get()
        while item is not None:
            if isinstance(item, Exception):
                raise item
            f, img = item
            if first:
                pipe.warmup(img.shape)
                first = False
                clock0 = time.perf_counter()
            if paced:
                arrive = clock0 + n_seen / rate
                now = time.perf_counter()
                if now < arrive:
                    time.sleep(max(0.0, arrive - now - 0.0005))
                    while time.perf_counter() < arrive:
                        pass
                else:
                    # frames that have already arrived after this one: a capture would hand over only the newest
                    late = int((now - arrive) * rate)
                    skipped = 0
                    while skipped < late:
                        try:
                            nxt = q.get_nowait()
                        except queue.Empty:
                            clock0 += (late - skipped) / rate      # the decoder fell behind, not the tracker
                            stalls += 1
                            break
                        if nxt is None or isinstance(nxt, Exception):
                            q.put(nxt)
                            break
                        skipped += 1
                        n_seen += 1
                        f, img = nxt
                    dropped += skipped
                    arrive = clock0 + n_seen / rate
            tr = pipe(img, t=(f - start_frame) / video_fps)
            if paced:
                lat.append((time.perf_counter() - arrive) * 1000)
            live.append((f, tr.ids, tr.boxes, tr.conf))
            n_seen += 1
            item = q.get()
        wall = time.perf_counter() - t_begin
        pipe.finish()
        k = pipe.k
        fmap = [x[0] for x in live]          # pipeline step -> video frame (steps skip dropped frames)
        final = [(fmap[s], ids, boxes, conf) for s, ids, boxes, conf in pipe.history(None) if s < len(fmap)]
        sp = pipe.speed()
        out = dict(live=_rows(live), final=_rows(final), steps=len(live), wall=wall, rate=rate,
                   ms_mean=sp.get("mean", 0.0), ms_p50=sp.get("p50", 0.0), ms_p95=sp.get("p95", 0.0),
                   ms_p99=sp.get("p99", 0.0), ms_max=sp.get("max", 0.0), over_8ms=sp.get("over_8ms", 0.0),
                   parts={p: sp[p] for p in ("start", "camera", "detect", "embed", "match", "labels")},
                   identity=pipe.identity_stats(), id_every=k, slow=sp.get("slow"),
                   gc_ms=(sp.get("gc_ms_total", 0.0), sp.get("gc_ms_worst", 0.0)),
                   # the five slowest frames: (step, matched frame?, boxes, ms total, start, camera, detect, embed,
                   # match, labels)
                   slowest=sorted(pipe.slow, key=lambda r: -r[3])[:5])
        if paced:
            a = np.array(lat) if lat else np.zeros(1)
            out.update(dropped=dropped, decoder_stalls=stalls, lat_p50=round(float(np.median(a)), 2),
                       lat_p99=round(float(np.percentile(a, 99)), 2), lat_max=round(float(a.max()), 1))
        return out
    finally:
        stop.set()
        th.join(timeout=1)
        pipe.close()
