# This script was written by Claude Opus 5.5.
# Tracks Roblox characters in a video file or on the screen with rblx_track and shows / saves the result.
# Run from the repository root:
#   video:  python examples/track_video.py --source clip.mp4 --out out.mp4 [--start 10 --end 70] [--show]
#   screen: python examples/track_video.py --source screen --tracker starfish_plus_fast --show   (press q to stop)
# Outputs: the drawn video (--out), <out>.live.jsonl (what was shown each frame) and <out>.final.jsonl (the same frames
# relabelled with the labels as known 5 s later). A thin box with "?" = identity not settled yet.
# --tracker picks a config: starfish_plus (default), starfish_plus_fast (TensorRT), botsort, or a .json path.
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rblx_track import TrackerPipeline, draw, list_trackers  # noqa: E402


def screen_frames(monitor, capture="dxcam"):
    """newest screen frame. dxcam (DXGI desktop duplication, up to the screen's refresh rate) by default; mss as the
    fallback, grabbed in its own thread (a 2560x1440 grab takes about 17 to 20 ms, so about 30 per second at most)"""
    if capture == "dxcam":
        try:
            import dxcam
            cam = dxcam.create(output_idx=monitor - 1, output_color="BGR")
            cam.start(target_fps=240, video_mode=False)
        except Exception as e:
            print("dxcam unavailable, using mss:", repr(e), flush=True)
        else:
            try:
                while True:
                    f = cam.get_latest_frame()
                    if f is not None:
                        yield f
            finally:
                cam.stop()
            return
    import threading
    import mss
    box = {"img": None, "n": 0, "stop": False}

    def grab():
        try:
            capture_loop()
        except Exception as exc:
            box["error"] = exc

    def capture_loop():
        with mss.mss() as sct:
            mon = sct.monitors[monitor]
            while not box["stop"]:
                box["img"] = np.ascontiguousarray(np.array(sct.grab(mon))[:, :, :3])
                box["n"] += 1

    threading.Thread(target=grab, daemon=True).start()
    seen = 0
    try:
        while True:
            while box["n"] == seen:
                if "error" in box:
                    raise RuntimeError("monitor capture failed") from box["error"]
                time.sleep(0.001)
            seen = box["n"]
            yield box["img"]
    finally:
        box["stop"] = True


class Writer:
    """drawing and video writing in a thread, so they do not slow the tracker. Frames given a time t (screen capture)
    are repeated or skipped so the video plays at real speed whatever rate the tracker reached."""

    def __init__(self, path, fps, scale):
        import queue
        import threading
        self.q, self.path, self.fps, self.scale, self.w = queue.Queue(maxsize=64), path, fps, scale, None
        self.written = 0
        self.error = None
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        try:
            try:
                self._write_frames()
            finally:
                if self.w is not None:
                    self.w.release()
        except Exception as exc:
            self.error = exc

    def _write_frames(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            img, tracks, t = item
            copies = 1 if t is None else int(t * self.fps) + 1 - self.written
            if copies <= 0:
                continue
            vis = draw(img, tracks)
            if self.scale != 1.0:
                vis = cv2.resize(vis, (int(vis.shape[1] * self.scale), int(vis.shape[0] * self.scale)))
            if self.w is None:
                self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (vis.shape[1], vis.shape[0]))
                if not self.w.isOpened():
                    raise OSError(f"cannot open output video: {self.path}")
                self.size = vis.shape[:2]
            elif vis.shape[:2] != self.size:
                raise ValueError("output frame size changed during recording")
            for _ in range(copies):
                self.w.write(vis)
            self.written += copies

    def put(self, img, tracks, t=None):
        self._enqueue((img, tracks, t))

    def _enqueue(self, item):
        import queue
        while self.t.is_alive():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue
        self._check()
        raise RuntimeError("video writer has stopped")

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f"video writer failed: {self.error}") from self.error

    def close(self):
        if self.t.is_alive():
            self._enqueue(None)
        self.t.join()
        self._check()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file or 'screen'")
    ap.add_argument("--out", default=None, help="drawn output video (.mp4)")
    ap.add_argument("--tracker", default=None, help=", ".join(list_trackers()) + " (default: starfish_plus_fast for the "
                    "screen, starfish_plus for video files; starfish_plus_eagle_orca adds Eagle, offline only)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--capture", default="dxcam", help="screen capture: dxcam (fast) or mss")
    ap.add_argument("--max-fps", type=float, default=30.0, help="screen: at most this many frames per second (0 = no cap)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--delay", type=float, default=5.0, help="label delay for the .final.jsonl")
    ap.add_argument("--out-scale", type=float, default=1.0, help="size of the drawn video (0.5 = half)")
    ap.add_argument("--write-fps", type=float, default=None,
                    help="frame rate of the drawn video (default 30; screen frames are repeated or skipped to match "
                         "real time, so it plays at real speed)")
    a = ap.parse_args()
    if a.out and a.source != "screen" and Path(a.source).resolve() == Path(a.out).resolve():
        ap.error("input and output video must differ")
    if not np.isfinite(a.out_scale) or a.out_scale <= 0 or (
            a.write_fps is not None and (not np.isfinite(a.write_fps) or a.write_fps <= 0)):
        ap.error("output scale and frame rate must be positive and finite")
    if a.tracker is None:
        a.tracker = "starfish_plus_fast" if a.source == "screen" else "starfish_plus"

    pipe = TrackerPipeline(a.tracker)
    if a.source == "screen" and not a.out and hasattr(pipe.tracker, "history_s"):
        pipe.tracker.history_s = 60.0        # nothing is relabelled at the end: keep memory flat in long sessions
    writer = Writer(a.out, a.write_fps or pipe.fps, a.out_scale) if a.out else None
    live_rows, count, t0 = [], 0, time.time()
    if a.source == "screen":
        def screen_src():
            ts, k = time.perf_counter(), 0
            for img in screen_frames(a.monitor, a.capture):
                now = time.perf_counter() - ts
                if a.max_fps and now < k / a.max_fps:          # the trackers were tuned at 30 frames per second
                    continue
                k = int(now * a.max_fps) + 1 if a.max_fps else k + 1
                yield pipe(img, t=now), img, now  # real time: frames the tracker cannot keep up with are skipped
        src = screen_src()
    else:
        src = ((tr, im, None) for tr, im in pipe.run_video(a.source, a.start, a.end))
    try:
        for n, (tracks, img, t_real) in enumerate(src):
            count += 1
            if writer is not None:
                live_rows.append(tracks.to_row())
                writer.put(img, tracks, t_real)
            if a.show:
                vis = draw(img, tracks)
                cv2.imshow("rblx_track", cv2.resize(vis, (vis.shape[1] * 2 // 3, vis.shape[0] * 2 // 3)))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if n % 150 == 0:
                print(f"frame {n}: {len(tracks)} tracks, {pipe.speed()} ms per frame", flush=True)
            if a.end and a.source == "screen" and time.time() - t0 > a.end:
                break
    except KeyboardInterrupt:
        pass
    finally:
        el = time.time() - t0
        try:
            if writer is not None:
                writer.close()
        finally:
            src.close()
            cv2.destroyAllWindows()
    if a.out:
        base = Path(a.out).with_suffix("")
        Path(f"{base}.live.jsonl").write_text("\n".join(json.dumps(r) for r in live_rows) + "\n", encoding="utf-8")
        if hasattr(pipe.tracker, "finish"):
            pipe.tracker.finish()
        final = [t.to_row() for t in pipe.tracker.history(a.delay)]
        Path(f"{base}.final.jsonl").write_text("\n".join(json.dumps(r) for r in final) + "\n", encoding="utf-8")
    print(f"speed (ms per frame): {pipe.speed()}; {count} frames in {el:.0f} s ({count / max(el, 1e-9):.1f} per second)")


if __name__ == "__main__":
    main()
