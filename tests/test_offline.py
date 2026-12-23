# Written by OpenAI Codex
"""CPU regressions. Run from the repository root with python -m unittest discover -s tests."""
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from examples import track_video
from rblx_track.components import YoloDetector, YoloPlusEagle
from rblx_track.fast.clip import _reader, run_clip
from rblx_track.fast.gpu import FrameSlots
from rblx_track.pipeline import TrackerPipeline

from eagle import MaxDetector, FastDetector, VideoDetector
from examples import eagle_predict


def capture():
    cap = Mock()
    cap.get.return_value = 60
    cap.retrieve.return_value = (True, np.zeros((4, 6, 3), np.uint8))
    return cap


class Offline(unittest.TestCase):
    def test_engine_errors(self):
        import torch
        from eagle.fast import TrtRfdetr
        from rblx_track.components import GpuYoloDetector, DinoLooks, TrtReID

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, tensorrt=Mock()) as modules:
            f = Path(d) / "model.engine"
            f.write_bytes(bytes(8))
            load = modules["tensorrt"].Runtime.return_value.deserialize_cuda_engine
            load.return_value = None
            with self.assertRaisesRegex(RuntimeError, "cannot load"):
                GpuYoloDetector(f)
            load.return_value = Mock()
            load.return_value.get_tensor_shape.return_value = (1, 3, 10, 10)
            with self.assertRaisesRegex(ValueError, "engine is"):
                GpuYoloDetector(f, imgsz=(5, 5))

        ctx = Mock()
        engine = Mock()
        engine.engine.return_value = dict(ctx=ctx, inp="images")
        tracker = SimpleNamespace(ctx=ctx, inp="images", outn="output", in_half=False, out_half=False)
        x = torch.zeros((1, 3, 10, 10))
        with patch.object(torch.cuda, "current_stream"):
            for accepted in (False, True):
                ctx.set_input_shape.return_value = accepted
                ctx.execute_async_v3.return_value = False
                with self.assertRaises(RuntimeError):
                    TrtRfdetr.run(engine, 10, 1)
                for model in (DinoLooks, TrtReID):
                    with self.assertRaises(RuntimeError):
                        model._run(tracker, x)
            tracker.h, tracker.w, tracker.device, tracker.x = 10, 10, "cpu", x
            with self.assertRaisesRegex(RuntimeError, "execution failed"):
                GpuYoloDetector.__call__(tracker, np.zeros((10, 10, 3), np.uint8))

    def test_successful_video_roundtrip(self):
        from rblx_track.core import Tracks
        with tempfile.TemporaryDirectory() as d:
            name = str(Path(d) / "out.mp4")
            w = track_video.Writer(name, 30, 1)
            for n in range(4):
                w.put(np.full((48, 64, 3), n * 30, np.uint8), Tracks.empty())
            w.close()
            rows = list(TrackerPipeline.run_video(Mock(fps=30), name))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1][1].shape, (48, 64, 3))

    def test_identity_worker_exit(self):
        from rblx_track.fast.identity import IdentityWorker
        worker = IdentityWorker.__new__(IdentityWorker)
        worker.proc, worker.q_in, worker.q_out = Mock(), Mock(), queue.Queue()
        worker.proc.is_alive.return_value = False
        worker.q_out.put(("error", "details"))
        with self.assertRaisesRegex(RuntimeError, "details"):
            worker.send(1, 0, [], [], [])
        with self.assertRaisesRegex(RuntimeError, "process ended"):
            worker.send(2, 0, [], [], [])
        worker.q_in.put.assert_not_called()
        with patch("multiprocessing.get_context") as context, patch.object(
                IdentityWorker, "_wait", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                IdentityWorker()
            context.return_value.Process.return_value.terminate.assert_called_once()
            context.return_value.Queue.return_value.cancel_join_thread.assert_called_once()

    def test_timing(self):
        pipe = Mock(fps=30)
        cap = capture()
        with patch.object(cv2, "VideoCapture", return_value=cap):
            rows = list(TrackerPipeline.run_video(pipe, "movie", 1 / 60, 6 / 60))
            self.assertEqual(len(rows), 3)
            self.assertEqual([c.kwargs["t"] for c in pipe.call_args_list], [0, 2 / 60, 4 / 60])
            cap.release.assert_called_once()
            self.assertEqual(list(TrackerPipeline.run_video(pipe, "movie", end_s=0)), [])
            cap.set.return_value = False
            with self.assertRaises(OSError):
                next(TrackerPipeline.run_video(pipe, "movie", start_s=1))
            self.assertEqual(cap.release.call_count, 3)

    def test_rates(self):
        for rate in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                next(TrackerPipeline.run_video(Mock(fps=30), "", video_fps=rate))
            with self.assertRaises(ValueError):
                next(VideoDetector.predict_video(Mock(), "", fps=rate))
            with self.assertRaises(ValueError):
                run_clip(None, "", 0, 1, rate)

    def test_reset(self):
        detector = YoloPlusEagle.__new__(YoloPlusEagle)
        detector.eagle = Mock()
        tracker = Mock(needs=set(), cfg={})
        pipe = TrackerPipeline(tracker, detector=detector)
        self.assertEqual(pipe.speed()["frames"], 0)
        pipe._prev = np.ones((2, 5))
        pipe.reset()
        detector.eagle.reset.assert_called_once()
        self.assertEqual(pipe._prev.shape, (0, 5))
        self.assertFalse(detector.last_yolo.size)

    def test_bad_images(self):
        for model in (MaxDetector, FastDetector, VideoDetector):
            with self.assertRaises(ValueError):
                model.predict(Mock(), np.zeros((0, 3, 3)))
            with patch.object(cv2, "imread", return_value=None), self.assertRaises(OSError):
                model.predict(Mock(), "bad.png")
        for image in (None, np.empty((0, 0, 3))):
            with self.assertRaises(ValueError):
                YoloDetector.__call__(Mock(), image)

    def test_video_end_and_fallback(self):
        cap = capture()
        cap.get.return_value = np.nan
        cap.read.side_effect = [(True, 10), (True, 20), (False, None)]
        with patch.object(cv2, "VideoCapture", return_value=cap):
            rows = list(VideoDetector.predict_video(Mock(), "", fps=None))
        self.assertEqual([r[1] for r in rows], [0, 1 / 30])
        cap.release.assert_called_once()

    def test_resize_during_capture(self):
        frame = np.ones((8, 8, 4), np.uint8)
        front = SimpleNamespace(shape=frame.shape, h_frames=[(np.zeros((6, 6, 4)),)] * 3)
        slots = FrameSlots(front)
        slots.write(frame, 1)
        np.testing.assert_equal(slots.take()[0], frame)
        front.h_frames = [(frame.copy(),) for _ in range(3)]
        slots.write(frame, 2)
        front.h_frames = [(frame.copy(),) for _ in range(3)]
        self.assertIsNone(slots.take())
        slots.write(frame, 3)
        self.assertEqual(slots.take()[1], 3)

    def test_reader_failure_and_cancellation(self):
        cap, q, stop = capture(), queue.Queue(1), threading.Event()
        cap.grab.side_effect = OSError("read")
        with patch.object(cv2, "VideoCapture", return_value=cap):
            _reader("", 0, 3, 1, q, stop)
            self.assertIsInstance(q.get_nowait(), OSError)
            cap.grab.side_effect = None
            t = threading.Thread(target=_reader, args=("", 0, 10, 1, q, stop), daemon=True)
            t.start()
            q.get(timeout=2)
            stop.set()
            t.join(2)
            self.assertFalse(t.is_alive())
            self.assertEqual(cap.release.call_count, 2)

    def test_writer_failure(self):
        encoder = Mock()
        encoder.isOpened.return_value = False
        with patch.object(cv2, "VideoWriter", return_value=encoder), patch.object(
                track_video, "draw", side_effect=lambda frame, tracks: frame):
            w = track_video.Writer("out.mp4", 30, 1)
            w.put(np.zeros((10, 10, 3), np.uint8), None)
            with self.assertRaisesRegex(RuntimeError, "cannot open"):
                w.close()
            encoder.release.assert_called_once()
            with self.assertRaises(RuntimeError):
                w.put(None, None)

    def test_capture_failure(self):
        with patch.dict(sys.modules, mss=Mock()), patch("mss.mss", side_effect=OSError("bad monitor")):
            with self.assertRaisesRegex(RuntimeError, "monitor capture"):
                next(track_video.screen_frames(1, "mss"))

    def test_same_path(self):
        with patch.object(sys, "argv", ["track", "--source", "input.mp4", "--out", "input.mp4"]):
            with self.assertRaises(SystemExit):
                track_video.main()

    def test_folder_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            img = np.zeros((8, 8, 3), np.uint8)
            cv2.imwrite(str(root / "a.png"), img)
            args = ["predict", "--source", d, "--out", d, "--draw"]
            with patch.object(sys, "argv", args), patch.object(eagle_predict, "Eagle"), patch.object(
                    cv2, "imwrite", return_value=False):
                with self.assertRaisesRegex(OSError, "cannot write"):
                    eagle_predict.main()
                (root / "a.jpg").touch()
                with self.assertRaises(SystemExit):
                    eagle_predict.main()
