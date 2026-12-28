# This script was written by Claude Fable 5.2.
"""Identity layer of the 120 pipeline: the grouping tracker of Starfish+ (rblx_track.trackers.GroupTracker,
unchanged) fed with frame-to-frame matches made by the real-time loop, either inside the loop (IdentityCore, repeatable,
for tests) or in its own process (IdentityWorker, live use).

Why its own process: the regrouping is Python work that takes 30 ms to 0.5 s with hundreds of remembered pieces. As a
thread it held the interpreter and froze the frame loop. A separate process cannot do that:
the frame loop only sends each sampled frame's matches and looks, and reads back the newest labels when they are ready.

The identity layer gets `id_rate` samples a second (30, the rate it was tuned at) whatever the frame rate, so its
settings keep their meaning."""
from __future__ import annotations

import time

import numpy as np

from ..core import _REGISTRY, FrameInput, load_config


class _Given:
    """stands in for BoT-SORT inside GroupTracker: hands over the rows the real-time loop computed"""
    rows = np.zeros((0, 8))

    def update(self, x):
        return self.rows


def make_group_tracker(config="starfish_plus_fast", **overrides):
    """the config's GroupTracker with its frame-to-frame layer replaced by _Given"""
    from .. import trackers  # noqa: F401  (registers the classes)
    cfg = load_config(config)
    cfg.update(overrides)
    cfg.pop("pipeline", None)
    base = _REGISTRY[cfg.pop("class")]

    class Fed(base):
        def _make_l1(self):
            return _Given()

    return Fed(**cfg)


class IdentityCore:
    """update(step, t, rows, boxes, looks) -> labels of the tracks to show: (raw ids, ids, settled, id_conf, raw ids of the
    tracks that are left out on purpose: second boxes, faint ones). A track in none of the two waits for its ID.
    rows: (M, 8) x1 y1 x2 y2 raw_id score cls detection_index, as BoT-SORT returns them."""

    def __init__(self, config="starfish_plus_fast", **overrides):
        self.tr = make_group_tracker(config, **overrides)
        self.steps = []              # step number of every sample, in order (history() rows line up with it)

    def update(self, step, t, rows, boxes, looks):
        self.tr.l1.rows = np.asarray(rows, np.float64).reshape(-1, 8)
        out = self.tr.update(FrameInput(boxes=boxes, looks=looks, step=step, t=t))
        if not self.tr.history_s:
            self.steps.append(step)
        away = set(self.tr.l1.rows[:, 4].astype(np.int64).tolist()) - set(out.raw.tolist()) - set(out.waiting[:, 5].astype(np.int64).tolist())
        return (np.asarray(out.raw, np.int64), np.asarray(out.ids, np.int64), np.asarray(out.settled, bool),
                np.asarray(out.id_conf, np.float64), np.array(sorted(away), np.int64))

    def stats(self):
        return dict(pieces=len(self.tr.T), regroup_ms=self.tr.last_update_s * 1000)

    def history(self, delay=None):
        """[(step, ids, boxes, conf)] per sample, relabelled with what was learned later (GroupTracker.history)"""
        return [(h.step, h.ids, h.boxes, h.conf) for h in self.tr.history(delay)]

    def reset(self):
        self.tr.reset()
        self.steps = []

    def close(self):
        pass


def _worker_main(q_in, q_out, config, overrides, threads):
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # below normal
    except Exception:  # noqa: BLE001
        pass
    import multiprocessing as mp
    import sys
    # The regrouping runs as a thread in this process and is pure Python. With the default 5 ms switch interval every
    # sample waited several times 5 ms for it, and in a crowded scene answers fell 2 s behind (a long crowded fight
    # played at double speed). 0.5 ms keeps the per-sample answers prompt while a regrouping runs.
    sys.setswitchinterval(0.0005)
    limit = None
    if threads:
        from threadpoolctl import threadpool_limits
        limit = threadpool_limits(threads)       # noqa: F841  (the pair model must not take every core from the game)
    try:
        core = IdentityCore(config, **overrides)
        q_out.put(("ready", None))
        parent = mp.parent_process()
        while True:
            try:
                msg = q_in.get(timeout=2.0)
            except Exception:  # noqa: BLE001  (queue.Empty)
                if parent is not None and not parent.is_alive():
                    return
                continue
            kind = msg[0]
            if kind == "frame":
                _, step, t, rows, boxes, looks, sent = msg
                lab = core.update(step, t, rows, boxes, looks)
                q_out.put(("labels", (step, lab, core.stats(), sent, q_in.qsize())))
            elif kind == "history":
                q_out.put(("history", core.history(msg[1])))
            elif kind == "reset":
                core.reset()
                q_out.put(("reset", None))
            elif kind == "stop":
                return
    except BaseException as e:  # noqa: BLE001  (reported to the frame loop, which raises it there)
        import traceback
        q_out.put(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


class IdentityWorker:
    """IdentityCore in its own process. send() never waits; poll() returns the newest labels that have arrived."""

    def __init__(self, config="starfish_plus_fast", threads=1, start_timeout=120.0, **overrides):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q_in, self.q_out = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_worker_main, args=(self.q_in, self.q_out, config, overrides, threads),
                                daemon=True, name="rblx_track identity")
        self.proc.start()
        self.sent = self.got = 0
        self.worst = dict(pieces=0, regroup_ms=0.0, lag_ms=0.0, backlog=0)
        self.info = dict(pieces=0, regroup_ms=0.0, lag_ms=0.0, backlog=0)
        try:
            self._wait("ready", start_timeout)
        except BaseException:
            self.close()
            raise

    def _wait(self, kind, timeout):
        end = time.perf_counter() + timeout
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                raise TimeoutError(f"the identity process did not answer '{kind}' within {timeout:.0f} s")
            try:
                k, v = self.q_out.get(timeout=min(left, 1.0))
            except Exception:  # noqa: BLE001  (queue.Empty)
                if not self.proc.is_alive():
                    raise RuntimeError("the identity process ended") from None
                continue
            if k == "error":
                raise RuntimeError("the identity process failed:\n" + v)
            if k == kind:
                return v
            if k == "labels":
                self._take(v)

    def _take(self, v):
        step, lab, st, sent, backlog = v
        self.got += 1
        lag = (time.perf_counter() - sent) * 1000
        w = self.worst                           # the worst seen so far: what a long session's freezes would show as
        w["lag_ms"] = max(w["lag_ms"], lag)
        w["regroup_ms"] = max(w["regroup_ms"], st.get("regroup_ms", 0.0))
        w["pieces"] = max(w["pieces"], st.get("pieces", 0))
        w["backlog"] = max(w["backlog"], backlog)
        self.info = dict(st, lag_ms=lag, backlog=backlog, worst=dict(w))
        self._latest = (step, lab)

    _latest = None

    def send(self, step, t, rows, boxes, looks):
        if not self.proc.is_alive():
            self.poll()  # surface a queued traceback before the generic exit error
            raise RuntimeError("the identity process ended")
        self.q_in.put(("frame", step, t, rows, boxes, looks, time.perf_counter()))
        self.sent += 1

    def poll(self, until=None, step=None):
        """the newest (step, labels) that arrived since the last call, or None. With until (a time.perf_counter()
        value) and step: waits until the answer for that step has come or that moment has passed."""
        self._latest = None
        while True:
            try:
                k, v = self.q_out.get_nowait()
            except Exception:  # noqa: BLE001  (queue.Empty)
                if until is not None and (self._latest is None or self._latest[0] < step) \
                        and time.perf_counter() < until:
                    # short sleeps, not get(timeout): a timed wait on Windows can overshoot by up to 15 ms
                    time.sleep(0.0002)
                    continue
                break
            if k == "error":
                raise RuntimeError("the identity process failed:\n" + v)
            if k == "labels":
                self._take(v)
        return self._latest

    def drain(self, timeout=600.0):
        """wait until every sample sent so far has been answered; returns the newest labels"""
        end = time.perf_counter() + timeout
        last = None
        while self.got < self.sent:
            r = self.poll()
            last = r or last
            if not self.proc.is_alive():
                raise RuntimeError("the identity process ended")
            if time.perf_counter() > end:
                raise TimeoutError("the identity process is not answering")
            time.sleep(0.001)
        return last

    def stats(self):
        return dict(self.info)

    def history(self, delay=None):
        self.drain()
        self.q_in.put(("history", delay))
        return self._wait("history", 1800.0)

    def reset(self):
        self.q_in.put(("reset", None))
        self._wait("reset", 60.0)
        self.sent = self.got = 0

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.q_in.put(("stop",))
            self.proc.join(3.0)
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(1.0)
            # The input feeder can otherwise hang at exit if its reader died.
            self.q_in.cancel_join_thread()
            self.q_in.close()
            self.q_out.close()
