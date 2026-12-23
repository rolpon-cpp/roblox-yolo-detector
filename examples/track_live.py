# This script was written by Claude Opus 5.5.
"""Live tracker overlay for Roblox (Windows, NVIDIA GPU): every character gets a box with its ID, up to 120 frames a
second, drawn on a transparent, click-through window on top of the game.

Captures the Roblox window and runs the Starfish+ tracker through rblx_track.fast.FastPipeline (config
starfish_plus_120): about 3 ms a frame on an RTX 5080 at 1440p. Every frame the game draws gets fresh boxes; 30 times
a second a frame also gets the matching and identity work, and the identity grouping runs in its own process, so it
never freezes the boxes. The overlay redraws 240 times a second and moves each box on at its own speed between
tracker answers.

1. Start Roblox (the first run builds TensorRT engines for your GPU: a few minutes, once).
2. Run from the repository root:
       python examples/track_live.py
3. Quit with F6 (works while the game has focus) or Ctrl+C in the console.

Options:
  --fps N            track at most N frames a second (default 120; the game's own rate is measured at the start and
                     the tracker is set for the lower of the two)
  --overlay-fps N    how often the boxes are redrawn (default 240)
  --smooth MS        how long a drawn box takes to settle on a new position (default 15; bigger = calmer boxes that
                     trail more, 0 = no easing)
  --delay MS         time from drawing a box to seeing it on screen, which the boxes are moved ahead by (default 25)
  --exe NAME         capture another program's window (for example RobloxStudioBeta.exe)
  --bench S          run for S seconds, print a speed summary and quit (--no-draw: without the overlay window)
"""
import colorsys
import ctypes
import math
import pathlib
import sys
import threading
import time
import traceback
from ctypes import wintypes

import numpy as np
import pygame
import psutil
import win32api
import win32con
import win32gui
import win32process

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

# ---------------------------------------------------------------- settings
EXE_NAME = "RobloxPlayerBeta.exe"
TRACKER = "starfish_plus_120"
MAX_VISION_FPS = 120         # tracker rate (--fps)
OVERLAY_FPS = 240            # drawing rate of the overlay (--overlay-fps)
QUIT_KEY = win32con.VK_F6    # works while the game has focus
SHOW_MIN_CONF = 0.0          # hide boxes whose detector confidence is below this
PREDICT = 1.0                # how far boxes are moved ahead to make up for the delay (0 = off, 1 = all of it)
MAX_LEAD = 0.24              # never move a box further ahead than this many seconds
SMOOTH = 0.015               # seconds a drawn box takes to settle on its target (--smooth, in ms)
DISPLAY_DELAY = 0.025        # seconds from drawing a box to seeing it over the game (--delay, in ms)
VEL_TAU = 0.048              # seconds over which a box's speed is averaged
CAPTURE_GAP = 0.002          # copy at most one captured frame per this many seconds
BENCH = 0.0
DRAW = True
DWMWA_EXTENDED_FRAME_BOUNDS = 9

result = (0.0, [])           # (time of the frame, [(x1, y1, x2, y2, id, id_conf)]); replaced as a whole
new_frame = threading.Event()
running = True
captured = 0                 # frames the capture handed over
last_arrival = 0.0
slots = None                 # frame hand-over to the tracker thread (rblx_track.fast.gpu.FrameSlots)
stats = {"ms": [], "lat": [], "arr": [], "tracked": 0, "t0": None, "captured0": 0}


def get_program_geometry(hwnd):
    rect = wintypes.RECT()
    ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(hwnd), DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect),
                                               ctypes.sizeof(rect))
    return {"x": rect.left, "y": rect.top, "w": rect.right - rect.left, "h": rect.bottom - rect.top}


def find_program_hwnd():
    pids = {p.pid for p in psutil.process_iter(["name"])
            if p.info["name"] and p.info["name"].lower() == EXE_NAME.lower()}
    if not pids:
        raise SystemExit(f"{EXE_NAME} is not running")
    matches = []

    def callback(hwnd, _):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd):
            if win32process.GetWindowThreadProcessId(hwnd)[1] in pids:
                matches.append(hwnd)
        return True

    win32gui.EnumWindows(callback, None)
    if not matches:
        raise SystemExit(f"{EXE_NAME} is running, but has no visible window")
    return matches[0]


# ---------------------------------------------------------------- tracking
class Vision:
    """one captured frame (a page-locked buffer from `slots`) in, the boxes to draw out"""

    def __init__(self, rate):
        from rblx_track.fast import FastPipeline
        self.pipe = FastPipeline(TRACKER, rate=rate)
        self.slots = self.pipe.slots()
        self.start = None

    def step(self, frame, now):
        if self.start is None:
            self.start = now
        tr = self.pipe(frame, t=now - self.start)
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), int(i), float(q))
                for b, i, q, c in zip(tr.boxes, tr.ids, tr.id_conf, tr.conf) if c >= SHOW_MIN_CONF]


def vision_loop(vision):
    """track the newest captured frame every time one arrives (at most MAX_VISION_FPS a second)"""
    global result, running
    last_print, n, busy, worst, seen, skipped0 = time.perf_counter(), 0, 0.0, 0.0, captured, 0
    gap = 1.0 / MAX_VISION_FPS
    last_start = 0.0
    sl = vision.slots
    try:
        while running:
            if not new_frame.wait(0.1):
                continue
            # The capture hands frames over unevenly, and more of them than the game draws when another part of the
            # window repaints. A frame is tracked as soon as it arrives, unless the last one started under 0.75 / rate
            # ago; then it waits for that moment and the newest frame is taken. Frames of a game drawing at the rate
            # are never merged, and the tracker never runs over 1.33 x the rate.
            spare = last_start + 0.75 * gap - time.perf_counter()
            if spare > 0:
                time.sleep(spare)
            new_frame.clear()
            got = sl.take()
            if got is None:
                continue
            frame, arrived = got
            t0 = last_start = time.perf_counter()
            result = (arrived, vision.step(frame, arrived))
            t1 = time.perf_counter()
            took = t1 - t0
            busy += took
            worst = max(worst, took)
            n += 1
            if stats["t0"] is not None:
                stats["ms"].append(took * 1000)
                stats["lat"].append((t1 - arrived) * 1000)
                stats["arr"].append(arrived)
                stats["tracked"] += 1
            if t1 - last_print > 2:
                el = t1 - last_print
                idn = vision.pipe.identity_stats()
                print(f"Tracker: {n / el:.0f} frames a second ({busy / n * 1000:.1f} ms a frame, worst "
                      f"{worst * 1000:.1f}) | game frames: {(captured - seen) / el:.0f}/s, skipped "
                      f"{max(0, (sl.written - sl.taken) - skipped0)} | memory: {idn.get('pieces', 0)} pieces, "
                      f"regrouping {idn.get('regroup_ms', 0):.0f} ms, labels {idn.get('lag_ms', 0):.0f} ms behind")
                last_print, n, busy, worst, seen = t1, 0, 0.0, 0.0, captured
                skipped0 = sl.written - sl.taken
    except Exception:
        traceback.print_exc()
        running = False                          # close the overlay rather than leave old boxes on screen


# ---------------------------------------------------------------- smoothing
class Smoother:
    """boxes for any moment between two tracker answers: each ID's centre is moved on at its recent speed (and ahead
    by the display delay), and the drawn box eases towards that target, so the overlay moves at its own rate"""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.tracks = {}         # id -> dict(c, s centre and size at time t, v speed, dc, ds drawn centre and size, q)
        self.t = None
        self.drawn = None

    def update(self, t, boxes):
        if t == self.t:
            return
        self.t = t
        seen = {}
        for x1, y1, x2, y2, tid, q in boxes:
            c, s = np.array([(x1 + x2) / 2, (y1 + y2) / 2]), np.array([x2 - x1, y2 - y1])
            old = self.tracks.get(tid)
            if old is None or t - old["t"] > 0.2 or np.linalg.norm(c - old["c"]) > 1.5 * max(s[1], 40):
                seen[tid] = dict(c=c, s=s, v=np.zeros(2), t=t, dc=c.copy(), ds=s.copy(), q=q)   # new or jumped: snap
            else:
                dt = max(t - old["t"], 1e-3)
                v = (c - old["c"]) / dt
                a = 1.0 - math.exp(-dt / VEL_TAU)          # speed averaged over VEL_TAU seconds
                old.update(c=c, s=s, v=(1 - a) * old["v"] + a * v, t=t, q=q)
                seen[tid] = old
        self.tracks = seen

    def boxes(self, now):
        dt = 0.0 if self.drawn is None else now - self.drawn
        self.drawn = now
        a = 1.0 - math.exp(-dt / SMOOTH) if SMOOTH > 0 else 1.0
        out = []
        for tid, k in self.tracks.items():
            lead = min(max(now - k["t"] + SMOOTH + self.delay, 0.0), MAX_LEAD) * PREDICT
            k["dc"] += (k["c"] + k["v"] * lead - k["dc"]) * a
            k["ds"] += (k["s"] - k["ds"]) * a
            (x1, y1), (x2, y2) = k["dc"] - k["ds"] / 2, k["dc"] + k["ds"] / 2
            out.append((x1, y1, x2, y2, tid, k["q"]))
        return out


# ---------------------------------------------------------------- drawing
def colour_of(i):
    """a bright colour per ID (never black, which the overlay treats as transparent)"""
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.8, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


_labels = {}                 # (label, colour) -> rendered text (rendering a font every frame is slow)


def draw_boxes(screen, font, boxes):
    """draws the boxes and returns the rectangles it touched (x, y, w, h)"""
    touched = []
    for x1, y1, x2, y2, tid, id_conf in boxes:
        colour = colour_of(tid)
        r = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        pygame.draw.rect(screen, colour, r, 3)
        touched.append((r[0] - 2, r[1] - 2, r[2] + 4, r[3] + 4))
        name = f"temp {tid - 10 ** 9}" if tid >= 10 ** 9 else f"{tid}"   # identical avatars seen together
        label = name if np.isnan(id_conf) else f"{name}  {id_conf:.0%}"
        text = _labels.get((label, colour))
        if text is None:
            if len(_labels) > 2000:
                _labels.clear()
            text = _labels[(label, colour)] = font.render(label, False, (10, 10, 10), colour)
        pos = (int(x1), max(0, int(y1) - text.get_height()))
        screen.blit(text, pos)
        touched.append((pos[0], pos[1], text.get_width(), text.get_height()))
    return touched


class Presenter:
    """shows the overlay, sending Windows only the rectangles that changed. Filling and flipping the whole window moves
    about 15 MB through Windows per redraw of a 1440p overlay, which costs the game frames. Falls back to a full flip
    if SDL cannot be reached."""

    class Rect(ctypes.Structure):
        _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int), ("w", ctypes.c_int), ("h", ctypes.c_int)]

    def __init__(self, window):
        self.window, self.old, self.size, self.last = window, [], None, None
        self.sdl = self.win = None
        try:
            import os
            self.sdl = ctypes.CDLL(os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll"))
            self.sdl.SDL_GetWindowFromID.restype = ctypes.c_void_p
            self.sdl.SDL_UpdateWindowSurfaceRects.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self.win = self.sdl.SDL_GetWindowFromID(window.id)
        except Exception:  # noqa: BLE001
            self.sdl = None

    def show(self, font, boxes):
        screen = self.window.get_surface()
        if not screen:
            return
        if self.sdl is None or not self.win or screen.get_size() != self.size:
            self.size = screen.get_size()               # first frame or resized: everything once
            screen.fill((0, 0, 0, 255))
            self.old = draw_boxes(screen, font, boxes)
            self.last = None
            self.window.flip()
            return
        key = [(int(b[0]), int(b[1]), int(b[2]), int(b[3]), b[4], None if np.isnan(b[5]) else round(b[5], 2))
               for b in boxes]
        if key == self.last:
            return                                      # nothing moved: nothing to send
        self.last = key
        for r in self.old:
            screen.fill((0, 0, 0, 255), r)              # black is the transparent colour
        new = draw_boxes(screen, font, boxes)
        w, h = self.size
        rects = []
        for x, y, rw, rh in self.old + new:
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + rw, w), min(y + rh, h)
            if x1 > x0 and y1 > y0:
                rects.append((x0, y0, x1 - x0, y1 - y0))
        self.old = new
        if rects:
            arr = (self.Rect * len(rects))(*rects)
            if self.sdl.SDL_UpdateWindowSurfaceRects(self.win, arr, len(rects)) != 0:
                self.size = None                        # SDL refused: full redraw next time


# ---------------------------------------------------------------- main
def arg(name, default=None, cast=str):
    a = sys.argv[1:]
    return cast(a[a.index(name) + 1]) if name in a else default


def measure_game_rate(seconds=1.5):
    """frames a second the game delivers right now (the capture only hands over frames the game draws)"""
    c0, t0 = captured, time.perf_counter()
    time.sleep(seconds)
    return (captured - c0) / (time.perf_counter() - t0)


def bench_summary():
    ms, lat = np.array(stats["ms"]), np.array(stats["lat"])
    if not len(ms):
        print("BENCH: no frame was tracked")
        return
    el = time.perf_counter() - stats["t0"]
    gaps = np.diff(np.array(stats["arr"])) * 1000 if len(stats["arr"]) > 1 else np.zeros(1)
    limit = 1500.0 / stats.get("rate", MAX_VISION_FPS)   # 1.5 frames at the tracker's rate
    print(f"BENCH, {el:.0f} s: tracked {stats['tracked'] / el:.1f} frames a second (capture handed over "
          f"{(captured - stats['captured0']) / el:.1f}) | gaps between tracked frames over {limit:.1f} ms: "
          f"{int((gaps > limit).sum())} of {len(gaps)} | tracker ms per frame: mean {ms.mean():.2f}, 99% "
          f"{np.percentile(ms, 99):.2f}, worst {ms.max():.1f}, over 8.33 ms {100 * (ms > 8.33).mean():.2f}% | capture "
          f"to boxes: median {np.median(lat):.2f} ms", flush=True)


def main():
    global running, MAX_VISION_FPS, OVERLAY_FPS, SMOOTH, DISPLAY_DELAY, EXE_NAME, BENCH, DRAW, slots
    from windows_capture import WindowsCapture, Frame, InternalCaptureControl

    MAX_VISION_FPS = max(1, arg("--fps", MAX_VISION_FPS, int))
    OVERLAY_FPS = arg("--overlay-fps", OVERLAY_FPS, int)
    if OVERLAY_FPS <= 0:
        raise SystemExit("--overlay-fps must be positive")
    SMOOTH = arg("--smooth", SMOOTH * 1000, float) / 1000
    DISPLAY_DELAY = arg("--delay", DISPLAY_DELAY * 1000, float) / 1000
    EXE_NAME = arg("--exe", EXE_NAME)
    BENCH = arg("--bench", 0.0, float)
    DRAW = "--no-draw" not in sys.argv[1:]

    hwnd = find_program_hwnd()
    print(f"Capturing: {win32gui.GetWindowText(hwnd)}. Press F6 to quit.")
    # keep the display awake: with the display asleep a game stops drawing and the capture delivers nothing
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000002 | 0x00000001)

    # minimum_update_interval 1 ms: by default Windows hands over at most about 60 frames a second however fast the
    # game draws, and with 4 to 8 ms some frames of a 120 FPS game come merged with their neighbour
    capture = WindowsCapture(cursor_capture=False, draw_border=False, window_hwnd=hwnd, minimum_update_interval=1)

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        global captured, last_arrival
        captured += 1
        now = time.perf_counter()
        if slots is None or now - last_arrival < CAPTURE_GAP:
            return                               # still loading, or a repaint right after the last frame
        last_arrival = now
        slots.write(frame.frame_buffer, now)     # one copy, straight into a page-locked buffer the GPU reads from
        new_frame.set()

    @capture.event
    def on_closed():
        global running
        print("Capture session closed")
        running = False

    control = capture.start_free_threaded()

    print("Loading the tracker (the first run builds TensorRT engines for your GPU and takes a few minutes)...")
    sys.setswitchinterval(0.001)                 # threads of this program hand over quickly (Python's default: 5 ms)
    game = measure_game_rate()
    rate = int(min(MAX_VISION_FPS, max(20, round(game / 5.0) * 5)))
    print(f"The game draws {game:.0f} frames a second: the tracker is set for {rate} a second.")
    stats["rate"] = rate
    vision = Vision(rate)
    w = get_program_geometry(hwnd)
    vision.pipe.warmup((w["h"], w["w"], 4))
    slots = vision.slots                         # from here on the capture hands frames over
    worker = threading.Thread(target=vision_loop, args=(vision,), daemon=True)

    window = font = None
    if DRAW:
        pygame.init()
        window = pygame.Window("Overlay", (ctypes.windll.user32.GetSystemMetrics(0),
                                           ctypes.windll.user32.GetSystemMetrics(1)),
                               borderless=True, always_on_top=True, resizable=True)
        window.get_surface().set_alpha(255)
        font = pygame.font.SysFont("Arial", 15, bold=True)
        pyg_hwnd = window.handle
        win32gui.SetWindowPos(pyg_hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
        # click-through, colour-keyed, and never takes the keyboard focus (a game that is not the active window may
        # slow down)
        win32gui.SetWindowLong(pyg_hwnd, win32con.GWL_EXSTYLE, win32gui.GetWindowLong(
            pyg_hwnd, win32con.GWL_EXSTYLE) | win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT
            | win32con.WS_EX_NOACTIVATE)
        win32gui.SetLayeredWindowAttributes(pyg_hwnd, win32api.RGB(0, 0, 0), 0, win32con.LWA_COLORKEY)
        try:
            win32gui.SetForegroundWindow(hwnd)       # give the focus back to the game
        except Exception:  # noqa: BLE001
            pass

    worker.start()
    smoother = Smoother(delay=DISPLAY_DELAY)
    presenter = Presenter(window) if DRAW else None
    try:
        due = t_start = time.perf_counter()
        last_geo, pos, size = 0.0, None, None
        while running:
            now = time.perf_counter()
            if BENCH:
                if stats["t0"] is None and now - t_start > 3.0:      # start-up left out
                    stats["t0"], stats["captured0"] = now, captured
                if now - t_start > BENCH + 3.0:
                    running = False
            if win32api.GetAsyncKeyState(QUIT_KEY) & 0x8000:
                running = False
            if DRAW:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                if now - last_geo > 0.25:            # the game window rarely moves
                    last_geo = now
                    g = get_program_geometry(hwnd)
                    if pos != (g["x"], g["y"]):
                        pos = window.position = (g["x"], g["y"])
                    if size != (g["w"], g["h"]):
                        size = window.size = (g["w"], g["h"])
                smoother.update(*result)
                presenter.show(font, smoother.boxes(time.perf_counter()))
            due = max(due + 1.0 / OVERLAY_FPS, time.perf_counter())     # pygame's clock is too coarse at this rate
            time.sleep(max(0.0, due - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        worker.join(timeout=2)
        if BENCH:
            bench_summary()
        vision.pipe.close()
        if DRAW:
            pygame.quit()
        control.stop()


if __name__ == "__main__":
    main()
