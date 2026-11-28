"""Continuous capture of the game window on Windows.

Grabs the window's client area from the composed desktop (DXGI Desktop Duplication through
dxcam when available, else GDI through mss) at up to MAX_FPS. Frames are only taken while the
game is the foreground window: when the user switches away, whatever covers the game (chat,
a browser) never reaches the model; the last game frame stays available instead.
"""

from __future__ import annotations

import logging
import re
import threading
import time

from PIL import Image

from . import winutil

log = logging.getLogger(__name__)


class PortalError(RuntimeError):
    """Kept under the Linux name so callers catch one error type on both platforms."""


def state_dir():
    return winutil.state_dir()


class _MssGrabber:
    name = "gdi"

    def __init__(self):
        import mss

        self._mss = mss.mss()

    def grab(self, x: int, y: int, w: int, h: int):
        shot = self._mss.grab({"left": x, "top": y, "width": w, "height": h})
        return shot.bgra, (shot.width, shot.height), "BGRX"

    def close(self):
        self._mss.close()


class _DxcamGrabber:
    """Desktop Duplication: fast and works for fullscreen games, one camera per monitor."""

    name = "dxgi"

    def __init__(self):
        import dxcam

        self._dxcam = dxcam
        self._cams: dict[tuple[int, int], object] = {}
        self._outputs = self._list_outputs()
        if not self._outputs:
            raise RuntimeError("dxcam found no outputs")

    def _list_outputs(self):
        """(device_idx, output_idx, left, top, right, bottom) for every monitor."""
        res = []
        fac = getattr(self._dxcam, "__factory")  # the module's singleton DXFactory
        for d, outs in enumerate(fac.outputs):
            for o, out in enumerate(outs):
                r = out.desc.DesktopCoordinates
                res.append((d, o, r.left, r.top, r.right, r.bottom))
        return res

    def grab(self, x: int, y: int, w: int, h: int):
        cx, cy = x + w // 2, y + h // 2
        for d, o, left, top, right, bottom in self._outputs:
            if left <= cx < right and top <= cy < bottom:
                break
        else:
            raise PortalError("the game window is on no monitor")
        cam = self._cams.get((d, o))
        if cam is None:
            cam = self._dxcam.create(device_idx=d, output_idx=o, output_color="RGB", processor_backend="numpy")
            self._cams[(d, o)] = cam
        l, t = max(x, left) - left, max(y, top) - top
        r, b = min(x + w, right) - left, min(y + h, bottom) - top
        arr = cam.grab(region=(l, t, r, b))
        if arr is None:  # nothing changed on screen since the last grab
            return None
        return arr.tobytes(), (arr.shape[1], arr.shape[0]), "RGB"

    def close(self):
        for cam in self._cams.values():
            try:
                cam.release()
            except Exception:
                pass


class WindowCapture:
    """Keeps the newest frame of the game window available as an RGB PIL image."""

    MAX_FPS = 60  # a new frame costs ~5 ms here; more frames = fresher views after each action

    def __init__(self, window_class: str = r"gmod|hl2"):
        winutil.make_dpi_aware()
        self.pattern = re.compile(window_class, re.I)
        self.hwnd = None
        self.width = 0
        self.height = 0
        self.grabber_name = ""
        self._cond = threading.Condition()
        self._raw = None            # (bytes, size, rawmode)
        self._sample_t = 0.0
        self._seq = 0
        self._cache: tuple[int, Image.Image] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        deadline = time.monotonic() + 120
        while not (hwnd := winutil.find_window(self.pattern)):
            if time.monotonic() > deadline:
                raise PortalError("Garry's Mod window not found; start the game first")
            log.info("Waiting for the Garry's Mod window ...")
            time.sleep(2)
        self.hwnd = hwnd
        rect = winutil.client_rect(hwnd)
        if rect:
            self.width, self.height = rect[2], rect[3]
        log.info("Game window: %s %r, %dx%d", winutil.identity(hwnd), winutil.caption(hwnd),
                 self.width, self.height)
        # The grabber is made on the capture thread: dxcam's COM setup (single-threaded) must not
        # meet the multithreaded COM that the audio library already set up on the main thread.
        ready = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(ready,), daemon=True, name="capture")
        self._thread.start()
        ready.wait(15)
        if getattr(self, "_grabber", None) is None:
            raise PortalError("no screen capture backend works (install dxcam or mss)")
        try:
            self.frame(timeout=3.0)
            seq, t0 = self._seq, time.monotonic()
            time.sleep(1.0)
            log.info("Capturing with %s at %.0f frames/s", self.grabber_name,
                     (self._seq - seq) / (time.monotonic() - t0))
        except PortalError:
            log.info("No frame yet: frames are taken while the game window is in front")

    def _make_grabber(self):
        for cls in (_DxcamGrabber, _MssGrabber):
            try:
                g = cls()
                self.grabber_name = g.name
                return g
            except Exception as exc:
                log.info("%s capture unavailable: %s", cls.name, exc)
        raise PortalError("no screen capture backend works (install dxcam or mss)")

    def _loop(self, ready: threading.Event) -> None:
        try:
            self._grabber = self._make_grabber()
        except PortalError:
            self._grabber = None
            return
        finally:
            ready.set()
        period = 1.0 / self.MAX_FPS
        fails = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._grab_once()
                fails = 0
            except Exception as exc:
                fails += 1
                if fails in (1, 50):
                    log.warning("capture failed: %s", exc)
                if fails >= 20 and self.grabber_name == "dxgi":
                    log.warning("switching capture to GDI")
                    try:
                        self._grabber.close()
                        self._grabber = _MssGrabber()
                        self.grabber_name = "gdi"
                    except Exception:
                        pass
                    fails = 0
            self._stop.wait(max(0.0, period - (time.monotonic() - t0)))

    def _grab_once(self) -> None:
        hwnd = self.hwnd
        if not hwnd or not winutil.user32.IsWindow(hwnd):
            hwnd = self.hwnd = winutil.find_window(self.pattern)
            if not hwnd:
                return
        if winutil.foreground() != hwnd or winutil.user32.IsIconic(hwnd):
            return  # never capture what covers the game
        rect = winutil.client_rect(hwnd)
        if not rect or rect[2] < 16 or rect[3] < 16:
            return
        got = self._grabber.grab(*rect)
        if got is None:
            # the screen did not change: the previous frame is still current
            with self._cond:
                if self._raw is not None:
                    self._sample_t = time.monotonic()
                    self._cond.notify_all()
            return
        with self._cond:
            self._raw = got
            self._sample_t = time.monotonic()
            self._seq += 1
            self._cond.notify_all()

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def frame_age(self) -> float:
        return time.monotonic() - self._sample_t if self._sample_t else float("inf")

    def frame(self, after: float | None = None, timeout: float = 1.0) -> Image.Image:
        """Newest frame as an RGB PIL image; with `after`, waits up to `timeout` for a newer one."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._raw is None or (after is not None and self._sample_t <= after):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            if self._raw is None:
                raise PortalError("No frame of the game yet: bring the Garry's Mod window to the front")
            raw, seq = self._raw, self._seq
        cache = self._cache
        if cache is not None and cache[0] == seq:
            return cache[1]
        data, size, mode = raw
        img = Image.frombuffer("RGB", size, data, "raw", mode, 0, 1)
        self.width, self.height = size
        self._cache = (seq, img)
        return img

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        g = getattr(self, "_grabber", None)
        if g:
            g.close()
