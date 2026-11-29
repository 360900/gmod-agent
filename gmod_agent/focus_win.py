"""Knowing whether the game window has keyboard focus on Windows, so input never lands in
another app. Polls the foreground window every 50 ms (cheap Win32 calls)."""

from __future__ import annotations

import logging
import re
import threading
import time

from . import winutil

log = logging.getLogger(__name__)


class FocusGuard:
    def __init__(self, window_class: str):
        winutil.make_dpi_aware()
        self.pattern = re.compile(window_class, re.I)
        self.active_class = ""
        self.active_caption = ""
        self.changed_at = time.monotonic()
        self.listeners: list = []
        self.backend = "none"
        self.window_rect: tuple[float, float, float, float] | None = None
        self.desktop_rect: tuple[float, float, float, float] | None = None
        self._event = threading.Condition()
        self._stop = threading.Event()
        self._hwnd = None
        self._last_fg = None

    @property
    def focused(self) -> bool:
        if self.backend == "none":
            return True
        return bool(self.pattern.search(self.active_class))

    def _set(self, cls: str, caption: str) -> None:
        was = self.focused
        with self._event:
            self.active_class, self.active_caption = cls, caption
            self.changed_at = time.monotonic()
            self._event.notify_all()
        if was != self.focused:
            for fn in self.listeners:
                try:
                    fn(self.focused)
                except Exception:
                    log.exception("focus listener failed")

    def wait_focused(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._event:
            while not self.focused:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._event.wait(left)
        return True

    def start(self, allow_none: bool = False) -> None:
        self.backend = "win32"
        self._poll_once()
        threading.Thread(target=self._poll, daemon=True, name="focus-win32").start()
        log.info("Focus guard: Win32 (active window: %s)", self.active_class or "unknown")

    def _poll_once(self) -> None:
        fg = winutil.foreground()
        ident = winutil.identity(fg) if fg else ""
        if self.pattern.search(ident):
            self._hwnd = fg
            rect = winutil.client_rect(fg)
            if rect:
                self.window_rect = tuple(map(float, rect))
        self.desktop_rect = tuple(map(float, winutil.virtual_screen()))
        if fg != self._last_fg or ident != self.active_class:
            self._last_fg = fg
            self._set(ident, winutil.caption(fg) if fg else "")

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception:
                log.exception("focus poll failed")
            self._stop.wait(0.05)

    def cursor_shown(self) -> bool:
        """A menu or the round report is open: the game shows the cursor (it hides it while it
        holds the mouse)."""
        return self.focused and winutil.cursor_showing()

    def to_desktop(self, fx: float, fy: float) -> tuple[float, float]:
        """Fraction (0..1) of the game window -> fraction of the desktop, for the pointer."""
        if not self.window_rect or not self.desktop_rect:
            raise RuntimeError("the game window position is unknown, so clicking at positions is "
                               "unavailable (keys still work, e.g. the key that opened a menu)")
        wx, wy, ww, wh = self.window_rect
        dx, dy, dw, dh = self.desktop_rect
        return (wx + fx * ww - dx) / dw, (wy + fy * wh - dy) / dh

    def activate(self, timeout: float = 2.0) -> bool:
        if self.backend == "none":
            return True
        hwnd = self._hwnd if self._hwnd and winutil.user32.IsWindow(self._hwnd) else winutil.find_window(self.pattern)
        if not hwnd:
            return False
        winutil.activate(hwnd)
        return self.wait_focused(timeout)

    def stop(self) -> None:
        self._stop.set()
