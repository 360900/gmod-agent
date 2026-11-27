"""Virtual mouse and keyboard through /dev/uinput (works on Wayland, X11 and in Proton/Wine).

Angles follow the Source engine: one mouse count turns `m_yaw * sensitivity` degrees,
which is exact as long as mouse acceleration is off (raw input, or a flat profile).
"""

from __future__ import annotations

import threading
import time

import evdev
from evdev import ecodes as e

MOUSE_BUTTONS = {
    "mouse1": e.BTN_LEFT, "lmb": e.BTN_LEFT,
    "mouse2": e.BTN_RIGHT, "rmb": e.BTN_RIGHT,
    "mouse3": e.BTN_MIDDLE, "mmb": e.BTN_MIDDLE,
    "mouse4": e.BTN_SIDE, "mouse5": e.BTN_EXTRA,
}

KEY_ALIASES = {
    "ctrl": "KEY_LEFTCTRL", "shift": "KEY_LEFTSHIFT", "alt": "KEY_LEFTALT",
    "space": "KEY_SPACE", "tab": "KEY_TAB", "enter": "KEY_ENTER", "return": "KEY_ENTER",
    "esc": "KEY_ESC", "escape": "KEY_ESC", "backspace": "KEY_BACKSPACE",
    "`": "KEY_GRAVE", "grave": "KEY_GRAVE", "console": "KEY_GRAVE",
    "up": "KEY_UP", "down": "KEY_DOWN", "left": "KEY_LEFT", "right": "KEY_RIGHT",
    "-": "KEY_MINUS", "=": "KEY_EQUAL", "[": "KEY_LEFTBRACE", "]": "KEY_RIGHTBRACE",
    ";": "KEY_SEMICOLON", "'": "KEY_APOSTROPHE", ",": "KEY_COMMA", ".": "KEY_DOT",
    "/": "KEY_SLASH", "\\": "KEY_BACKSLASH",
}

# US layout: character -> (key name, needs shift). Used for typing console commands.
_US_SHIFTED = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", ":": ";", '"': "'", "<": ",", ">": ".", "?": "/",
    "|": "\\", "~": "`",
}


def key_code(name: str) -> int:
    """Map a friendly key name (w, space, ctrl, f5, mouse1, ...) to an evdev code."""
    n = name.strip().lower()
    if not n:
        raise ValueError("empty key name")
    if n in MOUSE_BUTTONS:
        return MOUSE_BUTTONS[n]
    if n in KEY_ALIASES:
        return getattr(e, KEY_ALIASES[n])
    attr = "KEY_" + n.upper()
    if hasattr(e, attr):
        return getattr(e, attr)
    raise ValueError(f"unknown key {name!r}")


def char_to_key(ch: str) -> tuple[int, bool]:
    if ch == " ":
        return e.KEY_SPACE, False
    if ch.isalpha() and ch.isascii():
        return getattr(e, "KEY_" + ch.upper()), ch.isupper()
    if ch.isdigit():
        return getattr(e, "KEY_" + ch), False
    if ch in _US_SHIFTED:
        return key_code(_US_SHIFTED[ch]), True
    if ch in KEY_ALIASES:
        return key_code(ch), False
    raise ValueError(f"cannot type {ch!r}")


class VirtualInput:
    """Owns one uinput mouse and one uinput keyboard and tracks which inputs are held."""

    def __init__(self, yaw_per_count: float, pitch_per_count: float, name: str = "gmod-agent"):
        self.yaw_per_count = yaw_per_count
        self.pitch_per_count = pitch_per_count
        self.mouse = evdev.UInput(
            {
                e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_HWHEEL],
                e.EV_KEY: sorted(set(MOUSE_BUTTONS.values())),
            },
            name=f"{name} mouse",
        )
        keys = [c for c in range(e.KEY_ESC, e.KEY_MICMUTE + 1)]
        self.keyboard = evdev.UInput({e.EV_KEY: keys}, name=f"{name} keyboard")
        self.held: set[int] = set()
        self.pitch = 0.0  # estimated view pitch, degrees, positive = up
        self._lock = threading.RLock()
        self._residual_x = 0.0
        self._residual_y = 0.0
        time.sleep(0.3)  # let the compositor pick up the new devices

    # buttons and keys ---------------------------------------------------------------
    def _dev(self, code: int):
        return self.mouse if code in MOUSE_BUTTONS.values() else self.keyboard

    def press(self, code: int) -> None:
        with self._lock:
            dev = self._dev(code)
            dev.write(e.EV_KEY, code, 1)
            dev.syn()
            self.held.add(code)

    def release(self, code: int) -> None:
        with self._lock:
            dev = self._dev(code)
            dev.write(e.EV_KEY, code, 0)
            dev.syn()
            self.held.discard(code)

    def tap(self, code: int, hold: float = 0.03) -> None:
        self.press(code)
        time.sleep(hold)
        self.release(code)

    def release_all(self) -> None:
        with self._lock:
            for code in list(self.held):
                self.release(code)

    def type_text(self, text: str, delay: float = 0.008) -> None:
        for ch in text:
            code, shift = char_to_key(ch)
            if shift:
                self.press(e.KEY_LEFTSHIFT)
            self.tap(code, delay)
            if shift:
                self.release(e.KEY_LEFTSHIFT)
            time.sleep(delay)

    def scroll(self, clicks: int) -> None:
        with self._lock:
            step = 1 if clicks > 0 else -1
            for _ in range(abs(clicks)):
                self.mouse.write(e.EV_REL, e.REL_WHEEL, step)
                self.mouse.syn()
                time.sleep(0.02)

    # mouse look ---------------------------------------------------------------------
    def move_counts(self, dx: float, dy: float, duration: float = 0.0) -> None:
        """Relative mouse motion in counts. With a duration, spread at ~1 kHz."""
        steps = max(1, int(duration * 1000)) if duration > 0 else max(1, int(max(abs(dx), abs(dy)) // 1500) + 1)
        sx, sy = dx / steps, dy / steps
        t0 = time.perf_counter()
        for i in range(steps):
            self._residual_x += sx
            self._residual_y += sy
            ix, iy = int(round(self._residual_x)), int(round(self._residual_y))
            self._residual_x -= ix
            self._residual_y -= iy
            with self._lock:
                if ix:
                    self.mouse.write(e.EV_REL, e.REL_X, ix)
                if iy:
                    self.mouse.write(e.EV_REL, e.REL_Y, iy)
                if ix or iy:
                    self.mouse.syn()
            if duration > 0:
                target = t0 + (i + 1) * duration / steps
                while (left := target - time.perf_counter()) > 0:
                    time.sleep(min(left, 0.001))
            elif steps > 1:
                time.sleep(0.0005)  # keep each event's delta modest; libinput and Wine like that

    def turn(self, yaw: float, pitch: float = 0.0, duration: float = 0.0) -> tuple[float, float]:
        """Turn the view by degrees (+yaw right, +pitch up). Returns the turn actually applied,
        accounting for Source's +-89 degree pitch clamp."""
        target = max(-89.0, min(89.0, self.pitch + pitch))
        applied_pitch = target - self.pitch
        self.pitch = target
        dx = yaw / self.yaw_per_count
        dy = -applied_pitch / self.pitch_per_count  # mouse down = look down
        self.move_counts(dx, dy, duration)
        return yaw, applied_pitch

    def level(self) -> None:
        """Reset pitch to the horizon: slam the view down past the clamp, then up 89 degrees."""
        self.move_counts(0, 200 / self.pitch_per_count)
        time.sleep(0.05)
        self.move_counts(0, -89 / self.pitch_per_count)
        self.pitch = 0.0

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self.mouse.close()
            self.keyboard.close()
