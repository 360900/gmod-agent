"""Virtual mouse and keyboard through /dev/uinput (works on Wayland, X11 and in Proton/Wine).

Angles follow the Source engine: one mouse count turns `m_yaw * sensitivity` degrees,
which is exact as long as mouse acceleration is off (raw input, or a flat profile).
"""

from __future__ import annotations

import threading
import time

import evdev
from evdev import ecodes as e

from .textfold import droppable, fold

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


class VirtualInput:
    """Owns one uinput mouse and one uinput keyboard and tracks which inputs are held."""

    ABS_MAX = 65535

    def __init__(self, yaw_per_count: float, pitch_per_count: float, name: str = "gmod-agent",
                 layout: str | None = None):
        self.yaw_per_count = yaw_per_count
        self.pitch_per_count = pitch_per_count
        self.name = name
        self._keyboards: list = []       # the real keyboards, for _user_modifier
        self._keyboards_t = -1e9
        self.mouse = evdev.UInput(
            {
                e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_HWHEEL],
                e.EV_KEY: sorted(set(MOUSE_BUTTONS.values())),
            },
            name=f"{name} mouse",
        )
        keys = [c for c in range(e.KEY_ESC, e.KEY_MICMUTE + 1)]
        self.keyboard = evdev.UInput({e.EV_KEY: keys}, name=f"{name} keyboard")
        # Absolute pointer (like a VM tablet) for clicking menus at exact positions.
        absinfo = evdev.AbsInfo(value=0, min=0, max=self.ABS_MAX, fuzz=0, flat=0, resolution=0)
        self.pointer = evdev.UInput(
            {e.EV_ABS: [(e.ABS_X, absinfo), (e.ABS_Y, absinfo)],
             e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE]},
            name=f"{name} pointer",
        )
        self.layout = layout
        self.keymap: dict | None = None
        self.held: set[int] = set()
        # Keys held apart from `held` (push-to-talk while a line plays): release_all() and the
        # hold watchdog leave them alone; only their owner, or release_all(protected=True), lets go.
        self.protected: set[int] = set()
        self.typing = threading.Event()        # set while chat() types into the chat box
        self.typing_guard = threading.Lock()   # held to check `typing` and press a key atomically
        self.pitch = 0.0  # estimated view pitch, degrees, positive = up
        self.yaw = 0.0  # heading turned since start, degrees (+right); exact: every turn is ours
        self._lock = threading.RLock()
        self._residual_x = 0.0
        self._residual_y = 0.0
        time.sleep(0.3)  # let the compositor pick up the new devices

    # buttons and keys ---------------------------------------------------------------
    def _dev(self, code: int):
        return self.mouse if code in MOUSE_BUTTONS.values() else self.keyboard

    def press(self, code: int, protected: bool = False) -> None:
        with self._lock:
            dev = self._dev(code)
            dev.write(e.EV_KEY, code, 1)
            dev.syn()
            (self.protected if protected else self.held).add(code)

    def release(self, code: int, protected: bool = False) -> None:
        """Let go of a key. A key the other side (protected or not) still holds stays down:
        Shift for Traitor voice and Shift for walking are the same physical key."""
        with self._lock:
            mine, other = (self.protected, self.held) if protected else (self.held, self.protected)
            mine.discard(code)
            if code in other:
                return
            dev = self._dev(code)
            dev.write(e.EV_KEY, code, 0)
            dev.syn()

    FKEYS = frozenset(getattr(e, f"KEY_F{i}") for i in range(1, 25))

    def tap(self, code: int, hold: float = 0.03) -> None:
        if code in self.FKEYS:          # Ctrl/Alt/Meta + F-keys are desktop shortcuts, never the game's
            self.tap_alone(code, hold)
            return
        self.press(code)
        time.sleep(hold)
        self.release(code)

    MODIFIERS = frozenset({e.KEY_LEFTCTRL, e.KEY_RIGHTCTRL, e.KEY_LEFTSHIFT, e.KEY_RIGHTSHIFT, e.KEY_LEFTALT,
                           e.KEY_RIGHTALT, e.KEY_LEFTMETA, e.KEY_RIGHTMETA})

    def _user_modifier(self) -> bool:
        """A modifier held on a real keyboard (someone plays while we watch): our tap would be a
        shortcut of theirs (Shift + keypad 0 pastes). Read from /dev/input, where we may."""
        now = time.monotonic()
        if now - self._keyboards_t > 10.0:       # keyboards come and go
            self._keyboards_t = now
            for d in self._keyboards:
                d.close()
            self._keyboards = []
            for path in evdev.list_devices():
                try:
                    d = evdev.InputDevice(path)
                except OSError:
                    continue
                if d.name.startswith(self.name) or e.KEY_LEFTSHIFT not in d.capabilities().get(e.EV_KEY, ()):
                    d.close()
                else:
                    self._keyboards.append(d)
        for d in self._keyboards:
            try:
                if self.MODIFIERS.intersection(d.active_keys()):
                    return True
            except OSError:
                pass
        return False

    def tap_alone(self, code: int, hold: float = 0.015, ours: bool = True) -> bool:
        """Tap a key only while no modifier is down, ours (unless `ours` is off: a key no desktop
        combines with one) or the user's, and keep every other key change out until it's up: a
        bare key is the game's bind, with Ctrl or Shift it is the desktop's (Ctrl+F9: KDE's
        overview; Shift+keypad 0: paste). False when skipped."""
        with self._lock:
            if ours and (self.held | self.protected) & self.MODIFIERS or self._user_modifier():
                return False
            self.press(code)
            time.sleep(hold)
            self.release(code)
            return True

    def release_all(self, protected: bool = False) -> None:
        """Release every held key; protected ones (push-to-talk) only with protected=True, the
        safety release when the game loses focus or input is paused."""
        with self._lock:
            for code in list(self.held):
                self.release(code)
            if protected:
                for code in list(self.protected):
                    self.release(code, protected=True)

    def _ensure_keymap(self) -> dict:
        if self.keymap is None:
            from . import keymap

            try:
                self.keymap = keymap.build(self.layout)
            except (OSError, ValueError) as exc:
                raise ValueError(f"keyboard layout unavailable: {exc}") from exc
        return self.keymap

    def code(self, name: str) -> int:
        """Like key_code, but letters and digits follow the keyboard layout: the game binds
        "w" to whatever key types w (on AZERTY that is the key labelled Z)."""
        n = name.strip().lower()
        if len(n) == 1 and n.isalnum():
            try:
                hit = self._ensure_keymap().get(n)
            except ValueError:
                hit = None
            if hit and not hit[1]:
                return hit[0]
        return key_code(n)

    def typeable(self, text: str) -> str:
        """The text as it can be typed with the user's layout: typographic quotes, dashes and
        accented letters it lacks become ASCII, emoji are left out. Letters that still can't be
        typed raise ValueError (before anything is typed)."""
        km = self._ensure_keymap()

        def ok(ch: str) -> bool:
            return ch == " " or ch in km

        text = "".join(ch for ch in fold(text, ok) if ok(ch) or not droppable(ch))
        missing = sorted({ch for ch in text if not ok(ch)})
        if missing:
            raise ValueError(f"cannot type {''.join(missing)!r} with this keyboard layout")
        return text

    def chat(self, open_code: int, text: str, delay: float = 0.008) -> str:
        """Open the chat box with `open_code`, type the message and send it. The text is
        checked first, so nothing opens when it can't be typed; a failure while typing closes
        the box with Esc. `typing` is set meanwhile (push-to-talk waits for it). Returns the
        text as typed."""
        text = self.typeable(text).strip()
        if not text:
            raise ValueError("nothing to type")
        with self.typing_guard:
            self.typing.set()
        try:
            self.tap(open_code, 0.04)
            time.sleep(0.15)
            self.type_text(text, delay)
            time.sleep(0.05)
            self.tap(e.KEY_ENTER, 0.04)
        except BaseException:
            try:
                self.tap(e.KEY_ESC, 0.04)
            except Exception:
                pass
            raise
        finally:
            self.typing.clear()
        return text

    def type_text(self, text: str, delay: float = 0.008) -> None:
        """Type text using the user's keyboard layout (see typeable: letters it lacks raise
        ValueError before anything is typed)."""
        text = self.typeable(text)
        mod_keys = {"shift": e.KEY_LEFTSHIFT, "altgr": e.KEY_RIGHTALT}
        for ch in text:
            code, mods = (e.KEY_SPACE, ()) if ch == " " else self.keymap[ch]
            for m in mods:
                self.press(mod_keys[m])
            self.tap(code, delay)
            for m in mods:
                self.release(mod_keys[m])
            time.sleep(delay)

    def point(self, nx: float, ny: float) -> None:
        """Move the cursor to a position given as 0..1 of the area the compositor maps the
        absolute pointer to (the whole desktop)."""
        with self._lock:
            self.pointer.write(e.EV_ABS, e.ABS_X, round(min(1, max(0, nx)) * self.ABS_MAX))
            self.pointer.write(e.EV_ABS, e.ABS_Y, round(min(1, max(0, ny)) * self.ABS_MAX))
            self.pointer.syn()

    def click_at(self, nx: float, ny: float, button: int = e.BTN_LEFT, hold: float = 0.05) -> None:
        self.point(nx, ny)
        time.sleep(0.04)  # let the game see the hover before the press
        with self._lock:
            self.pointer.write(e.EV_KEY, button, 1)
            self.pointer.syn()
        time.sleep(hold)
        with self._lock:
            self.pointer.write(e.EV_KEY, button, 0)
            self.pointer.syn()

    # mouse look ---------------------------------------------------------------------
    def move_counts(self, dx: float, dy: float, duration: float = 0.0) -> None:
        """Relative mouse motion in counts. With a duration, spread at ~1 kHz."""
        steps = max(1, int(duration * 1000)) if duration > 0 else max(1, int(max(abs(dx), abs(dy)) // 1500) + 1)
        sx, sy = dx / steps, dy / steps
        self.yaw = (self.yaw + dx * self.yaw_per_count) % 360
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
            self.release_all(protected=True)
        finally:
            self.mouse.close()
            self.keyboard.close()
            self.pointer.close()
