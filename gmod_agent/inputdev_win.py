"""Mouse and keyboard on Windows through SendInput.

Keys are sent as hardware scan codes (what games read), mouse look as relative motion (seen
by raw input exactly; without raw input, Windows pointer speed and "Enhance pointer
precision" scale it, which calibration measures). Menu clicks put the cursor at an exact
desktop pixel.

Codes: keyboard keys are scan codes (+0x100 for extended keys such as the arrows), mouse
buttons are MOUSE_BASE + n. Names follow the Linux backend (w, space, ctrl, f5, mouse1, ...).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import threading
import time

from . import winutil
from .textfold import PUNCT, fold

user32 = ctypes.WinDLL("user32", use_last_error=True)

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wt.DWORD), ("u", _U)]


user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wt.UINT
user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
user32.MapVirtualKeyW.restype = wt.UINT
user32.VkKeyScanW.argtypes = [wt.WCHAR]
user32.VkKeyScanW.restype = ctypes.c_short
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, KEYEVENTF_SCANCODE = 0x1, 0x2, 0x4, 0x8
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_WHEEL = 0x0800
XBUTTON1, XBUTTON2 = 1, 2
MAPVK_VK_TO_VSC_EX = 4

MOUSE_BASE = 0x10000
MOUSE1, MOUSE2, MOUSE3, MOUSE4, MOUSE5 = (MOUSE_BASE + i for i in range(1, 6))
# down flag, up flag, mouseData
_BUTTON_FLAGS = {
    MOUSE1: (0x0002, 0x0004, 0), MOUSE2: (0x0008, 0x0010, 0), MOUSE3: (0x0020, 0x0040, 0),
    MOUSE4: (0x0080, 0x0100, XBUTTON1), MOUSE5: (0x0080, 0x0100, XBUTTON2),
}
MOUSE_BUTTONS = {
    "mouse1": MOUSE1, "lmb": MOUSE1, "mouse2": MOUSE2, "rmb": MOUSE2,
    "mouse3": MOUSE3, "mmb": MOUSE3, "mouse4": MOUSE4, "mouse5": MOUSE5,
}

# virtual-key codes for named keys
_VK = {
    "ctrl": 0xA2, "lctrl": 0xA2, "rctrl": 0xA3, "shift": 0xA0, "lshift": 0xA0, "rshift": 0xA1,
    "alt": 0xA4, "lalt": 0xA4, "ralt": 0xA5, "altgr": 0xA5,
    "space": 0x20, "tab": 0x09, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "capslock": 0x14, "scrolllock": 0x91,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    **{f"kp{i}": 0x60 + i for i in range(10)},
}
_VK.update({f"f{i}": 0x6F + i for i in range(1, 25)})
# Fixed scan codes: the console key is the one left of 1 on every layout.
_SCAN = {"`": 0x29, "grave": 0x29, "console": 0x29}


# Keys that share a scan code with the keypad and need the extended flag (MapVirtualKey does
# not always report the E0 prefix): arrows, Insert/Delete/Home/End/PageUp/PageDown, right Ctrl/Alt.
_EXTENDED_VK = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0xA3, 0xA5, 0x6F, 0x5B, 0x5C}


def _scan_of_vk(vk: int) -> int:
    sc = user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)
    if not sc:
        raise ValueError(f"no scan code for virtual key {vk:#x}")
    ext = (sc & 0xFF00) in (0xE000, 0xE100) or vk in _EXTENDED_VK
    return (sc & 0xFF) | (0x100 if ext else 0)


# what GetAsyncKeyState says is down, and our own keys that would make it say so
USER_MODIFIERS = {0x10: (0xA0, 0xA1), 0x11: (0xA2, 0xA3), 0x12: (0xA4, 0xA5), 0x5B: (0x5B,), 0x5C: (0x5C,)}


def key_code(name: str) -> int:
    """Map a key name (w, space, ctrl, f5, mouse1, a single character, ...) to a code."""
    n = name.strip().lower()
    if not n:
        raise ValueError("empty key name")
    if n in MOUSE_BUTTONS:
        return MOUSE_BUTTONS[n]
    if n in _SCAN:
        return _SCAN[n]
    if n.startswith("key_"):
        n = n[4:]
    if n in _VK:
        return _scan_of_vk(_VK[n])
    if len(n) == 1:
        res = user32.VkKeyScanW(n)
        if res == -1:
            raise ValueError(f"no key types {name!r} on this keyboard layout")
        return _scan_of_vk(res & 0xFF)
    raise ValueError(f"unknown key {name!r}")


_NAMES: dict[int, str] = {}


def name_of(code: int) -> str:
    """A readable name for a code (for status lines)."""
    if not _NAMES:
        for nm in ("mouse1", "mouse2", "mouse3", "mouse4", "mouse5", *_VK, "console"):
            try:
                _NAMES.setdefault(key_code(nm), nm)
            except ValueError:
                pass
        for ch in "abcdefghijklmnopqrstuvwxyz0123456789":
            try:
                _NAMES.setdefault(key_code(ch), ch)
            except ValueError:
                pass
    return _NAMES.get(code, hex(code))


def _send(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    if user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT)) != len(inputs):
        raise OSError(f"SendInput failed ({ctypes.get_last_error()}): input may be blocked by an "
                      "elevated window (run as the same user level as the game)")


def _key_input(code: int, up: bool) -> INPUT:
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_EXTENDEDKEY if code & 0x100 else 0) | (KEYEVENTF_KEYUP if up else 0)
    return INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, code & 0xFF, flags, 0, 0))


def _mouse_input(dx: int = 0, dy: int = 0, data: int = 0, flags: int = 0) -> INPUT:
    return INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(dx, dy, ctypes.c_ulong(data & 0xFFFFFFFF).value, flags, 0, 0))


class VirtualInput:
    """Same interface as the Linux uinput backend."""

    def __init__(self, yaw_per_count: float, pitch_per_count: float, name: str = "gmod-agent",
                 layout: str | None = None):
        winutil.make_dpi_aware()
        self.yaw_per_count = yaw_per_count
        self.pitch_per_count = pitch_per_count
        self.layout = layout  # Windows types with the active layout; kept for the interface
        self.held: set[int] = set()
        self.protected: set[int] = set()       # push-to-talk and the like, see inputdev.VirtualInput
        self.typing = threading.Event()        # set while chat() types into the chat box
        self.typing_guard = threading.Lock()
        self.pitch = 0.0
        self.yaw = 0.0  # heading turned since start, degrees (+right); exact: every turn is ours
        self._lock = threading.RLock()
        self._residual_x = 0.0
        self._residual_y = 0.0
        self.desktop = winutil.virtual_screen()

    # buttons and keys ---------------------------------------------------------------
    def _event(self, code: int, up: bool) -> INPUT:
        if code in _BUTTON_FLAGS:
            down_f, up_f, data = _BUTTON_FLAGS[code]
            return _mouse_input(data=data, flags=up_f if up else down_f)
        return _key_input(code, up)

    def press(self, code: int, protected: bool = False) -> None:
        with self._lock:
            _send(self._event(code, False))
            (self.protected if protected else self.held).add(code)

    def release(self, code: int, protected: bool = False) -> None:
        """Let go of a key, unless the other side (protected or not) still holds it."""
        with self._lock:
            mine, other = (self.protected, self.held) if protected else (self.held, self.protected)
            mine.discard(code)
            if code in other:
                return
            _send(self._event(code, True))

    FKEYS = frozenset(range(0x70, 0x88))   # VK_F1..VK_F24

    def tap(self, code: int, hold: float = 0.03) -> None:
        if code in self.FKEYS:          # Ctrl/Alt/Win + F-keys are desktop shortcuts, never the game's
            self.tap_alone(code, hold)
            return
        self.press(code)
        time.sleep(hold)
        self.release(code)

    MODIFIERS = frozenset({0xA2, 0xA3, 0xA0, 0xA1, 0xA4, 0xA5, 0x5B, 0x5C})   # ctrl, shift, alt, win

    def tap_alone(self, code: int, hold: float = 0.015, ours: bool = True) -> bool:
        """Tap a key only while no modifier is down (Ctrl+F9 isn't the game's F9, Shift+keypad 0
        pastes): ours, or with `ours` off only one the person at the keyboard holds. False when
        skipped."""
        with self._lock:
            mine = self.held | self.protected
            if ours and mine & self.MODIFIERS or any(user32.GetAsyncKeyState(vk) & 0x8000 and not mine & set(codes)
                                                     for vk, codes in USER_MODIFIERS.items()):
                return False
            self.press(code)
            time.sleep(hold)
            self.release(code)
            return True

    def release_all(self, protected: bool = False) -> None:
        """Release every held key; protected ones (push-to-talk) only with protected=True."""
        with self._lock:
            for code in list(self.held):
                self.release(code)
            if protected:
                for code in list(self.protected):
                    self.release(code, protected=True)

    def code(self, name: str) -> int:
        return key_code(name)

    def typeable(self, text: str) -> str:
        """Typographic quotes, dashes and ellipses become ASCII; everything else can be typed
        (as Unicode where the layout lacks a key)."""
        return fold(text, lambda ch: ch not in PUNCT)

    def chat(self, open_code: int, text: str, delay: float = 0.008) -> str:
        """Open the chat box, type the message and send it; a failure closes it with Esc.
        `typing` is set meanwhile. Returns the text as typed."""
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
            self.tap(key_code("enter"), 0.04)
        except BaseException:
            try:
                self.tap(key_code("esc"), 0.04)
            except Exception:
                pass
            raise
        finally:
            self.typing.clear()
        return text

    def _unicode(self, ch: str, delay: float) -> None:
        """One character as Unicode input; outside the BMP (emoji) as its UTF-16 surrogate pair."""
        units = [ord(ch)] if ord(ch) <= 0xFFFF else list(
            int.from_bytes(ch.encode("utf-16-le")[i:i + 2], "little") for i in (0, 2))
        with self._lock:
            _send(*(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, u, KEYEVENTF_UNICODE, 0, 0)) for u in units))
            _send(*(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0))
                    for u in units))
        time.sleep(delay)

    def type_text(self, text: str, delay: float = 0.008) -> None:
        """Type with the active keyboard layout; characters it lacks go as Unicode."""
        shift, ctrl, alt = key_code("shift"), key_code("ctrl"), key_code("alt")
        for ch in self.typeable(text):
            # VkKeyScanW takes one UTF-16 unit: characters beyond it (emoji) can only go as Unicode
            res = 0x20 if ch == " " else -1 if ord(ch) > 0xFFFF else user32.VkKeyScanW(ch)
            if res == -1 or (res >> 8) & 0xF8:
                self._unicode(ch, delay)
                continue
            code = _scan_of_vk(res & 0xFF)
            mods = [m for bit, m in ((1, shift), (2, ctrl), (4, alt)) if (res >> 8) & bit]
            for m in mods:
                self.press(m)
            self.tap(code, delay)
            for m in reversed(mods):
                self.release(m)
            time.sleep(delay)

    def point(self, nx: float, ny: float) -> None:
        """Move the cursor to a position given as 0..1 of the whole desktop."""
        x, y, w, h = self.desktop
        with self._lock:
            user32.SetCursorPos(x + min(w - 1, round(min(1, max(0, nx)) * w)), y + min(h - 1, round(min(1, max(0, ny)) * h)))

    def click_at(self, nx: float, ny: float, button: int = MOUSE1, hold: float = 0.05) -> None:
        self.point(nx, ny)
        time.sleep(0.04)  # let the game see the hover before the press
        with self._lock:
            _send(self._event(button, False))
        time.sleep(hold)
        with self._lock:
            _send(self._event(button, True))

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
            if ix or iy:
                with self._lock:
                    _send(_mouse_input(ix, iy, flags=MOUSEEVENTF_MOVE))
            if duration > 0:
                target = t0 + (i + 1) * duration / steps
                while (left := target - time.perf_counter()) > 0:
                    time.sleep(min(left, 0.001))
            elif steps > 1:
                time.sleep(0.0005)

    def turn(self, yaw: float, pitch: float = 0.0, duration: float = 0.0) -> tuple[float, float]:
        target = max(-89.0, min(89.0, self.pitch + pitch))
        applied_pitch = target - self.pitch
        self.pitch = target
        dx = yaw / self.yaw_per_count
        dy = -applied_pitch / self.pitch_per_count
        self.move_counts(dx, dy, duration)
        return yaw, applied_pitch

    def level(self) -> None:
        self.move_counts(0, 200 / self.pitch_per_count)
        time.sleep(0.05)
        self.move_counts(0, -89 / self.pitch_per_count)
        self.pitch = 0.0

    def close(self) -> None:
        self.release_all(protected=True)
