"""Win32 helpers shared by the Windows backends: finding the game window, its client area in
screen pixels, the foreground window, and bringing a window to the front."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.GetForegroundWindow.restype = wt.HWND
    user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user32.GetWindowThreadProcessId.restype = wt.DWORD
    user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    user32.IsWindowVisible.argtypes = [wt.HWND]
    user32.IsIconic.argtypes = [wt.HWND]
    user32.IsWindow.argtypes = [wt.HWND]
    user32.SetForegroundWindow.argtypes = [wt.HWND]
    user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    user32.EnumWindows.argtypes = [WNDENUMPROC, wt.LPARAM]
    kernel32.OpenProcess.restype = wt.HANDLE
    kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD)]
    kernel32.CloseHandle.argtypes = [wt.HANDLE]

    class CURSORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("flags", wt.DWORD), ("hCursor", wt.HANDLE), ("ptScreenPos", wt.POINT)]

    user32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_dpi_done = False


def make_dpi_aware() -> None:
    """Work in physical pixels everywhere (capture, window rects, SendInput), whatever the
    display scaling is."""
    global _dpi_done
    if _dpi_done or not IS_WINDOWS:
        return
    _dpi_done = True
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            user32.SetProcessDPIAware()


def state_dir() -> Path:
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local")
    else:
        base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    path = Path(base) / "gmod-agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir() -> Path:
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local")
        path = Path(base) / "gmod-agent"
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
        path = Path(base) / "gmod-agent"
    path.mkdir(parents=True, exist_ok=True)
    return path


def process_exe(hwnd) -> str:
    pid = wt.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(h)


def class_name(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, len(buf))
    return buf.value


def caption(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, len(buf))
    return buf.value


def identity(hwnd) -> str:
    """What the window-class regex is matched against: "<exe> <class>", e.g.
    "gmod.exe Valve001"."""
    if not hwnd:
        return ""
    return f"{process_exe(hwnd)} {class_name(hwnd)}"


def foreground():
    return user32.GetForegroundWindow()


def cursor_showing() -> bool:
    """A game that holds the mouse hides the cursor; its menus show it."""
    ci = CURSORINFO(cbSize=ctypes.sizeof(CURSORINFO))
    return bool(user32.GetCursorInfo(ctypes.byref(ci)) and ci.flags & 1 and ci.hCursor)   # CURSOR_SHOWING, not blank


def client_rect(hwnd) -> tuple[int, int, int, int] | None:
    """(x, y, width, height) of the window's client area in screen pixels."""
    if not hwnd or not user32.IsWindow(hwnd):
        return None
    r = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    p = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return p.x, p.y, r.right - r.left, r.bottom - r.top


def virtual_screen() -> tuple[int, int, int, int]:
    """The whole desktop across all monitors: (x, y, width, height)."""
    return (user32.GetSystemMetrics(76), user32.GetSystemMetrics(77),
            user32.GetSystemMetrics(78), user32.GetSystemMetrics(79))


def find_window(pattern) -> int | None:
    """The largest visible top-level window whose identity matches the regex."""
    found: list[tuple[int, int]] = []

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd) and pattern.search(identity(hwnd)):
            rect = client_rect(hwnd)
            if rect and rect[2] > 100 and rect[3] > 100:
                found.append((rect[2] * rect[3], hwnd))
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return max(found)[1] if found else None


def activate(hwnd) -> None:
    """Bring a window to the front. Windows only allows that to the foreground process, so
    tap Alt first (the documented workaround: the last input event then counts as ours)."""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.keybd_event(0x12, 0, 0, 0)       # VK_MENU down
    user32.keybd_event(0x12, 0, 2, 0)       # VK_MENU up
    user32.SetForegroundWindow(hwnd)
