"""A small window with the web UI that floats over the game without keeping focus.

Keyboard input always goes to the focused window, so the game must keep focus while the model
plays. The overlay is a browser app window run through XWayland and marked as an on-screen
display: KWin draws those above everything, including fullscreen games (a plain "keep above"
window stays below an active fullscreen window). A KWin script then places it on the game's
desktop, keeps it out of alt-tab and the taskbar, and gives the game focus back. Nothing in the
user's configuration is changed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time

from .capture import state_dir

log = logging.getLogger(__name__)

TITLE = "gmod-agent overlay"
CLASS = "gmod-agent-overlay"
SCRIPT = "gmod-agent-overlay"
PATH = "/gmod-agent-overlay"
BROWSERS = ("chromium", "google-chrome-stable", "google-chrome", "brave", "brave-browser",
            "microsoft-edge-stable", "vivaldi-stable", "vivaldi")


def browser() -> str | None:
    return next((b for b in BROWSERS if shutil.which(b)), None)


def _x_env() -> dict:
    return {**os.environ, "DISPLAY": os.environ.get("DISPLAY") or ":0"}


def _x11_window(timeout: float = 15.0) -> str | None:
    """The overlay's X11 window id, once the page has set its title (Chromium also has a
    hidden leader window with the same class)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        out = subprocess.run(["xdotool", "search", "--class", CLASS], capture_output=True, text=True,
                             timeout=3, env=_x_env()).stdout.split()
        for wid in out:
            name = subprocess.run(["xprop", "-id", wid, "WM_NAME"], capture_output=True, text=True,
                                  timeout=3, env=_x_env()).stdout
            if f'"{TITLE}"' in name:
                return wid
        time.sleep(0.3)
    return None


def _mark_osd(wid: str) -> None:
    subprocess.run(["xprop", "-id", wid, "-f", "_NET_WM_WINDOW_TYPE", "32a", "-set", "_NET_WM_WINDOW_TYPE",
                    "_KDE_NET_WM_WINDOW_TYPE_ON_SCREEN_DISPLAY,_NET_WM_WINDOW_TYPE_NOTIFICATION"],
                   capture_output=True, timeout=3, env=_x_env())


def launch(url: str, focus) -> subprocess.Popen:
    exe = browser()
    if exe is None:
        raise RuntimeError(f"no Chromium-based browser found; open {url.rstrip('/')}{PATH} yourself and "
                           "set it to stay on top")
    profile = state_dir() / "overlay-browser"
    proc = subprocess.Popen(
        # XWayland, so the window type can be set (Wayland clients can't ask to be an OSD)
        [exe, f"--app={url.rstrip('/')}{PATH}", f"--user-data-dir={profile}", "--window-size=400,860",
         "--ozone-platform=x11", f"--class={CLASS}",
         "--no-first-run", "--no-default-browser-check", "--disable-features=Translate"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    if not (shutil.which("xdotool") and shutil.which("xprop")):
        log.warning("xdotool/xprop missing: the overlay can't be raised above a fullscreen game")
    else:
        wid = _x11_window()
        if wid:
            _mark_osd(wid)
            time.sleep(0.5)  # KWin picks up the new type asynchronously; restack after it has
        else:
            log.warning("The overlay window didn't show up")
    if focus.backend == "kwin":
        game = json.dumps(focus.pattern.pattern)
        focus._run_kwin_script(SCRIPT, f"""
const game = new RegExp({game}, "i");
let g = null;
for (const w of workspace.windowList()) {{
    if (w.normalWindow && game.test(String(w.resourceClass))) {{ g = w; break; }}
}}
for (const w of workspace.windowList()) {{
    if (String(w.caption) !== {json.dumps(TITLE)}) continue;
    const s = workspace.virtualScreenGeometry;
    const width = 400, height = Math.round(s.height * 0.6);
    w.noBorder = true;
    w.skipTaskbar = true;
    w.skipPager = true;
    w.skipSwitcher = true;
    w.opacity = 0.9;
    // right side, between the kill feed (top right) and the weapon list (bottom right)
    w.frameGeometry = {{ x: s.x + s.width - width - 16, y: s.y + Math.round(s.height * 0.17),
                         width: width, height: height }};
    // re-evaluate the stacking layer now that it is an on-screen display
    w.keepAbove = false;
    w.keepAbove = true;
    if (g) {{
        w.desktops = g.desktops;  // live where the game lives, and follow it
        g.desktopsChanged.connect(function () {{ w.desktops = g.desktops; }});
    }} else {{
        w.onAllDesktops = true;
    }}
}}
if (g) workspace.activeWindow = g;
""")
    else:
        log.warning("Not on KDE: set the overlay window to stay on top yourself")
    return proc


def close(proc: subprocess.Popen | None, focus) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
    if focus.backend == "kwin":
        try:
            focus._unload_kwin_script(SCRIPT)
        except Exception:
            pass
