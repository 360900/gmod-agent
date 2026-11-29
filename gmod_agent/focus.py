"""Knowing whether the game window has keyboard focus, so input never lands in another app.

Backends:
- KWin (KDE Plasma 6, Wayland or X11): a small KWin script pushes every focus change to us
  over D-Bus, so checks are free and instant.
- X11 (any X11 desktop): polls the active window's WM_CLASS with xdotool.
- none: no guard (only with --no-focus-guard).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

from gi.repository import Gio, GLib

log = logging.getLogger(__name__)

OBJ_PATH = "/io/github/gmodagent"
IFACE = "io.github.gmodagent.Focus"
XML = f"""
<node><interface name="{IFACE}">
  <method name="Active"><arg type="s" direction="in"/><arg type="s" direction="in"/><arg type="i" direction="in"/>
    <arg type="s" direction="in"/><arg type="s" direction="in"/></method>
  <method name="Cursor"><arg type="i" direction="in"/><arg type="i" direction="in"/></method>
</interface></node>
"""
SCRIPT_NAME = "gmod-agent-focus"
# KWin effects that take over the whole screen: the game window stays "active" underneath, but
# input goes to the effect (keys type into the overview's search)
SCREEN_EFFECTS = {"overview", "windowview", "desktopgrid", "expo", "present", "cube", "screenshot"}


class FocusGuard:
    def __init__(self, window_class: str):
        self.pattern = re.compile(window_class, re.I)
        self.active_class = ""
        self.active_caption = ""
        self.changed_at = time.monotonic()
        self.changed_at_report = False   # the KWin script has reported at least once
        self.script_name = SCRIPT_NAME
        self.listeners: list = []
        self.backend = "none"
        # geometry of the game window and of the whole desktop, in compositor pixels
        self.window_rect: tuple[float, float, float, float] | None = None
        self.desktop_rect: tuple[float, float, float, float] | None = None
        self._event = threading.Condition()
        # the desktop cursor: while the game holds the mouse it doesn't move; when it does, the
        # game has let go of it (a menu, the scoreboard, the map vote) or something else has the
        # screen (the desktop overview): our turns would move the cursor, into a hot corner
        self.cursor: tuple[float, float] | None = None
        self.cursor_t = 0.0
        self.off_since: float | None = None   # the cursor has been away from the middle since
        self.free_until = 0.0                 # we had to rescue the cursor: the mouse is free
        self.rescue = None                    # fn(): put the cursor back in the middle of the game
        self.mouse_used = None                # fn() -> seconds since we last moved the mouse
        self.effects: set[str] = set()    # KWin effects active now

    # state --------------------------------------------------------------------------
    @property
    def focused(self) -> bool:
        if self.backend == "none":
            return True
        return bool(self.pattern.search(self.active_class)) and not (self.effects & SCREEN_EFFECTS)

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
                except Exception:  # listener bugs must not kill focus tracking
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

    # backends -----------------------------------------------------------------------
    def start(self, allow_none: bool = False) -> None:
        if self._kwin_available():
            self._start_kwin()
        elif os.environ.get("XDG_SESSION_TYPE") == "x11" and shutil.which("xdotool"):
            self._start_x11()
        elif allow_none:
            log.warning("No focus backend: input is sent regardless of which window is focused")
        else:
            raise RuntimeError(
                "Cannot tell which window is focused on this desktop (supported: KDE Plasma, any X11 "
                "session). Pass --no-focus-guard to send input anyway."
            )

    def _kwin_available(self) -> bool:
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            res = bus.call_sync("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                                "NameHasOwner", GLib.Variant("(s)", ("org.kde.KWin",)), None,
                                Gio.DBusCallFlags.NONE, 2000, None)
            return res.unpack()[0]
        except GLib.Error:
            return False

    def _run_kwin_script(self, name: str, source: str) -> None:
        bus = self._bus
        call = lambda path, iface, method, args: bus.call_sync(  # noqa: E731
            "org.kde.KWin", path, iface, method, args, None, Gio.DBusCallFlags.NONE, 5000, None)
        try:
            call("/Scripting", "org.kde.kwin.Scripting", "unloadScript", GLib.Variant("(s)", (name,)))
        except GLib.Error:
            pass
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(source)
            path = f.name
        try:
            sid = call("/Scripting", "org.kde.kwin.Scripting", "loadScript",
                       GLib.Variant("(ss)", (path, name))).unpack()[0]
            call(f"/Scripting/Script{sid}", "org.kde.kwin.Script", "run", None)
        finally:
            # KWin reads the file when the script runs; give it a moment before removing it.
            threading.Timer(2.0, os.unlink, (path,)).start()

    def _unload_stale(self) -> None:
        """Unload the scripts of daemons that ended without cleaning up (recorded in a state
        file), and the shared names older versions used."""
        from .winutil import state_dir

        record = state_dir() / "kwin-scripts.json"
        try:
            old = json.loads(record.read_text())
        except (OSError, ValueError):
            old = []
        alive = []
        for name in old + [SCRIPT_NAME]:
            pid = name.rsplit("-", 1)[-1]
            if pid.isdigit() and int(pid) != os.getpid() and os.path.exists(f"/proc/{pid}"):
                alive.append(name)   # another daemon is running: leave it alone
                continue
            for n in (name, name + "-activate"):
                try:
                    self._unload_kwin_script(n)
                except GLib.Error:
                    pass
        record.write_text(json.dumps(alive + [self.script_name]))

    def _unload_kwin_script(self, name: str) -> None:
        self._bus.call_sync("org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript",
                            GLib.Variant("(s)", (name,)), None, Gio.DBusCallFlags.NONE, 2000, None)

    def _start_kwin(self) -> None:
        # A private connection so our object lives on a name nobody else uses.
        address = Gio.dbus_address_get_for_bus_sync(Gio.BusType.SESSION, None)
        self._bus = Gio.DBusConnection.new_for_address_sync(
            address,
            Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | Gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION,
            None, None,
        )
        node = Gio.DBusNodeInfo.new_for_xml(XML)

        def on_call(_conn, _sender, _path, _iface, method, params, invocation):
            if method == "Active":
                self.changed_at_report = True
                cls, caption, _pid, win, desk = params.unpack()
                # geometry arrives as JSON: KWin's callDBus can't send typed arrays reliably
                try:
                    desk, win = json.loads(desk or "[]"), json.loads(win or "[]")
                except ValueError:
                    desk, win = [], []
                if len(desk) == 4:
                    self.desktop_rect = tuple(map(float, desk))
                if len(win) == 4 and self.pattern.search(cls):
                    self.window_rect = tuple(map(float, win))
                self._set(cls, caption)
            elif method == "Cursor":
                x, y = params.unpack()
                self._on_cursor(float(x), float(y))
            invocation.return_value(None)

        self._bus.register_object(OBJ_PATH, node.interfaces[0], on_call, None, None)
        me = self._bus.get_unique_name()
        script = f"""
function rect(g) {{ return JSON.stringify([g.x, g.y, g.width, g.height]); }}
function report(w) {{
    callDBus("{me}", "{OBJ_PATH}", "{IFACE}", "Active",
             w ? String(w.resourceClass) : "", w ? String(w.caption) : "", w ? w.pid : 0,
             w ? rect(w.clientGeometry) : "", rect(workspace.virtualScreenGeometry));
}}
let tracked = null;
function onActivated(w) {{
    if (tracked) tracked.frameGeometryChanged.disconnect(onMoved);
    tracked = w;
    if (w) w.frameGeometryChanged.connect(onMoved);
    report(w);
}}
function onMoved() {{ report(tracked); }}
let cursorT = 0;
workspace.cursorPosChanged.connect(function () {{
    const now = Date.now();
    const p = workspace.cursorPos;
    const d = workspace.virtualScreenGeometry;
    const m = 0.1 * Math.min(d.width, d.height);
    const edge = p.x < d.x + m || p.y < d.y + m || p.x > d.x + d.width - m || p.y > d.y + d.height - m;
    // near a screen edge (hot corners): every move, at once; elsewhere a few times a second
    if (!edge && now - cursorT < 30) return;
    cursorT = now;
    callDBus("{me}", "{OBJ_PATH}", "{IFACE}", "Cursor", p.x, p.y);
}});
workspace.windowActivated.connect(onActivated);
workspace.virtualScreenGeometryChanged.connect(function () {{ report(workspace.activeWindow); }});
onActivated(workspace.activeWindow);
"""
        # Each daemon has its own script name: a daemon that is still shutting down unloads its
        # scripts by name, and with a shared name it took the new daemon's script with it.
        self.script_name = f"{SCRIPT_NAME}-{os.getpid()}"
        self._unload_stale()
        self.backend = "kwin"
        for attempt in range(2):
            self._run_kwin_script(self.script_name, script)
            deadline = time.monotonic() + 3
            while not self.changed_at_report and time.monotonic() < deadline:
                time.sleep(0.05)
            if self.changed_at_report:
                break
            log.warning("KWin focus script sent nothing; loading it again")
        self._watch_effects()
        log.info("Focus guard: KWin (active window: %s)", self.active_class or "unknown")

    def _watch_effects(self) -> None:
        """Follow KWin's active effects (the overview, the window switcher grid...)."""
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

            def on_changed(_c, _s, _p, _i, _sig, params):
                iface, changed, _inv = params.unpack()
                if iface == "org.kde.kwin.Effects" and "activeEffects" in changed:
                    was = self.focused
                    self.effects = set(changed["activeEffects"])
                    if was != self.focused:
                        log.info("Desktop effect %s: input %s", ", ".join(sorted(self.effects & SCREEN_EFFECTS)) or "closed",
                                 "held" if not self.focused else "resumed")
                        with self._event:
                            self.changed_at = time.monotonic()
                            self._event.notify_all()
                        for cb in list(self.listeners):
                            try:
                                cb(self.focused)
                            except Exception:
                                log.exception("focus listener")

            self._effects_sub = bus.signal_subscribe(
                "org.kde.KWin", "org.freedesktop.DBus.Properties", "PropertiesChanged", "/Effects",
                "org.kde.kwin.Effects", Gio.DBusSignalFlags.NONE, on_changed)
            res = bus.call_sync("org.kde.KWin", "/Effects", "org.freedesktop.DBus.Properties", "Get",
                                GLib.Variant("(ss)", ("org.kde.kwin.Effects", "activeEffects")), None,
                                Gio.DBusCallFlags.NONE, 2000, None)
            self.effects = set(res.unpack()[0])
        except GLib.Error as exc:
            log.warning("Can't follow KWin's effects (%s): the overview won't pause input", exc.message)

    def _start_x11(self) -> None:
        self.backend = "x11"

        def poll():
            while True:
                try:
                    out = subprocess.run(["xdotool", "getactivewindow", "getwindowclassname"],
                                         capture_output=True, text=True, timeout=1).stdout.strip()
                    if self.pattern.search(out):
                        geo = subprocess.run(["xdotool", "getactivewindow", "getwindowgeometry", "--shell"],
                                             capture_output=True, text=True, timeout=1).stdout
                        g = dict(line.split("=", 1) for line in geo.split() if "=" in line)
                        self.window_rect = (float(g["X"]), float(g["Y"]), float(g["WIDTH"]), float(g["HEIGHT"]))
                        disp = subprocess.run(["xdotool", "getdisplaygeometry"], capture_output=True,
                                              text=True, timeout=1).stdout.split()
                        self.desktop_rect = (0.0, 0.0, float(disp[0]), float(disp[1]))
                except (subprocess.SubprocessError, OSError, KeyError, ValueError, IndexError):
                    out = ""
                if out != self.active_class:
                    self._set(out, "")
                time.sleep(0.1)

        threading.Thread(target=poll, daemon=True, name="focus-x11").start()

    def _centered(self, x: float, y: float) -> bool:
        if not self.window_rect:
            return False
        wx, wy, ww, wh = self.window_rect
        return abs(x - (wx + ww / 2)) <= 0.12 * ww and abs(y - (wy + wh / 2)) <= 0.12 * wh

    def _near_edge(self, x: float, y: float) -> bool:
        rect = self.desktop_rect or self.window_rect
        if not rect:
            return False
        dx, dy, dw, dh = rect
        m = 0.1 * min(dw, dh)
        return x < dx + m or y < dy + m or x > dx + dw - m or y > dy + dh - m

    def _on_cursor(self, x: float, y: float) -> None:
        now = time.monotonic()
        self.cursor, self.cursor_t = (x, y), now
        if self._centered(x, y):
            self.off_since = None
        elif self.off_since is None:
            self.off_since = now
        # our turns dragged the cursor toward a screen edge (a hot corner opens the overview):
        # put it back at once, and treat the mouse as free for a while
        used = self.mouse_used() if self.mouse_used is not None else 1e9
        if self._near_edge(x, y) and used < 0.7 and self.focused and self.rescue is not None:
            self.free_until = now + 2.0
            log.info("cursor dragged to (%.0f, %.0f) near a screen edge: put back in the middle, not turning for 2 s", x, y)
            try:
                self.rescue()
            except Exception:
                log.exception("cursor rescue")

    def cursor_free(self) -> bool:
        """The game isn't holding the mouse (a menu, the round report, the desktop): turning
        would drag the desktop cursor. Seen as the cursor staying away from the middle of the
        game window (a game that recenters it brings it straight back), or our having had to
        rescue it from a screen edge."""
        now = time.monotonic()
        if now < self.free_until:
            return True
        return self.off_since is not None and now - self.off_since > 0.15 and now - self.cursor_t < 3.0

    def to_desktop(self, fx: float, fy: float) -> tuple[float, float]:
        """Fraction (0..1) of the game window -> fraction of the desktop, for the absolute pointer."""
        if not self.window_rect or not self.desktop_rect:
            raise RuntimeError("the game window position is unknown on this desktop, so clicking at "
                               "positions is unavailable (keys still work, e.g. the key that opened a menu)")
        wx, wy, ww, wh = self.window_rect
        dx, dy, dw, dh = self.desktop_rect
        return (wx + fx * ww - dx) / dw, (wy + fy * wh - dy) / dh

    # actions ------------------------------------------------------------------------
    def activate(self, timeout: float = 2.0) -> bool:
        """Bring the game window to the front. Only KWin and X11 can do this."""
        if self.backend == "kwin":
            pat = self.pattern.pattern.replace("\\", "\\\\").replace('"', '\\"')
            self._run_kwin_script(self.script_name + "-activate", f"""
const re = new RegExp("{pat}", "i");
for (const w of workspace.windowList()) {{
    if (w.normalWindow && re.test(String(w.resourceClass))) {{ workspace.activeWindow = w; break; }}
}}
""")
        elif self.backend == "x11":
            subprocess.run(["xdotool", "search", "--class", self.pattern.pattern, "windowactivate"],
                           capture_output=True, timeout=2)
        else:
            return True
        return self.wait_focused(timeout)

    def stop(self) -> None:
        if self.backend == "kwin":
            for name in (self.script_name, self.script_name + "-activate"):
                try:
                    self._bus.call_sync("org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", "unloadScript",
                                        GLib.Variant("(s)", (name,)), None, Gio.DBusCallFlags.NONE, 2000, None)
                except GLib.Error:
                    pass
