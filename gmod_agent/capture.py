"""Continuous window capture through the xdg-desktop-portal ScreenCast API and PipeWire.

Works on any compositor with a ScreenCast portal (KDE, GNOME, wlroots, Hyprland).
The first start shows the portal's window picker; the restore token is saved so
later starts reuse the same window without asking again.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from pathlib import Path

import gi
from PIL import Image

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

log = logging.getLogger(__name__)

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
REQUEST_IFACE = "org.freedesktop.portal.Request"

SOURCE_MONITOR = 1
SOURCE_WINDOW = 2
CURSOR_HIDDEN = 1
CURSOR_EMBEDDED = 2
PERSIST_UNTIL_REVOKED = 2


from .winutil import state_dir  # noqa: E402,F401  (one place for the state folder)


# PIL raw decoder mode for every pixel format we accept.
_RAWMODE = {
    "RGB": "RGB", "BGR": "BGR", "RGBx": "RGBX", "RGBA": "RGBX", "BGRx": "BGRX", "BGRA": "BGRX",
    "xRGB": "XRGB", "ARGB": "XRGB", "xBGR": "XBGR", "ABGR": "XBGR",
}


class PortalError(RuntimeError):
    pass


class _Portal:
    """Minimal synchronous wrapper around the portal's request/response pattern."""

    def __init__(self, bus: Gio.DBusConnection, context: GLib.MainContext):
        self.bus = bus
        self.context = context
        self.sender = bus.get_unique_name()[1:].replace(".", "_")

    def request(self, method: str, args_builder, timeout: float = 300.0) -> dict:
        token = "gmodagent_" + secrets.token_hex(6)
        path = f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        result: dict = {}
        done = threading.Event()

        def on_response(_conn, _sender, _path, _iface, _signal, params):
            code, results = params.unpack()
            result["code"] = code
            result["results"] = results
            done.set()

        sub = self.bus.signal_subscribe(
            PORTAL_BUS, REQUEST_IFACE, "Response", path, None, Gio.DBusSignalFlags.NO_MATCH_RULE, on_response
        )
        # iteration(True) sleeps until a source in this context fires; without a timer of its
        # own, a portal that never answers would block it forever.
        timer = GLib.timeout_source_new(max(1, int(timeout * 1000)))
        timed_out = threading.Event()

        def on_timeout(*_):
            timed_out.set()
            return GLib.SOURCE_REMOVE

        timer.set_callback(on_timeout)
        timer.attach(self.context)
        try:
            self.bus.call_sync(
                PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, method, args_builder(token),
                None, Gio.DBusCallFlags.NONE, -1, None,
            )
            while not done.is_set():
                if timed_out.is_set():
                    raise PortalError(f"{method}: timed out after {timeout:g} s waiting for the portal "
                                      "(was the screen-share dialog answered?)")
                self.context.iteration(True)
        finally:
            timer.destroy()
            self.bus.signal_unsubscribe(sub)
        if result["code"] != 0:
            reason = {1: "cancelled by the user", 2: "failed"}.get(result["code"], f"code {result['code']}")
            raise PortalError(f"{method}: {reason}")
        return result["results"]


class WindowCapture:
    """Keeps the newest frame of a captured window available as an RGB numpy array."""

    def __init__(self, source_types: int = SOURCE_WINDOW):
        self.source_types = source_types
        self._token_file = state_dir() / "restore_token"
        self._pipeline = None
        self._appsink = None
        self._bus = None
        self._session = None
        self._cond = threading.Condition()
        self.width = 0
        self.height = 0

    def start(self) -> None:
        Gst.init(None)
        context = GLib.MainContext.new()
        context.push_thread_default()
        try:
            self._bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            portal = _Portal(self._bus, context)
            fd, node = self._negotiate(portal)
        finally:
            context.pop_thread_default()
        self._start_pipeline(fd, node)

    def _negotiate(self, portal: _Portal) -> tuple[int, int]:
        session_token = "gmodagent_" + secrets.token_hex(6)
        res = portal.request(
            "CreateSession",
            lambda t: GLib.Variant("(a{sv})", ({
                "handle_token": GLib.Variant("s", t),
                "session_handle_token": GLib.Variant("s", session_token),
            },)),
        )
        self._session = res["session_handle"]

        options = {
            "types": GLib.Variant("u", self.source_types),
            "multiple": GLib.Variant("b", False),
            # Draw the cursor into frames so the model sees where it points in menus; in
            # mouse-look the game hides it anyway.
            "cursor_mode": GLib.Variant("u", self._cursor_mode()),
            "persist_mode": GLib.Variant("u", PERSIST_UNTIL_REVOKED),
        }
        if self._token_file.exists():
            options["restore_token"] = GLib.Variant("s", self._token_file.read_text().strip())

        def select(t):
            opts = dict(options, handle_token=GLib.Variant("s", t))
            return GLib.Variant("(oa{sv})", (self._session, opts))

        portal.request("SelectSources", select)
        log.info("Waiting for the screen-share dialog (pick the Garry's Mod window) ...")
        res = portal.request(
            "Start",
            lambda t: GLib.Variant("(osa{sv})", (self._session, "", {"handle_token": GLib.Variant("s", t)})),
        )
        if token := res.get("restore_token"):
            self._token_file.write_text(token)
        streams = res.get("streams") or []
        if not streams:
            raise PortalError("The portal returned no stream")
        node, props = streams[0]
        size = props.get("size")
        if size:
            self.width, self.height = size

        reply, fds = self._bus.call_with_unix_fd_list_sync(
            PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (self._session, {})), GLib.VariantType("(h)"),
            Gio.DBusCallFlags.NONE, -1, None, None,
        )
        fd = fds.get(reply.unpack()[0])
        return fd, node

    def _cursor_mode(self) -> int:
        try:
            res = self._bus.call_sync(PORTAL_BUS, PORTAL_PATH, "org.freedesktop.DBus.Properties", "Get",
                                      GLib.Variant("(ss)", (SCREENCAST_IFACE, "AvailableCursorModes")),
                                      None, Gio.DBusCallFlags.NONE, 2000, None)
            modes = res.unpack()[0]
        except GLib.Error:
            modes = CURSOR_HIDDEN
        return CURSOR_EMBEDDED if modes & CURSOR_EMBEDDED else CURSOR_HIDDEN

    MAX_FPS = 30  # frames the compositor copies for us; the game itself may render far more

    def _start_pipeline(self, fd: int, node: int) -> None:
        """Ask for at most MAX_FPS frames: every captured frame is copied from the GPU into
        memory by the compositor, and copying every frame of a fullscreen game (170+/s) is heavy
        GPU work right next to the game. Falls back to an uncapped stream if refused."""
        formats = "format={BGRx,BGRA,RGBx,RGBA,xRGB,ARGB,xBGR,ABGR,RGB,BGR}"
        for caps in (f"video/x-raw,{formats},framerate=0/1,max-framerate={self.MAX_FPS}/1",
                     f"video/x-raw,{formats}"):
            own_fd = os.dup(fd)  # each attempt owns a connection; a failed one closes its own
            desc = (f"pipewiresrc fd={own_fd} path={node} always-copy=false do-timestamp=true keepalive-time=1000 "
                    f"! {caps} ! appsink name=sink max-buffers=1 drop=true sync=false emit-signals=true")
            self._pipeline = Gst.parse_launch(desc)
            self._appsink = self._pipeline.get_by_name("sink")
            self._appsink.connect("new-sample", self._on_sample)
            self._pipeline.set_state(Gst.State.PLAYING)
            try:
                self.frame(timeout=5.0)  # fail early if no frame ever arrives
            except PortalError:
                self._pipeline.set_state(Gst.State.NULL)
                log.warning("capture with a frame-rate cap failed; trying without")
                continue
            seq, t0 = self._seq, time.monotonic()
            time.sleep(1.0)
            log.info("Capturing at %.0f frames/s", (self._seq - seq) / (time.monotonic() - t0))
            return
        raise PortalError("No frame received from PipeWire")

    # The streaming thread only stores a reference; conversion happens on demand.
    _cond = threading.Condition()
    _sample = None
    _sample_t = 0.0
    _seq = 0
    _cache: tuple[int, Image.Image] | None = None

    def _on_sample(self, sink):
        sample = sink.emit("pull-sample")
        with self._cond:
            self._sample = sample
            self._sample_t = time.monotonic()
            self._seq += 1
            self._cond.notify_all()
        return Gst.FlowReturn.OK

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def frame_age(self) -> float:
        return time.monotonic() - self._sample_t if self._sample_t else float("inf")

    def frame(self, after: float | None = None, timeout: float = 1.0) -> Image.Image:
        """Newest frame as an RGB PIL image. With `after` (a time.monotonic() value), waits
        for a frame that arrived later than that, up to `timeout`; returns the newest one
        available if none arrives (the game may render nothing new)."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._sample is None or (after is not None and self._sample_t <= after):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            if self._sample is None:
                raise PortalError("No frame received from PipeWire (is the window minimized?)")
            sample, seq = self._sample, self._seq
        cache = self._cache
        if cache is not None and cache[0] == seq:
            return cache[1]
        caps = sample.get_caps().get_structure(0)
        w, h, fmt = caps.get_value("width"), caps.get_value("height"), caps.get_value("format")
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            raise PortalError("Could not map the video buffer")
        try:
            stride = len(info.data) // h
            img = Image.frombuffer("RGB", (w, h), bytes(info.data), "raw", _RAWMODE[fmt], stride, 1)
        finally:
            buf.unmap(info)
        self.width, self.height = w, h
        self._cache = (seq, img)
        return img

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
        if self._session and self._bus:
            try:
                self._bus.call_sync(
                    PORTAL_BUS, self._session, "org.freedesktop.portal.Session", "Close",
                    None, None, Gio.DBusCallFlags.NONE, -1, None,
                )
            except GLib.Error:
                pass
            self._session = None
