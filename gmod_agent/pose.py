"""Where we are and where we look, from the game's own numbers.

With `cl_showpos 1` the game prints the eye position, the view angles and the speed in the top
right corner (see showpos.py for reading them). This turns those readings into a Pose for every
captured frame and keeps our own bookkeeping honest:

- yaw: every turn goes through our virtual mouse, so `game.yaw_total` is exact between frames,
  but it says nothing about where the map's +x axis is, and a respawn or the user's own mouse
  changes the real heading behind our back. The reading anchors it: world yaw = offset -
  yaw_total (Source yaw grows to the left, our turns are +right).
- pitch: the daemon only estimated it from its own mouse moves, which drifted and was reset by
  respawns, so looking at a body sometimes meant looking at the sky. The reading corrects it.
- position: exact, so the navigator can plan on the map, stuck detection is "the position
  doesn't change", and falls, water and hazards are known by where we are.

Reading: with glyph templates learned from captures (showpos.py, ~1 ms a frame) when they
exist, else with the general text reader (showpos.OcrShowpos, ~25 ms a reading, so about 15
readings a second), which needs no calibration. Between readings the position is extrapolated
from the velocity.

Conventions (Source): units are inches, z up, yaw in degrees counter-clockwise from +x, pitch
positive DOWN. The daemon's input.pitch is positive up; it's converted here.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from . import showpos

log = logging.getLogger(__name__)

EYE_STAND, EYE_CROUCH = 64.0, 28.0
STALE_S = 0.5          # a pose older than this is not used for control


@dataclass(frozen=True)
class Pose:
    t: float                                  # when the frame behind it arrived (monotonic)
    eye: tuple[float, float, float]
    yaw: float                                # Source yaw (CCW degrees) at that frame
    pitch: float                              # Source pitch (+ down) at that frame
    speed: float | None                       # 3D speed from the game, units/s
    vel: tuple[float, float, float]           # our own estimate from successive positions
    crouched: bool

    @property
    def feet(self) -> tuple[float, float, float]:
        x, y, z = self.eye
        return (x, y, z - (EYE_CROUCH if self.crouched else EYE_STAND))

    def age(self, now: float | None = None) -> float:
        return (time.monotonic() if now is None else now) - self.t

    def hspeed(self) -> float:
        return math.hypot(self.vel[0], self.vel[1])


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def forward(yaw: float, pitch: float = 0.0) -> tuple[float, float, float]:
    """Unit view vector from Source angles (pitch + down)."""
    p, y = math.radians(pitch), math.radians(yaw)
    return (math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p))


class PoseTracker:
    """Reads cl_showpos from every new frame in its own thread; see the module docstring."""

    def __init__(self, game):
        self.game = game
        self.reader = showpos.ShowposTracker() if showpos.font_available() else None
        self.mode = "templates" if self.reader is not None else "text reader"
        self.pose: Pose | None = None
        self.yaw_offset: float | None = None   # world yaw = offset - yaw_total
        self._offset_cand: tuple[float, int] | None = None
        self.history: deque[Pose] = deque(maxlen=90)   # ~3 s at 30 fps
        self.cond = threading.Condition()
        self.seen_text = 0.0                   # last time any showpos field was readable
        self.reads = self.fails = 0
        self.listeners: list = []              # called with each new Pose (map id, world model)

    @property
    def available(self) -> bool:
        return self.reader is not None

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="pose").start()

    def _ensure_reader(self) -> bool:
        if self.reader is not None:
            return True
        try:
            self.reader = showpos.ShowposTracker(showpos.OcrShowpos())
            return True
        except Exception as exc:
            log.warning("exact position unavailable (no text reader: %s); `move` steers by depth only", exc)
            self.reader = False
            return False

    # queries ------------------------------------------------------------------------------
    def current(self, max_age: float = STALE_S) -> Pose | None:
        """The newest pose, moved on by its velocity to now (at most 0.25 s of it)."""
        p = self.pose
        if p is None or p.age() > max_age:
            return None
        dt = min(0.25, p.age())
        if dt < 0.01:
            return p
        vx, vy, vz = p.vel
        eye = (p.eye[0] + vx * dt, p.eye[1] + vy * dt, p.eye[2])
        return Pose(p.t, eye, p.yaw, p.pitch, p.speed, p.vel, p.crouched)

    def at(self, t: float, within: float = 0.12) -> Pose | None:
        """The pose of the frame that arrived at t: the closest reading, moved on by what happened
        between the two (readings come a few times a second, a turn is much faster). Our own turns
        are known exactly; while only watching, the user turns the view, at the rate the readings
        around t show."""
        hist = list(self.history)
        if not hist:
            return None
        i = min(range(len(hist)), key=lambda k: abs(hist[k].t - t))
        p = hist[i]
        dt = t - p.t
        if abs(dt) > within:
            return None
        early, late = self._turned_since(min(t, p.t)), self._turned_since(max(t, p.t))
        sign = 1.0 if dt > 0 else -1.0
        yaw = p.yaw - sign * (early[0] - late[0])        # ours: + right; Source yaw grows left
        pitch = p.pitch - sign * (early[1] - late[1])    # ours: + up; Source pitch grows down
        j = i + 1 if dt > 0 and i + 1 < len(hist) else i - 1
        if self.game.cfg.watch and j >= 0 and 0 < abs(hist[j].t - p.t) < 0.5:
            a, b = sorted((p, hist[j]), key=lambda q: q.t)
            yaw += wrap(b.yaw - a.yaw) / (b.t - a.t) * dt
            pitch += (b.pitch - a.pitch) / (b.t - a.t) * dt
        eye = (p.eye[0] + p.vel[0] * dt, p.eye[1] + p.vel[1] * dt, p.eye[2])
        return Pose(t, eye, wrap(yaw), pitch, p.speed, p.vel, p.crouched)

    def world_yaw(self) -> float | None:
        """The view's Source yaw right now, including turns made since the last frame."""
        if self.yaw_offset is None:
            return None
        return wrap(self.yaw_offset - self.game.yaw_total)

    def world_pitch(self) -> float:
        """Source pitch (+ down) right now, from the corrected estimate."""
        return -self.game.input.pitch

    def text(self) -> str:
        p = self.current(1.0)
        if p is None:
            if self.reader is False:
                return "position unknown (no text reader: start the game with -condebug)"
            if self.reader is None:
                return ""
            return ("position unknown (start the game with -condebug, or type cl_showpos 1 in its console)"
                    if time.monotonic() - self.seen_text > 5 else "")
        x, y, z = p.feet
        return f"at ({x:.0f}, {y:.0f}, {z:.0f})"

    def wait_new(self, after: float, timeout: float) -> Pose | None:
        with self.cond:
            self.cond.wait_for(lambda: self.pose is not None and self.pose.t > after, timeout)
        p = self.pose
        return p if p is not None and p.t > after else None

    # loop ---------------------------------------------------------------------------------
    def _loop(self) -> None:
        last = 0.0
        while True:
            try:
                if not self.game.playing() or not self.game.input_allowed():
                    time.sleep(0.25)
                    continue
                if not self._ensure_reader():
                    return
                frame = self.game.capture.frame(after=last, timeout=0.2)
                arrived = time.monotonic() - min(0.2, self.game.capture.frame_age)
                if arrived <= last:
                    continue
                last = arrived
                self.update(frame, arrived)
            except Exception as exc:
                if type(exc).__name__ != "PortalError":
                    log.exception("pose")
                time.sleep(0.2)

    def _turned_since(self, t: float) -> tuple[float, float]:
        yaw = pitch = 0.0
        for when, y, p in list(self.game.turn_log):
            if when > t:
                yaw += y
                pitch += p
        return yaw, pitch

    def console_live(self) -> bool:
        con = getattr(self.game, "conlog", None)
        return bool(con is not None and time.monotonic() - con.pos_t < 0.6)

    def feed(self, eye, pitch: float, yaw: float, t: float) -> Pose | None:
        """A reading from another source (the console's getpos: exact, a few times a second)."""
        from . import showpos as sp

        return self._apply(sp.Showpos(pos=tuple(eye), ang=(pitch, yaw, 0.0)), t)

    def update(self, frame, t: float) -> Pose | None:
        if self.console_live():
            return None   # the console gives exact numbers already: no need to read the screen
        return self._apply(self.reader.update(frame, t), t)

    def _apply(self, r, t: float) -> Pose | None:
        if r.pos is None and r.ang is None and r.vel is None:
            self.fails += 1
            return None
        self.seen_text = time.monotonic()
        dyaw, dpitch = self._turned_since(t)
        if r.ang is not None:
            self._anchor_yaw(r.ang[1], dyaw)
            self._fix_pitch(r.ang[0], dpitch, t)
        if r.pos is None or self.yaw_offset is None:
            return None
        self.reads += 1
        yaw = wrap(self.yaw_offset - (self.game.yaw_total - dyaw))
        pitch = r.ang[0] if r.ang is not None else -(self.game.input.pitch - dpitch)
        held = self.game.input.held
        try:
            crouched = self.game.input.code("ctrl") in held
        except ValueError:
            crouched = False
        prev = self.pose
        vel = (0.0, 0.0, 0.0)
        if prev is not None and 0.0 < t - prev.t < 0.5:
            dt = t - prev.t
            vel = tuple((a - b) / dt for a, b in zip(r.pos, prev.eye))
            if prev.crouched != crouched:   # the eye moves 36 u when ducking, the body doesn't
                vel = (vel[0], vel[1], prev.vel[2])
        pose = Pose(t, tuple(r.pos), yaw, pitch, r.vel, vel, crouched)
        with self.cond:
            self.pose = pose
            self.history.append(pose)
            self.cond.notify_all()
        for fn in list(self.listeners):
            try:
                fn(pose)
            except Exception:
                log.exception("pose listener")
        return pose

    def _anchor_yaw(self, shown: float, turned_since: float) -> None:
        """Offset such that world yaw = offset - yaw_total, from a reading taken `turned_since`
        degrees of our own turning ago. Small differences are smoothed (frame timing); a big
        one (respawn, the user's own mouse) is taken once two readings agree, and at once while
        only watching."""
        total_then = self.game.yaw_total - turned_since
        off = wrap(shown + total_then)
        if self.yaw_offset is None or self.game.cfg.watch:   # watching: the user turns, only the reading knows
            self.yaw_offset = off
            return
        diff = wrap(off - self.yaw_offset)
        if abs(diff) < 3.0:
            self.yaw_offset = wrap(self.yaw_offset + 0.3 * diff)
            self._offset_cand = None
            return
        cand = self._offset_cand
        if cand is not None and abs(wrap(off - cand[0])) < 3.0:
            log.info("view heading re-anchored by %+.1f° (respawn or a turn we didn't make)", diff)
            self.yaw_offset, self._offset_cand = off, None
        else:
            self._offset_cand = (off, 1)

    def _fix_pitch(self, shown: float, pitched_since: float, t: float) -> None:
        """Keep input.pitch (+ up) equal to the game's pitch; not while a turn is under way,
        when the reading may lag the movement."""
        if any(when > t - 0.05 for when, _, p in list(self.game.turn_log)[-4:] if p):
            return
        actual = -shown + pitched_since
        if abs(actual - self.game.input.pitch) > 0.7:
            self.game.input.pitch = max(-89.0, min(89.0, actual))
