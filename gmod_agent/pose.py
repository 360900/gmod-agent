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
        if self.reader is None:
            log.info("cl_showpos glyph templates are missing: exact position unavailable "
                     "(run `gmod-agent showpos learn`); navigation uses the depth-only fallback")
            return
        threading.Thread(target=self._loop, daemon=True, name="pose").start()

    # queries ------------------------------------------------------------------------------
    def current(self, max_age: float = STALE_S) -> Pose | None:
        p = self.pose
        return p if p is not None and p.age() <= max_age else None

    def at(self, t: float, within: float = 0.12) -> Pose | None:
        """The reading from the frame that arrived closest to t (the frame the model saw)."""
        best = min(list(self.history), key=lambda p: abs(p.t - t), default=None)
        return best if best is not None and abs(best.t - t) <= within else None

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
            if self.reader is None:
                return ""
            return "position unknown (is cl_showpos 1 on?)" if time.monotonic() - self.seen_text > 5 else ""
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
                if not self.game.model_playing():
                    time.sleep(0.25)
                    continue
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

    def update(self, frame, t: float) -> Pose | None:
        r = self.reader.update(frame, t)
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
        one (respawn, the user's own mouse) is taken once two readings agree."""
        total_then = self.game.yaw_total - turned_since
        off = wrap(shown + total_then)
        if self.yaw_offset is None:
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
