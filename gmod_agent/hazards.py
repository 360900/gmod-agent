"""A short memory of where the lava and fire are, all around the player, not only in view.

Hot floor (see nav.hazard_mask) lies on the ground, so each such pixel below the horizon is a
point on the floor: from the eye height and the angle down to it follows its distance. Those
points go into a map around the player that follows its moves: turns are known exactly (every
turn goes through game.turn), walking is estimated from the keys held and the run speed, and
counts for nothing while the body says it's stuck. Points fade after a while, since the
estimate drifts. The navigator and the walking reflex ask it before going anywhere, so lava
seen a moment ago stays avoided after turning away, even right behind.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

EYE = 64.0          # eye height above the floor, in game units (a standing player)
RUN = 220.0         # TTT run speed, units per second
CROUCH = 0.35       # crouched speed factor
FORGET = 40.0       # seconds a point is kept
RANGE = 1200.0      # farthest floor point trusted, in units
HALF_WIDTH = 26.0   # half the corridor a player needs, in units
MAX_POINTS = 4000


class HazardMap:
    def __init__(self, game):
        self.game = game
        self.pos = np.zeros(2)                       # where we are, in units (x right, y forward at start)
        self.points = np.zeros((0, 3))               # x, y, time seen
        self._last = time.monotonic()
        self._lock = threading.Lock()

    # pose ------------------------------------------------------------------------------
    def heading(self) -> float:
        return math.radians(self.game.yaw_total)

    def _dirs(self, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        fwd = np.array([math.sin(yaw), math.cos(yaw)])
        right = np.array([math.cos(yaw), -math.sin(yaw)])
        return fwd, right

    def move(self, now: float) -> None:
        """Dead reckoning from the walking keys since the last call."""
        dt, self._last = min(now - self._last, 0.5), now
        g = self.game
        body = getattr(g, "body", None)
        if body is None or getattr(body, "_still_since", None):
            return   # stuck against something: not moving
        held = g.input.held
        code = g.input.code
        f = (code("w") in held) - (code("s") in held)
        r = (code("d") in held) - (code("a") in held)
        if not (f or r):
            return
        speed = RUN * (CROUCH if code("ctrl") in held else 1.0)
        fwd, right = self._dirs(self.heading())
        v = f * fwd + r * right
        with self._lock:
            self.pos = self.pos + v / max(1e-6, np.linalg.norm(v)) * speed * dt

    # seeing ----------------------------------------------------------------------------
    def observe(self, mask: np.ndarray, pitch: float, fov: float, now: float) -> None:
        """Add the hot floor pixels of a mask (from the current view) as floor points."""
        from .view import Projection

        ys, xs = np.nonzero(mask[::3, ::3])
        if len(xs) == 0:
            return
        ys, xs = ys * 3, xs * 3
        h, w = mask.shape
        proj = Projection(fov, w, h)
        f = proj.focal
        rx, uy = xs - w / 2, h / 2 - ys
        p0 = math.radians(pitch)
        fwd = f * math.cos(p0) - uy * math.sin(p0)
        up = f * math.sin(p0) + uy * math.cos(p0)
        down = np.arctan2(-up, np.hypot(fwd, rx))    # angle below the horizon
        ok = down > math.radians(2)
        dist = EYE / np.tan(down[ok])
        yaw = np.arctan2(rx[ok], fwd[ok]) + self.heading()
        keep = dist < RANGE
        dist, yaw = dist[keep], yaw[keep]
        if len(dist) == 0:
            return
        with self._lock:
            new = np.stack([self.pos[0] + dist * np.sin(yaw), self.pos[1] + dist * np.cos(yaw),
                            np.full(len(dist), now)], 1)
            pts = np.concatenate([self.points, new])
            pts = pts[pts[:, 2] > now - FORGET]
            self.points = pts[-MAX_POINTS:]

    # asking ----------------------------------------------------------------------------
    def blocked(self, rel_yaw: float, length: float = 260.0, start: float = 0.0) -> bool:
        """Remembered lava or fire within `length` units along a heading (degrees from where we
        look now, + right), in the corridor a player needs."""
        with self._lock:
            pts, pos = self.points, self.pos
        if len(pts) == 0:
            return False
        fwd, right = self._dirs(self.heading() + math.radians(rel_yaw))
        d = pts[:, :2] - pos
        along, side = d @ fwd, d @ right
        return bool(((along > start) & (along < length) & (np.abs(side) < HALF_WIDTH)).any())

    def near(self, radius: float = 140.0, within: float = 10.0) -> bool:
        """Lava or fire seen lately close around us (we may be standing in it)."""
        with self._lock:
            pts, pos = self.points, self.pos
        if len(pts) == 0:
            return False
        recent = pts[pts[:, 2] > time.monotonic() - within]
        return bool(len(recent) and (np.hypot(*(recent[:, :2] - pos).T) < radius).any())

    def extent(self, rel_yaw: float, length: float = 500.0) -> float:
        """How far the remembered lava reaches along a heading, in units: 0 when that way is
        clear. The shortest one is the quickest way out of a pool."""
        with self._lock:
            pts, pos = self.points, self.pos
        if len(pts) == 0:
            return 0.0
        fwd, right = self._dirs(self.heading() + math.radians(rel_yaw))
        d = pts[:, :2] - pos
        along, side = d @ fwd, d @ right
        hit = (along > -10) & (along < length) & (np.abs(side) < HALF_WIDTH)
        return float(along[hit].max()) if hit.any() else 0.0

    def clear(self) -> None:
        with self._lock:
            self.points = np.zeros((0, 3))
