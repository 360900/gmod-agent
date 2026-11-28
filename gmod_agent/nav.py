"""Continuous navigation without a map: the fallback when the exact position (cl_showpos) or
the map is unknown. With both, navigator.MapNavigator drives instead.

The model needs over a second per turn, far too slow to walk well. `goto x y` hands the spot the
model picked to this loop, which runs 25 times a second on the CPU:

- the goal: the image patch around that spot is found again in every frame (normalised
  cross-correlation in a small window, predicted from our own turns), so it keeps heading for
  the same doorway or person as the view changes; when the patch is lost it keeps the heading;
- obstacles: the depth model's reading, column by column across the view, says what's open;
- steering: each tick it heads for the open direction closest to the goal, turning smoothly and
  walking while the way ahead is clear, turning on the spot when the goal is far to the side;
- trouble: a closed door in the way gets E; when stuck it backs up and tries the more open side;
  it gives up after a few tries, and stops on arrival, when hit or when the model takes over.
"""

from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np
from PIL import Image

from . import view
from .executive import Ch, Prio

log = logging.getLogger(__name__)

RATE = 25.0          # ticks per second
SMALL_W = 320        # frame width for goal tracking
PATCH = 12           # half size of the goal patch, in small-frame pixels
SEARCH = (48, 30)    # half size of the search window (x, y)
MIN_SCORE = 0.55     # correlation needed to trust a match
TURN_RATE = 200.0    # degrees per second while walking
BODY_COLS = 0        # neighbouring columns that must be open too (0: a distant doorway is one column)
MAX_TRIES = 3        # stuck recoveries before giving up


def ncc_search(img: np.ndarray, tpl: np.ndarray, cx: float, cy: float, sx: int, sy: int) -> tuple[float, float, float]:
    """Best match of tpl in img around (cx, cy): (x, y, score), x/y the patch centre."""
    th, tw = tpl.shape
    h, w = img.shape
    x0, y0 = int(max(0, cx - sx - tw / 2)), int(max(0, cy - sy - th / 2))
    x1, y1 = int(min(w, cx + sx + tw / 2)), int(min(h, cy + sy + th / 2))
    win = img[y0:y1, x0:x1]
    if win.shape[0] < th or win.shape[1] < tw:
        return cx, cy, 0.0
    views = np.lib.stride_tricks.sliding_window_view(win, (th, tw))
    t = tpl - tpl.mean()
    tn = np.sqrt((t * t).sum()) + 1e-6
    v = views - views.mean(axis=(2, 3), keepdims=True)
    score = (v * t).sum(axis=(2, 3)) / (np.sqrt((v * v).sum(axis=(2, 3))) * tn + 1e-6)
    iy, ix = np.unravel_index(int(score.argmax()), score.shape)
    return x0 + ix + tw / 2, y0 + iy + th / 2, float(score[iy, ix])


def choose(closeness: np.ndarray, yaws: np.ndarray, goal: float, near: float, wall: float,
           hazard: np.ndarray | None = None) -> tuple[float | None, bool]:
    """The heading to walk: the open direction closest to the goal. Returns (yaw, clear) where
    clear says whether the way ahead along it is open; None when every direction is blocked."""
    n = len(closeness)
    blocked = closeness >= wall
    wide = blocked.copy()
    for k in range(1, BODY_COLS + 1):   # a gap must fit the player
        wide[k:] |= blocked[:-k]
        wide[:-k] |= blocked[k:]
    cost = np.abs(yaws - goal) + 40.0 * np.clip((closeness - near) / max(wall - near, 1e-6), 0, 1)
    cost[wide] = np.inf
    if hazard is not None:
        cost[hazard] = np.inf   # directions ruled out by the caller
        wide = wide | hazard
    if not np.isfinite(cost).any():
        return None, False
    i = int(cost.argmin())
    return float(yaws[i]), not wide[n // 2]


class Navigator:
    def __init__(self, game):
        self.game = game
        self.goal: dict | None = None
        self._lock = threading.RLock()
        self._wake = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="navigator").start()

    @property
    def active(self) -> bool:
        return self.goal is not None

    def text(self) -> str:
        g = self.goal
        if g is None:
            return ""
        return "NAVIGATING" + (" (goal in sight)" if g["seen"] and time.monotonic() - g["seen"] < 0.5 else "")

    # model side ------------------------------------------------------------------------
    def go(self, frame, fx: float, fy: float, yaw_to_goal: float, ms: float) -> None:
        """Head for frame pixel (fx, fy) of the current view, which is yaw_to_goal away."""
        g = self.game
        small, scale = self._small(frame)
        sx, sy = fx * scale, fy * scale
        inside = PATCH <= sx <= small.shape[1] - PATCH and PATCH <= sy <= small.shape[0] - PATCH
        tpl = small[int(sy) - PATCH:int(sy) + PATCH, int(sx) - PATCH:int(sx) + PATCH].copy() if inside else None
        now = time.monotonic()
        self.lease = g.exe.acquire("goto", Prio.NAV, Ch.VIEW | Ch.LEGS | Ch.HANDS, ttl=0.5)
        with self._lock:   # replaces any goal: walking goes on, now toward the new one
            self.goal = {"yaw": g.yaw_total + yaw_to_goal, "y": sy,
                         "tpl": tpl if tpl is not None and tpl.size == (2 * PATCH) ** 2 else None,
                         "tpl_t": now, "until": now + ms / 1000, "t0": now, "seen": now, "tries": 0,
                         "door_t": 0.0, "hit0": g.body.last_hit, "walk_t": 0.0}
        self._wake.set()

    def stop(self, why: str = "") -> None:
        with self._lock:
            had, self.goal = self.goal is not None, None
        lease, self.lease = getattr(self, "lease", None), None
        if had:
            if lease is not None:
                lease.stop_legs()
            self.game.exe.release(lease, why or "stopped")
            if why:
                self.game.events.add("instinct", f"goto: {why}")

    # loop ------------------------------------------------------------------------------
    def _loop(self) -> None:
        last = 0.0
        while True:
            if self.goal is None:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            t0 = time.monotonic()
            try:
                frame = self.game.capture.frame(after=last, timeout=0.15)
                last = time.monotonic()
                self.tick(frame, last)
            except Exception as exc:
                log.exception("navigator")
                self.stop(f"stopped ({exc})")
            time.sleep(max(0.0, 1 / RATE - (time.monotonic() - t0)))

    @staticmethod
    def _small(frame) -> tuple[np.ndarray, float]:
        scale = SMALL_W / frame.width
        small = frame.convert("L").resize((SMALL_W, max(1, round(frame.height * scale))), Image.BILINEAR)
        return np.asarray(small, np.float32), scale

    def tick(self, frame, now: float) -> None:
        g = self.game
        goal = self.goal
        if goal is None:
            return
        body = g.body
        lease = getattr(self, "lease", None)
        if lease is None or not lease.valid:
            lease = self.lease = g.exe.acquire("goto", Prio.NAV, Ch.VIEW | Ch.LEGS | Ch.HANDS, ttl=0.5)
        if lease is None:
            return   # someone stronger drives right now; carry on when it's free
        lease.renew(0.5)
        if now < goal.get("hold_until", 0.0):
            return   # a door is opening or a jump is under way
        if now >= goal["until"]:
            return self.stop("time up")
        if not g.input_allowed():
            return self.stop("input paused")
        if body.last_hit > goal["hit0"]:
            return self.stop("hit, stopped")
        if goal["walk_t"] and not body.walking() and now - goal["walk_t"] < 0.3:
            # body stopped us (blocked) while we were walking: recover
            goal["walk_t"] = 0.0
            return self._unstick(goal)
        proj = view.Projection(g.fov, frame.width, frame.height)
        rel = (goal["yaw"] - g.yaw_total + 180) % 360 - 180
        self._track(goal, frame, rel, now)
        rel = (goal["yaw"] - g.yaw_total + 180) % 360 - 180
        half = proj.hfov / 2
        if abs(rel) > half - 10:   # goal far to the side or behind: turn toward it first
            lease.stop_legs()
            goal["walk_t"] = 0.0
            self._turn(math.copysign(min(abs(rel), 40.0), rel))
            return
        heading, clear = self._steer(rel, now)
        if self._arrived(goal, rel, now):
            return self.stop("arrived")
        if heading is None:   # nothing open in front
            return self._blocked(goal, rel, now)
        step = max(-TURN_RATE / RATE, min(TURN_RATE / RATE, 0.6 * heading))
        if abs(step) > 0.5:
            self._turn(step)
        if self.goal is not goal:
            return   # stopped from another thread while turning
        if abs(heading) < 35:
            lease.walk(["w"], 400)   # refreshed every tick; stops by itself if this loop does
            goal["walk_t"] = now
        else:
            lease.stop_legs()
            goal["walk_t"] = 0.0

    def _turn(self, yaw: float) -> None:
        lease = getattr(self, "lease", None)
        if lease is not None:
            lease.turn(yaw, 0.0, 1000 / RATE * 0.8 if abs(yaw) > 3 else 0.0)

    def _track(self, goal: dict, frame, rel: float, now: float) -> None:
        """Find the goal patch again and correct the goal's heading from where it is."""
        if goal["tpl"] is None:
            return
        g = self.game
        small, _ = self._small(frame)
        sp = view.Projection(g.fov, small.shape[1], small.shape[0])
        if abs(rel) > sp.hfov / 2 - 3:
            return
        px = sp.yaw_to_x(rel)
        x, y, score = ncc_search(small, goal["tpl"], px, goal["y"], *SEARCH)
        if score < MIN_SCORE:
            return
        goal["yaw"] = g.yaw_total + sp.pixel_to_turn(x, small.shape[0] / 2)[0]
        goal["y"] = y
        goal["seen"] = now
        if score > 0.75 and now - goal["tpl_t"] > 0.6:   # it grows as we get closer: refresh it
            patch = small[int(y) - PATCH:int(y) + PATCH, int(x) - PATCH:int(x) + PATCH]
            if patch.shape == goal["tpl"].shape:
                goal["tpl"], goal["tpl_t"] = patch.copy(), now

    def _steer(self, rel: float, now: float) -> tuple[float | None, bool]:
        """The direction to walk, from the latest depth reading shifted by our turns since."""
        g = self.game
        depth = getattr(g, "depth", None)
        cols = depth.columns() if depth else None
        if cols is None:
            return rel, True
        closeness, yaws, t = cols
        from .depth import NEAR, WALL

        turned = sum(y for when, y, _ in list(g.turn_log) if when > t)
        return choose(closeness, yaws - turned, rel, NEAR, WALL)

    def _arrived(self, goal: dict, rel: float, now: float) -> bool:
        """At the goal: it's straight ahead, still in sight, and close (but not a wall in the way,
        which may be a closed door: that gets E instead)."""
        depth = getattr(self.game, "depth", None)
        cols = depth.columns() if depth else None
        if cols is None or abs(rel) > 12 or now - goal["seen"] > 0.5 or now - goal["t0"] < 0.5:
            return False
        from .depth import NEAR, WALL

        closeness, yaws, _ = cols
        c = float(closeness[int(np.abs(yaws - rel).argmin())])
        return NEAR <= c < WALL

    def _blocked(self, goal: dict, rel: float, now: float) -> None:
        """Everything ahead is close. A door on the way gets E once; else find another way."""
        g = self.game
        lease = self.lease
        lease.stop_legs()
        goal["walk_t"] = 0.0
        if abs(rel) < 20 and now - goal["door_t"] > 3:
            goal["door_t"] = now
            goal["hold_until"] = now + 1.2   # give the door time to open before judging again
            lease.tap("e", 0.05)
            g.events.add("instinct", "goto: something in the way, pressed E (a door opens that way)")
            return
        self._unstick(goal)

    def _unstick(self, goal: dict) -> None:
        g = self.game
        goal["tries"] += 1
        if goal["tries"] > MAX_TRIES:
            return self.stop("stuck, gave up; look and pick another way")
        lease = self.lease
        if goal["tries"] == 1 and not g.fighting():
            # Often it's a ledge, a crate or a fence: first try jumping over it, still walking.
            lease.walk(["w"], 700)
            lease.crouch_jump(500)
            goal["walk_t"] = 0.0
            goal["hold_until"] = time.monotonic() + 0.8
            g.events.add("instinct", "goto: stuck, jumped forward")
            return
        depth = getattr(g, "depth", None)
        space = depth.fresh() if depth else None
        side = 1.0 if not space or space[3] + space[4] < space[0] + space[1] else -1.0
        lease.walk(["s"], 350)
        goal["hold_until"] = time.monotonic() + 0.4
        self._turn(side * 45)
        # keep the detour for a moment instead of turning straight back to the goal
        goal["yaw"] = g.yaw_total + side * 20
        g.events.add("instinct", f"goto: stuck, backed up and turned {'right' if side > 0 else 'left'}")
