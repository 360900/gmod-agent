"""Continuous navigation: the model picks where to go, this drives there.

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


def hazard_mask(rgb: np.ndarray, horizon: float = 0.5) -> np.ndarray:
    """Pixels of glowing hot floor (lava, fire): bright and strongly red, orange or yellow, on
    the floor below the horizon. The HUD strip at the bottom and the gun on the lower right are
    left out. rgb is uint8 (h, w, 3)."""
    h, w, _ = rgb.shape
    x = rgb.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hot = (r > 180) & (r - b > 110) & (g < r - 25) & (g > b)   # red to yellow, not pink or white
    hot[:int(h * min(max(horizon, 0.3), 0.8))] = False         # floor only
    hot[int(h * 0.86):] = False                                 # HUD
    hot[int(h * 0.62):, int(w * 0.58):] = False                 # our own gun
    return hot


def hazard_columns(rgb: np.ndarray, yaws_px: np.ndarray, horizon: float = 0.5, share: float = 0.04) -> np.ndarray:
    """Which of the columns centred on the given x positions have hot floor in them."""
    hot = hazard_mask(rgb, horizon)
    w = hot.shape[1]
    edges = np.clip(np.round(np.concatenate([[0], (yaws_px[:-1] + yaws_px[1:]) / 2, [w]])).astype(int), 0, w)
    rows = max(1, hot.shape[0] // 2)
    return np.array([hot[:, a:b].sum() / max(1, rows * (b - a)) > share if b > a else False
                     for a, b in zip(edges[:-1], edges[1:])])


def hazard_ahead(rgb: np.ndarray, horizon: float = 0.5) -> bool:
    """Hot floor right in front: the lower middle of the view."""
    hot = hazard_mask(rgb, horizon)
    h, w = hot.shape
    near = hot[int(h * 0.62):int(h * 0.86), int(w * 0.35):int(w * 0.58)]
    return near.mean() > 0.03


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
        cost[hazard] = np.inf   # lava, fire: never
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
        tpl = small[int(sy) - PATCH:int(sy) + PATCH, int(sx) - PATCH:int(sx) + PATCH].copy()
        now = time.monotonic()
        with self._lock:   # replaces any goal: walking goes on, now toward the new one
            self.goal = {"yaw": g.yaw_total + yaw_to_goal, "y": sy, "tpl": tpl if tpl.size == (2 * PATCH) ** 2 else None,
                         "tpl_t": now, "until": now + ms / 1000, "t0": now, "seen": now, "tries": 0,
                         "door_t": 0.0, "hit0": g.body.last_hit, "walk_t": 0.0}
        self._wake.set()

    def stop(self, why: str = "") -> None:
        with self._lock:
            had, self.goal = self.goal is not None, None
        if had:
            self.game.body.stop_move()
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
            body.stop_move()
            goal["walk_t"] = 0.0
            self._turn(math.copysign(min(abs(rel), 40.0), rel))
            return
        rgb = np.asarray(frame.resize((SMALL_W, max(1, round(frame.height * SMALL_W / frame.width))), Image.BILINEAR))
        from .depth import horizon as horizon_at

        hz = horizon_at(g.input.pitch, g.fov)
        mem = getattr(g, "hazards", None)
        if hazard_ahead(rgb, hz) or (mem is not None and mem.blocked(0.0, length=90.0)):
            body.stop_move()   # lava or fire right in front: back off now, unless it's behind too
            if mem is None or not mem.blocked(180.0, length=80.0):
                body.walk(["s"], 400)
            goal["walk_t"] = 0.0
            g.events.add("instinct", "goto: lava or fire right ahead, backed off")
            self._turn(30.0 if rel >= 0 else -30.0)
            return
        heading, clear = self._steer(rel, now, rgb, hz)
        if self._arrived(goal, rel, now):
            return self.stop("arrived")
        if heading is None:   # nothing open in front
            return self._blocked(goal, rel, now)
        step = max(-TURN_RATE / RATE, min(TURN_RATE / RATE, 0.6 * heading))
        if abs(step) > 0.5:
            self._turn(step)
        if abs(heading) < 35:
            body.walk(["w"], 400)   # refreshed every tick; stops by itself if this loop does
            goal["walk_t"] = now
        else:
            body.stop_move()
            goal["walk_t"] = 0.0

    def _turn(self, yaw: float) -> None:
        g = self.game
        g.body.last_model_aim = time.monotonic()   # instincts keep out of it
        g.turn(yaw, 0.0, 1000 / RATE * 0.8 if abs(yaw) > 3 else 0.0)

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

    def _steer(self, rel: float, now: float, rgb: np.ndarray | None = None,
               hz: float = 0.5) -> tuple[float | None, bool]:
        """The direction to walk: depth (shifted by our turns since that reading) for walls,
        the current frame for lava and fire on the floor."""
        g = self.game
        depth = getattr(g, "depth", None)
        cols = depth.columns() if depth else None
        from .depth import NEAR, WALL

        if cols is None:
            proj = view.Projection(g.fov, SMALL_W, rgb.shape[0] if rgb is not None else 180)
            yaws = np.linspace(-proj.hfov / 2 + 2, proj.hfov / 2 - 2, 24)
            closeness = np.zeros(len(yaws))
        else:
            closeness, yaws, t = cols
            yaws = yaws - sum(y for when, y, _ in list(g.turn_log) if when > t)
        hazard = np.zeros(len(yaws), bool)
        if rgb is not None:
            proj = view.Projection(g.fov, rgb.shape[1], rgb.shape[0])
            hazard |= hazard_columns(rgb, np.array([proj.yaw_to_x(y) for y in yaws]), hz)
        mem = getattr(g, "hazards", None)
        if mem is not None:   # lava seen before, maybe no longer in view
            hazard |= np.array([mem.blocked(float(y)) for y in yaws])
        return choose(closeness, yaws, rel, NEAR, WALL, hazard)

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
        g.body.stop_move()
        goal["walk_t"] = 0.0
        if abs(rel) < 20 and now - goal["door_t"] > 3:
            goal["door_t"] = now
            g.input.tap(g.input.code("e"), 0.05)
            g.events.add("instinct", "goto: something in the way, pressed E (a door opens that way)")
            return
        self._unstick(goal)

    def _unstick(self, goal: dict) -> None:
        g = self.game
        goal["tries"] += 1
        if goal["tries"] > MAX_TRIES:
            return self.stop("stuck, gave up; look and pick another way")
        depth = getattr(g, "depth", None)
        space = depth.fresh() if depth else None
        side = 1.0 if not space or space[3] + space[4] < space[0] + space[1] else -1.0
        mem = getattr(g, "hazards", None)
        if mem is not None and mem.blocked(side * 45.0):
            side = -side   # not toward remembered lava
        if mem is None or not mem.blocked(180.0, length=80.0):
            g.body.walk(["s"], 350)
            time.sleep(0.35)
        self._turn(side * 45)
        g.events.add("instinct", f"goto: stuck, backed up and turned {'right' if side > 0 else 'left'}")
