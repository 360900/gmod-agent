"""Always moving: a local controller that keeps walking between model turns.

It holds a course (a world heading), keeps it clear of walls with the depth memory, and picks
a new open direction when the course is blocked or the player gets stuck. Meanwhile the camera
keeps looking around the course (ahead, a bit right, ahead, a bit left), so the memory always
knows what's beside the path. Looking aside doesn't bend the path: Source moves relative to the
view, so the movement keys are chosen to keep the course (looking 45° right of the course,
w+a walks straight on).

The model stays in charge: aiming, goto and fights pause it, and an aim or goto sets the new
course. With nobody playing (no model calls), it does nothing.
"""

from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)

# movement keys -> direction of travel relative to the view (degrees, +right)
MOVES = ((0.0, ("w",)), (45.0, ("w", "d")), (-45.0, ("w", "a")), (90.0, ("d",)), (-90.0, ("a",)),
         (135.0, ("s", "d")), (-135.0, ("s", "a")), (180.0, ("s",)))
SCAN = (0.0, 40.0, 0.0, -40.0)   # camera offsets from the course, in turn
SCAN_DWELL = 0.9                 # seconds per offset
TURN_RATE = 170.0                # degrees per second: a calm person looking around
TICK = 0.05
UNKNOWN_M = 3.0                  # how attractive an unseen direction is (exploring)


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def keys_for(rel: float) -> tuple[str, ...]:
    """The movement keys that walk closest to `rel` degrees from the view direction."""
    return min(MOVES, key=lambda m: abs(wrap(m[0] - rel)))[1]


def choose_course(course: float, yaw: float, around, exclude_course: bool = False,
                  clear_m: float = 2.0, side: float = 0.0) -> tuple[float, float, str]:
    """Pick a heading from the 8 remembered directions: open and far beats near, small turns
    beat big ones, backwards only at a dead end. `side` (+1 right, -1 left) is the way the last
    turn went: turning back the other way soon after looks indecisive and is avoided.
    Returns (heading, distance, why)."""
    best = None
    for i, (name, dist, _age) in enumerate(around):
        heading = (yaw + i * 45.0) % 360
        turn = abs(wrap(heading - course))
        if exclude_course and turn < 30:
            continue
        d = UNKNOWN_M if dist is None else min(dist, 8.0)
        if dist is not None and dist < clear_m:
            continue
        score = d - 0.025 * turn - (2.5 if "behind" in name else 0.0)
        if side and wrap(heading - course) * side < -1:
            score -= 2.0
        if best is None or score > best[0]:
            best = (score, heading, d, name)
    if best is None:
        return (course + 180.0) % 360, 0.0, "dead end: turning around"
    return best[1], best[2], f"open {best[3]}"


class Roamer:
    def __init__(self, game, enabled: bool = False):
        self.game = game
        self.enabled = enabled
        self.course: float | None = None
        self.course_t = 0.0
        self.course_why = ""
        self.last_side = 0.0          # +1 / -1: which way the last course change turned
        self.paused_until = 0.0
        self.scan_i = 0
        self.scan_t = 0.0
        self.driving = False          # holding keys right now
        self._keys: tuple[str, ...] = ()
        self._t = time.monotonic()

    # control from commands -------------------------------------------------------------
    def set(self, on: bool) -> None:
        self.enabled = on
        if not on:
            self._release()
        self.course = None

    def follow_view(self, pause_s: float = 0.0) -> None:
        """The model aimed or went somewhere: that's the new course; let it look first."""
        self.course = None
        self.paused_until = max(self.paused_until, time.monotonic() + pause_s)

    def hold(self, seconds: float) -> None:
        self.paused_until = max(self.paused_until, time.monotonic() + seconds)
        self._release()

    def text(self) -> str:
        if not self.enabled:
            return ""
        if not self.driving or self.course is None:
            return "roaming (paused)"
        rel = wrap(self.course - getattr(self.game.input, "yaw", 0.0))
        return f"roaming, course {rel:+.0f}° ({self.course_why})"

    # loop --------------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="roam").start()

    def _loop(self) -> None:
        while True:
            time.sleep(TICK)
            try:
                self.tick(time.monotonic())
            except Exception:
                log.exception("roam tick")

    def _may_drive(self, now: float) -> bool:
        g = self.game
        body = getattr(g, "body", None)
        tracker = getattr(g, "tracker", None)
        nav = getattr(g, "navigator", None)
        return bool(self.enabled and body and g.model_playing()
                    and now - g.last_call < g.cfg.hold_timeout and g.input_allowed()
                    and not body.dead and not body.shooting and not (nav and nav.active)
                    and not (getattr(g, "world", None) is not None and g.world.router.active)
                    and not (tracker and tracker.active) and now >= self.paused_until)

    def tick(self, now: float) -> None:
        g = self.game
        dt, self._t = min(0.2, now - self._t), now
        if not self._may_drive(now):
            self._release()
            return
        depth = getattr(g, "depth", None)
        around = depth.around() if depth is not None and hasattr(depth, "around") else None
        yaw = float(getattr(g.input, "yaw", 0.0))
        if self.course is None:
            # taken from the view, not chosen: free to change at once (the commit window is for
            # courses roam picked itself)
            self.course, self.course_t, self.course_why = yaw, now - 1.5, "where you looked"
        body = g.body
        stuck = now - getattr(body, "last_blocked", 0.0) < 0.3
        if around:
            from .depth import NEAR_M

            i = round(wrap(self.course - yaw) / 45.0) % 8
            ahead = around[i][1]
            # commit to a new course for a second unless something is right in the face
            # (and even then not again within 0.4 s: give the turn time to happen, no spinning in corners)
            settled = now - self.course_t > 1.0 or (ahead is not None and ahead < 1.0 and now - self.course_t > 0.4)
            if stuck or (settled and ahead is not None and ahead < NEAR_M):
                side = self.last_side if now - self.course_t < 3.0 else 0.0
                heading, dist, why = choose_course(self.course, yaw, around, exclude_course=stuck, side=side)
                if abs(wrap(heading - self.course)) > 1:
                    self.last_side = 1.0 if wrap(heading - self.course) > 0 else -1.0
                    self.course, self.course_t, self.course_why = heading, now, why
                    g.events.add("instinct", f"roam: {'stuck' if stuck else 'wall ahead'}, "
                                             f"new course {wrap(heading - yaw):+.0f}° ({why})")
        # the camera: look where you're going after a course change, then look around it
        if now - self.course_t < 0.7:
            offset = 0.0
        else:
            if now - self.scan_t > SCAN_DWELL:
                self.scan_i, self.scan_t = (self.scan_i + 1) % len(SCAN), now
            offset = SCAN[self.scan_i]
        diff = wrap(self.course + offset - yaw)
        step = max(-TURN_RATE * dt, min(TURN_RATE * dt, diff))
        pitch_fix = max(-30 * dt, min(30 * dt, -4.0 - g.input.pitch))  # eyes level, floor in view
        if (abs(step) > 0.3 or abs(pitch_fix) > 0.3) and g.act_lock.acquire(blocking=False):
            try:
                g.turn(step, pitch_fix, 0)
            finally:
                g.act_lock.release()
        # the legs: keep the course whatever the camera does
        self._set_keys(keys_for(wrap(self.course - float(getattr(g.input, "yaw", 0.0)))))

    def _set_keys(self, keys: tuple[str, ...]) -> None:
        body, inp = self.game.body, self.game.input
        until = time.monotonic() + 0.4  # refreshed every tick; lets go by itself if we stop
        with body._lock:
            for k in set(self._keys) - set(keys):
                code = inp.code(k)
                body._releases.pop(code, None)
                inp.release(code)
            for k in keys:   # not body.walk(): that restarts the stuck timer every tick
                code = inp.code(k)
                if code not in inp.held:
                    inp.press(code)
                body._releases[code] = until
        self._keys = keys
        self.driving = True

    def _release(self) -> None:
        if not self._keys:
            self.driving = False
            return
        body = getattr(self.game, "body", None)
        for k in self._keys:
            code = self.game.input.code(k)
            if body:
                with body._lock:
                    body._releases.pop(code, None)
            self.game.input.release(code)
        self._keys = ()
        self.driving = False
