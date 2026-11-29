"""Always moving: a local controller that keeps walking between model turns.

It holds a course (a world heading), keeps it clear of walls with the depth memory, and picks
a new open direction when the course is blocked or the player gets stuck. Meanwhile the camera
keeps looking around the course (ahead, a bit right, ahead, a bit left), so the memory always
knows what's beside the path. Looking aside doesn't bend the path: Source moves relative to the
view, so the movement keys are chosen to keep the course (looking 45° right of the course,
w+a walks straight on).

It drives through two idle-priority intents (a look and a walk), so anything else that wants
the eyes or the legs (the model, a route, a fight, the survival guard) simply wins and roaming
waits. An aim or goto sets the new course. With nobody playing (no model calls), it does nothing.
"""

from __future__ import annotations

import logging
import random
import math
import threading
import time

from .brain import P, T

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
                  clear_m: float = 2.0, side: float = 0.0, avoid=()) -> tuple[float, float, str]:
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
        if any(abs(wrap(heading - a)) < 50 for a in avoid):
            score -= 4.0     # back where we just came from: only if nothing else is open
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
        self.look = self.legs = None    # its two idle intents (without the map)
        self.trip = None                # with the map: the move intent to the next place
        self.linger_until = 0.0
        self._blocked_seen = 0.0
        self.recent: list[tuple[float, str]] = []   # (when, area) places we headed for
        self.reversals: list[tuple[float, float]] = []   # (when, course) for anti back-and-forth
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
        return bool(self.enabled and body and g.model_playing()
                    and now - g.last_call < g.cfg.hold_timeout and g.input_allowed()
                    and not body.dead and now >= self.paused_until)

    # with the map: go somewhere new, look around there, stay a moment, pick the next place ----
    LINGER = (3.0, 7.0)       # seconds spent looking around at each place
    NEAR, FAR = 400.0, 1600.0  # how far the next place may be (u): not next door, not across the map

    def _tick_map(self, now: float, nav, pose) -> None:
        g = self.game
        brain = g.brain
        it = self.trip
        if it is not None and it.live:
            self.driving = brain.winners.get(T.LEGS) is it
            return
        if it is not None and not it.live:
            # arrived (or gave up): look around here for a while before the next place
            self.trip = None
            self.linger_until = now + random.uniform(*self.LINGER)
            if it.ok:
                side = random.choice((-1.0, 1.0))
                first = brain.add("look", T.GAZE, P.IDLE, "roam", {"rel": (side * random.uniform(50, 80), 0.0)},
                                  {"once": True}, ttl=2.0, supersede=False, why="roam: look around")
                brain.add("look", T.GAZE, P.IDLE, "roam", {"rel": (-side * random.uniform(100, 150), 0.0)},
                          {"once": True}, ttl=2.5, after=first.id, supersede=False, why="roam: look around")
            return
        if now < self.linger_until:
            self.driving = False
            return
        dest = self._next_place(nav, pose, now)
        if dest is None:
            self.linger_until = now + 3.0
            return
        label, center = dest
        self.recent.append((now, label))
        self.trip = brain.add("move", T.LEGS, P.IDLE, "roam", {"point": tuple(center), "label": f"area {label}"},
                              {"near": 64.0}, why=f"roam: to area {label}", supersede=False,
                              ttl=8.0 + 2.5 * math.dist(pose.feet[:2], center[:2]) / 220.0)   # a detour, not a siege
        self.course_why = f"heading to area {label}"
        g.events.add("instinct", f"roam: going to area {label} ({math.dist(pose.feet[:2], center[:2]) * 0.0254:.0f} m)")

    def _next_place(self, nav, pose, now: float):
        """An area not visited lately, at a walking distance, preferring roomy ones; never the
        one we just came from, so we don't pace back and forth."""
        visited = getattr(self.game.interact, "visited", {})
        recent = {lab for t, lab in self.recent if now - t < 180}
        here = nav.region_label(pose.feet)
        best = None
        for r in nav.regions():
            label = r.get("label")
            if not label or label == here or label in recent or r.get("narrow"):
                continue
            d = math.dist(pose.feet[:2], r["center"][:2])
            if not self.NEAR <= d <= self.FAR:
                continue
            seen_ago = now - visited.get(label, -1e9)
            score = min(seen_ago, 600) / 600 + min(r.get("size", 0) / 200000, 1.0) * 0.5 + random.uniform(0, 0.4)
            if best is None or score > best[0]:
                best = (score, label, r["center"])
        return None if best is None else (best[1], best[2])

    def tick(self, now: float) -> None:
        g = self.game
        self._t = now
        if not self._may_drive(now):
            self._release()
            return
        nav = g.maps.nav if getattr(g, "maps", None) is not None else None
        pose = g.pose.current(0.6) if getattr(g, "pose", None) is not None else None
        if nav is not None and pose is not None:
            for it in (self.look, self.legs):   # the depth-only roaming's intents aren't needed
                if it is not None and it.live:
                    g.brain.finish(it, "cancelled: roaming by the map")
            self.look = self.legs = None
            self._tick_map(now, nav, pose)
            return
        brain = g.brain
        if self.look is None or not self.look.live:
            self.look = brain.add("look", T.GAZE, P.IDLE, "roam", {"abs": (g.yaw_total, g.input.pitch)},
                                  {"rate": TURN_RATE}, why="roam: look around", supersede=False)
        if self.legs is None or not self.legs.live:
            self.legs = brain.add("keys", T.LEGS, P.IDLE, "roam", args={"keys": ["w"]}, why="roam: walk",
                                  supersede=False)
        depth = getattr(g, "depth", None)
        around = depth.around() if depth is not None and hasattr(depth, "around") else None
        yaw = float(getattr(g.input, "yaw", 0.0))
        if self.course is None:
            # taken from the view, not chosen: free to change at once (the commit window is for
            # courses roam picked itself)
            self.course, self.course_t, self.course_why = yaw, now - 1.5, "where you looked"
        body = g.body
        blocked_t = getattr(body, "last_blocked", 0.0)
        stuck = now - blocked_t < 0.3 and blocked_t != self._blocked_seen   # each block once, not every tick
        if stuck:
            self._blocked_seen = blocked_t
        pose = g.pose.current(0.5) if getattr(g, "pose", None) is not None else None
        if pose is not None and self.driving and now - self.course_t > 1.2:
            # pressing on without getting anywhere along the course (sliding along a fence the
            # depth reading can't see): that course is done
            if not hasattr(self, "_course_from") or self._course_from[1] != self.course_t:
                self._course_from = (pose.feet, self.course_t)
            elif now - self.course_t > 2.0:
                moved = math.dist(pose.feet[:2], self._course_from[0][:2])
                if moved < 220 * 0.35 * (now - self.course_t):   # well under a third of walking speed
                    stuck = True
        if around:
            from .depth import NEAR_M

            i = round(wrap(self.course - yaw) / 45.0) % 8
            ahead = around[i][1]
            # commit to a new course for a second unless something is right in the face
            # (and even then not again within 0.4 s: give the turn time to happen, no spinning in corners)
            settled = now - self.course_t > 1.0 or (ahead is not None and ahead < 1.0 and now - self.course_t > 0.4)
            if stuck or (settled and ahead is not None and ahead < NEAR_M):
                side = self.last_side if now - self.course_t < 3.0 else 0.0
                # never straight back along a course taken in the last half minute (pacing a street
                # end to end), unless there's nothing else
                self.reversals = [(t, c) for t, c in self.reversals if now - t < 30] + [(now, self.course)]
                avoid = [wrap(c + 180.0) for _, c in self.reversals]
                heading, dist, why = choose_course(self.course, yaw, around, exclude_course=stuck, side=side,
                                                   avoid=avoid)
                if abs(wrap(heading - self.course)) > 1:
                    self.last_side = 1.0 if wrap(heading - self.course) > 0 else -1.0
                    self.course, self.course_t, self.course_why = heading, now, why
                    g.events.add("instinct", f"roam: {'stuck' if stuck else 'wall ahead'}, "
                                             f"new course {wrap(heading - yaw):+.0f}° ({why})")
                else:
                    self.course_t = now     # same course after all: judge it afresh, not every tick
        course = self.course          # pause() from another thread may clear it meanwhile
        if course is None or self.look is None or self.legs is None:
            return
        # the camera: look where you're going after a course change, then look around it
        if now - self.course_t < 0.7:
            offset = 0.0
        else:
            if now - self.scan_t > SCAN_DWELL:
                self.scan_i, self.scan_t = (self.scan_i + 1) % len(SCAN), now
            offset = SCAN[self.scan_i]
        diff = wrap(course + offset - yaw)
        self.look.target["abs"] = (g.yaw_total + diff, -4.0)   # eyes about level, floor in view
        # the legs: keep the course whatever the camera does
        self._keys = keys_for(wrap(course - float(getattr(g.input, "yaw", 0.0))))
        self.legs.args["heading"] = course   # the brain picks the keys after its turn
        self.driving = brain.winners.get(T.LEGS) is self.legs

    def _release(self) -> None:
        """Roaming's own intents end; whatever else drives the body is untouched."""
        for it in (self.look, self.legs, self.trip):
            if it is not None and it.live:
                self.game.brain.finish(it, "cancelled: roam paused")
        self.look = self.legs = self.trip = None
        self._keys = ()
        self.driving = False
