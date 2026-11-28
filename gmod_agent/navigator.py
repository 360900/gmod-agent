"""Driving to a place on the map, with the exact position as feedback.

The model needs over a second per turn, far too slow to walk well; it picks where to go and this
loop drives there, ticking on every new position reading (~30 per second):

- route: a path over the map's walkable areas (world/mapnav), planned around walls, lava and
  other hurt volumes, deadly drops and water, with an action on each step: walk, crouch, swim,
  door, jump or crouch-jump, drop, ladder, teleport. Replanned when the goal moves, when we
  stray from it, after learning an obstacle, and when the map's costs change (a shooter's lines
  of sight).
- legs: pure pursuit of a point a little ahead on the route. Movement keys are chosen relative
  to the current view, so the legs keep the course whatever the eyes do: glancing around while
  walking, or a fight holding the view on a threat while this keeps walking to cover.
- eyes: turned toward the route smoothly, with an occasional glance to the side on long
  straight stretches, like a person who looks where they go and around them.
- actions: doors get E when we reach them and stop moving; jumps and crouch-jumps go off at the
  edge facing the landing; ladders are climbed looking up or down; water is swum with jump held.
- safety: every tick a probe along the actual direction of travel checks the map for drops,
  open air and hurt volumes ahead. Anything the route doesn't expect stops the legs at once and
  marks the spot. That guard doesn't trust the plan: plans can be wrong, the map can't.
- stuck: the position stops changing while the legs push: first a crouch-jump, then the spot
  ahead is marked blocked and the route replanned, then a step back; it gives up after that and
  says so.

It holds a NAV lease on view, legs and hands (see executive.py), so a reflex or the model can
take any of them over; it keeps driving with whatever it still holds and resumes the rest when
they're free again.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field

from .executive import Ch, Lease, Prio

log = logging.getLogger(__name__)

RATE = 30.0
LOOKAHEAD = 56.0         # units ahead on the route that the legs aim for
REACHED = 22.0           # a waypoint counts as passed within this distance (xy)
ARRIVE = 28.0            # default arrival radius (xy)
OFF_ROUTE = 72.0         # this far from the route segment: replan
STUCK_SPEED = 30.0       # u/s while pushing = not moving
STUCK_AFTER = 0.6        # s
TURN_RATE = 260.0        # deg/s for the eyes while walking
DOOR_RANGE = 80.0        # +use reaches ~80 u
MAX_TRIES = 4

# movement keys -> direction of travel relative to the view, + = right
MOVES = ((0.0, ("w",)), (45.0, ("w", "d")), (-45.0, ("w", "a")), (90.0, ("d",)), (-90.0, ("a",)),
         (135.0, ("s", "d")), (-135.0, ("s", "a")), (180.0, ("s",)))


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def heading(a, b) -> float:
    """Source yaw (CCW degrees from +x) from point a to point b."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def dist2(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def keys_for(rel_right: float) -> tuple[str, ...]:
    """The movement keys closest to travelling rel_right degrees right of the view."""
    return min(MOVES, key=lambda m: abs(wrap(m[0] - rel_right)))[1]


def key_angle(keys) -> float:
    for ang, ks in MOVES:
        if set(ks) == set(keys):
            return ang
    return 0.0


@dataclass
class Goal:
    id: int
    target: tuple[float, float, float]      # feet position
    until: float
    why: str = ""
    arrive: float = ARRIVE
    follow: object = None                   # callable -> feet position or None (follow a player)
    started: float = field(default_factory=time.monotonic)
    route: list = field(default_factory=list)
    i: int = 1                              # index of the waypoint we're heading to
    planned_at: float = 0.0
    replan: bool = True
    tries: int = 0
    stuck_since: float = 0.0
    action_until: float = 0.0               # a jump/door/ladder in progress: no stuck checks
    door_tries: dict = field(default_factory=dict)
    glance: tuple[float, float] = (0.0, 0.0)  # (offset deg, until)
    next_glance: float = 0.0
    suspended: bool = False
    travelled: float = 0.0
    last_feet: tuple | None = None


class MapNavigator:
    """See the module docstring. `game.maps.nav` is the current MapNav (or None)."""

    def __init__(self, game):
        self.game = game
        self.goal: Goal | None = None
        self._ids = 0
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self.lease: Lease | None = None
        self.last_result = ""

    # model side ------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.goal is not None

    def usable(self) -> bool:
        """Exact position and a loaded map: otherwise the depth-only navigator drives."""
        maps = getattr(self.game, "maps", None)
        return bool(maps and maps.nav is not None and self.game.pose.current(0.6) is not None)

    def go(self, target, ms: float = 15000.0, why: str = "", arrive: float = ARRIVE, follow=None) -> int:
        with self._lock:
            self._ids += 1
            g = self.goal
            if g is not None and dist2(g.target, target) < 48 and g.follow is None and follow is None:
                g.until = time.monotonic() + ms / 1000     # the same place again: keep the route
                g.why = why or g.why
                return g.id
            self.goal = Goal(self._ids, tuple(float(v) for v in target), time.monotonic() + ms / 1000, why,
                             arrive, follow)
        self._wake.set()
        return self._ids

    def stop(self, why: str = "", event: bool = True) -> None:
        with self._lock:
            g, self.goal = self.goal, None
        lease, self.lease = self.lease, None
        if lease is not None:
            lease.stop_legs()
            lease.release(why or "stopped")
        if g is not None and why:
            self.last_result = why
            if event:
                self.game.events.add("instinct", f"goto: {why}", goal=g.id)

    def text(self) -> str:
        g = self.goal
        if g is None:
            return ""
        pose = self.game.pose.current(1.0)
        left = f", {dist2(pose.feet, g.target) * 0.0254:.0f} m to go" if pose else ""
        nxt = ""
        if g.route and g.i < len(g.route):
            act = g.route[g.i]["action"]
            nxt = f", next: {act}" if act not in ("walk", "start") else ""
        return f"GOTO{' (paused: ' + self._held_by() + ')' if g.suspended else ''}{left}{nxt}"

    def _held_by(self) -> str:
        exe = self.game.exe
        return exe.owner(Ch.LEGS) or exe.owner(Ch.VIEW) or "busy"

    # loop -------------------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="map-navigator").start()

    def _loop(self) -> None:
        last = 0.0
        while True:
            if self.goal is None:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            pose = self.game.pose.wait_new(last, 1 / RATE * 2)
            if pose is not None:
                last = pose.t
            try:
                self.tick(time.monotonic())
            except Exception as exc:
                log.exception("map navigator")
                self.stop(f"stopped ({exc})")
            if pose is None:
                time.sleep(1 / RATE)

    def _on_lost(self, lease: Lease, why: str) -> None:
        g = self.goal
        if g is not None and lease is self.lease:
            g.suspended = True

    def _on_free(self) -> None:
        g = self.goal
        if g is not None and g.suspended:
            g.suspended, g.replan = False, True
            self._wake.set()

    def _hold(self, now: float) -> Lease | None:
        """Our lease on view, legs and hands; a partial one when someone stronger took some."""
        lease = self.lease
        if lease is not None and lease.valid:
            lease.renew(0.3)
            return lease
        lease = self.game.exe.acquire("goto", Prio.NAV, Ch.VIEW | Ch.LEGS | Ch.HANDS, ttl=0.3,
                                      on_lost=self._on_lost, on_free=self._on_free)
        if lease is None:
            # legs only (e.g. the view is in a fight): keep walking, steering with the keys
            lease = self.game.exe.acquire("goto", Prio.NAV, Ch.LEGS | Ch.HANDS, ttl=0.3,
                                          on_lost=self._on_lost, on_free=self._on_free)
        self.lease = lease
        return lease

    def tick(self, now: float) -> None:
        g = self.goal
        if g is None:
            return
        game = self.game
        if now >= g.until:
            return self.stop("time up before arriving; look and pick the next step")
        if not game.input_allowed():
            return self.stop("input paused", event=False)
        nav = game.maps.nav if game.maps else None
        pose = game.pose.current(0.6)
        if nav is None or pose is None:
            if now - g.started > 1.5:
                return self.stop("lost my position (cl_showpos unreadable or map unknown); stopped")
            return
        lease = self._hold(now)
        if lease is None:
            g.suspended = True
            return
        g.suspended = not lease.holds(Ch.VIEW)
        feet = pose.feet
        if g.last_feet is not None:
            g.travelled += dist2(g.last_feet, feet)
        g.last_feet = feet

        if g.follow is not None:
            target = g.follow()
            if target is None:
                return self.stop("lost sight of who I was following")
            if dist2(target, g.target) > 48:
                g.target, g.replan = tuple(target), True
        if dist2(feet, g.target) < g.arrive and abs(feet[2] - g.target[2]) < 48:
            if g.follow is not None:
                lease.stop_legs()
                return
            return self.stop(f"arrived ({g.travelled * 0.0254:.0f} m in {now - g.started:.0f} s)")

        if g.replan or not g.route or now - g.planned_at > 4.0:
            if not self._plan(g, nav, feet, now):
                return
        wp = self._advance(g, feet)
        if wp is None:
            return self.stop(f"arrived near it ({g.travelled * 0.0254:.0f} m)")
        if self._off_route(g, feet) > OFF_ROUTE and now - g.planned_at > 0.5:
            g.replan = True
        self._drive(g, nav, pose, lease, wp, now)

    # planning ---------------------------------------------------------------------------------
    def _plan(self, g: Goal, nav, feet, now: float) -> bool:
        res = nav.path(feet, g.target)
        g.planned_at, g.replan = now, False
        if not res or not res.get("ok") or len(res["waypoints"]) < 2:
            near = nav.nearest_walkable(g.target, 256.0)
            if near is not None and dist2(near, g.target) > 8:
                g.target = tuple(float(v) for v in near)
                res = nav.path(feet, g.target)
            if not res or not res.get("ok") or len(res["waypoints"]) < 2:
                self.stop("no way there on the map; pick another target")
                return False
        g.route, g.i = res["waypoints"], 1
        return True

    def _advance(self, g: Goal, feet) -> dict | None:
        """Move past waypoints we've reached (or passed); returns the one we head for."""
        route = g.route
        while g.i < len(route):
            wp = route[g.i]
            p = wp["p"]
            if wp["action"] in ("jump", "gapjump", "drop", "ladder", "teleport", "door"):
                # links count as done only once we stand where they lead
                if dist2(feet, p) < REACHED and abs(feet[2] - p[2]) < 24:
                    g.i += 1
                    continue
                return wp
            if dist2(feet, p) < REACHED and abs(feet[2] - p[2]) < 40:
                g.i += 1
                continue
            # passed it: we're closer to the next one than this one is
            if g.i + 1 < len(route):
                nxt = route[g.i + 1]["p"]
                seg = dist2(p, nxt)
                if seg > 1 and dist2(feet, nxt) < seg - 4 and abs(feet[2] - p[2]) < 40 \
                        and route[g.i + 1]["action"] in ("walk", "crouch", "swim"):
                    g.i += 1
                    continue
            return wp
        return None

    def _off_route(self, g: Goal, feet) -> float:
        if g.i < 1 or g.i >= len(g.route):
            return 0.0
        a, b = g.route[g.i - 1]["p"], g.route[g.i]["p"]
        if g.route[g.i]["action"] in ("drop", "jump", "gapjump", "ladder", "teleport"):
            return 0.0
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 < 1 else max(0.0, min(1.0, ((feet[0] - ax) * vx + (feet[1] - ay) * vy) / L2))
        return math.hypot(feet[0] - (ax + t * vx), feet[1] - (ay + t * vy))

    def _aim_point(self, g: Goal, feet, wp: dict):
        """Pure pursuit: LOOKAHEAD units ahead along the route from where we are, never past
        the next link (jumps, ladders and doors are approached exactly)."""
        if wp["action"] not in ("walk", "crouch", "swim", "start"):
            return wp.get("from") or wp["p"]
        left = LOOKAHEAD
        pos = feet
        k = g.i
        while k < len(g.route):
            nxt = g.route[k]
            if nxt["action"] not in ("walk", "crouch", "swim", "start"):
                return nxt.get("from") or nxt["p"]
            d = dist2(pos, nxt["p"])
            if d >= left:
                f = left / d
                return (pos[0] + (nxt["p"][0] - pos[0]) * f, pos[1] + (nxt["p"][1] - pos[1]) * f, nxt["p"][2])
            left -= d
            pos = nxt["p"]
            k += 1
        return g.route[-1]["p"]

    # driving ----------------------------------------------------------------------------------
    def _drive(self, g: Goal, nav, pose, lease: Lease, wp: dict, now: float) -> None:
        game = self.game
        feet = pose.feet
        view = game.pose.world_yaw()
        if view is None:
            return
        act = wp["action"]
        aim = self._aim_point(g, feet, wp)
        move_yaw = heading(feet, aim)

        if act in ("jump", "gapjump") and self._jump(g, lease, feet, wp, view, now):
            return
        if act == "door" and self._door(g, nav, lease, pose, wp, now):
            return
        if act == "ladder":
            return self._ladder(g, lease, feet, wp, view, now)

        # eyes: toward where we go, glancing aside now and then on easy stretches
        look = move_yaw
        if g.glance[1] > now:
            look = wrap(move_yaw + g.glance[0])
        elif now >= g.next_glance and act == "walk" and dist2(feet, g.target) > 300:
            side = random.choice((-1.0, 1.0))
            g.glance = (side * random.uniform(30.0, 50.0), now + random.uniform(0.5, 0.8))
            g.next_glance = now + random.uniform(2.5, 4.5)
        if lease.holds(Ch.VIEW):
            err = wrap(look - view)                 # + = left
            step = max(-TURN_RATE / RATE, min(TURN_RATE / RATE, 0.45 * err))
            pitch_fix = max(-2.0, min(2.0, -(game.input.pitch + 3.0) * 0.3))   # eyes about level
            if abs(step) > 0.3 or abs(pitch_fix) > 0.2:
                lease.turn(-step, pitch_fix, 0)
                view = wrap(view + step)

        # legs: the keys closest to the direction of travel, relative to the view
        rel_right = -wrap(move_yaw - view)
        if abs(rel_right) > 100 and lease.holds(Ch.VIEW):
            keys: tuple[str, ...] = ()                 # turn around first rather than walk back
        else:
            keys = keys_for(rel_right)
        travel = wrap(view - key_angle(keys)) if keys else move_yaw
        if keys and not self._safe(g, nav, pose, travel, act, now, lease):
            return
        if act == "crouch":
            lease.press("ctrl", 250)
        elif act == "swim":
            lease.press("space", 250)
        if keys:
            lease.walk(keys, 300)
        else:
            lease.stop_legs()
        self._stuck(g, nav, pose, lease, bool(keys) and act != "swim", travel, now)

    def _safe(self, g: Goal, nav, pose, travel: float, act: str, now: float, lease: Lease) -> bool:
        """The map guard: nothing deadly within the next ~0.3 s of travel."""
        speed = pose.hspeed()
        reach = max(28.0, min(96.0, speed * 0.3 + 24.0))
        pr = nav.probe(pose.feet, travel, reach)
        reason = pr.get("reason")
        if reason in (None, "wall", "off-mesh"):
            return True
        if reason == "drop" and not pr.get("lethal") and (act == "drop" or (pr.get("drop") or 0) < 64):
            return True
        lease.stop_legs()
        ahead = (pose.feet[0] + math.cos(math.radians(travel)) * (pr["safe_dist"] + 16),
                 pose.feet[1] + math.sin(math.radians(travel)) * (pr["safe_dist"] + 16), pose.feet[2])
        what = {"hazard": "a hurt zone (lava, fire, a trap)", "void": "open air", "drop": "a deadly drop"}.get(
            reason, reason)
        if act not in ("drop", "jump", "gapjump"):
            nav.block(ahead, 20.0, ttl=20.0)
            g.replan = True
        self.game.events.add("instinct", f"goto: stopped before {what} ahead, finding another way")
        return False

    def _stuck(self, g: Goal, nav, pose, lease: Lease, pushing: bool, travel: float, now: float) -> None:
        if not pushing or now < g.action_until or pose.hspeed() > STUCK_SPEED:
            g.stuck_since = 0.0
            return
        if not g.stuck_since:
            g.stuck_since = now
            return
        if now - g.stuck_since < STUCK_AFTER:
            return
        g.stuck_since = 0.0
        g.tries += 1
        if g.tries > MAX_TRIES:
            return self.stop("stuck, gave up; look and pick another way")
        if g.tries == 1 and not self.game.fighting():
            lease.crouch_jump(500)
            g.action_until = now + 0.8
            self.game.events.add("instinct", "goto: stuck, jumped")
            return
        ahead = (pose.feet[0] + math.cos(math.radians(travel)) * 28, pose.feet[1] + math.sin(math.radians(travel)) * 28,
                 pose.feet[2])
        nav.block(ahead, 22.0, ttl=25.0)
        g.replan = True
        if g.tries >= 3:
            lease.walk(["s"], 300)
            g.action_until = now + 0.4
        self.game.events.add("instinct", "goto: stuck, marked the obstacle and took another way")

    def _jump(self, g: Goal, lease: Lease, feet, wp: dict, view: float, now: float) -> bool:
        """Approach the take-off point, face the landing, then jump while walking."""
        src, dst = wp.get("from") or feet, wp["p"]
        if now < g.action_until:
            return True        # in the air
        if dist2(feet, src) > 20 and dist2(feet, dst) > dist2(src, dst) - 8:
            return False       # not at the edge yet: the normal drive takes us there
        want = heading(src, dst)
        err = wrap(want - view)
        if abs(err) > 25 and lease.holds(Ch.VIEW):
            lease.turn(-max(-30.0, min(30.0, err)), 0.0, 30)
            lease.stop_legs()
            return True
        lease.walk(["w"], 700)
        if wp.get("crouch_jump") or (dst[2] - src[2]) > 18:
            lease.crouch_jump(700)
        else:
            lease.jump()
        g.action_until = now + 0.8
        return True

    def _door(self, g: Goal, nav, lease: Lease, pose, wp: dict, now: float) -> bool:
        """At a closed door: aim at it and press E; a door that doesn't open after a few tries is
        locked or opens elsewhere (a button): mark it and plan around it."""
        feet = pose.feet
        center = wp.get("door_center") or wp["p"]
        d = dist2(feet, center)
        if d > DOOR_RANGE or (pose.hspeed() > 60 and d > 40):
            return False       # walk on; touch-opening doors open by themselves
        if now < g.action_until:
            lease.stop_legs()
            return True
        door = wp.get("door")
        tries = g.door_tries.get(door, 0)
        if tries >= 3:
            nav.set_door(door, "locked")
            g.replan = True
            self.game.events.add("instinct", "goto: a door didn't open (locked, or a button opens it); "
                                             "going around")
            return True
        lease.stop_legs()
        eye = pose.eye
        want_yaw = heading(feet, center)
        dz = (center[2] + 40) - eye[2]
        want_pitch = -math.degrees(math.atan2(dz, max(1.0, d)))     # Source: + down
        view = self.game.pose.world_yaw() or want_yaw
        if lease.holds(Ch.VIEW):
            lease.turn(-wrap(want_yaw - view), -(want_pitch - self.game.pose.world_pitch()), 60)
        lease.tap("e", 0.05)
        g.door_tries[door] = tries + 1
        g.action_until = now + 0.9
        if tries == 0:
            self.game.events.add("instinct", "goto: opened a door (E)")
        return True

    def _ladder(self, g: Goal, lease: Lease, feet, wp: dict, view: float, now: float) -> None:
        src, dst = wp.get("from") or feet, wp["p"]
        up = dst[2] > src[2]
        if dist2(feet, src) > 28 and abs(feet[2] - src[2]) < 24:
            # walk to the foot (or top) of the ladder first
            want = heading(feet, src)
        else:
            want = heading(src, dst) if dist2(src, dst) > 8 else heading(feet, dst)
        err = wrap(want - view)
        if lease.holds(Ch.VIEW):
            pitch_goal = 45.0 if up else -45.0              # daemon pitch: + up
            lease.turn(-max(-20.0, min(20.0, 0.5 * err)),
                       max(-6.0, min(6.0, pitch_goal - self.game.input.pitch)), 0)
        lease.walk(["w"], 300)
        g.action_until = now + 0.3
        if up and feet[2] >= dst[2] - 8:
            lease.jump()   # off at the top
