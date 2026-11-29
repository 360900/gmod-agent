"""The legs of a `move` intent: drive to a place, or keep near someone, with exact feedback.

The model needs over a second per turn, far too slow to walk well; it says where (an entity of
the world model or a world point) and this drives there, every brain tick (30 per second):

- route: a path over the map's walkable areas (world/mapnav), planned around walls, lava and
  other hurt volumes, deadly drops and water, with an action on each step: walk, crouch, swim,
  door, jump or crouch-jump, drop, ladder, teleport. Replanned when the target moves, when we
  stray from it, after learning an obstacle, and every few seconds.
- legs: pure pursuit of a point a little ahead on the route; the brain picks the keys relative
  to the view, so the legs keep the course whatever the eyes do.
- eyes: the driver asks for them with its own low-priority look intent (toward the route, with
  an occasional glance aside). Anything more important that wants the eyes (the model, a fight)
  simply wins; the legs keep going.
- actions: doors get a short "use" intent (look at the door, E) when we reach them and stop
  moving; jumps and crouch-jumps go off at the edge facing the landing; ladders are climbed
  looking up or down; water is swum with jump held.
- safety: every tick a probe along the actual direction of travel checks the map for drops,
  open air and hurt volumes ahead; anything the route doesn't expect stops the legs and marks
  the spot. That guard doesn't trust the plan: plans can be wrong, the map can't.
- stuck: the position stops changing while the legs push: a crouch-jump, then the spot is marked
  blocked and the route replanned, then a step back; then it gives up and says so.

Without the exact position or a map, a simpler drive steers toward the target's direction with
the depth reading (nav.choose) and presses E when something is right in front.
"""

from __future__ import annotations

import logging
import math
import random

from .brain import Out, P, T

log = logging.getLogger(__name__)

LOOKAHEAD = 56.0         # units ahead on the route that the legs aim for
REACHED = 22.0
ARRIVE = 28.0
OFF_ROUTE = 72.0
STUCK_SPEED = 30.0
STUCK_AFTER = 0.6
DOOR_RANGE = 80.0
MAX_TRIES = 6
LINKS = ("jump", "gapjump", "drop", "ladder", "teleport", "door")


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def heading(a, b) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def dist2(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


class RouteDriver:
    def __init__(self, game, it):
        self.game = game
        self.it = it
        self.route: list = []
        self.i = 1
        self.goal = None
        self.planned_at = -1e9
        self.replan = True
        self.tries = 0
        self.stuck_since = 0.0
        self.busy_until = 0.0
        self.door_tries: dict = {}
        self.door_intent = None
        self.eyes = None
        self.glance = (0.0, 0.0)
        self.next_glance = 0.0
        self.travelled = 0.0
        self.last_feet = None
        self.started = None
        self.stuck_at = None        # (feet, travelled) at the last stuck
        self.lost_since = 0.0
        self.jump_check = None      # (from, to, z before) of a planned jump, checked on landing
        self.door_wait: dict = {}   # door id -> when E was pressed
        self.ladder_top = 0.0       # when we reached a ladder's top (getting off)

    def close(self) -> None:
        brain = self.game.brain
        for child in (self.eyes, self.door_intent):
            if child is not None and child.live:
                brain.finish(child, "cancelled: the move ended")

    # the eyes ---------------------------------------------------------------------------------
    def _look(self, brain, point) -> None:
        """Keep a low-priority look at `point` (eye height added by the look controller)."""
        if self.eyes is None or not self.eyes.live:
            self.eyes = brain.add("look", T.GAZE, P.NAV, f"route{self.it.id}", {"point": point, "dz": 56.0},
                                  why="look where I walk", supersede=False)
        self.eyes.target["point"] = point

    # one tick ---------------------------------------------------------------------------------
    def step(self, brain, it, ctx) -> Out:
        g = self.game
        now = ctx.now
        nav = g.maps.nav if getattr(g, "maps", None) else None
        if self.started is None:
            self.started = now
        if ctx.pose is None or nav is None or ctx.view_yaw is None:
            if nav is None:
                return self._without_map(brain, it, ctx)
            # the position or the map is missing for a moment (a message over the numbers, the
            # map still loading): hold still and wait, don't give up at once
            self.lost_since = self.lost_since or ctx.now
            if ctx.now - self.lost_since > (20.0 if nav is None else 2.5):
                brain.finish(it, "failed: lost my position (cl_showpos/-condebug) or the map; stopped")
            return Out()
        self.lost_since = 0.0
        pose = ctx.pose
        feet = pose.feet
        if self.last_feet is not None:
            self.travelled += dist2(self.last_feet, feet)
        self.last_feet = feet
        target = self._target(ctx, it)
        if target is None:
            e = ctx.world.get(it.target["entity"]) if "entity" in it.target else None
            if e is not None and e.box is not None and ctx.now - e.box_t < 3.0:
                return self._without_map(brain, it, ctx)   # seen but not placed on the map: go by sight
            brain.finish(it, "failed: lost track of the target")
            return Out()
        near = it.args.get("near", ARRIVE)
        follow = it.args.get("follow", False)
        if self.goal is None or dist2(self.goal, target) > (48 if follow else 8):
            self.goal, self.replan = target, True
        d_goal = dist2(feet, self.goal)
        if d_goal < near and abs(feet[2] - self.goal[2]) < 48:
            if follow and self._gone(ctx, it):
                brain.finish(it, "failed: went to where they were last seen; they're gone from there")
                return Out()
            if follow:
                self._look(brain, self.goal)
                return Out()   # keep near: stand while close enough
            brain.finish(it, f"done: arrived ({self.travelled * 0.0254:.0f} m in {now - self.started:.0f} s)")
            return Out()
        if self.replan or not self.route or now - self.planned_at > 4.0:
            if not self._plan(brain, it, nav, feet, now):
                return Out()
        wp = self._advance(feet)
        if wp is None:
            if follow:
                return Out()
            brain.finish(it, f"done: arrived near it ({self.travelled * 0.0254:.0f} m)")
            return Out()
        if self._off_route(feet) > OFF_ROUTE and now - self.planned_at > 0.5:
            self.replan = True
        return self._drive(brain, it, ctx, nav, wp)

    def _target(self, ctx, it):
        t = it.target
        if "entity" in t:
            e = ctx.world.get(t["entity"])
            if e is None or e.pos is None:
                return None
            # out of sight: head for where they were last seen (a player would), and give up only
            # once there without seeing them (see _gone)
            return e.pos
        if "abs" in t and "point" not in t:
            # a direction (`move dir 30`): a spot that far that way on the map
            pose = ctx.pose
            off = ctx.game.pose.yaw_offset
            if pose is None or off is None:
                return None
            yaw = math.radians(off - t["abs"][0])
            d = it.args.get("dist", 400.0)
            nav = ctx.game.maps.nav
            p = nav.nearest_walkable((pose.feet[0] + math.cos(yaw) * d, pose.feet[1] + math.sin(yaw) * d,
                                      pose.feet[2]), 256.0)
            if p is None:
                return None
            t["point"] = tuple(float(v) for v in p)
        return t.get("point")

    @staticmethod
    def _gone(ctx, it) -> bool:
        e = ctx.world.get(it.target.get("entity")) if "entity" in it.target else None
        return e is None or ctx.now - e.seen > 4.0

    # planning ---------------------------------------------------------------------------------
    def _plan(self, brain, it, nav, feet, now) -> bool:
        if it.args.get("escape"):
            # out of a hurt zone: the map picked a point reachable in a straight line
            self.route = [{"p": list(feet), "action": "start"}, {"p": list(self.goal), "action": "walk"}]
            self.i, self.planned_at, self.replan = 1, now, False
            return True
        res = nav.path(feet, self.goal)
        self.planned_at, self.replan = now, False
        if not res or not res.get("ok") or len(res["waypoints"]) < 2:
            near = nav.nearest_walkable(self.goal, 256.0)
            if near is not None and dist2(near, self.goal) > 8:
                self.goal = tuple(float(v) for v in near)
                res = nav.path(feet, self.goal)
            if not res or not res.get("ok") or len(res["waypoints"]) < 2:
                brain.finish(it, "failed: no way there on the map; pick another target")
                return False
        self.route, self.i = res["waypoints"], 1
        return True

    def _advance(self, feet):
        route = self.route
        while self.i < len(route):
            wp = route[self.i]
            p = wp["p"]
            if wp["action"] in LINKS:
                if dist2(feet, p) < REACHED and abs(feet[2] - p[2]) < 24:
                    if wp["action"] == "door" and wp.get("door") is not None:
                        nav = self.game.maps.nav if self.game.maps else None
                        if nav is not None and wp.get("door") in self.door_wait:
                            nav.set_door(wp["door"], "open")   # through it: open, for the next plans
                    self.i += 1
                    continue
                return wp
            if dist2(feet, p) < REACHED and abs(feet[2] - p[2]) < 40:
                self.i += 1
                continue
            # overshot it along the route (moving fast past a corner): it's behind us now
            a = route[self.i - 1]["p"]
            vx, vy = p[0] - a[0], p[1] - a[1]
            L2 = vx * vx + vy * vy
            if L2 > 1 and dist2(feet, p) < 48 and abs(feet[2] - p[2]) < 40 \
                    and ((feet[0] - a[0]) * vx + (feet[1] - a[1]) * vy) / L2 >= 1.0:
                self.i += 1
                continue
            return wp
        return None

    def _off_route(self, feet) -> float:
        if self.i < 1 or self.i >= len(self.route):
            return 0.0
        a, b = self.route[self.i - 1]["p"], self.route[self.i]["p"]
        if self.route[self.i]["action"] in LINKS:
            return 0.0
        vx, vy = b[0] - a[0], b[1] - a[1]
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 < 1 else max(0.0, min(1.0, ((feet[0] - a[0]) * vx + (feet[1] - a[1]) * vy) / L2))
        return math.hypot(feet[0] - (a[0] + t * vx), feet[1] - (a[1] + t * vy))

    def _aim_point(self, feet, wp):
        if wp["action"] not in ("walk", "crouch", "swim", "start"):
            return wp.get("from") or wp["p"]
        left, pos, k = LOOKAHEAD, feet, self.i
        prev_dir = None
        while k < len(self.route):
            nxt = self.route[k]
            if nxt["action"] not in ("walk", "crouch", "swim", "start"):
                return nxt.get("from") or nxt["p"]
            d = dist2(pos, nxt["p"])
            if d < 1e-3:
                k += 1
                continue
            direction = heading(pos, nxt["p"])
            if prev_dir is not None and abs(wrap(direction - prev_dir)) > 35:
                return pos   # a sharp corner: go round it, don't cut it (walls and props hide there)
            if d >= left:
                f = left / d
                return (pos[0] + (nxt["p"][0] - pos[0]) * f, pos[1] + (nxt["p"][1] - pos[1]) * f, nxt["p"][2])
            left -= d
            pos, prev_dir = nxt["p"], direction
            k += 1
        return self.route[-1]["p"]

    # driving ----------------------------------------------------------------------------------
    def _drive(self, brain, it, ctx, nav, wp) -> Out:
        now, pose = ctx.now, ctx.pose
        feet = pose.feet
        act = wp["action"]
        aim = self._aim_point(feet, wp)
        move_yaw = heading(feet, aim)
        if now < self.busy_until:      # a door opening, a jump in the air
            return Out(crouch=act == "crouch")
        if self.jump_check is not None and self._jump_failed(nav, feet, now):
            return Out()
        if act in ("jump", "gapjump"):
            o = self._jump(brain, ctx, feet, wp)
            if o is not None:
                return o
        if act == "door":
            o = self._door(brain, it, ctx, nav, wp)
            if o is not None:
                return o
        if act == "ladder":
            return self._ladder(brain, ctx, feet, wp)

        # the eyes (if nobody more important has them): toward the route, a glance aside now and then
        look_yaw = move_yaw
        if self.glance[1] > now:
            look_yaw = wrap(move_yaw + self.glance[0])
        elif now >= self.next_glance and act == "walk" and dist2(feet, self.goal) > 300:
            self.glance = (random.choice((-1.0, 1.0)) * random.uniform(30.0, 50.0), now + random.uniform(0.5, 0.8))
            self.next_glance = now + random.uniform(2.5, 4.5)
        far = 200.0
        self._look(brain, (feet[0] + math.cos(math.radians(look_yaw)) * far,
                           feet[1] + math.sin(math.radians(look_yaw)) * far, feet[2] - 6))

        # the legs: the keys only walk 8 directions relative to the view; the brain alternates
        # the two nearest to move_yaw. Both must be safe, else only the safe one is used.
        if not self._safe(brain, it, ctx, nav, move_yaw, act, quiet=True):
            # the shortcut toward the lookahead point grazes danger (narrow ledges beside lava):
            # the route itself was planned safe, so follow it exactly to its next corner
            exact = heading(feet, wp["p"])
            if dist2(feet, wp["p"]) > 4 and self._safe(brain, it, ctx, nav, exact, act, quiet=True):
                move_yaw = exact
            elif not self._safe(brain, it, ctx, nav, move_yaw, act):
                return Out()
        avoid = []
        rel = -wrap(move_yaw - ctx.view_yaw)
        for k in (math.floor(rel / 45.0) * 45.0, math.floor(rel / 45.0) * 45.0 + 45.0):
            if abs(wrap(k - rel)) > 1.0 and not self._safe(brain, it, ctx, nav, wrap(ctx.view_yaw - k), act, quiet=True):
                avoid.append(wrap(k))
        unstick = self._stuck(brain, it, ctx, nav, move_yaw, act)
        if unstick is not None:
            return unstick
        return Out(travel=move_yaw, crouch=act == "crouch", hold_jump=act == "swim", avoid=tuple(avoid))

    def _safe(self, brain, it, ctx, nav, travel, act, quiet: bool = False) -> bool:
        pose = ctx.pose
        reach = max(28.0, min(96.0, pose.hspeed() * 0.3 + 24.0))
        pr = nav.probe(pose.feet, travel, reach)
        reason = pr.get("reason")
        if reason in (None, "wall", "off-mesh"):
            return True
        if reason == "hazard" and it.args.get("escape"):
            return True   # walking out of the lava we stand in: through hurt ground is the way out
        if reason == "drop" and not pr.get("lethal") and (act == "drop" or (pr.get("drop") or 0) < 64):
            return True
        if quiet:
            return False
        ahead = (pose.feet[0] + math.cos(math.radians(travel)) * (pr["safe_dist"] + 16),
                 pose.feet[1] + math.sin(math.radians(travel)) * (pr["safe_dist"] + 16), pose.feet[2])
        what = {"hazard": "a hurt zone (lava, fire, a trap)", "void": "open air", "drop": "a deadly drop"}.get(
            reason, reason)
        if act not in ("drop", "jump", "gapjump"):
            nav.block(ahead, 20.0, ttl=20.0)
            self.replan = True
        self.game.events.add("instinct", f"move: stopped before {what} ahead, finding another way")
        return False

    def _stuck(self, brain, it, ctx, nav, travel, act) -> Out | None:
        now, pose = ctx.now, ctx.pose
        if act == "swim" or pose.hspeed() > STUCK_SPEED:
            self.stuck_since = 0.0
            return None
        if not self.stuck_since:
            self.stuck_since = now
            return None
        if now - self.stuck_since < STUCK_AFTER:
            return None
        self.stuck_since = 0.0
        if self.stuck_at is not None and self.travelled - self.stuck_at[1] > 96:
            self.tries = 0          # we got somewhere since the last time: a new obstacle
        self.tries += 1
        near_last = self.stuck_at is not None and dist2(self.stuck_at[0], pose.feet) < 48
        self.stuck_at = (pose.feet, self.travelled)
        if self.tries > MAX_TRIES:
            brain.finish(it, "failed: stuck; look and pick another way")
            return Out()
        if self.tries == 1 and not self.game.fighting():
            self.busy_until = now + 0.8
            self.game.events.add("instinct", "move: stuck, jumping")
            return Out(travel=travel, jump="crouch")
        # stuck again at the same spot: the obstacle is wider than we thought
        radius = 22.0 + (14.0 * (self.tries - 2) if near_last else 0.0)
        ahead = (pose.feet[0] + math.cos(math.radians(travel)) * (16 + radius),
                 pose.feet[1] + math.sin(math.radians(travel)) * (16 + radius), pose.feet[2])
        nav.block(ahead, radius, ttl=25.0)
        self.replan = True
        self.game.events.add("instinct", "move: stuck, marked the obstacle and took another way")

    def _jump(self, brain, ctx, feet, wp) -> Out | None:
        src, dst = wp.get("from") or feet, wp["p"]
        if dist2(feet, src) > 20 and dist2(feet, dst) > dist2(src, dst) - 8:
            return None
        want = heading(src, dst)
        view = ctx.view_yaw
        self._look(brain, (dst[0], dst[1], dst[2]))
        if abs(wrap(want - view)) > 30:
            return Out()        # wait for the view to face the landing (keys need a direction)
        self.busy_until = ctx.now + 0.8
        crouch = wp.get("crouch_jump") or (dst[2] - src[2]) > 18
        self.jump_check = (tuple(src), tuple(dst), feet[2])
        return Out(travel=want, jump="crouch" if crouch else "plain")

    def _jump_failed(self, nav, feet, now) -> bool:
        """After a planned jump: did we get up (or across)? If not, that ledge is too high for
        us here: mark it and plan another way. Coming down lower is no failure."""
        src, dst, z0 = self.jump_check
        self.jump_check = None
        up = dst[2] - src[2]
        if feet[2] < z0 - 18 or dist2(feet, dst) < REACHED + 8 or (up > 4 and feet[2] > z0 + up - 12):
            return False
        if dist2(feet, src) > 48:
            return False   # went somewhere else entirely
        nav.block(((src[0] + dst[0]) / 2, (src[1] + dst[1]) / 2, dst[2]), 24.0, ttl=60.0)
        self.replan = True
        self.game.events.add("instinct", f"move: the jump up there didn't make it (needs {up:.0f} units): "
                                         "too high from here, going another way")
        return True

    def _door(self, brain, it, ctx, nav, wp) -> Out | None:
        feet = ctx.pose.feet
        center = wp.get("door_center") or wp["p"]
        d = dist2(feet, center)
        if d > DOOR_RANGE:
            return None
        di = self.door_intent
        if di is not None and di.live:
            return Out()        # the use intent is looking at the door and pressing E
        door = wp.get("door")
        pressed = self.door_wait.get(door)
        if pressed is not None and ctx.now - pressed < 2.5:
            # E was pressed: walk through. Only stuck there again means it didn't open (pressing
            # E on an open door would close it)
            if ctx.now - pressed > 1.0 and ctx.pose.hspeed() < STUCK_SPEED and self.stuck_since \
                    and ctx.now - self.stuck_since > 0.5:
                self.door_wait.pop(door, None)
            return Out(travel=heading(feet, wp["p"]))
        tries = self.door_tries.get(door, 0)
        if tries >= 3:
            nav.set_door(door, "locked")
            self.replan = True
            self.game.events.add("instinct", "move: a door didn't open (locked, or a button opens it); going around")
            return Out()
        self.door_tries[door] = tries + 1
        self.door_wait[door] = ctx.now
        view = ctx.view_yaw
        if view is not None and abs(wrap(heading(feet, center) - view)) < 25 and abs(ctx.game.input.pitch) < 30:
            # walking up to it and it's in front: E on the way, like a player, no stop to aim
            if tries == 0:
                self.game.events.add("instinct", "move: opening a door (E)")
            return Out(travel=heading(feet, wp["p"]), taps=("e",))
        # off to the side: a moment of the eyes even if the model is looking somewhere
        self.door_intent = brain.add("use", T.GAZE | T.HANDS, P.MODEL + 1, f"route{it.id}",
                                     {"point": tuple(center), "dz": 40.0}, why="open the door",
                                     supersede=False, ttl=1.2)
        if tries == 0:
            self.game.events.add("instinct", "move: opening a door (E)")
        return Out()

    def _ladder(self, brain, ctx, feet, wp) -> Out:
        src, dst = wp.get("from") or feet, wp["p"]
        up = dst[2] > src[2]
        if dist2(feet, src) > 28 and abs(feet[2] - src[2]) < 24:
            want = heading(feet, src)
            self._look(brain, (src[0], src[1], src[2]))
        else:
            want = heading(src, dst) if dist2(src, dst) > 8 else heading(feet, dst)
            # look well up (or down) the ladder: forward then climbs
            self._look(brain, (feet[0] + math.cos(math.radians(want)) * 40,
                               feet[1] + math.sin(math.radians(want)) * 40,
                               feet[2] + (64 + 60 if up else 64 - 120) - 56))
        o = Out(travel=want)
        if up and feet[2] >= dst[2] - 24:
            # at the top: walk on first; still there after a moment: a crouch jump; then E
            # (some ladders only let go that way)
            if not self.ladder_top:
                self.ladder_top, self.ladder_stage = ctx.now, 0
            wait = ctx.now - self.ladder_top
            if wait >= 0.6 and self.ladder_stage == 0:
                o.jump, self.ladder_stage = "crouch", 1
            elif wait >= 1.3 and self.ladder_stage == 1:
                o.taps, self.ladder_stage = ("e",), 2
            elif wait > 2.5:
                self.ladder_top = 0.0
        else:
            self.ladder_top = 0.0
        return o

    # without the exact position or a map -------------------------------------------------------
    def _without_map(self, brain, it, ctx) -> Out:
        """Steer toward the target direction with the depth reading. The direction is absolute
        (the daemon's own yaw bookkeeping), so it holds while we turn."""
        g = self.game
        t = it.target
        goal_yaw_total, near = self._blind_heading(ctx, it)
        if goal_yaw_total is None:
            if ctx.now - self.started > 3.0:
                brain.finish(it, "failed: can't tell which way that is (out of sight, no map yet)")
            return Out()
        if near:
            if it.args.get("follow"):
                return Out()      # close to them: stand and keep near
            brain.finish(it, "done: arrived (by sight)")
            return Out()
        rel = wrap(goal_yaw_total - g.yaw_total)       # + = right of the view
        if "abs" in t and ctx.now - self.started > it.args.get("blind_s", 8.0):
            brain.finish(it, "done: walked that way (no map to know exactly where it ends)")
            return Out()
        heading_rel = rel
        depth = getattr(g, "depth", None)
        cols = depth.columns() if depth else None
        if cols is not None:
            from .depth import NEAR, WALL
            from .nav import choose

            closeness, yaws, t_frame = cols
            turned = sum(y for when, y, _ in list(g.turn_log) if when > t_frame)
            h, clear = choose(closeness, yaws - turned, rel, NEAR, WALL)
            if h is None:
                if not self.door_tries.get("blind"):
                    self.door_tries["blind"] = 1
                    return Out(taps=("e",))
                brain.finish(it, "failed: blocked ahead; look and pick another way")
                return Out()
            heading_rel = h
        self._look_abs(brain, g.yaw_total + heading_rel)
        if abs(heading_rel) > 35:
            return Out()
        return Out(keys=("w",))

    def _blind_heading(self, ctx, it) -> tuple[float | None, bool]:
        """Without the map: which way the target is, in the daemon's own heading (yaw_total), and
        whether we're already close. A player from their screen box (seen recently) and its size,
        a point from our exact position, a direction as given."""
        g = self.game
        t = it.target
        if "abs" in t:
            return t["abs"][0], False
        if "entity" in t:
            e = ctx.world.get(t["entity"])
            if e is not None and e.box is not None and ctx.now - e.box_t < 3.0:
                from .view import Projection

                W, H = g.capture.width or 2560, g.capture.height or 1440
                proj = Projection(g.fov, W, H)
                b = e.box
                ty, _ = proj.pixel_to_turn((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, e.pitch_at_box)
                dist = proj.focal * 72.0 / max(1.0, b[3] - b[1])   # a player is 72 u tall
                return e.yaw_total_at_box + ty, dist < it.args.get("near", 110.0)
            if e is None or e.pos is None or ctx.pose is None:
                return None, False
            point = e.pos
        elif "point" in t and ctx.pose is not None:
            point = t["point"]
        else:
            return None, False
        off = g.pose.yaw_offset
        if off is None:
            return None, False
        feet = ctx.pose.feet
        world = math.degrees(math.atan2(point[1] - feet[1], point[0] - feet[0]))
        return off - world, dist2(feet, point) < it.args.get("near", ARRIVE)   # yaw_total = offset - world yaw

    def _look_abs(self, brain, yaw_total: float) -> None:
        g = self.game
        if self.eyes is None or not self.eyes.live:
            self.eyes = brain.add("look", T.GAZE, P.NAV, f"route{self.it.id}", {"abs": (yaw_total, g.input.pitch)},
                                  why="look where I walk", supersede=False)
        self.eyes.target["abs"] = (yaw_total, max(-10.0, min(5.0, g.input.pitch)))
