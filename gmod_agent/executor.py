"""The executor: turns each answer of the actor into the body's action, held until the next one.

It decides nothing. The actor's answer names where to walk, where to look, whom to shoot and which
key to press; the executor hands those to the brain (brain.py), which drives keys and mouse 30
times a second: human-like aim that follows a person's box, routes on the map that go around walls
and drops, a trigger that fires only while that very person is under the crosshair.

- look at a person: the gaze locks onto that person's tracked box and follows it.
- look at a spot: the spot becomes a world point (the map) or a fixed direction, so it holds while
  we move or get pushed.
- turn left / right / behind / up / down: one smooth turn, measured from the view of the frame
  the answer was decided on (answers are late: two that saw the same view mean one turn).
- go to a person or spot: a route on the map (navigator.py), else straight toward it. A person
  who is out of sight: to where they were last seen. A walk that fails is told to the actor.
- go forward / back / left / right: those keys until the next answer (with a short lifetime, so
  the legs stop if the actor stops answering).
- shoot a person: the eyes go to them at once; the trigger starts when the next answer names them
  too (a single look can be wrong, and this is someone's life), pulls for a moment, is renewed by
  every answer that says so, and is held back by the guard whenever someone else is under the
  crosshair.
- keys: tapped, the same key at most once a second; `use` that comes with a look target waits
  until the eyes are on it. Clicks in the game's windows are the planner's (planner._hands).
"""

from __future__ import annotations

import logging
import math
import time

from .brain import RATE, P, T, fire_guard
from .view import Projection

log = logging.getLogger(__name__)

OWNER = "actor"
KEYS_TTL = 1.2       # walking keys outlive one answer by a little
SHOOT_TTL = 0.7      # the trigger keeps going this long after the last answer that said shoot (two answers)
TAP_GAP = 1.0
AIMED = 2.5          # degrees off at most for "the eyes are on it"
STILL_S = 0.8     # a walk that has not moved for this long (two looks) is said so
GO_KEYS = {"forward": "w", "back": "s", "left": "a", "right": "d"}
TURNS = {"left": (-90.0, 0.0), "right": (90.0, 0.0), "behind": (180.0, 0.0), "up": (0.0, 30.0), "down": (0.0, -30.0)}
TAPS = {"use": "e", "reload": "r", "zoom": "mouse2", "drop": "q", **{f"slot{i}": str(i) for i in range(1, 7)}}


def eyes_on(ctx, it) -> str | None:
    """The guard of a press that came with a look target: not before the eyes are on it."""
    look = it.args["look"]
    return None if look.ok or look.live and look.state.get("off", 99.0) <= AIMED else "the eyes are not on it yet"


class Executor:
    def __init__(self, game):
        self.game = game
        self.legs: tuple | None = None       # (what, intent)
        self.gaze: tuple | None = None
        self.fire: tuple | None = None
        self.stance = None
        self.asked: str | None = None        # whom the answer before this one wanted shot
        self.way_asked = None      # the way the last look asked for (see _legs)
        self.moved = None          # (walk, where, since when) the body has not moved on it
        self.tapped: dict[str, float] = {}

    # helpers -----------------------------------------------------------------------------
    def _live(self, slot) -> bool:
        return slot is not None and slot[1].live

    def _frame_view(self, frame, frame_t: float):
        """Projection, pitch and daemon yaw at the moment the frame was taken."""
        g = self.game
        dy, dp = g.turned_since(frame_t)
        return Projection(g.fov, frame.width, frame.height), g.input.pitch - dp, g.input.yaw - dy, g.yaw_total - dy

    def _pixel(self, a: dict, frame) -> tuple[float, float] | None:
        try:
            x, y = (int(v) for v in a["point"].split(","))
        except (ValueError, AttributeError):
            return None
        return x / 1000 * frame.width, y / 1000 * frame.height

    def _world_hit(self, px, py, frame, frame_t, walkable: bool):
        """The map point under a pixel of that frame: where it hits (look) or the walkable spot
        there (go). None without the map or the exact position."""
        g = self.game
        nav = g.maps.nav if getattr(g, "maps", None) is not None else None
        pose = g.pose.at(frame_t) if getattr(g, "pose", None) is not None else None
        if nav is None or pose is None:
            return None
        try:
            if walkable:
                p = nav.goal_from_pixel(px, py, pose.eye, pose.yaw, pose.pitch, frame.width, frame.height, g.fov)
                return tuple(float(v) for v in p) if p is not None else None
            from .world import bsp

            o, d = bsp.pixel_ray(px, py, frame.width, frame.height, pose.eye, pose.yaw, pose.pitch, g.fov)
            hit = nav.raycast(o, d)
            return tuple(float(v) for v in hit["p"]) if hit is not None else None
        except Exception:
            log.debug("executor: map lookup failed", exc_info=True)
            return None

    def _keep(self, slot, what, ttl: float):
        """The same order again: let the running intent live on instead of starting over."""
        if self._live(slot) and slot[0] == what:
            slot[1].until = max(slot[1].until, time.monotonic() + ttl)
            return True
        return False

    # the answer --------------------------------------------------------------------------
    def apply(self, a: dict, ids: dict[str, str], frame, frame_t: float, ways=()) -> None:
        g = self.game
        if not g.driving():
            return
        brain = g.brain
        self._still()
        self._legs(a, ids, frame, frame_t, brain, ways)
        look = self._eyes(a, ids, frame, frame_t, brain)
        self._trigger(a, ids, brain)
        self._key(a, frame, brain, look)

    def rest(self) -> None:
        """Hands off: everything the actor ordered ends (a window of the game has the mouse and
        the planner works it; a held key or a turn beside its clicks would interfere)."""
        if any(x is not None for x in (self.legs, self.gaze, self.fire, self.stance)):
            self.game.brain.cancel("all", owner=OWNER, why="a window of the game is open")
        self.legs = self.gaze = self.fire = self.stance = self.asked = self.way_asked = self.moved = None

    def _still(self) -> None:
        """Since when the body has not moved on the walk the actor ordered (see still_text).
        Standing near someone in sight is not that: it is being with them."""
        g = self.game
        at, now = g.pose_tuple(), time.monotonic()
        it = self.legs[1] if self._live(self.legs) and self.legs[1].kind == "move" else None
        e = g.world.get(it.target.get("entity", "")) if it is not None else None
        if it is None or at is None or (e is not None and now - e.box_t < 3.0):
            self.moved = None
        elif self.moved is None or self.moved[0] is not it or math.dist(at[0], self.moved[1]) > 40:
            self.moved = (it, at[0], now)

    def still_text(self) -> str:
        """Said from the second look on which a walk does not move: the route driver can stand near
        a spot it cannot quite reach, and live the actor kept sending it there for 22 s. The fact
        is the body's to tell; what to do about it is the actor's to decide (measured on those
        looks: with this wording it goes there again in 15% of them, 100% without)."""
        if self.moved is None or not self.moved[0].live or time.monotonic() - self.moved[2] < STILL_S:
            return ""
        it, s = self.moved[0], time.monotonic() - self.moved[2]
        n = self.game.actor.numbers.get(it.target.get("entity"))
        if n is not None:
            return (f"THE PLAYER STANDS WHERE {n} WAS LAST SEEN ({s:.0f} seconds now) AND {n} IS NOT THERE. "
                    f"go = {n} does not work now. Go somewhere else (a way or a visible floor spot) or turn the eyes to look for "
                    "people (look = left, right or behind).")
        return (f"THE WALK IS NOT MOVING ({s:.0f} seconds now). That way does not work now. Go another way or turn "
                "the eyes (look = left, right or behind).")

    def _legs(self, a, ids, frame, frame_t, brain, ways=()) -> None:
        go = a["go"]
        if go == "stay":
            if self._live(self.legs):
                brain.finish(self.legs[1], "cancelled: stay")
            self.legs = self.way_asked = None
            return
        # a way by its letter; "forward" is the way ahead when there is one (the route driver steers
        # it around things and through doors, where the bare key walks into them)
        way = next((w for w in ways if w.label == go), None)
        if way is None and go == "forward":
            way = min((w for w in ways if abs(w.bearing) <= 45), key=lambda w: abs(w.bearing), default=None)
        if way is not None:
            what = ("way", way.region)
            on = self.legs[0] if self._live(self.legs) else None
            # It picks among the ways anew at every look, and not steadily (measured: the same one
            # again 41% of the time; live it swung between two, turning round each time). As with the
            # trigger: another way than the one being walked is taken when two looks in a row ask for it.
            if on is not None and on[0] == "way" and on != what and self.way_asked != what:
                self.way_asked = what
                self._keep(self.legs, on, 20)
                return
            self.way_asked = what
            if not self._keep(self.legs, what, 20):
                it = brain.add("move", T.LEGS, P.MODEL, OWNER, {"point": way.point, "label": f"way {way.label}", "way": way.region},
                               {"near": 40.0}, ttl=20, why=f"walk way {way.label}", on_end=self._walked)
                self.legs = (what, it)
            return
        self.way_asked = None
        if go in GO_KEYS:
            what = ("keys", go)
            if not self._keep(self.legs, what, KEYS_TTL):
                it = brain.add("keys", T.LEGS, P.MODEL, OWNER, args={"keys": [GO_KEYS[go]], "timed": True},
                               ttl=KEYS_TTL, why=f"walk {go}")
                self.legs = (what, it)
            return
        if go in ids:
            what = ("follow", ids[go])
            if not self._keep(self.legs, what, 20):
                it = brain.add("move", T.LEGS, P.MODEL, OWNER, {"entity": ids[go], "ref": ids[go]},
                               {"near": 120.0, "follow": True}, ttl=20, why=f"walk to {go}", on_end=self._walked)
                self.legs = (what, it)
            return
        px = self._pixel(a, frame) if go == "point" else None
        if px is None:
            return
        goal = self._world_hit(*px, frame, frame_t, walkable=True)
        if goal is not None:
            what = ("point", tuple(round(v / 32) for v in goal))
            if not self._keep(self.legs, what, 20):
                it = brain.add("move", T.LEGS, P.MODEL, OWNER, {"point": goal, "label": "a spot"}, {"near": 28.0},
                               ttl=20, why="walk to a spot", on_end=self._walked)
                self.legs = (what, it)
            return
        # no map: walk toward that direction for a moment, the next answer corrects it
        proj, pitch, yaw_in, _ = self._frame_view(frame, frame_t)
        dyaw, _ = proj.pixel_to_turn(*px, pitch)
        it = brain.add("keys", T.LEGS, P.MODEL, OWNER, args={"heading": yaw_in + dyaw, "timed": True},
                       ttl=KEYS_TTL, why="walk toward a spot")
        self.legs = (("heading",), it)

    def _walked(self, it) -> None:
        """A walk that could not be finished is the actor's to know (no way there, they are gone),
        and where it led is no place to go back to."""
        g = self.game
        if not it.status.startswith("failed") or "not moving" in it.status:     # legs that push: the body says so
            return
        e = g.world.get(it.target.get("entity", ""))
        if e is not None and ("gone from there" in it.status or "no way there" in it.status):
            e.missed = e.seen
        if "way" in it.target:
            g.ways.failed[it.target["way"]] = time.monotonic()
        if g.blocked is None or time.monotonic() - g.blocked[0] > 0.5:
            g.note_blocked(it.status.split(": ", 1)[1])

    def _eyes(self, a, ids, frame, frame_t, brain):
        """Returns the look this answer asked for (None: keep)."""
        look = a["look"]
        shooting = a["shoot"] in ids
        if shooting:
            look = a["shoot"]                 # the eyes follow whoever is being shot
        if look == "keep":
            return None
        if look in TURNS:
            # from the view of the frame it saw: answers decided on the same view ask for one turn, not one each
            _, pitch, _, yaw_total = self._frame_view(frame, frame_t)
            dyaw, dpitch = TURNS[look]
            target = {"abs": (yaw_total + dyaw, max(-89.0, min(89.0, pitch + dpitch))), "label": look}
            it = brain.add("look", T.GAZE, P.MODEL, OWNER, target, {"once": True}, ttl=2, why=f"turn {look}")
            self.gaze = (("turn", look), it)
            return it
        if look in ids:
            what = ("entity", ids[look], shooting)
            if not self._keep(self.gaze, what, 10):
                it = brain.add("look", T.GAZE, P.COMBAT if shooting else P.MODEL, OWNER,
                               {"entity": ids[look], "ref": ids[look]}, {"combat": shooting, "react": 0.0}, ttl=10,
                               why=f"look at {look}")     # no reaction pause: the model's answer was one already
                self.gaze = (what, it)
            return self.gaze[1]
        px = self._pixel(a, frame) if look == "point" else None
        if px is None:
            return None
        hit = self._world_hit(*px, frame, frame_t, walkable=False)
        if hit is not None:
            target = {"point": hit, "label": "a spot"}
        else:
            proj, pitch, _, yaw_total = self._frame_view(frame, frame_t)
            dyaw, dpitch = proj.pixel_to_turn(*px, pitch)
            target = {"abs": (yaw_total + dyaw, max(-89.0, min(89.0, pitch + dpitch))), "label": "a spot"}
        it = brain.add("look", T.GAZE, P.MODEL, OWNER, target, {}, ttl=10, why="look at a spot")
        self.gaze = (("spot",), it)
        return it

    def _trigger(self, a, ids, brain) -> None:
        who = ids.get(a["shoot"]) if self.game.cfg.shoot else None
        asked, self.asked = self.asked, who
        if who is None:
            return                            # the last one runs out by itself (one flickering answer won't stop it)
        what = ("fire", who)
        # Whom it may shoot is not its own to say, beyond shooting back: being hurt (the health went
        # down) it shoots back at once; anyone else only when the planner cleared them by name (KOS)
        # and that name is the one read off this player. Two looks that agreed were not enough: live
        # it read "aims gun at player" twice in a row off an innocent holding a gun, and killed him.
        e = self.game.world.get(who)
        kos = self.game.planner.cleared(e.name if e is not None else "")
        if not (self.game.being_shot() or kos):
            return
        if self._keep(self.fire, what, SHOOT_TTL):
            return
        it = brain.add("fire", T.TRIGGER, P.COMBAT, OWNER, {"entity": who, "ref": who},
                       {"every": 0.0, "timed": True, "kos": "" if self.game.being_shot() else kos},
                       ttl=SHOOT_TTL, guard=fire_guard, why=f"shoot {a['shoot']}", on_end=self._stopped)
        self.fire = (what, it)
        self.game.events.add("action", f"started shooting at {self._name(who)}")

    def _name(self, eid: str) -> str:
        e = self.game.world.get(eid)
        return e.name if e is not None and e.name else "a person whose name is not read yet"

    def _stopped(self, it) -> None:
        """The planner has to know whom the body shot, to answer for it in voice chat."""
        fired, held = it.state.get("acted", 0) / RATE, it.state.get("held_n", 0) / RATE
        self.game.events.add("action", f"stopped shooting at {self._name(it.target['entity'])}: the trigger was pulled "
                                       f"for {fired:.1f} s" + (f" and held back for {held:.1f} s" if held else ""))

    def _key(self, a, frame, brain, look) -> None:
        k = a["key"]
        g = self.game
        if k == "crouch":
            if not self._keep(self.stance, ("crouch",), 0.8):
                self.stance = (("crouch",), brain.add("stance", T.STANCE, P.MODEL, OWNER, args={"crouch": True},
                                                      ttl=0.8, why="crouch"))
            return
        if k in ("-", "") or time.monotonic() - self.tapped.get(k, -1e9) < TAP_GAP:
            return
        self.tapped[k] = time.monotonic()
        if k == "jump":
            brain.add("jump", T.HANDS, P.MODEL, OWNER, args={"crouch": True}, ttl=1, supersede=False, why="jump")
        elif k in TAPS:
            wait = k == "use" and look is not None    # E is for what the eyes were just sent to
            brain.add("tap", T.HANDS, P.MODEL, OWNER, args={"keys": [TAPS[k]], "look": look}, ttl=2 if wait else 1,
                      guard=eyes_on if wait else None, supersede=False, why=k)

