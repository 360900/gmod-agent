"""Fast reactions, as intents like everything else: hurt, shot at, walking into lava.

The reflexes don't touch keys or the mouse themselves; they add intents with a high priority
and let the brain do the rest, so a reflex and whatever the models asked for compose: the shot-at
reflex turns the view and fires while the model's `follow` keeps the legs going; the survival
guard takes the legs for a moment and the route resumes on its own.

- defend: hurt by a player (a gunshot right before the hit, or a knife/crowbar/silenced gun
  heard): stand still, turn toward it (and behind, since stereo can't tell front from back),
  and when exactly one player is there, aim and fire at that player, guarded every tick like
  any trigger (only while that player is under the crosshair). Several players there: hold
  fire and remember them; the next shot's direction picks one. Hurt by something unexplained:
  only look, never fire.
- survival: the legs carry us toward a hurt volume, open air or a deadly drop: stop and step
  back; standing in a hurt volume: walk out the shortest way the map knows.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from .brain import P, T, fire_guard

log = logging.getLogger(__name__)

DEFEND_S = 2.5          # how long return fire lasts after the last hit
LOOK_OFF = 18.0         # degrees from the crosshair a shooter may stand after we face the shots
SUSPECT_S = 6.0
PICK_WITHIN = 10.0
PICK_MARGIN = 8.0
MOVE_ANGLE = {("w",): 0.0, ("d", "w"): 45.0, ("d",): 90.0, ("d", "s"): 135.0, ("s",): 180.0,
              ("a", "s"): -135.0, ("a",): -90.0, ("a", "w"): -45.0}


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class Reflexes:
    def __init__(self, game):
        self.game = game
        self._busy = threading.Lock()
        self.suspects: tuple[float, list[str]] | None = None
        self.fight = None              # the fire intent of a running defence
        self.fight_look = None         # and its aim
        self._last_stop = 0.0
        self._escaping = threading.Lock()

    # being hurt -------------------------------------------------------------------------------------
    def defend(self, bearing: float, kind: str = "shot") -> None:
        """Hurt by a player from `bearing` (+ right of the view), or by something unexplained."""
        f = self.fight
        if f is not None and f.live and kind == "shot":
            # still fighting back: keep at it, aim and trigger both
            for it in (f, self.fight_look):
                if it is not None and it.live:
                    it.until = max(it.until, time.monotonic() + DEFEND_S)
            return
        if not self._busy.acquire(blocking=False):
            return
        threading.Thread(target=self._defend, args=(bearing, kind), daemon=True, name="defend").start()

    def _defend(self, bearing: float, kind: str) -> None:
        from .audio import bearing_text, mirror_behind

        g = self.game
        brain = g.brain
        what = {"shot": "the shots", "attacked": "the attacker", "unknown": "what hurt me"}.get(kind, "it")
        try:
            if kind != "unknown":
                brain.add("keys", T.LEGS, P.COMBAT, "reflex", args={"keys": [], "timed": True}, ttl=0.5,
                          why="stand still to aim")
            sus = self.suspects
            if kind == "shot" and sus is not None and time.monotonic() - sus[0] < SUSPECT_S:
                if self._pick(bearing, sus[1], bearing_text(bearing)):
                    return
            turns = [bearing] if kind == "unknown" else [bearing, mirror_behind(bearing) - bearing]
            # the two readings of a stereo bearing, as world headings fixed now (Source yaw grows left)
            v0 = g.pose.world_yaw() if g.pose is not None and g.pose.current(1.0) is not None else None
            readings = None if v0 is None else (wrap(v0 - bearing), wrap(v0 - mirror_behind(bearing)))
            for i, turn in enumerate(turns):
                look = brain.add("look", T.GAZE, P.COMBAT, "reflex", {"rel": (turn, 0.0)}, {"once": True, "combat": True},
                                 why=f"face {what}", ttl=1.2)
                end = time.monotonic() + 1.2
                while look.live and time.monotonic() < end:
                    time.sleep(0.02)
                time.sleep(0.12)   # a fresh frame through perception
                people = self._near_crosshair(LOOK_OFF)
                if kind == "attacked":   # a blade: only someone right next to us
                    h = g.capture.height or 1440
                    people = [e for e in people if e.box[3] - e.box[1] > 0.45 * h]
                if (len(people) == 1 and kind in ("shot", "attacked") and readings is not None
                        and (behind := self._seen_toward(readings[1 - i]))):
                    # stereo can't tell front from back, and someone was seen there just now
                    g.events.add("instinct", f"hurt from {bearing_text(bearing)}: {people[0].label()} in front, but "
                                             f"{', '.join(e.label() for e in behind)} behind could be the one: holding fire")
                    self.suspects = (time.monotonic(), [people[0].id] + [e.id for e in behind])
                    return
                if len(people) == 1 and kind in ("shot", "attacked"):
                    e = people[0]
                    g.world.note(e.id, "shot at me" if kind == "shot" else "attacked me")
                    self._fire_at(e, f"turned to {what} ({bearing_text(bearing)}" + (", from behind" if i else "") + ")")
                    return
                if len(people) == 1:
                    g.events.add("instinct", f"turned to {what}: {people[0].label()} is there, NOT shooting (no "
                                             "gunshot or blade heard: be sure before you attack)")
                    return
                if len(people) > 1:
                    if kind == "shot":
                        self.suspects = (time.monotonic(), [e.id for e in people])
                    g.events.add("instinct", f"hurt from {bearing_text(bearing)}: {', '.join(e.label() for e in people)} "
                                             "there, holding fire (can't tell who; if they shoot again I'll go for the one "
                                             "in the line of fire)")
                    return
            g.events.add("instinct", f"turned to {what} ({bearing_text(bearing)}): nobody in sight"
                         + ("; take cover (`cover`)" if kind != "unknown" else ""))
        except Exception:
            log.exception("defend")
        finally:
            self._busy.release()

    def _seen_toward(self, other: float) -> list:
        """Players seen in the last 3 s near world heading `other` (the other reading of a stereo
        bearing): if any, the one in front may not be the shooter."""
        g = self.game
        pose = g.pose.current(1.0) if g.pose is not None else None
        if pose is None:
            return []
        now = time.monotonic()
        out = []
        for e in g.world.players():
            if e.pos is None or now - e.seen > 3.0:
                continue
            yaw = math.degrees(math.atan2(e.pos[1] - pose.feet[1], e.pos[0] - pose.feet[0]))
            if abs(wrap(yaw - other)) < 30 and math.dist(e.pos[:2], pose.feet[:2]) > 48:
                out.append(e)
        return out

    def _near_crosshair(self, limit: float) -> list:
        g = self.game
        from .view import Projection

        W, H = g.capture.width or 2560, g.capture.height or 1440
        proj = Projection(g.fov, W, H)
        now = time.monotonic()
        out = []
        for e in g.world.players():
            if not e.fresh(now, 0.3):
                continue
            yaw, _ = proj.pixel_to_turn((e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2)
            yaw -= g.yaw_total - e.yaw_total_at_box
            if abs(yaw) <= limit:
                out.append(e)
        return out

    def _pick(self, bearing: float, ids: list[str], where: str) -> bool:
        """Shot again while several players stood where the shots came from: we face them now,
        so the new shot's direction is sharp. Fire at the one it points to, if clearly one."""
        g = self.game
        ranked = []
        for e in self._near_crosshair(30.0):
            if e.id not in ids:
                continue
            from .view import Projection

            proj = Projection(g.fov, g.capture.width or 2560, g.capture.height or 1440)
            yaw, _ = proj.pixel_to_turn((e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2)
            ranked.append((abs(yaw - bearing), e))
        ranked.sort(key=lambda r: r[0])
        if ranked and ranked[0][0] <= PICK_WITHIN and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= PICK_MARGIN):
            self.suspects = None
            e = ranked[0][1]
            g.world.note(e.id, "shot at me")
            self._fire_at(e, f"shot again from {where}: that's the player in the line of fire")
            return True
        g.events.add("instinct", f"shot again from {where}: still can't tell which player, holding fire")
        self.suspects = (time.monotonic(), ids)
        return True

    def _fire_at(self, e, why: str) -> None:
        g = self.game
        brain = g.brain
        tgt = {"entity": e.id, "ref": e.label()}
        self.fight_look = brain.add("look", T.GAZE, P.COMBAT, "reflex", tgt, {"combat": True}, why=f"aim at {e.label()}",
                                    ttl=DEFEND_S)
        self.fight = brain.add("fire", T.TRIGGER, P.COMBAT, "reflex", tgt, {"every": 0.0, "timed": True},
                               why=f"fire back at {e.label()}", ttl=DEFEND_S, guard=fire_guard)
        if g.interact is not None and e.pos is not None:
            g.interact.note_attacker((e.pos[0], e.pos[1], e.pos[2] + 64))
        g.events.add("instinct", f"under attack: {why}, firing back at {e.label()} (#{self.fight.id})")

    def step_back(self, why: str) -> None:
        """Hurt while walking without any sign of a player: back off what we walked into."""
        g = self.game
        g.brain.add("keys", T.LEGS, P.SURVIVAL, "survival", args={"keys": ["s"], "timed": True}, ttl=0.5, why=why)

    # the survival guard ---------------------------------------------------------------------------
    def on_pose(self, pose) -> None:
        """Every new position: about to walk into something deadly? Standing in lava?"""
        g = self.game
        nav = g.maps.nav if getattr(g, "maps", None) else None
        if nav is None or not g.input_allowed() or not g.model_playing() or g.body.dead:
            return
        if nav.environment_at(pose.feet) == "hazard":   # visible hazards only (lava, fire), no traps
            self.escape("standing in a hurt zone")
            return
        legs = g.brain.winners.get(T.LEGS)
        if legs is not None and legs.kind == "move" or legs is not None and legs.owner == "survival":
            return   # a route probes its own way; survival is already acting
        keys = tuple(sorted(k for k in ("w", "a", "s", "d") if g.input.code(k) in g.input.held))
        view = g.pose.world_yaw()
        rel = MOVE_ANGLE.get(keys)
        if not keys or view is None or rel is None:
            return
        travel = wrap(view - rel)
        speed = max(pose.hspeed(), 120.0)
        pr = nav.probe(pose.feet, travel, max(28.0, min(96.0, speed * 0.3 + 24.0)))
        reason = pr.get("reason")
        deadly = reason in ("hazard", "void") or (reason == "drop" and pr.get("lethal"))
        if not deadly or time.monotonic() - self._last_stop < 0.5:
            return
        self._last_stop = time.monotonic()
        back = {"w": "s", "s": "w", "a": "d", "d": "a"}
        what = {"hazard": "a hurt zone (lava, fire, a trap)", "void": "open air", "drop": "a deadly drop"}[reason]
        g.brain.add("keys", T.LEGS, P.SURVIVAL, "survival", args={"keys": [back[k] for k in keys], "timed": True},
                    ttl=0.25, why=f"don't walk into {what}")
        g.events.add("instinct", f"stopped: walking into {what}; stepped back")

    def escape(self, why: str) -> None:
        """Walk out of a hurt volume the shortest way the map knows."""
        if not self._escaping.acquire(blocking=False):
            return
        try:
            g = self.game
            nav = g.maps.nav if g.maps else None
            pose = g.pose.current(0.5)
            if nav is None or pose is None:
                return
            for it in g.brain.intents.values():
                if it.live and it.owner == "survival" and it.kind == "move":
                    return   # already on the way out
            out = nav.escape(pose.feet)
            if out is None:
                g.events.add("instinct", f"{why}, and no way out found on the map: jump and move!")
                return
            g.brain.add("move", T.LEGS, P.SURVIVAL, "survival", {"point": tuple(out)}, {"near": 16.0, "escape": True},
                        why=f"{why}: getting out", ttl=2.5)
            g.events.add("instinct", f"{why}: getting out the shortest way")
        finally:
            self._escaping.release()
