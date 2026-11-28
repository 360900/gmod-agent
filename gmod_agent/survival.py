"""The reflex that keeps us out of lava and off deadly ledges, whoever is walking.

The navigator checks its own route, but the legs are also moved by the model's `walk`, by
roaming and by the fight reflexes. This guard watches every new position: when the legs carry us
toward a hurt volume, open air or a deadly drop within the next ~0.3 s, it takes the legs at
survival priority, stops, and steps back. When we're already standing in a hurt volume (lava,
fire, a trap that just went off), it walks out the shortest way the map knows. It only acts
with a loaded map and only on what a player can see: hidden traps that haven't gone off are
ordinary floor to it.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from .executive import Ch, Prio

log = logging.getLogger(__name__)

MOVE_ANGLE = {("w",): 0.0, ("w", "d"): 45.0, ("d",): 90.0, ("s", "d"): 135.0, ("s",): 180.0,
              ("a", "s"): -135.0, ("a",): -90.0, ("a", "w"): -45.0}


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class SurvivalGuard:
    def __init__(self, game):
        self.game = game
        self._escaping = threading.Lock()
        self._last_stop = 0.0
        self.enabled = True

    def on_pose(self, pose) -> None:
        g = self.game
        maps = getattr(g, "maps", None)
        nav = maps.nav if maps else None
        if nav is None or not self.enabled or not g.input_allowed() or not g.model_playing() or g.body.dead:
            return
        if nav.environment_at(pose.feet) == "hazard":   # visible hazards only (lava, fire), no traps
            self.escape("standing in a hurt zone")
            return
        if g.exe.owner(Ch.LEGS) in ("goto", "survival"):
            return   # the map navigator probes its own route
        keys = tuple(sorted(k for k in g.body.walking()))
        if not keys:
            return
        view = g.pose.world_yaw()
        if view is None:
            return
        rel = MOVE_ANGLE.get(keys)
        if rel is None:
            return
        travel = wrap(view - rel)   # Source yaw grows to the left; key angles are + right
        speed = max(pose.hspeed(), 120.0)
        pr = nav.probe(pose.feet, travel, max(28.0, min(96.0, speed * 0.3 + 24.0)))
        reason = pr.get("reason")
        deadly = reason in ("hazard", "void") or (reason == "drop" and pr.get("lethal"))
        if not deadly or time.monotonic() - self._last_stop < 0.5:
            return
        lease = g.exe.acquire("survival", Prio.SURVIVAL, Ch.LEGS, ttl=0.4)
        if lease is None:
            return
        self._last_stop = time.monotonic()
        lease.stop_legs()
        back = {"w": "s", "s": "w", "a": "d", "d": "a"}
        lease.walk([back[k] for k in keys], 200)
        what = {"hazard": "a hurt zone (lava, fire, a trap)", "void": "open air", "drop": "a deadly drop"}[reason]
        g.events.add("instinct", f"stopped: walking into {what}; stepped back")

    def escape(self, why: str) -> None:
        """Walk out of a hurt volume the shortest way, in a thread (takes up to ~1.5 s)."""
        if not self._escaping.acquire(blocking=False):
            return
        threading.Thread(target=self._escape, args=(why,), daemon=True, name="escape").start()

    def _escape(self, why: str) -> None:
        g = self.game
        try:
            nav = g.maps.nav if g.maps else None
            pose = g.pose.current(0.5)
            if nav is None or pose is None:
                return
            out = nav.escape(pose.feet)
            if out is None:
                g.events.add("instinct", f"{why}, and no way out found on the map: jump and move!")
                return
            lease = g.exe.acquire("survival", Prio.SURVIVAL, Ch.LEGS | Ch.HANDS, ttl=2.0)
            if lease is None:
                return
            g.events.add("instinct", f"{why}: getting out the shortest way")
            deadline = time.monotonic() + 1.8
            jumped = False
            while time.monotonic() < deadline and lease.valid:
                pose = g.pose.current(0.5)
                view = g.pose.world_yaw()
                if pose is None or view is None:
                    break
                if nav.environment_at(pose.feet, hurting=True) != "hazard" and math.dist(pose.feet[:2], out[:2]) < 24:
                    break
                want = math.degrees(math.atan2(out[1] - pose.feet[1], out[0] - pose.feet[0]))
                rel_right = -wrap(want - view)
                keys = min(MOVE_ANGLE.items(), key=lambda kv: abs(wrap(kv[1] - rel_right)))[0]
                lease.walk(list(keys), 200)
                if not jumped and out[2] - pose.feet[2] > 16:
                    lease.jump()   # lava pools often sit lower than their rim
                    jumped = True
                time.sleep(1 / 30)
            lease.stop_legs()
            lease.release("out of the hazard")
        except Exception:
            log.exception("escape")
        finally:
            self._escaping.release()
