"""Behaviours: what the body keeps doing on its own between orders, done properly and locally.

An order names a behaviour (and maybe a target); the behaviour then runs itself several times
a second through the same commands any pilot uses (commands.py), so the brain's routes, doors,
reflexes and reloading all apply:

- group:   stay with other players: follow the nearest one in view (or the one named), switch
           when they're gone, explore when nobody is around
- search:  go to the nearest body not searched yet (or the one named) and search it; then group
- explore: go to parts of the map not visited lately
- hunt:    follow a player and attack them; the trigger fires only if the orders allow shooting
           them or they shoot at us (may_shoot, fire_guard), otherwise it just shadows them
- cover:   get out of the last attacker's sight; then group
- hold:    stay here and watch: look around now and then

Everywhere: a player close by (within ~6 m) gets looked at when nothing else needs the eyes.

Whoever gives orders (the fast local model several times a second, a model pilot, or nobody:
then `group`) only picks the behaviour; switching is the order-giver's business, keeping it
going is ours.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time

from .brain import T

log = logging.getLogger(__name__)

MODES = ("group", "search", "explore", "hunt", "cover", "hold")
TICK = 0.2
SEEN_S = 6.0          # a player not seen for this long is gone for following
CLOSE_U = 240.0       # ~6 m: close enough to look at
NEAR_BODY_U = 320.0   # ~8 m: a body this close gets searched on the way


class Behaviours:
    def __init__(self, game):
        self.game = game
        self.mode = "group"
        self.target: str | None = None       # the named target, if any
        self.since = 0.0
        self.running: dict[str, tuple[str, int | None]] = {}   # track -> (command, intent id)
        self._next_look = 0.0
        self.enabled = False
        self._stop = False

    # orders ------------------------------------------------------------------------------------
    def set(self, mode: str, target: str | None = None, why: str = "") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown behaviour {mode!r} (one of {', '.join(MODES)})")
        target = target if target and target != "-" else None
        if mode == self.mode and target == self.target:
            return
        self.mode, self.target, self.since = mode, target, time.monotonic()
        self._end_all("behaviour changed")
        self.game.events.add("action", f"behaviour: {mode}{' ' + target if target else ''}" + (f" ({why})" if why else ""))

    def text(self) -> str:
        return f"{self.mode}{' ' + self.target if self.target else ''}" if self.enabled else ""

    # the loop ----------------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="behave").start()

    def _loop(self) -> None:
        while not self._stop:
            time.sleep(TICK)
            try:
                scout = getattr(self.game, "scout", None)
                on = bool(scout is not None and scout.enabled and scout.pilot.active())
                if on != self.enabled:               # the local pilot took over, or a model pilot is back
                    self.enabled = on
                    if on:
                        self.mode, self.target, self.since = "group", None, time.monotonic()
                    else:
                        self._end_all("a model pilot drives")
                if self.enabled and self._may_act():
                    self.tick(time.monotonic())
            except Exception:
                log.exception("behaviour tick")

    def _may_act(self) -> bool:
        g = self.game
        body = getattr(g, "body", None)
        return bool(body and not body.dead and g.model_playing() and g.input_allowed())

    def tick(self, now: float) -> None:
        getattr(self, f"_{self.mode}")(now)
        self._look_at_close(now)

    # helpers -----------------------------------------------------------------------------------
    def _live(self, track: str) -> bool:
        cur = self.running.get(track)
        if cur is None or cur[1] is None:
            return False
        it = self.game.brain.intents.get(cur[1])
        return it is not None and it.live

    def _doing(self, track: str) -> str | None:
        cur = self.running.get(track)
        return cur[0] if cur is not None and self._live(track) else None

    def _run(self, track: str, cmd: str) -> None:
        try:
            lines, _ = self.game.run_commands(cmd, owner="behave")
        except Exception as exc:
            log.debug("behaviour %r: %s", cmd, exc)
            self.running[track] = (cmd, None)
            return
        m = re.search(r"#(\d+)", " ".join(lines))
        self.running[track] = (cmd, int(m.group(1)) if m else None)

    def _end_all(self, why: str) -> None:
        brain = self.game.brain
        for track, (cmd, iid) in list(self.running.items()):
            it = brain.intents.get(iid) if iid is not None else None
            if it is not None and it.live:
                brain.finish(it, f"cancelled: {why}")
        self.running.clear()

    def _players(self, now: float) -> list:
        g = self.game
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        out = []
        for e in g.world.players():
            if now - e.seen > SEEN_S or "dead" in e.notes:
                continue
            d = math.dist(pose.feet[:2], e.pos[:2]) if pose is not None and e.pos is not None else 1e9
            out.append((d, e))
        return [e for _, e in sorted(out, key=lambda x: x[0])]

    def _bodies(self, now: float) -> list:
        g = self.game
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        out = []
        for e in list(g.world.entities.values()):
            if e.kind != "body" or "searched" in e.notes or now - e.seen > 120:
                continue
            d = math.dist(pose.feet[:2], e.pos[:2]) if pose is not None and e.pos is not None else 1e9
            out.append((d, e))
        return [e for _, e in sorted(out, key=lambda x: x[0])]

    def _look_at_close(self, now: float) -> None:
        """Someone close and nothing else wants the eyes: look at them now and then."""
        if now < self._next_look or self._live("look"):
            return
        g = self.game
        w = g.brain.winners.get(T.GAZE)
        if w is not None and w.owner not in ("roam", "behave"):
            return                               # the eyes are busy with something that matters more
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        for e in self._players(now):
            if pose is None or e.pos is None or now - e.seen > 1.0:
                continue
            if math.dist(pose.feet[:2], e.pos[:2]) < CLOSE_U:
                self._run("look", f"look {e.id} once")
                self._next_look = now + 4.0
                return

    # the behaviours ------------------------------------------------------------------------------
    def _group(self, now: float) -> None:
        # a body close by that nobody searched: search it first, as anyone would (not under fire)
        if not self._live("hands") and not self.game.body.under_fire(4.0):
            pose = self.game.pose.current(1.0) if getattr(self.game, "pose", None) is not None else None
            for b in self._bodies(now):
                if pose is not None and b.pos is not None and math.dist(pose.feet[:2], b.pos[:2]) < NEAR_BODY_U:
                    self._run("hands", f"id {b.id}")
                    return
        if self._live("hands"):
            return                               # searching: the legs wait
        if self._live("legs"):
            cmd = self._doing("legs") or ""
            # following someone who's gone: pick again
            m = re.match(r"follow (\S+)", cmd)
            if m:
                e = self.game.world.get(m.group(1))
                if e is not None and now - e.seen <= SEEN_S:
                    return
            elif not cmd.startswith("explore"):
                return
            else:
                if not self._players(now):
                    return                       # exploring while alone: keep at it
        people = self._players(now)
        if self.target:
            who = self.game.world.get(self.target)
            if who is not None and now - who.seen <= SEEN_S * 3:
                people = [who]
        if people:
            self._run("legs", f"follow {people[0].id} near 160")
        else:
            self._run("legs", "explore")

    def _search(self, now: float) -> None:
        if self._live("legs") or self._live("hands"):
            return
        bodies = self._bodies(now)
        if self.target:
            b = self.game.world.get(self.target)
            bodies = [b] if b is not None and "searched" not in b.notes else []
        if bodies:
            self._run("hands", f"id {bodies[0].id}")
        else:
            self.mode, self.target = "group", None    # nothing left to search
            self.game.events.add("action", "behaviour: group (no bodies left to search)")

    def _explore(self, now: float) -> None:
        if not self._live("legs"):
            self._run("legs", "explore")

    def _hunt(self, now: float) -> None:
        if not self.target:
            self.mode = "group"
            return
        e = self.game.world.get(self.target)
        if e is None:
            self.mode, self.target = "group", None
            return
        if not self._live("legs"):
            self._run("legs", f"follow {self.target} near 300")
        if not self._live("trigger"):
            self._run("trigger", f"attack {self.target} for 6000")

    def _cover(self, now: float) -> None:
        if self._live("legs"):
            return
        if "cover" in (self.running.get("legs") or ("",))[0]:
            self.mode = "group"                  # got there (or couldn't): carry on with the group
            return
        self._run("legs", "cover")

    def _hold(self, now: float) -> None:
        if self._live("look"):
            return
        if now >= self._next_look:
            self._run("look", "look dir -70 0 once > look dir 140 0 once > look dir -70 0 once")
            self._next_look = now + 6.0
