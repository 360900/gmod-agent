"""The body's one executive: intents on tracks, arbitrated every tick, turned into keys and mouse.

Everything that wants the body to do something (the models' commands, the reflexes, the
survival guard, multi-step routines) adds an Intent. An intent drives one or more tracks of the
body:

    GAZE (where we look), LEGS (where we go), STANCE (crouched or standing), TRIGGER (firing),
    HANDS (E, R, jump, number keys, clicks), VOICE (talking)

and carries a target (an entity of the world model, a world point, a direction), a priority,
an owner, a reason, a lifetime, a guard (may it act right now? re-checked every tick against
the world model, e.g. "the player under the crosshair is still p3 and we may shoot") and a done
condition. Intents can be chained: one starts when another has finished.

Every tick (30 per second) the executive, alone, decides:
1. which intents act: by priority (survival > combat > model > interaction > navigation > idle,
   newest first within a class), each needing all its tracks free and its guard passing.
   An intent that loses a track or fails its guard waits (and says why) and acts again as soon as
   it can: nothing is lost by being interrupted.
2. what the body does: each acting intent's controller proposes its part (a turn, a direction of
   travel, crouch, fire, a key tap), and the executive merges them into ONE set of held keys and
   one mouse movement. Legs go where they're told whatever the eyes do (keys are chosen relative
   to the view after this tick's turn); crouch is held while anybody needs it; the trigger fires
   only while its guard holds.

So any combination composes without special cases: crouch + search a body + shoot + stand up;
follow p3 + talk + fire at p5; stop firing the instant the wrong player is under the crosshair.
"""

from __future__ import annotations

import itertools
import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Callable

log = logging.getLogger(__name__)

RATE = 30.0


class T(IntFlag):
    GAZE = 1
    LEGS = 2
    STANCE = 4
    TRIGGER = 8
    HANDS = 16
    VOICE = 32


class P(IntEnum):
    IDLE = 10
    NAV = 20
    INTERACT = 30
    MODEL = 35
    COMBAT = 40
    SURVIVAL = 50


def tracks_text(mask: int) -> str:
    return "+".join(t.name.lower() for t in T if mask & t)


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


@dataclass
class Out:
    """One controller's proposal for this tick."""
    turn: tuple[float, float] | None = None      # (yaw + right, pitch + up) degrees
    turn_ms: float = 0.0
    travel: float | None = None                  # world yaw (Source, CCW) to walk toward
    keys: tuple[str, ...] | None = None          # raw movement keys relative to the view
    heading: float | None = None                 # or a direction in the daemon's own heading (input.yaw,
                                                 # + right): keys chosen after this tick's turn
    crouch: bool = False
    jump: str = ""                               # "plain" | "crouch" (one shot)
    hold_jump: bool = False                      # swimming up, climbing out of water
    fire: float | None = None                    # None: no; 0: hold; >0: tap every ms
    taps: tuple[str, ...] = ()
    avoid: tuple[float, ...] = ()                # key directions (+ right of the view) not to walk


@dataclass(eq=False)
class Intent:
    id: int
    kind: str
    tracks: int
    prio: P
    owner: str
    target: dict = field(default_factory=dict)
    args: dict = field(default_factory=dict)
    why: str = ""
    created: float = field(default_factory=time.monotonic)
    until: float = math.inf
    after: int | None = None          # starts once this intent finished successfully
    guard: Callable[["Ctx", "Intent"], str | None] | None = None
    status: str = "pending"           # pending | waiting: ... | active | done: ... | failed: ... | cancelled: ...
    started: float = 0.0
    ttl: float = math.inf             # seconds it may run once it starts (chained steps wait first)
    state: dict = field(default_factory=dict)    # the controller's memory
    on_end: Callable[["Intent"], None] | None = None

    @property
    def live(self) -> bool:
        return not self.status.startswith(("done", "failed", "cancelled"))

    @property
    def ok(self) -> bool:
        return self.status.startswith("done")

    def text(self) -> str:
        tgt = self.target.get("ref") or self.target.get("label") or ""
        return f"#{self.id} {self.kind}{' ' + tgt if tgt else ''} ({self.status})"


@dataclass
class Ctx:
    """What a controller may look at this tick."""
    now: float
    game: object
    pose: object            # Pose or None
    view_yaw: float | None  # world yaw now (Source) or None without cl_showpos
    world: object           # WorldModel


class Brain:
    """The executive. See the module docstring."""

    def __init__(self, game):
        self.game = game
        self.lock = threading.RLock()
        self.intents: dict[int, Intent] = {}
        self._ids = itertools.count(1)
        self.owned: set[int] = set()          # key codes this executive pressed
        self.fire_next = 0.0
        self.firing = False
        self.last_fire = 0.0
        self.pull_n = 0
        self.crouch_jump_until = 0.0
        self.pushing_rel = 0.0          # the way the legs last pushed, degrees right of the view
        self.winners: dict[T, Intent] = {}
        self.history: list[str] = []          # ended intents, for the models
        self.manual_until = 0.0               # raw view commands (sweep, level) own the view meanwhile
        self._dither_acc = 0.0

    # adding and ending ----------------------------------------------------------------------
    def add(self, kind: str, tracks: int, prio: P, owner: str, target: dict | None = None,
            args: dict | None = None, why: str = "", ttl: float | None = None, after: int | None = None,
            guard=None, supersede: bool = True, on_end=None) -> Intent:
        """A new intent. With supersede, the owner's older intents on the same tracks end
        (a new `look` replaces the last `look`), except the ones it is chained after."""
        ttl = ttl if ttl and ttl > 0 else math.inf
        it = Intent(next(self._ids), kind, int(tracks), prio, owner, dict(target or {}), dict(args or {}), why,
                    until=time.monotonic() + ttl if after is None else math.inf, ttl=ttl, after=after,
                    guard=guard, on_end=on_end)
        with self.lock:
            if supersede:
                keep = set()
                a = after
                while a is not None and a in self.intents:   # don't cancel our own chain
                    keep.add(a)
                    a = self.intents[a].after
                for old in list(self.intents.values()):
                    if old.live and old.owner == owner and old.tracks & it.tracks and old.id not in keep:
                        self._end(old, f"cancelled: replaced by #{it.id}")
            self.intents[it.id] = it
        return it

    def cancel(self, which: str = "all", owner: str | None = None, why: str = "cancelled") -> list[int]:
        """End intents: '#5'/'5', a track name ('legs'), a kind ('fire'), or 'all' (of an owner)."""
        which = which.strip().lower().lstrip("#")
        ended = []
        with self.lock:
            for it in list(self.intents.values()):
                if not it.live or (owner and it.owner != owner):
                    continue
                hit = (which == "all" or which == str(it.id) or which == it.kind
                       or (which.upper() in T.__members__ and it.tracks & T[which.upper()]))
                if hit:
                    self._end(it, f"cancelled: {why}")
                    ended.append(it.id)
            # chained followers of a cancelled intent can't start any more
            for it in list(self.intents.values()):
                if it.live and it.after in ended:
                    self._end(it, f"cancelled: #{it.after} was cancelled")
        return ended

    def manual(self, seconds: float) -> None:
        """A raw command turns the view by itself for a moment (sweep, level): no gaze meanwhile."""
        self.manual_until = max(self.manual_until, time.monotonic() + seconds)

    def get(self, iid: int) -> Intent | None:
        return self.intents.get(iid)

    def _end(self, it: Intent, status: str) -> None:
        if not it.live:
            return
        if it.guard is not None and (it.state.get("acted") or it.state.get("held")):
            # a guarded intent (a trigger) says how it went: how long it acted, why it held back
            parts = [f"acted {it.state.get('acted', 0) / RATE:.1f} s"]
            if it.state.get("held"):
                parts.append(f"held {it.state.get('held_n', 0) / RATE:.1f} s, last because {it.state['held']}")
            status = f"{status} ({'; '.join(parts)})"
        it.status = status
        self.history.append(f"#{it.id} {it.kind}: {status}")
        del self.history[:-20]
        if it.on_end is not None:
            try:
                it.on_end(it)
            except Exception:
                log.exception("intent end callback")
        ctl = CONTROLLERS.get(it.kind)
        if ctl is not None and hasattr(ctl, "end"):
            try:
                ctl.end(self, it)
            except Exception:
                log.exception("controller end")
        if it.owner == "model" or it.status.startswith("failed"):
            self.game.events.add("intent", f"#{it.id} {it.kind}: {status.split(': ', 1)[-1] if ': ' in status else status}",
                                 intent=it.id)

    def finish(self, it: Intent, how: str) -> None:
        with self.lock:
            self._end(it, how)

    # the tick ---------------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="brain").start()

    def _loop(self) -> None:
        while True:
            t0 = time.monotonic()
            try:
                self.tick(t0)
            except Exception:
                log.exception("brain tick")
            time.sleep(max(0.0, 1 / RATE - (time.monotonic() - t0)))

    def tick(self, now: float) -> None:
        g = self.game
        if not g.input_allowed() or getattr(g.body, "dead", False) or not g.model_playing():
            # paused, unfocused, dead, or no model calling any more: the body is the user's
            self._let_go()
            return
        if g.typing.is_set() or (getattr(g.input, "typing", None) is not None and g.input.typing.is_set()):
            self._hold(set())   # chat is open: any key would be typed into it; intents wait
            return
        pose = g.pose.current(0.6) if getattr(g, "pose", None) is not None else None
        ctx = Ctx(now, g, pose, g.pose.world_yaw() if pose is not None else None, g.world)
        with self.lock:
            live = []
            for it in list(self.intents.values()):
                if not it.live:
                    if now - it.created > 120:
                        del self.intents[it.id]
                    continue
                if now >= it.until:
                    self._end(it, "done: time up" if it.args.get("timed") else "failed: time up")
                    continue
                if it.after is not None:
                    pre = self.intents.get(it.after)
                    if pre is not None and pre.live:
                        it.status = f"waiting: after #{it.after}"
                        continue
                    if pre is not None and not pre.ok:
                        self._end(it, f"cancelled: #{it.after} {pre.status.split(':')[0]}")
                        continue
                    it.after = None                  # its turn: its lifetime starts now
                    it.until = now + it.ttl
                live.append(it)
            live.sort(key=lambda i: (-i.prio, -i.id))
            free = int(T.GAZE | T.LEGS | T.STANCE | T.TRIGGER | T.HANDS | T.VOICE)
            winners: dict[T, Intent] = {}
            acting: list[Intent] = []
            for it in live:
                if it.tracks & ~free:
                    holder = next((w for t, w in winners.items() if it.tracks & t), None)
                    it.status = f"waiting: {tracks_text(it.tracks & ~free)} busy with #{holder.id} {holder.kind}" if holder else "waiting"
                    continue
                why = it.guard(ctx, it) if it.guard is not None else None
                if why:
                    it.status = f"waiting: {why}"
                    it.state["held"] = why
                    it.state["held_n"] = it.state.get("held_n", 0) + 1
                    continue
                if it.guard is not None:
                    it.state["acted"] = it.state.get("acted", 0) + 1
                free &= ~it.tracks
                for t in T:
                    if it.tracks & t:
                        winners[t] = it
                if not it.started:
                    it.started = now
                it.status = "active"
                acting.append(it)
            self.winners = winners
        outs: list[tuple[Intent, Out]] = []
        for it in acting:
            if not it.live:
                continue   # ended meanwhile (cancelled by the model, ended by another controller)
            ctl = CONTROLLERS.get(it.kind)
            if ctl is None:
                self.finish(it, f"failed: unknown kind {it.kind}")
                continue
            try:
                o = ctl.step(self, it, ctx)
            except Exception as exc:
                log.exception("controller %s", it.kind)
                self.finish(it, f"failed: {exc}")
                continue
            if o is not None:
                outs.append((it, o))
        with self.lock:
            outs = [(it, o) for it, o in outs if it.live or o.taps or o.jump]   # a last press still counts
        self._apply(outs, ctx)

    # turning proposals into keys and mouse ----------------------------------------------------
    def _apply(self, outs: list[tuple[Intent, Out]], ctx: Ctx) -> None:
        g = self.game
        turn = None
        turn_ms = 0.0
        travel = keys = None
        crouch = hold_jump = False
        heading = None
        avoid: set[float] = set()
        fire = None
        jump = ""
        taps: list[str] = []
        for it, o in outs:
            if o.turn is not None and it.tracks & T.GAZE:
                turn, turn_ms = o.turn, o.turn_ms
            if it.tracks & T.LEGS:
                if o.travel is not None:
                    travel = o.travel
                if o.keys is not None:
                    keys = o.keys
                if o.heading is not None:
                    heading = o.heading
                avoid |= set(o.avoid)
                hold_jump |= o.hold_jump
            jump = jump or o.jump
            crouch |= o.crouch
            if o.fire is not None and it.tracks & T.TRIGGER:
                fire = o.fire
            taps.extend(o.taps)
        if turn is not None and now_ok(self, ctx) and (abs(turn[0]) > 0.05 or abs(turn[1]) > 0.05):
            g.turn(turn[0], turn[1], min(turn_ms, 1000 / RATE * 0.8))   # never longer than a tick
        # legs: keys relative to the view as it is after this tick's turn
        moves: tuple[str, ...] = ()
        if keys is not None:
            moves = keys
        elif heading is not None:
            moves = keys_for(wrap(heading - float(getattr(g.input, "yaw", 0.0))))
        elif travel is not None:
            view = g.pose.world_yaw() if ctx.pose is not None else None
            if view is not None:
                moves = self._dither(-wrap(travel - view), avoid)
        if moves:
            moves = self._personal_space(moves, ctx)
            self.pushing_rel = KEY_ANGLES.get(tuple(sorted(moves)), self.pushing_rel)
        now = ctx.now
        if jump:
            g.input.tap(g.input.code("space"), 0.03)
            if jump == "crouch" and not g.fighting():
                self.crouch_jump_until = now + 0.7
        want = set(moves)
        if crouch or now < self.crouch_jump_until:
            want.add("ctrl")
        if hold_jump:
            want.add("space")
        if fire is not None and g.may_shoot() is None:
            if fire == 0:
                # pulled again and again, not held: a pistol, deagle or rifle fires once per
                # pull; an automatic keeps firing within each pull
                # (counted in ticks, so a release is never skipped between two ticks)
                self.pull_n = self.pull_n + 1 if self.firing else 0
                if self.pull_n % (PULL_DOWN + PULL_UP) < PULL_DOWN:
                    want.add("mouse1")
            elif now >= self.fire_next:
                taps.append("mouse1")
                self.fire_next = now + fire / 1000
            self.firing, self.last_fire = True, now
            g.body.last_fire = now   # our own shots: not someone shooting at us
        else:
            self.firing = False
        self._hold(want)
        for k in taps:
            if k == "mouse1" and g.may_shoot() is not None:
                continue
            g.input.tap(g.input.code(k), 0.03)

    def _dither(self, rel_right: float, avoid: set[float]) -> tuple[str, ...]:
        """Keys give only 8 directions; alternating between the two nearest ones in the right
        proportion walks any direction on average (a straight line, not a 22° drift), except
        a direction the legs' controller found unsafe (`avoid`: key angles, + right)."""
        lo = math.floor(rel_right / 45.0) * 45.0
        hi = lo + 45.0
        frac = (rel_right - lo) / 45.0
        lo_w, hi_w = wrap(lo), wrap(hi)
        if lo_w in avoid and hi_w not in avoid:
            return keys_for(hi_w)
        if hi_w in avoid and lo_w not in avoid:
            return keys_for(lo_w)
        self._dither_acc += frac
        if self._dither_acc >= 1.0:
            self._dither_acc -= 1.0
            return keys_for(hi_w)
        return keys_for(lo_w)

    SPACE = 80.0        # units: closer than this ahead, another player is in the way

    def _personal_space(self, moves: tuple[str, ...], ctx: Ctx) -> tuple[str, ...]:
        """Don't walk into people, whoever moves the legs: when the keys would carry us into a
        player seen in the last second, step around them on the freer side, or stop."""
        g = self.game
        pose, view = ctx.pose, ctx.view_yaw
        if pose is None or view is None:
            return moves
        people = [e.pos for e in g.world.players()
                  if e.pos is not None and ctx.now - e.seen < 1.0 and math.dist(e.pos[:2], pose.feet[:2]) < self.SPACE * 1.6]
        if not people:
            return moves

        def blocked(rel_right: float) -> bool:
            yaw = math.radians(wrap(view - rel_right))
            dx, dy = math.cos(yaw), math.sin(yaw)
            for p in people:
                vx, vy = p[0] - pose.feet[0], p[1] - pose.feet[1]
                along = vx * dx + vy * dy
                if 0 < along < self.SPACE and abs(vx * dy - vy * dx) < 36:   # in our path, body width
                    return True
            return False

        rel = KEY_ANGLES.get(tuple(sorted(moves)))
        if rel is None or not blocked(rel):
            return moves
        for turn in (45.0, -45.0, 90.0, -90.0):
            if not blocked(rel + turn):
                return keys_for(wrap(rel + turn))
        return ()

    MANAGED = ("w", "a", "s", "d", "ctrl", "space", "mouse1")

    def _hold(self, want: set[str]) -> None:
        inp = self.game.input
        for k in self.MANAGED:
            code = inp.code(k)
            if k in want:
                if code not in inp.held:
                    inp.press(code)
                self.owned.add(code)
            elif code in self.owned:
                if code in inp.held:
                    inp.release(code)
                self.owned.discard(code)

    def _let_go(self) -> None:
        """Paused, unfocused or dead: release what we hold; model intents end, nothing resumes
        behind the user's back."""
        self._hold(set())
        self.firing = False
        with self.lock:
            for it in list(self.intents.values()):
                if it.live:
                    self._end(it, "cancelled: input paused or dead")

    # for the models ---------------------------------------------------------------------------
    def text(self, owner: str | None = None, limit: int = 6) -> str:
        with self.lock:
            live = [i for i in self.intents.values() if i.live and (owner is None or i.owner in (owner, "macro"))
                    or (i.live and i.owner in ("reflex", "survival"))]
        live.sort(key=lambda i: i.id)
        if not live:
            return ""
        return "DOING: " + " | ".join(i.text() for i in live[-limit:])


def now_ok(brain: Brain, ctx: Ctx) -> bool:
    return ctx.now >= brain.manual_until


PULL_DOWN, PULL_UP = 2, 1     # the trigger finger: ticks pressed, ticks released (10 pulls a second)

KEY_ANGLES = {("w",): 0.0, ("d", "w"): 45.0, ("d",): 90.0, ("d", "s"): 135.0, ("s",): 180.0,
              ("a", "s"): -135.0, ("a",): -90.0, ("a", "w"): -45.0}


def keys_for(rel_right: float) -> tuple[str, ...]:
    """The movement keys closest to travelling rel_right degrees right of the view."""
    moves = ((0.0, ("w",)), (45.0, ("w", "d")), (-45.0, ("w", "a")), (90.0, ("d",)), (-90.0, ("a",)),
             (135.0, ("s", "d")), (-135.0, ("s", "a")), (180.0, ("s",)))
    return min(moves, key=lambda m: abs(wrap(m[0] - rel_right)))[1]


# controllers ---------------------------------------------------------------------------------------
# Each turns an intent into its part of the body's action for one tick. They keep their memory in
# intent.state, so any number of intents of a kind can exist at once.
CONTROLLERS: dict[str, object] = {}


def controller(name: str):
    def reg(cls):
        CONTROLLERS[name] = cls()
        return cls
    return reg


def target_point(ctx: Ctx, it: Intent, eye_height: float = 0.0):
    """World point of an intent's target: an entity's position, a point, or None."""
    t = it.target
    if "entity" in t:
        e = ctx.world.get(t["entity"])
        if e is None or e.pos is None:
            return None
        return (e.pos[0], e.pos[1], e.pos[2] + eye_height)
    if "point" in t:
        p = t["point"]
        return (p[0], p[1], p[2] + eye_height)
    return None


def aim_turn(ctx: Ctx, point) -> tuple[float, float] | None:
    """(yaw + right, pitch + up) that puts a world point under the crosshair."""
    if ctx.pose is None or ctx.view_yaw is None:
        return None
    eye = ctx.pose.eye
    d = math.dist(eye[:2], point[:2])
    want_yaw = math.degrees(math.atan2(point[1] - eye[1], point[0] - eye[0]))
    want_pitch_up = math.degrees(math.atan2(point[2] - eye[2], max(1.0, d)))
    return -wrap(want_yaw - ctx.view_yaw), want_pitch_up - ctx.game.input.pitch


def box_turn(ctx: Ctx, e, aim_at=(0.0, 0.3)) -> tuple[float, float] | None:
    """Turn onto a point of an entity's fresh screen box (upper body by default), corrected for
    our turns since that frame."""
    g = ctx.game
    if e.box is None:
        return None
    from .view import Projection

    W, H = g.capture.width or 2560, g.capture.height or 1440
    proj = Projection(g.fov, W, H)
    b = e.box
    x = (b[0] + b[2]) / 2 + aim_at[0] * (b[2] - b[0])
    y = b[1] + aim_at[1] * (b[3] - b[1])
    ty, tp = proj.pixel_to_turn(x, y, e.pitch_at_box)
    return ty - (g.yaw_total - e.yaw_total_at_box), tp - (g.input.pitch - e.pitch_at_box)


@controller("look")
class Look:
    """Gaze at an entity (its upper body, tracked on screen while visible), a world point, an
    absolute direction (daemon yaw_total/pitch, works without cl_showpos) or a direction relative
    to where we look now. `once`: done when aimed. Moves like a hand: a reaction delay for a new
    combat target, a quick flick that over- or undershoots, then corrections that lag a bit."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        g = ctx.game
        st = it.state
        combat = it.prio >= P.COMBAT or it.args.get("combat")
        if "react_at" not in st:
            st["react_at"] = ctx.now + (random.uniform(0.15, 0.28) if combat else 0.0)
            st["gain"] = random.uniform(0.3, 0.45) if combat else 0.5
        if ctx.now < st["react_at"]:
            return Out()
        t = it.target
        err = None
        e = ctx.world.get(t["entity"]) if "entity" in t else None
        if e is not None and e.fresh(ctx.now, 0.3):
            if ctx.now >= st.get("aim_until", 0.0):   # where on them we aim wanders a little
                st["aim_at"] = (random.uniform(-0.12, 0.12), random.uniform(0.15, 0.35))
                st["aim_until"] = ctx.now + random.uniform(0.4, 1.0)
            err = box_turn(ctx, e, st["aim_at"] if combat else (0.0, 0.25))
        elif e is not None or "point" in t:
            p = target_point(ctx, it, 56.0 if e is not None and e.kind == "player" else t.get("dz", 0.0))
            err = aim_turn(ctx, p) if p is not None else None
            if err is None and e is not None:
                return Out()   # an entity out of sight without a position: hold still
        elif "abs" in t:
            yaw_total, pitch = t["abs"]
            err = (yaw_total - g.yaw_total, pitch - g.input.pitch)
        elif "rel" in t:
            if "abs" not in st:
                st["abs"] = (g.yaw_total + t["rel"][0], g.input.pitch + t["rel"][1])
            err = (st["abs"][0] - g.yaw_total, st["abs"][1] - g.input.pitch)
        if err is None:
            brain.finish(it, "failed: no idea where that is")
            return Out()
        ey, ep = err
        if abs(ey) < 1.0 and abs(ep) < 1.0 and it.args.get("once"):
            brain.finish(it, "done: looking at it")
            return Out()
        if combat:
            # a quick flick over a few ticks that over- or undershoots, then lagging corrections
            if not st.get("flicked"):
                st["flicked"] = True
                st["flick"] = (ey * random.uniform(0.8, 1.15), ep * random.uniform(0.8, 1.15))
            fy, fp = st.get("flick", (0.0, 0.0))
            if abs(fy) > 0.5 or abs(fp) > 0.5:
                cap = 1500.0 / RATE
                sy, sp = max(-cap, min(cap, fy)), max(-cap, min(cap, fp))
                st["flick"] = (fy - sy, fp - sp)
                return Out(turn=(sy, sp), turn_ms=1000 / RATE * 0.8)
            cap = 400.0 / RATE
            sy = max(-cap, min(cap, st["gain"] * ey + random.gauss(0, 0.2)))
            sp = max(-cap, min(cap, st["gain"] * ep + random.gauss(0, 0.2)))
            return Out(turn=(sy, sp), turn_ms=1000 / RATE * 0.8 if math.hypot(sy, sp) > 3 else 0.0)
        # calm: like a person looking around, quick for big angles, settling gently
        rate = it.args.get("rate", 360.0) / RATE
        sy = max(-rate, min(rate, 0.5 * ey if abs(ey) < 2 * rate else ey))
        sp = max(-rate, min(rate, 0.5 * ep if abs(ep) < 2 * rate else ep))
        return Out(turn=(sy, sp), turn_ms=1000 / RATE * 0.8 if math.hypot(sy, sp) > 3 else 0.0)


@controller("stance")
class Stance:
    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        return Out(crouch=it.args.get("crouch", True))


@controller("keys")
class Keys:
    """Walk with raw movement keys relative to the view (and jump/crouch with them)."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        o = Out(keys=tuple(k for k in it.args.get("keys", ()) if k in "wasd") if "heading" not in it.args else None,
                heading=it.args.get("heading"),
                crouch="ctrl" in it.args.get("keys", ()), hold_jump="space" in it.args.get("keys", ()))
        if it.args.get("jump") and not it.state.get("jumped"):
            it.state["jumped"] = True
            o.jump = "plain" if ctx.game.fighting() else "crouch"
        return o


@controller("jump")
class Jump:
    """One jump on the hands track, so it combines with whatever the legs do. A crouch jump
    (legs pulled up: clears ~56 u instead of ~20) except in a fight, where the server counts
    crouch-jumping as an exploit."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        st = it.state
        if "t" not in st:
            crouch = it.args.get("crouch", True) and not ctx.game.fighting()
            st.update(t=ctx.now, crouch=crouch, start=ctx.pose.feet if ctx.pose is not None else None,
                      peak=ctx.pose.feet[2] if ctx.pose is not None else None)
            return Out(jump="crouch" if crouch else "plain")
        # did it get anywhere? (with the exact position): up onto something, or over it
        if ctx.pose is not None and st["start"] is not None:
            st["peak"] = max(st["peak"], ctx.pose.feet[2])
        if ctx.now - st["t"] < 1.0:
            return Out()
        what = "crouch jump" if st["crouch"] else "jump (no crouch in a fight)"
        if ctx.pose is None or st["start"] is None:
            brain.finish(it, f"done: {what}")
            return Out()
        rise = ctx.pose.feet[2] - st["start"][2]
        moved = math.dist(ctx.pose.feet[:2], st["start"][:2])
        legs = brain.winners.get(T.LEGS)
        if rise < -18:
            brain.finish(it, f"done: {what}, came down {-rise:.0f} units")   # off a ledge: not "too high"
        elif legs is not None and rise < 10 and moved < 24:
            ctx.game.events.add("instinct", f"{what} didn't get over (rose {max(rise, 0):.0f} units, moved {moved:.0f}): "
                                            "too high. Go around, take a ladder, or stack a prop to climb on")
            brain.finish(it, "failed: too high to get over")
        else:
            brain.finish(it, f"done: {what}" + (f", got up {rise:.0f} units" if rise >= 10 else ""))
        return Out()


@controller("fire")
class Fire:
    """Pull the trigger: held for automatic weapons, or tapped every `every` ms. With a target
    the guard (fire_guard) lets it act only while that player is under the crosshair."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        return Out(fire=float(it.args.get("every", 0.0)))


@controller("tap")
class Tap:
    """Press keys once (E, R, a weapon slot, ...), then done."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        keys = tuple(it.args.get("keys", ()))
        brain.finish(it, "done: pressed " + "+".join(keys))
        return Out(taps=keys)


@controller("move")
class Move:
    """Go to an entity or a world point (or keep near a moving one with `follow`): the route on
    the map is planned and driven by navigator.RouteDriver; without the exact position and the
    map, the depth-only steering in nav.py drives toward the direction instead."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        from .navigator import RouteDriver

        drv = it.state.get("driver")
        if drv is None:
            drv = it.state["driver"] = RouteDriver(ctx.game, it)
        return drv.step(brain, it, ctx)

    def end(self, brain: Brain, it: Intent) -> None:
        drv = it.state.get("driver")
        if drv is not None:
            drv.close()


@controller("use")
class Use:
    """E on a target in reach: look at it, then press (and release) E once. Crouches while
    aiming when the target lies low (a body on the floor), then stands again by itself."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        st = it.state
        p = target_point(ctx, it)
        if p is None or ctx.pose is None:
            brain.finish(it, "failed: can't tell where it is")
            return Out()
        # a body lies on the floor (aim low, crouch when it's a little far); doors and buttons
        # are used at hand height
        low = it.args.get("low", False)
        d = math.dist(ctx.pose.feet[:2], p[:2])
        reach = it.args.get("reach", 70.0 if not low else 54.0)
        crouch = low and d > 40
        if d > reach + (25 if crouch else 0):
            brain.finish(it, f"failed: out of reach ({d * 0.0254:.1f} m); move closer first")
            return Out()
        if "frame_before" not in st and it.args.get("watch"):
            st["frame_before"] = ctx.game.capture.frame(timeout=0.05)
        aim = aim_turn(ctx, (p[0], p[1], p[2] + (8 if low else it.target.get("dz", 40.0))))
        if aim is None:
            return Out()
        if st.get("pressed_at"):
            if ctx.now - st["pressed_at"] > 0.15:
                brain.finish(it, "done: pressed E on it")
            return Out(crouch=crouch)
        if abs(aim[0]) < 2.5 and abs(aim[1]) < 2.5 and ctx.now - it.started > (0.25 if crouch else 0.05):
            st["pressed_at"] = ctx.now
            return Out(crouch=crouch, taps=("e",))
        return Out(turn=(max(-30.0, min(30.0, 0.6 * aim[0])), max(-30.0, min(30.0, 0.6 * aim[1]))), crouch=crouch)


@controller("say")
class Say:
    """Talk in voice chat through the speech queue; done when the line was spoken, cancelled
    (stops the line mid-way) or dropped."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        sp = getattr(ctx.game, "speech", None)
        st = it.state
        if sp is None or not getattr(sp, "can_speak", False):
            brain.finish(it, "failed: voice unavailable")
            return Out()
        if "ticket" not in st:
            st["ticket"] = sp.say_line(it.args["text"], it.args.get("team", False))
            return Out()
        state = sp.state(st["ticket"]) if hasattr(sp, "state") else "spoken"
        if state in ("spoken", "cut off", "dropped", "failed"):
            brain.finish(it, f"done: {state}" if state == "spoken" else f"failed: {state}")
        return Out()

    def end(self, brain: Brain, it: Intent) -> None:
        sp = getattr(brain.game, "speech", None)
        if it.status.startswith("cancelled") and sp is not None and hasattr(sp, "cancel") and "ticket" in it.state:
            sp.cancel(it.state["ticket"])


@controller("wait")
class Wait:
    """Do nothing for a while (a step in a chain): done when its time is up."""

    def step(self, brain: Brain, it: Intent, ctx: Ctx) -> Out:
        return Out()


# guards -------------------------------------------------------------------------------------------
def fire_guard(ctx: Ctx, it: Intent) -> str | None:
    """May this trigger intent fire right now? Shooting must be allowed (orders, self-defence),
    and with a target that very player must be under the crosshair, alone, and still look like
    the one we started on (the name the game prints under the crosshair)."""
    g = ctx.game
    why = g.may_shoot()
    if why:
        return "not allowed to shoot (orders/self-defence)"
    only = g.shoot_only() if hasattr(g, "shoot_only") else None
    ref = it.target.get("entity")
    if not ref:
        return f"only {', '.join(only)} may be shot: attack them by name" if only else None
    w = ctx.world
    e = w.get(ref)
    if e is None:
        return f"{ref} unknown"
    under = w.under_crosshair()
    if under is None:
        return f"{e.label()} not under the crosshair"
    if under.id != e.id:
        return f"{under.label()} is under the crosshair, not {e.label()}"
    if e.name and w.crosshair_name and not names_match(e.name, w.crosshair_name):
        return f"the name under the crosshair reads {w.crosshair_name!r}, not {e.name!r}"
    if getattr(w, "crowded", False):
        return "someone else is right next to the target"
    if only:
        # allowed only by a last-words KOS: the name under the crosshair must be one of them
        shown = w.crosshair_name or e.name
        if not shown:
            return "can't read the name under the crosshair yet: not sure it's the hunted player"
        if not any(names_match(shown, n) for n in only):
            return f"{shown!r} isn't who the last words named ({', '.join(only)})"
    return None


def names_match(a: str, b: str) -> bool:
    """Whether a name read under the crosshair is this player's (look-alike characters such as
    l/I/1 forgiven, other names not: "Huffman" is not "Hofman")."""
    from .ocr import same_player

    return same_player(a.strip(), b.strip())
