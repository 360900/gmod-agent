"""The fast loop that runs between model turns.

The model sets intent (walk, shoot, turn) and these keep going in the background until it
changes them. Instincts react within ~100 ms without the model: facing sounds that matter,
resolving front/back ambiguity, reloading when the clip runs dry, stopping when blocked.
Choosing targets and aiming at players stays with the model.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import audio
from .executive import Ch, Prio

log = logging.getLogger(__name__)

MOVE_KEYS = ("w", "a", "s", "d", "ctrl", "space")

# Vanilla TTT HUD geometry (cl_hud.lua), in window pixels from the bottom-left corner.
HUD_MARGIN = 10
HEALTH_ROW = 90 - 13      # health bar: y = H - 90 .. H - 65; sample its middle
AMMO_ROW = 55 - 13        # ammo bar:   y = H - 55 .. H - 30
BAR_X0, BAR_X1 = 20, 250
ROLE_ROW = 118            # role box above the info panel
ROLE_X0, ROLE_X1 = 150, 176
ROLE_COLORS = {"traitor": (200, 25, 25), "innocent": (25, 200, 25), "detective": (25, 25, 200),
               "none": (100, 100, 100)}


@dataclass
class Hud:
    role: str | None = None      # traitor | innocent | detective | ghost | none (no active round)
    hp: int | None = None
    ammo: float | None = None    # clip fraction 0..1; None = no ammo bar (melee, no weapon)
    t: float = 0.0

    def text(self) -> str:
        """HP and clip for the status line. The role is left out on purpose: a colour sample
        can't tell a spectated player's box or a dark scene from a role, so the model reads the
        role box itself."""
        parts = []
        if self.hp is not None:
            parts.append(f"HP {self.hp}")
        if self.ammo is not None:
            parts.append("clip EMPTY" if self.ammo <= 0.01 else f"clip {self.ammo:.0%}")
        return " | ".join(parts)


def _close(px: np.ndarray, rgb: tuple[int, int, int], tol: int) -> np.ndarray:
    return (np.abs(px.astype(np.int16) - np.array(rgb, np.int16)) <= tol).all(axis=-1)


def read_hud(frame) -> Hud:
    """Read role, health and clip from the vanilla TTT HUD. Fields stay None when the HUD
    isn't where vanilla draws it (custom HUD, spectating, menus)."""
    w, h = frame.size
    if h < 200 or w < 400:
        return Hud(t=time.monotonic())
    strip = np.asarray(frame.crop((0, h - 140, 260, h)))
    sh = strip.shape[0]

    def bar(row: int, fill, bg, tol=40):
        line = strip[sh - row, BAR_X0:BAR_X1]
        fill_px = _close(line, fill, tol)
        bg_px = _close(line, bg, 45)
        if fill_px.sum() + bg_px.sum() < 0.5 * len(line):
            return None  # no bar here
        idx = np.nonzero(fill_px)[0]
        return 0.0 if len(idx) == 0 else (idx[-1] + 1) / len(line)

    hp_frac = bar(HEALTH_ROW, (200, 50, 50), (100, 25, 25))
    ammo = bar(AMMO_ROW, (205, 155, 0), (20, 20, 5))
    role = None
    patch = strip[sh - ROLE_ROW - 3: sh - ROLE_ROW + 3, ROLE_X0:ROLE_X1].reshape(-1, 3).mean(0)
    best = min(ROLE_COLORS, key=lambda k: np.abs(patch - ROLE_COLORS[k]).sum())
    if np.abs(patch - ROLE_COLORS[best]).sum() < 120:
        role = best
    if role is not None and _desaturated(frame):
        # Dead players on some servers play "ghost deathmatch": the world turns grey and the
        # role box reuses a role colour, so it says nothing about this round's role.
        role = "ghost"
    return Hud(role=role if hp_frac is not None else None,
               hp=None if hp_frac is None else round(hp_frac * 100),
               ammo=ammo if hp_frac is not None else None, t=time.monotonic())


def _desaturated(frame) -> bool:
    w, h = frame.size
    centre = np.asarray(frame.crop((w // 4, h // 6, w * 3 // 4, h * 3 // 4)).resize((128, 72)), np.int16)
    # Ghost deathmatch strips the colour from the whole world (about none left anywhere); grey
    # stone or a dark wall up close still keeps a few percent of tinted pixels.
    colourful = (centre.max(-1) - centre.min(-1)) > 6
    return colourful.mean() < 0.01


class Body:
    def __init__(self, game, instincts: bool = True):
        self.game = game
        self.instincts = instincts
        self.hud = Hud()
        self._lock = threading.RLock()
        self._releases: dict[int, float] = {}   # key code -> release time
        self._fire: dict | None = None           # {"until", "interval", "next"}
        self.last_model_aim = 0.0
        self.last_instinct_turn = 0.0
        self._verify: dict | None = None         # pending front/back check after a turn
        self._last_gunshot: tuple[float, float] | None = None  # (time, bearing)
        self._still_since: float | None = None
        self.last_blocked = 0.0                  # when walking last got blocked (roam reads it)
        self._prev_small: np.ndarray | None = None
        self.walking_blocked = False
        self._assist_turned = 0.0      # how far walk assist turned during the current walk
        self._assist_logged = 0.0
        self.in_round = False          # a role was shown since the last round boundary
        self.dead = False              # died this round: out until the next one
        self._no_hp_since: float | None = None
        self.hp_ok: int | None = None       # health confirmed by two readings in a row
        self._hp_cand: int | None = None
        self._last_drop = 0.0               # when confirmed health last went down
        self._ghost_since: float | None = None
        self.last_hit = 0.0
        self.last_shot_hit = 0.0       # a hit right after a gunshot: someone shooting at us
        self.last_round_boundary = 0.0
        self.last_fire = 0.0           # our own trigger: our gunshots are not someone shooting at us
        self.reloading_until = 0.0
        self.last_hurt_kind = ""       # how the last damage was explained (see _classify_hit)

    # background actions -------------------------------------------------------------
    MAX_WALK = 2.0   # seconds: every walk ends on its own; the next frame decides whether to go on

    def walk(self, keys: list[str], ms: float | None) -> None:
        ms = min(ms or self.MAX_WALK * 1000, self.MAX_WALK * 1000) if any(k in "wasd" for k in keys) else ms
        with self._lock:
            fresh = False
            for k in keys:
                code = self.game.input.code(k)
                fresh |= code not in self.game.input.held
                self.game.input.press(code)
                if ms:
                    self._releases[code] = time.monotonic() + ms / 1000
                else:
                    self._releases.pop(code, None)
            if fresh:   # a walk that is only extended (the navigator) keeps the stuck check going
                self._still_since = None

    def crouch_jump(self, crouch_ms: float = 1000) -> None:
        """Jump, then hold crouch right after (never before) to pull the legs up mid-air and
        clear higher ledges. Crouch is released on its own; walking keys are left alone."""
        g = self.game
        space, ctrl = g.input.code("space"), g.input.code("ctrl")
        g.input.tap(space, 0.03)
        time.sleep(0.02)
        with self._lock:
            g.input.press(ctrl)
            self._releases[ctrl] = time.monotonic() + crouch_ms / 1000

    def stop_move(self, keys: tuple[str, ...] = MOVE_KEYS) -> None:
        with self._lock:
            for k in keys:
                code = self.game.input.code(k)
                self._releases.pop(code, None)
                self.game.input.release(code)

    def shoot(self, ms: float, interval_ms: float) -> None:
        """Fire for ms: hold attack (automatic weapons) or tap every interval_ms (semi-auto).
        Called again while firing, it only extends the time, so a semi-automatic rhythm holds.
        Nothing while reloading."""
        now = time.monotonic()
        if now < self.reloading_until:
            return
        with self._lock:
            until = now + min(ms, 4000) / 1000
            attack = self.game.input.code("mouse1")
            interval = max(0.05, interval_ms / 1000) if interval_ms > 0 else 0
            f = self._fire
            if f is not None and f["interval"] == interval:
                f["until"] = max(f["until"], until)
                return
            if interval == 0:
                self.game.input.press(attack)
                self.last_fire = now
            self._fire = {"until": until, "interval": interval, "next": 0}

    def stop_shoot(self) -> None:
        with self._lock:
            if self._fire is not None:
                self._fire = None
                self.game.input.release(self.game.input.code("mouse1"))

    @property
    def shooting(self) -> bool:
        return self._fire is not None

    def stop_all(self) -> None:
        self.stop_shoot()
        self.stop_move()

    def walking(self) -> list[str]:
        held = self.game.input.held
        return [k for k in ("w", "a", "s", "d") if self.game.input.code(k) in held]

    # loop ---------------------------------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._motor_loop, daemon=True, name="body-motor").start()
        threading.Thread(target=self._vision_loop, daemon=True, name="body-vision").start()

    def _motor_loop(self) -> None:
        while True:
            time.sleep(0.005)
            try:
                self._motor_tick()
            except Exception:
                log.exception("motor tick")

    def _motor_tick(self) -> None:
        now = time.monotonic()
        inp = self.game.input
        with self._lock:
            for code, t in list(self._releases.items()):
                if now >= t:
                    del self._releases[code]
                    inp.release(code)
            f = self._fire
            if f is not None:
                if now >= f["until"] or not self.game.input_allowed():
                    self.stop_shoot()
                elif f["interval"] and now >= f["next"]:
                    inp.tap(inp.code("mouse1"), 0.02)
                    f["next"] = now + f["interval"]
                    self.last_fire = now
                elif not f["interval"]:
                    self.last_fire = now

    def _vision_loop(self) -> None:
        while True:
            time.sleep(0.1)
            try:
                self._vision_tick()
            except Exception as exc:
                if type(exc).__name__ == "PortalError":  # no frame (game not in front): nothing to see
                    time.sleep(0.4)
                    continue
                log.exception("vision tick")

    def _vision_tick(self) -> None:
        g = self.game
        frame = g.capture.frame(timeout=0.2)
        self._overlay_tick(frame)
        hud = read_hud(frame)
        prev = self.hud
        self.hud = hud
        now = time.monotonic()
        self._round_tick(hud.role, now)
        if hud.role != prev.role and hud.role is not None and prev.t:
            log.debug("HUD role box reads %s", hud.role)  # only for round boundaries; the model reads the role
        old = self.hp_ok
        hp = self._confirm_hp(hud.hp)
        if hp is not None and old is not None and hp < old - 1:
            dmg = old - hp
            self._last_drop = now
            g.events.add("hit", f"took {dmg} damage, HP {hp}", damage=dmg, hp=hp)
            self._on_hit()
        self._dead_tick(hud, old, now)
        # clip ran dry while shooting: stop and reload, like anyone would
        if (self.instincts and self.shooting and g.model_playing() and now >= self.reloading_until
                and hud.ammo is not None and hud.ammo <= 0.01):
            self.stop_shoot()
            if g.input_allowed():
                g.input.tap(g.input.code("r"), 0.04)
                self.reloading_until = now + 2.0   # TTT reloads take ~1.5-3 s
                g.events.add("instinct", "clip empty: stopped shooting and reloaded")
        self._check_blocked(frame, now)
        self._walk_assist(now)

    def _overlay_tick(self, frame) -> None:
        """The Steam overlay over the game: pause at once; resume after two clear frames."""
        from .steam_overlay import is_open

        g = self.game
        if is_open(frame):
            self._overlay_clear = 0
            g.set_overlay(True)
        elif g.overlay_open:
            self._overlay_clear = getattr(self, "_overlay_clear", 0) + 1
            if self._overlay_clear >= 2:
                g.set_overlay(False)

    def _walk_assist(self, now: float) -> None:
        """Walking forward into a wall: steer toward the more open side in small steps, or stop
        at a dead end. Never right after the model aimed, never while shooting."""
        g = self.game
        nav = getattr(g, "navigator", None)
        if nav is not None and nav.active or getattr(g, "mapnav", None) and g.mapnav.active:
            return   # the navigator steers (toward its goal, around what's in the way)
        depth = getattr(g, "depth", None)
        space = depth.fresh() if depth else None
        roam = getattr(g, "roam", None)
        if roam is not None and roam.driving:
            return  # roaming steers by itself
        if (not space or not self.instincts or not g.model_playing() or self.shooting
                or g.input.code("w") not in g.input.held or not g.exe.free_for(Prio.IDLE, Ch.VIEW)
                or now - self.last_instinct_turn < 0.25):
            if g.input.code("w") not in g.input.held:
                self._assist_turned = 0.0
            return
        from .depth import NEAR, WALL

        far_left, left, ahead, right, far_right = space
        if ahead < WALL:
            return
        left_open, right_open = min(left, far_left), min(right, far_right)
        if min(left_open, right_open) >= WALL:
            # Both sides of the view are blocked too: the memory may still know an open way out
            # to the side (seen a moment ago), worth a larger turn than the view alone allows.
            around = depth.around() if hasattr(depth, "around") else None
            if around:
                from .depth import CLOSENESS_M

                side = {name: (CLOSENESS_M / max(dist, 0.05) if dist is not None else WALL)
                        for name, dist, _ in around}
                side_left = min(side["left"], side["ahead-left"])
                side_right = min(side["right"], side["ahead-right"])
                if min(side_left, side_right) < NEAR and abs(self._assist_turned) < 90:
                    left_open, right_open = side_left, side_right
        if min(left_open, right_open) >= WALL or abs(self._assist_turned) >= 90:
            self.stop_move()
            self._assist_turned = 0.0
            g.events.add("instinct", "wall ahead and no open side: stopped walking")
            return
        step = -15.0 if left_open < right_open else 15.0
        lease = g.exe.acquire("walk-assist", Prio.IDLE, Ch.VIEW, ttl=0.3, commit=0.0)
        if lease is None or not lease.turn(step, 0.0, 80):
            return
        lease.release()
        self.last_instinct_turn = time.monotonic()
        self._assist_turned += step
        if now - self._assist_logged > 2:
            self._assist_logged = now
            side = "left" if step < 0 else "right"
            g.events.add("instinct", f"wall ahead: steering {side} toward open space"
                         + ("" if min(left_open, right_open) < NEAR else " (tight)"))

    def _confirm_hp(self, hp: int | None) -> int | None:
        """A health reading counts once the next one agrees: a menu, the Steam overlay or a
        flash over the HUD for one frame must not look like damage, let alone death. Returns
        the newly confirmed health, or None while unconfirmed or unreadable."""
        if hp is None:
            self._hp_cand = None
            return None
        if self.hp_ok is not None and abs(hp - self.hp_ok) <= 1:
            self.hp_ok, self._hp_cand = hp, None
            return hp
        if self._hp_cand is not None and abs(hp - self._hp_cand) <= 3:
            self.hp_ok, self._hp_cand = hp, None
            return hp
        self._hp_cand = hp
        return None

    def _dead_tick(self, hud: Hud, old_hp: int | None, now: float) -> None:
        """Dead, judged carefully (a false death silences the player for the rest of the round):
        health confirmed at 0; ghost deathmatch (grey world) for 3 s; or the health bar gone
        for 6 s right after taking damage (killed, now spectating). A menu, the scoreboard or an
        overlay hides the bar too, but without damage just before. Alive again with a real bar."""
        self._no_hp_since = (self._no_hp_since or now) if hud.hp is None else None
        self._ghost_since = (self._ghost_since or now) if hud.role == "ghost" else None
        killed = (self._no_hp_since is not None and now - self._no_hp_since > 6
                  and 0 < self._no_hp_since - self._last_drop < 2 and self.in_round)
        ghost = self._ghost_since is not None and now - self._ghost_since > 3
        if not self.dead and ((self.hp_ok == 0 and old_hp) or ghost or killed):
            self.dead = True
            self.stop_all()
            self.game.on_death()
            self.game.events.add("status", "You died: you're out until the next round. Wait quietly; "
                                           "don't talk about the round (the living can't hear you, and ghosting is banned).")
        elif self.dead and self.hp_ok and hud.hp and hud.role not in ("ghost", None):
            self.dead = False
            self.game.on_respawn()
            self.game.events.add("status", "You're alive again (new round).")

    def _round_tick(self, role: str | None, now: float) -> None:
        """Round boundary: the grey "no active round" box (round over, then preparing) after a
        round we took part in. Debounced to one boundary per round."""
        if role in ("traitor", "innocent", "detective", "ghost"):
            self.in_round = True
        elif role == "none" and self.in_round and now - self.last_round_boundary > 60:
            self.in_round = False
            self.last_round_boundary = now
            self.game.on_round_boundary()

    def _check_blocked(self, frame, now: float) -> None:
        """Walking forward but the view doesn't change: we're pressed against something."""
        small = np.asarray(frame.convert("L").resize((96, 54)), np.float32)[10:44, 24:72]
        prev, self._prev_small = self._prev_small, small
        if prev is None or not self.walking() or not self.instincts or not self.game.model_playing():
            self._still_since = None
            return
        pose = self.game.pose.current(0.4) if getattr(self.game, "pose", None) else None
        if pose is not None:
            # exact: the position doesn't change although the legs push
            if pose.hspeed() < 25.0 and not self.game.mapnav.active:
                self._still_since = self._still_since or now
                if now - self._still_since > 0.6:
                    self.stop_move()
                    self._still_since = None
                    self.last_blocked = now
                    self.game.events.add("instinct", "walking but not moving (blocked): stopped walking")
            else:
                self._still_since = None
            return
        if now - max(self.last_model_aim, self.last_instinct_turn) < 0.5:
            self._still_since = None
            return
        # Pressed against something: the view barely changes, or (sliding along a wall, where the
        # view keeps changing) the calibrated depth says it's right in front of the face.
        depth = getattr(self.game, "depth", None)
        space = depth.fresh() if depth else None
        from .depth import CLOSENESS_M

        touching = bool(space) and "w" in self.walking() and space[2] >= CLOSENESS_M / 0.5
        if np.abs(small - prev).mean() < 0.6 or touching:
            self._still_since = self._still_since or now
            if now - self._still_since > 0.6:
                self.stop_move()
                self._still_since = None
                self.last_blocked = now
                self.game.events.add("instinct", "walking but not moving (blocked): stopped walking")
        else:
            self._still_since = None

    # sound instincts ------------------------------------------------------------------
    # sound category -> how loud it must be to count (C4 warnings)
    THREATS = {"gunshot": -34.0, "explosion": -34.0, "scream": -30.0,
               "footsteps": -30.0, "C4 beeping": -40.0, "knife": -30.0, "melee": -30.0}

    def on_sound(self, ev: audio.SoundEvent) -> None:
        cats = [part.split(":")[0].strip() for part in ev.label.split(" + ")]
        # react to the most threatening sound in the mix
        cat = min(cats, key=lambda c: list(self.THREATS).index(c) if c in self.THREATS else 99)
        now = time.monotonic()
        own = self.shooting or now - self.last_fire < 0.3
        if "gunshot" in cats and not own:
            # our own gun is heard too (straight ahead): that's no one shooting at us
            self._last_gunshot = (now, ev.bearing)
        if any(c in ("knife", "melee") for c in cats) or "silenced" in ev.label.lower():
            self._last_quiet_attack = (now, ev.bearing)
        if not self.instincts:
            return
        if cat == "C4 beeping" and ev.level_db >= self.THREATS[cat]:
            self.game.events.add("instinct", f"beeping {audio.bearing_text(ev.bearing)}: possible C4")
            return
        # Sounds never turn the view on their own (the model hears them in the digest); the
        # only sound-driven turn is finishing a hit reaction whose shots turned out to be behind.
        v = self._verify
        if v and now < v["until"] and cat == v["label"]:
            self._verify = None
            if abs(ev.bearing) > 20:
                # Still off-centre after turning b toward it, so it was behind (true bearing
                # 180-b), which leaves exactly 180-2b to go.
                b = v["bearing"]
                rest = math.copysign(180 - 2 * abs(b), b)
                if abs(rest) > 5:
                    self._turn(rest, f"{ev.label} was behind: turned {rest:+.0f}° more")

    def under_fire(self, within: float = 4.0) -> bool:
        return time.monotonic() - self.last_shot_hit < within

    def _classify_hit(self, now: float) -> tuple[str, float | None]:
        """Why we lost health: ("shot", bearing), ("attacked", bearing or None) for a knife,
        crowbar or silenced gun, ("hazard"|"fall"|"water", None) for the environment, or
        ("unknown", None). Damage without a gunshot used to count as the environment, so a
        knife in the back got no reaction at all; now the environment has to be shown: the map
        says we stand in a hurt volume or water, or we just landed from a height."""
        gs = self._last_gunshot
        if gs is not None and now - gs[0] < 1.0:
            return "shot", gs[1]
        qa = getattr(self, "_last_quiet_attack", None)
        if qa is not None and now - qa[0] < 1.2:
            return "attacked", qa[1]
        g = self.game
        maps = getattr(g, "maps", None)
        pose = g.pose.current(0.6) if getattr(g, "pose", None) else None
        if maps is not None and maps.nav is not None and pose is not None:
            what = maps.environment_at(pose.feet, hurting=True)
            if what:
                return what, None
            hist = [p for p in g.pose.history if now - p.t < 1.5]
            if hist and max(p.eye[2] for p in hist) - pose.eye[2] > 150:
                return "fall", None
        return "unknown", None

    def _on_hit(self) -> None:
        now = time.monotonic()
        self.last_hit = now
        kind, bearing = self._classify_hit(now)
        self.last_hurt_kind = kind
        if kind in ("shot", "attacked"):
            self.last_shot_hit = now   # self-defence: may_shoot allows firing back for a moment
        if not self.instincts or not self.game.model_playing():
            return
        roam = getattr(self.game, "roam", None)
        if roam is not None and roam.enabled:
            roam.hold(1.5)
        g = self.game
        if kind in ("hazard", "fall", "water"):
            survival = getattr(g, "survival", None)
            if kind == "hazard" and survival is not None:
                survival.escape("hurt by the map (lava, fire, a trap)")
                return
            g.events.add("instinct", {"fall": "hurt by a fall", "water": "drowning: get out of the water",
                                      "hazard": "hurt by the map (lava, fire, a trap)"}[kind])
            return
        walking = self.walking()
        if kind == "unknown":
            # No gunshot, no blade heard and nothing on the map that hurts here.
            if walking:
                # most likely what we walked into (a cactus, fire): back off it
                lease = g.exe.acquire("reflex", Prio.SURVIVAL, Ch.LEGS, ttl=0.6)
                if lease is not None:
                    lease.stop_legs()
                    lease.walk(["s"], 500)
                g.events.add("instinct", "hurt without a gunshot while walking: probably the environment "
                                         "(cactus, fire, a fall); stepped back. Not a reason to shoot anyone")
                return
            # standing still: maybe an unheard knife. Look behind, where an attacker would be,
            # but don't fire: no gunshot, no blade heard, nobody proven
            g.events.add("instinct", "hurt by something I didn't hear (no gunshot): checking behind")
            bearing = 180.0
        elif walking:   # walking on while being shot is how you die
            lease = g.exe.acquire("reflex", Prio.COMBAT, Ch.LEGS, ttl=0.5)
            if lease is not None:
                lease.stop_legs()
            g.events.add("instinct", "hit: stopped walking")
        tracker = getattr(g, "tracker", None)
        if tracker is not None and tracker.detector.available:
            tracker.defend(bearing if bearing is not None else 180.0, kind)
            return
        if bearing is not None and abs(bearing) > 10:   # no person detector: at least face it
            self._turn(bearing, f"hit: faced the shots {audio.bearing_text(bearing)}", verify="gunshot")

    def _turn(self, yaw: float, what: str, verify: str | None = None) -> None:
        """A reflex turn. It overrides the model's last aim (seconds old by the time anything
        hits us) but never turns away from something we're shooting at."""
        g = self.game
        if not g.input_allowed() or not g.model_playing() or self.shooting:
            return
        lease = g.exe.acquire("reflex", Prio.COMBAT, Ch.VIEW, ttl=0.6)
        if lease is None:
            return
        lease.turn(yaw, 0.0, 70)
        if verify:
            self._verify = {"label": verify, "bearing": yaw, "until": time.monotonic() + 1.5}
        g.events.add("instinct", what, yaw=round(yaw, 1))
