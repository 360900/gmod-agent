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

    def stop_move(self) -> None:
        with self._lock:
            for k in MOVE_KEYS:
                code = self.game.input.code(k)
                self._releases.pop(code, None)
                self.game.input.release(code)

    def shoot(self, ms: float, interval_ms: float) -> None:
        """Fire for ms: hold attack (automatic weapons) or tap every interval_ms (semi-auto)."""
        with self._lock:
            until = time.monotonic() + min(ms, 4000) / 1000
            attack = self.game.input.code("mouse1")
            if interval_ms <= 0:
                self.game.input.press(attack)
                self._fire = {"until": until, "interval": 0, "next": 0}
            else:
                self._fire = {"until": until, "interval": max(0.05, interval_ms / 1000), "next": 0}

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
        if (self.instincts and self.shooting and g.model_playing()
                and hud.ammo is not None and hud.ammo <= 0.01):
            self.stop_shoot()
            if g.input_allowed():
                g.input.tap(g.input.code("r"), 0.04)
                g.events.add("instinct", "clip empty: stopped shooting and reloaded")
        self._check_blocked(frame, now)
        self._check_hazard(frame)
        self._walk_assist(now)

    def _walk_assist(self, now: float) -> None:
        """Walking forward into a wall: steer toward the more open side in small steps, or stop
        at a dead end. Never right after the model aimed, never while shooting."""
        g = self.game
        nav = getattr(g, "navigator", None)
        if nav is not None and nav.active:
            return   # the navigator steers (toward its goal, around what's in the way)
        depth = getattr(g, "depth", None)
        space = depth.fresh() if depth else None
        roam = getattr(g, "roam", None)
        if roam is not None and roam.driving:
            return  # roaming steers by itself
        if (not space or not self.instincts or not g.model_playing() or self.shooting
                or g.input.code("w") not in g.input.held or now - self.last_model_aim < 0.8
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
        if not g.act_lock.acquire(blocking=False):
            return
        try:
            g.turn(step, 0.0, 80)
        finally:
            g.act_lock.release()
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
            self.game.events.add("status", "You died: you're out until the next round. Wait quietly; "
                                           "don't talk about the round (the living can't hear you, and ghosting is banned).")
        elif self.dead and self.hp_ok and hud.hp and hud.role not in ("ghost", None):
            self.dead = False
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

    def _check_hazard(self, frame) -> None:
        """Remember the lava and fire in view, and stop walking forward onto it (seen now or
        remembered), whoever is steering."""
        g = self.game
        hz_map = getattr(g, "hazards", None)
        if hz_map is None:
            return
        now = time.monotonic()
        hz_map.move(now)
        if not g.model_playing():
            return
        from PIL import Image as PILImage

        from .depth import horizon
        from .nav import SMALL_W, hazard_ahead, hazard_mask

        rgb = np.asarray(frame.resize((SMALL_W, max(1, round(frame.height * SMALL_W / frame.width))), PILImage.BILINEAR))
        hz = horizon(g.input.pitch, g.fov)
        hz_map.observe(hazard_mask(rgb, hz), g.input.pitch, g.fov, now)
        if not self.instincts or g.input.code("w") not in g.input.held:
            return
        if hazard_ahead(rgb, hz) or hz_map.blocked(0.0, length=90.0):
            self.stop_move()
            if not hz_map.blocked(180.0, length=80.0):
                self.walk(["s"], 400)
            g.events.add("instinct", "lava or fire right ahead: stopped" +
                         ("" if hz_map.blocked(180.0, length=80.0) else " and stepped back"))

    def _check_blocked(self, frame, now: float) -> None:
        """Walking forward but the view doesn't change: we're pressed against something."""
        small = np.asarray(frame.convert("L").resize((96, 54)), np.float32)[10:44, 24:72]
        prev, self._prev_small = self._prev_small, small
        if prev is None or not self.walking() or not self.instincts or not self.game.model_playing():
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
        if "gunshot" in cats:
            self._last_gunshot = (time.monotonic(), ev.bearing)
        if not self.instincts:
            return
        if cat == "C4 beeping" and ev.level_db >= self.THREATS[cat]:
            self.game.events.add("instinct", f"beeping {audio.bearing_text(ev.bearing)}: possible C4")
            return
        # Sounds never turn the view on their own (the model hears them in the digest); the
        # only sound-driven turn is finishing a hit reaction whose shots turned out to be behind.
        now = time.monotonic()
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

    def _on_hit(self) -> None:
        now = time.monotonic()
        self.last_hit = now
        shot = self._last_gunshot is not None and now - self._last_gunshot[0] < 1.0
        if shot:
            self.last_shot_hit = now
        if not self.instincts or not self.game.model_playing():
            return
        roam = getattr(self.game, "roam", None)
        if roam is not None and roam.enabled:
            roam.hold(1.5)
        if not shot:
            hm = getattr(self.game, "hazards", None)
            if hm is not None and hm.near():
                return self._escape_hazard(hm, now)
            # Damage with no gunshot: a cactus, fire, a fall, drowning. Back off what we walked into.
            was_walking = bool(self.walking())
            self.stop_move()
            if was_walking:
                self.walk(["s"], 500)
            self.game.events.add("instinct", "hurt without any gunshot: the environment (cactus, fire, a "
                                 "fall, water), not a player" + ("; stepped back" if was_walking else ""))
            return
        if self.walking():   # walking on while being shot is how you die
            self.stop_move()
            self.game.events.add("instinct", "hit: stopped walking")
        t, bearing = self._last_gunshot
        if time.monotonic() - t < 0.6 and abs(bearing) > 10:
            self._turn(bearing, f"hit: faced the shots {audio.bearing_text(bearing)}", verify="gunshot")

    ESCAPE_HEADINGS = (180.0, 135.0, -135.0, 90.0, -90.0, 45.0, -45.0, 0.0)   # the way we came first

    def _escape_hazard(self, hm, now: float) -> None:
        """Burning in lava or fire: standing still is the worst. Head the shortest way out of
        what we remember of it (back where we came from on a tie) and walk out jumping."""
        if now < getattr(self, "_escape_until", 0.0):
            return   # already on the way out
        g = self.game
        heading = min(self.ESCAPE_HEADINGS, key=lambda h: (hm.extent(h), self.ESCAPE_HEADINGS.index(h)))
        self.stop_move()
        self.last_model_aim = time.monotonic()   # other instincts keep out of it
        g.turn(heading, 0.0, min(250.0, abs(heading) * 1.5))
        self.walk(["w", "space"], 1200)
        self._escape_until = time.monotonic() + 1.2
        where = "back the way we came" if abs(heading) > 150 else f"{heading:+.0f}°"
        g.events.add("instinct", f"burning in lava or fire: jumped out, {where}")

    def _turn(self, yaw: float, what: str, verify: str | None = None) -> None:
        g = self.game
        now = time.monotonic()
        # never fight the model: not while it acts, just aimed, or is shooting at something
        if (now - self.last_model_aim < 0.8 or now - self.last_instinct_turn < 0.35 or self.shooting
                or not g.input_allowed() or not g.model_playing() or not g.act_lock.acquire(blocking=False)):
            return
        try:
            g.turn(yaw, 0.0, 70)
            self.last_instinct_turn = time.monotonic()
            if verify:
                self._verify = {"label": verify, "bearing": yaw, "until": self.last_instinct_turn + 1.5}
        finally:
            g.act_lock.release()
        g.events.add("instinct", what, yaw=round(yaw, 1))
