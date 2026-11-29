"""The fast loop that runs between model turns.

The model sets intent (walk, shoot, turn) and these keep going in the background until it
changes them. Instincts react within ~100 ms without the model: facing sounds that matter,
resolving front/back ambiguity, reloading when the clip runs dry, stopping when blocked.
Choosing targets and aiming at players stays with the model.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import audio
from .brain import P, T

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
        self.last_model_aim = 0.0
        self.last_instinct_turn = 0.0
        self._last_gunshot: tuple[float, float] | None = None  # (time, bearing)
        self._still_since: float | None = None
        self._unstuck_t = 0.0
        self._gunfire_t = 0.0
        self._grey_since: float | None = None
        self._unstick_log: list[float] = []
        self.last_blocked = 0.0                  # when walking last got blocked (roam reads it)
        self._prev_small: np.ndarray | None = None
        self.walking_blocked = False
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
        self._reloaded_at = -1e9
        self._reload_check = 0.0
        self.last_hurt_kind = ""       # how the last damage was explained (see _classify_hit)

    # what the body is doing (the brain drives it; see brain.py) ----------------------
    @property
    def shooting(self) -> bool:
        brain = getattr(self.game, "brain", None)
        return bool(brain and brain.firing)

    def stop_all(self) -> None:
        brain = getattr(self.game, "brain", None)
        if brain is not None:
            brain.cancel("all", why="stopped")
            brain._hold(set())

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
        self._reload_tick(hud, now)
        self._check_blocked(frame, now)

    RELOAD_LOW = 0.4      # below this, top up the clip once things are quiet

    def _reload_tick(self, hud, now: float) -> None:
        """Reload like a player: when the clip runs dry in a fight, and when it's low once things
        are quiet (not shooting for a few seconds, nobody shooting at us). A clip still empty a
        while after reloading means no reserve ammo: tell the models to switch weapons."""
        g = self.game
        if not (self.instincts and g.model_playing() and g.input_allowed()) or hud.ammo is None:
            return
        if self._reload_check and now > self._reload_check:
            self._reload_check = 0.0
            if hud.ammo <= 0.01:
                g.events.add("instinct", "out of ammo for this gun (still empty after reloading): switch weapons "
                                         "(tap 2 pistol, tap 3 primary) or pick up ammo")
        if now < self.reloading_until:
            return
        why = None
        if self.shooting and hud.ammo <= 0.01:
            why = "clip empty: reloading"
        elif (hud.ammo < self.RELOAD_LOW and not self.shooting and now - self.last_fire > 3.0
              and not self.under_fire(3.0) and now - self._reloaded_at > 6.0):
            why = f"clip at {hud.ammo:.0%} and things are quiet: reloading"
        if why is None:
            return
        g.input.tap(g.input.code("r"), 0.04)
        self.reloading_until = now + 2.0      # TTT reloads take ~1.5-3 s
        self._reloaded_at = now
        self._reload_check = now + 3.5
        g.events.add("instinct", why)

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
        """Round boundary from the HUD: the grey "no active round" box (round over, then
        preparing) after a round we took part in, held for a few seconds (a menu over the box,
        the Traitor shop, reads grey for a moment). Only without the console log, which says
        exactly when a round ends (round_over)."""
        if role in ("traitor", "innocent", "detective", "ghost"):
            self.in_round = True
            self._grey_since = None
            return
        con = getattr(self.game, "conlog", None)
        if con is not None and con.round_state is not None:
            return
        if role == "none":
            self._grey_since = self._grey_since or now
            if now - self._grey_since > 3.0:
                self.round_over(now)
        else:
            self._grey_since = None

    def round_over(self, now: float) -> None:
        """The round ended (the console's round state, or the HUD): one boundary per round."""
        if self.in_round and now - self.last_round_boundary > 60:
            self.in_round = False
            self.last_round_boundary = now
            self.game.on_round_boundary()

    def _check_blocked(self, frame, now: float) -> None:
        """One progress check for every way the legs are driven (a route, roaming, the model's
        own keys): pushing but not moving means something is in the way (a kerb, a fence, the
        side of a pit). With the exact position: the position doesn't change; without it: the
        view barely changes. The body then gets itself out (reflex.Unstick: crouch jumps, the
        way it was pushing first, then toward the highest floor in reach, then the sides and
        back) and whoever drives the legs carries on or replans. If even that fails twice, the
        driver is told it's stuck there and must choose something else."""
        small = np.asarray(frame.convert("L").resize((96, 54)), np.float32)[10:44, 24:72]
        prev, self._prev_small = self._prev_small, small
        brain = getattr(self.game, "brain", None)
        legs = brain.winners.get(T.LEGS) if brain is not None else None
        if (prev is None or not self.walking() or not self.instincts or not self.game.model_playing()
                or legs is None or legs.kind == "unstick"):
            self._still_since = None
            return
        pose = self.game.pose.current(0.4) if getattr(self.game, "pose", None) else None
        stuck = pose.hspeed() < 25.0 if pose is not None else np.abs(small - prev).mean() < 0.6
        if not stuck or now - legs.started < 0.4:
            self._still_since = None
            return
        self._still_since = self._still_since or now
        if now - self._still_since < 0.6:
            return
        self._still_since = None
        self.last_blocked = now
        if now - self._unstuck_t < 2.0:
            return                     # just tried: give the driver a moment to choose differently
        self._unstuck_t = now
        self._unstick_log = [t for t in self._unstick_log if now - t < 20] + [now]
        if len(self._unstick_log) > 2:
            self._unstick_log.clear()
            brain.finish(legs, "failed: stuck here, jumping out didn't work; choose another way")
            self.game.events.add("instinct", "stuck: jumping out failed twice; that way is closed")
            return
        if legs.kind == "keys":
            brain.finish(legs, "failed: walking but not moving (stuck)")   # raw keys don't replan
        brain.add("unstick", T.LEGS | T.HANDS, P.SURVIVAL - 1, "body", args={"push": brain.pushing_rel},
                  why=f"pushing but not moving ({legs.kind} #{legs.id})", ttl=5.0)
        self.game.events.add("instinct", "pushing but not moving: getting out")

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
        if (any(c in ("knife", "melee") for c in cats) or "silenced" in ev.label.lower()) and not own:
            self._last_quiet_attack = (now, ev.bearing)   # our own swings and silenced shots don't count
        if not self.instincts:
            return
        if cat == "C4 beeping" and ev.level_db >= self.THREATS[cat]:
            self.game.events.add("instinct", f"beeping {audio.bearing_text(ev.bearing)}: possible C4")
            return
        # Gunfire right next to us that isn't in front: someone may be shooting at us and missing.
        # Turn to it and get out of the line of fire like a player would; never shoot on a sound.
        if ("gunshot" in cats and not own and ev.level_db >= self.CLOSE_GUNFIRE_DB and abs(ev.bearing) > 30
                and self.game.model_playing() and now - self._gunfire_t > 3.0):
            self._gunfire_t = now
            rf = getattr(self.game, "reflexes", None)
            if rf is not None:
                rf.defend(ev.bearing, "gunfire")
            return
        # Other sounds never turn the view on their own: the models hear them in the digest.

    CLOSE_GUNFIRE_DB = -22.0     # louder than this: a gun going off within a few metres

    def under_fire(self, within: float = 4.0) -> bool:
        return time.monotonic() - self.last_shot_hit < within

    def _classify_hit(self, now: float) -> tuple[str, float | None]:
        """Why we lost health: ("shot", bearing), ("attacked", bearing or None) for a knife,
        crowbar or silenced gun, ("hazard"|"fall"|"water", None) for the environment, or
        ("unknown", None). Damage without a gunshot used to count as the environment, so a
        knife in the back got no reaction at all; now the environment has to be shown: the map
        says we stand in a hurt volume or water, or we just landed from a height."""
        g = self.game
        maps = getattr(g, "maps", None)
        pose = g.pose.current(0.6) if getattr(g, "pose", None) else None
        if maps is not None and maps.nav is not None and pose is not None:
            # the map's word first: standing in a hurt volume, or just landed from a height,
            # explains the damage better than someone else's fight heard nearby
            what = maps.environment_at(pose.feet, hurting=True)
            if what:
                return what, None
            hist = [p for p in g.pose.history if now - p.t < 1.5]
            if hist and max(p.eye[2] for p in hist) - pose.eye[2] > 150:
                return "fall", None
        gs = self._last_gunshot
        if gs is not None and now - gs[0] < 1.0:
            return "shot", gs[1]
        qa = getattr(self, "_last_quiet_attack", None)
        if qa is not None and now - qa[0] < 1.2:
            return "attacked", qa[1]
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
            if kind == "hazard":
                g.reflexes.escape("hurt by the map (lava, fire, a trap)")
                return
            g.events.add("instinct", {"fall": "hurt by a fall", "water": "drowning: get out of the water",
                                      "hazard": "hurt by the map (lava, fire, a trap)"}[kind])
            return
        rf = g.reflexes
        if kind == "unknown":
            # No gunshot, no blade heard and nothing on the map that hurts here.
            if self.walking():
                # most likely what we walked into (a cactus, fire): back off it
                rf.step_back("hurt while walking")
                g.events.add("instinct", "hurt without a gunshot while walking: probably the environment "
                                         "(cactus, fire, a fall); stepped back. Not a reason to shoot anyone")
                return
            # standing still: maybe an unheard knife. Look behind, where an attacker would be,
            # but don't fire: no gunshot, no blade heard, nobody proven
            g.events.add("instinct", "hurt by something I didn't hear (no gunshot): checking behind")
            bearing = 180.0
        elif self.walking():   # walking on while being shot is how you die
            g.events.add("instinct", "hit: stopping to fight back")
        rf.defend(bearing if bearing is not None else 180.0, kind)
