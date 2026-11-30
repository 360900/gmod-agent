"""The running game session: capture, input, focus, audio, events, and the facts the models read."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from . import audio, view
from .winutil import IS_WINDOWS

if IS_WINDOWS:
    from . import audio_win as audio_io
    from .capture_win import WindowCapture
    from .focus_win import FocusGuard
    from .inputdev_win import VirtualInput
else:
    from gi.repository import GLib

    audio_io = audio
    from .capture import WindowCapture
    from .focus import FocusGuard
    from .inputdev import VirtualInput

log = logging.getLogger(__name__)


@dataclass
class Config:
    game_dir: Path | None = None
    window_class: str = r"steam_app_4000|hl2_linux|gmod"
    audio_app: str = r"^Garry's Mod$"  # regex on PipeWire application.name
    fov: float | None = None          # fov_desired; read from the game config when None
    sensitivity: float | None = None
    m_yaw: float | None = None
    m_pitch: float | None = None
    ptt_key: str = "x"
    keyboard_layout: str | None = None  # e.g. "de" or "fr(azerty)"; detected when None
    voice_device: str | None = None     # Windows: playback device for the voice (a virtual cable)
    rvc_model: str | None = None        # Applio voice model name or .pth: converts the TTS voice
    rvc_pitch: int = 0                  # semitones for the voice conversion
    focus_guard: bool = True
    listen: bool = True
    speak: bool = True
    hear_voice: bool = True    # also play the bot's voice on the user's default output
    player_name: str = ""      # the in-game name, so the planner recognizes itself
    voice: str = "pocket"      # text-to-speech voice, see speech.Voice (Pocket TTS as MrHat)
    speech_model_dir: Path | None = None
    instincts: bool = True     # the shoot-back reflex
    actor: str = "auto"        # the small vision model: auto (llama.cpp), off, or an OpenAI-compatible URL
    actor_model: str = "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
    planner_model: str = "sonnet"
    planner_api_key: bool = False   # let Claude Code use ANTHROPIC_API_KEY instead of its login
    watch: bool = False        # play nothing: the models decide and log, no input reaches the game
    shoot: bool = True         # off: the trigger is never pulled, by the actor or the reflex (a walk-only run)

@dataclass
class Event:
    id: int
    t: float
    kind: str      # action | sound | heard | said | chat | game | hit | status | system | note |
                   # instinct (the shoot-back reflex) | intent (what the legs and hands ran into)
    text: str
    data: dict = field(default_factory=dict)

    def as_dict(self, now: float) -> dict:
        return {"id": self.id, "ago": round(now - self.t, 2), "wall": time.time() - (now - self.t),
                "kind": self.kind, "text": self.text, "data": self.data}


class EventLog:
    def __init__(self, size: int = 2000):
        self.items: deque[Event] = deque(maxlen=size)
        self.next_id = 1
        self.cond = threading.Condition()

    def add(self, kind: str, text: str, **data) -> Event:
        with self.cond:
            ev = Event(self.next_id, time.monotonic(), kind, text, data)
            self.next_id += 1
            self.items.append(ev)
            self.cond.notify_all()
        log.info("[%s] %s", kind, text)
        return ev

    def since(self, after_id: int) -> list[Event]:
        with self.cond:
            return [e for e in self.items if e.id > after_id]

TURN_RATE_MIN, TURN_RATE_MAX = 15.0, 200.0   # mouse counts per ms (227 counts/deg: 66 to 880 deg/s)
def shoot_back(on_screen) -> str:
    """What to answer when shot at, given the numbers on the frame."""
    if not on_screen:
        return "Nobody is on the screen: the shooter is out of sight. Turn to find them (look = left, right or behind)."
    who = on_screen[0] if len(on_screen) == 1 else f"their number ({', '.join(on_screen[:-1])} or {on_screen[-1]})"
    return f"SHOOT BACK NOW at the person who is aiming at you: shoot = {who}."


STUCK = ('THE LEGS ARE BLOCKED: the player walks against something and does not move. The same "go" does not work now. '
         "Turn the eyes away from it (look = left, right or behind) and go where the way is open.")
TRIED_S = 20.0          # both gun keys pressed within this and still no gun in hand: there is none
GROUND_UP = 15.0        # degrees: eyes higher than this and the ground of the next steps is out of the picture
FLOOR_AHEAD = 160.0     # units in front of the body that floor_text looks at
DROP = 60.0             # a step down of less than this (1.5 m) is not worth a line
SEARCH = ("THE CROSSHAIR IS ON A DEAD BODY that nobody has searched. Walk up to it (go = point, point = 500,500) "
          "and search it (key = use).")
STUCK_DOOR = "THE LEGS ARE BLOCKED BY A CLOSED DOOR right ahead. key = use opens it."
NOTE_S = 2.0                                 # how long a hit, a sound or a blocked step stays news
NEWS_S = 10.0                                # and what was said or announced


class InputBlocked(RuntimeError):
    pass


class Game:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.events = EventLog()
        self.act_lock = threading.Lock()   # calibration owns the mouse meanwhile
        self.paused = False
        self.overlay_open = False   # the Steam overlay covers the game (see steam_overlay.py)
        self.speech = None   # set by speech.attach()
        self.listener = None
        self.speaker = None
        self.speaker_error = ""   # why there is no speaker although speaking is on
        self.analyzer = None
        self.links = None
        self.turn_log: deque = deque(maxlen=400)   # (time, yaw, pitch) of every turn
        self.yaw_total = 0.0                       # all yaw turned since start: a heading reference
        self._mouse_was_free = False
        self._probe_t = 0.0        # when the still cursor was last nudged (see _probe_cursor)
        self.last_turn_t = 0.0
        self.turn_rate = 60.0        # mouse counts per ms at most; tuned from where the cursor drifts
        self._overshoot_t = 0.0
        self._far_t = 0.0
        self.blocked: tuple[float, str] | None = None   # (time, what) a walk failed on
        self.stuck: tuple[float, tuple | None] | None = None   # (time, where) the legs pushed without moving
        from .actor import Actor
        from .brain import Brain
        from .executor import Executor
        from .ways import Ways
        from .planner import Planner
        from .reflex import Reflexes
        from .worldmodel import WorldModel

        self.world = WorldModel(self)     # who and what is where (worldmodel.py)
        self.brain = Brain(self)          # the only way to the view, legs, stance, trigger, hands
        self.executor = Executor(self)    # the actor's answers as the body's action
        self.ways = Ways(self)            # where the legs can walk from here (ways.py)
        self.actor = Actor(self, cfg.actor, cfg.actor_model)
        self.planner = Planner(self, cfg.planner_model, api_key=cfg.planner_api_key)
        self.reflexes = Reflexes(self)
        self.conlog = None                # the console log: map, position, role, chat (conlog.py)
        self.maps = None
        self.pose = None
        self.perception = None
        self._cvars: dict[str, str] = {}

    # setup --------------------------------------------------------------------------
    def start(self) -> None:
        self._loop = None
        if not IS_WINDOWS:
            self._loop = GLib.MainLoop()
            threading.Thread(target=self._loop.run, daemon=True, name="glib").start()
        self._load_settings()
        self.focus = FocusGuard(self.cfg.window_class)
        if self.cfg.focus_guard:
            self.focus.start()
        self.focus.listeners.append(self._on_focus)
        self.capture = WindowCapture(self.cfg.window_class) if IS_WINDOWS else WindowCapture()
        self.capture.start()
        self.input = VirtualInput(self.yaw_per_count, self.pitch_per_count, layout=self.cfg.keyboard_layout)
        self.focus.on_drift = self._on_drift
        if self.cfg.listen or self.cfg.speak:
            self.links = audio_io.LinkKeeper(self.cfg.audio_app)
            if self.cfg.listen:
                self.analyzer = audio.Analyzer(self._on_sound)
                self.listener = audio_io.Listener(self.analyzer, self.links)
                self.listener.start()
            if self.cfg.speak:
                if IS_WINDOWS:
                    self.speaker = audio_io.Speaker(self.links, monitor=self.cfg.hear_voice,
                                                    device=self.cfg.voice_device, listener=self.listener)
                else:
                    self.speaker = audio_io.Speaker(self.links, monitor=self.cfg.hear_voice)
                try:
                    self.speaker.start()
                except RuntimeError as exc:
                    log.warning("Voice output unavailable: %s", exc)
                    self.speaker, self.speaker_error = None, str(exc)
            time.sleep(0.3)
            self.links.sync()
            self.links.start()
        from . import speech
        from .body import Body
        from .depth import DepthSense
        from .maps import MapManager
        from .perceive import Perception
        from .pose import PoseTracker

        self.body = Body(self, instincts=self.cfg.instincts)
        self.body.start()
        self.depth = DepthSense(self)
        self.depth.start()
        self.pose = PoseTracker(self)
        self.maps = MapManager(self)
        self.pose.listeners += [self.maps.on_pose, self.reflexes.on_pose]
        self.pose.start()
        self.perception = Perception(self)
        threading.Thread(target=self.perception.detector.warm_up, daemon=True, name="detector-warmup").start()
        self.perception.start()
        from .conlog import ConsoleLog

        self.conlog = ConsoleLog(self)
        self.conlog.listeners.append(self._on_console)
        self.conlog.start()
        self.brain.start()
        speech.attach(self)
        self.actor.start()
        self.planner.start()
        threading.Thread(target=self._watchdog, daemon=True, name="watchdog").start()
        self.events.add("system", f"Started: {self.capture.width}x{self.capture.height}, "
                        f"fov {self.fov:g} (hfov {view.Projection(self.fov, 16, 9).hfov:.1f}), "
                        f"{1 / self.yaw_per_count:.1f} counts/deg, focus guard {self.focus.backend}"
                        + (" (watching only: no input)" if self.cfg.watch else ""))

    def _load_settings(self) -> None:
        if self.cfg.game_dir is None:
            self.cfg.game_dir = find_game_dir()
        if self.cfg.game_dir:
            self._cvars = view.read_source_cvars(self.cfg.game_dir / "cfg")
        cv = self._cvars
        self.fov = self.cfg.fov or float(cv.get("fov_desired", 75))
        sens = self.cfg.sensitivity or float(cv.get("sensitivity", 3))
        m_yaw = self.cfg.m_yaw or float(cv.get("m_yaw", 0.022))
        m_pitch = self.cfg.m_pitch or float(cv.get("m_pitch", 0.022))
        self.nominal_yaw_per_count = abs(m_yaw * sens)
        self.nominal_pitch_per_count = m_pitch * sens  # negative m_pitch = inverted mouse
        self.yaw_per_count = self.nominal_yaw_per_count
        self.pitch_per_count = self.nominal_pitch_per_count
        from . import calibrate
        self.apply_calibration(calibrate.load(), log_it=False)
        if float(cv.get("m_customaccel", 0)) != 0:
            log.warning("m_customaccel is on in the game; degree aiming will be off")

    def apply_calibration(self, cal: dict, log_it: bool = True) -> None:
        """Scale factors measured by calibrate.run (1.0 = the game config was exact)."""
        self.calibration = cal
        self.yaw_per_count = self.nominal_yaw_per_count / cal.get("yaw_scale", 1.0)
        self.pitch_per_count = self.nominal_pitch_per_count / cal.get("pitch_scale", 1.0)
        if hasattr(self, "input"):
            self.input.yaw_per_count = self.yaw_per_count
            self.input.pitch_per_count = self.pitch_per_count
        if log_it:
            self.events.add("system", f"Calibration applied: yaw x{cal.get('yaw_scale', 1):.4f}, "
                                      f"pitch x{cal.get('pitch_scale', 1):.4f}")

    def open_overlay(self, url: str) -> None:
        if IS_WINDOWS:
            raise RuntimeError(f"the floating overlay is Linux-only; open {url} in a browser instead")
        from . import overlay

        overlay.close(getattr(self, "overlay_proc", None), self.focus)
        self.overlay_proc = overlay.launch(url, self.focus)

    def stop(self) -> None:
        for part in (self.actor, self.planner):
            try:
                part.stop()
            except Exception:
                log.exception("stop")
        if self.conlog is not None:
            self.conlog.stop()
        if getattr(self, "depth", None):
            self.depth.stop()
        if self.perception is not None:
            self.perception.detector.stop()
        if getattr(self, "overlay_proc", None):
            from . import overlay

            overlay.close(self.overlay_proc, self.focus)
        for part in (self.speaker, self.listener, self.links):
            if part:
                part.stop()
        if self.speech:
            self.speech.stop()
        try:
            self.input.close()
        except Exception:
            pass
        self.capture.stop()
        self.focus.stop()
        if self._loop is not None:
            self._loop.quit()

    # guards -------------------------------------------------------------------------
    def _on_focus(self, focused: bool) -> None:
        if not hasattr(self, "body"):
            return  # still starting up: nothing is held yet
        if not focused:
            self.stop_driving("focus lost")
            self.body.stop_all()
            self.input.release_all(protected=True)
            self.events.add("system", "Game lost focus: input paused, keys released")
        else:
            self.events.add("system", "Game focused again")

    OVERLAY_MSG = ("The Steam overlay is open over the game (the user is in Steam): input and frames are "
                   "paused until it closes.")

    def check_overlay_now(self) -> None:
        """A fresh look for the Steam overlay, right before typing or clicking: keys would land in
        Steam (a friend's chat) otherwise. The vision loop also checks ten times a second."""
        from .steam_overlay import is_open

        try:
            if is_open(self.capture.frame(after=time.monotonic(), timeout=0.15)):
                self.set_overlay(True)
        except Exception:
            pass
        if self.overlay_open:
            raise InputBlocked(self.OVERLAY_MSG)

    def set_overlay(self, open_: bool) -> None:
        if open_ == self.overlay_open:
            return
        self.overlay_open = open_
        if open_:
            if hasattr(self, "body"):
                self.body.stop_all()
            self.stop_driving("Steam overlay open")
            self.input.release_all(protected=True)
            self.events.add("system", "Steam overlay opened: input and frames paused, keys released")
        else:
            self.events.add("system", "Steam overlay closed")

    def check_input(self) -> None:
        if self.paused:
            raise InputBlocked("Paused from the web UI. Wait; do not try to resume yourself.")
        if self.overlay_open:
            raise InputBlocked(self.OVERLAY_MSG)
        if not self.focus.focused:
            raise InputBlocked(
                f"The game window is not focused (active: {self.focus.active_class or 'unknown'}). The user "
                "switched away, which pauses the bot.")

    # rounds --------------------------------------------------------------------------
    def round_changed(self) -> None:
        """Preparing, started or over: the GOAL and the notes on players were for the state before."""
        self.planner.reset()
        self.world.forget_notes()
        self.ways.reset()

    def on_round_boundary(self) -> None:
        """Called when a round ends (console.log, or the HUD without it)."""
        self.body.dead = False
        self.round_changed()
        if self.maps is not None:
            self.maps.new_round()
        self.events.add("status", "Round over: the next round starts soon")

    def input_allowed(self) -> bool:
        return not self.paused and self.focus.focused and not self.overlay_open

    def playing(self) -> bool:
        """The bot is on (not paused from the web UI): senses and models run."""
        return not self.paused

    def driving(self) -> bool:
        """Input may reach the game: playing, not only watching, and the game in front."""
        return self.playing() and not self.cfg.watch and self.input_allowed()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            self.stop_driving("paused")
            self.body.stop_all()
            self.input.release_all(protected=True)
        self.events.add("system", "Paused from the web UI" if paused else "Resumed from the web UI")

    def stop_driving(self, why: str) -> None:
        """Every intent ends and the brain lets go of every key: nothing resumes on its own."""
        self.brain.cancel("all", why=why)
        self.brain._hold(set())

    def on_death(self) -> None:
        self.stop_driving("died")

    def on_respawn(self) -> None:
        """A new life: the game set our view to the spawn's, so the old pitch estimate and the
        remembered surroundings are wrong (the pose tracker re-anchors both when it can read
        cl_showpos; without it, level the view)."""
        if self.pose is None or self.pose.current(1.0) is None:
            try:
                self.input.pitch = 0.0
            except AttributeError:
                pass
        depth = getattr(self, "depth", None)
        if depth is not None:
            from .depth import Surroundings

            depth.memory = Surroundings()

    def _watchdog(self) -> None:
        """Nothing stays pressed while the game isn't ours to drive."""
        while True:
            time.sleep(0.1)
            try:
                if self.input.held and (self.paused or not self.focus.focused or self.overlay_open):
                    self.input.release_all(protected=True)
            except Exception:
                log.exception("watchdog")

    def held_names(self) -> str:
        if IS_WINDOWS:
            from .inputdev_win import name_of

            return "+".join(name_of(c) for c in sorted(self.input.held)) or "none"
        from evdev import ecodes as e
        names = []
        for c in sorted(self.input.held):
            n = e.KEY.get(c) or e.BTN.get(c) or str(c)
            if isinstance(n, list | tuple):
                n = n[0]
            names.append(str(n).replace("KEY_", "").replace("BTN_", "").lower())
        return "+".join(names) or "none"

    # turning bookkeeping --------------------------------------------------------------
    def turn(self, yaw: float, pitch: float = 0.0, ms: float = 0.0) -> tuple[float, float]:
        """Every view turn goes through here. None while the game doesn't hold the mouse (a
        menu, the desktop overview): the turn would drag the desktop cursor, into hot corners."""
        if self.mouse_free():
            return 0.0, 0.0
        now = time.monotonic()
        # never faster than the game recenters the cursor: a turn that throws it to the screen
        # edge within one frame gets cut short there (and drags it toward hot corners). What's
        # cut now is turned on the next ticks: every turn is chasing an error, not a distance.
        if now - self._overshoot_t > 3.0:     # no overshoot lately: 5% faster per second of turning
            self.turn_rate = min(TURN_RATE_MAX, self.turn_rate * 1.05 ** min(0.1, now - self.last_turn_t))
        counts = max(abs(yaw) / self.input.yaw_per_count, abs(pitch) / self.input.pitch_per_count)
        budget_ms = ms if ms > 0 else 1000 / 30 * 0.8
        budget = self.turn_rate * budget_ms
        if counts > budget:
            yaw, pitch = yaw * budget / counts, pitch * budget / counts
            counts = budget
        self.last_turn_t = now
        y, p = self.input.turn(yaw, pitch, max(ms / 1000, counts / self.turn_rate / 1000))
        self.turn_log.append((time.monotonic(), y, p))
        self.yaw_total += y
        return y, p

    def _on_drift(self, frac: float) -> None:
        """The cursor got `frac` of the way from the window's middle to its edge."""
        now = time.monotonic()
        if frac > 0.4 and now - self.last_turn_t < 0.3:
            self._far_t = now          # far out during a turn: a menu freed it, or a game that recenters
            return
        # back in the middle right after: the game recenters the cursor every frame and our turn
        # outran it. Not when it stays out: that's a menu, and turning just stops (mouse_free).
        # One cut per overshoot (it comes as a burst of reports).
        if frac < 0.15 and now - self._far_t < 0.25 and now - self._overshoot_t > 0.3:
            self._overshoot_t = now
            new = max(TURN_RATE_MIN, self.turn_rate * 0.7)
            if new < self.turn_rate - 1:
                log.info("turning slower (%.0f counts/ms): the game recenters the cursor only every frame", new)
            self.turn_rate = new

    def _probe_cursor(self) -> None:
        """A cursor is only heard of when it moves, so one that lies still in a window of the game
        looks, after three seconds, like a mouse the game holds again (live: the actor took over
        every three seconds while the planner worked the round report). Nudged there and back, a
        free cursor answers with a move; a held mouse does not."""
        f, now = self.focus, time.monotonic()
        if getattr(f, "off_since", None) is None or now - f.cursor_t < 1.0 or not self.driving():
            return
        if now - self._probe_t < (1.0 if now - f.cursor_t < 4.0 else 5.0):
            return
        self._probe_t = now
        self.input.move_counts(3, 0)
        self.input.move_counts(-3, 0)

    def mouse_free(self) -> bool:
        self._probe_cursor()
        free = bool(getattr(self.focus, "cursor_free", None) and self.focus.cursor_free())
        if free != self._mouse_was_free:
            self._mouse_was_free = free
            self.events.add("system", "The game let go of the mouse (a menu or the desktop): not turning"
                            if free else "The game holds the mouse again: turning")
        return free

    def menu_open(self) -> bool:
        """A menu has the mouse, so a click goes to it and not to the gun."""
        shown = getattr(self.focus, "cursor_shown", None)   # Windows: asked directly
        return bool(shown()) if shown else self.mouse_free()

    def game_menu(self) -> bool:
        """The game's own menu or its console is up: a menu has the mouse and the position key,
        which answered before, is silent (a window of the round lets it through). That menu is
        the user's: nothing is clicked in it."""
        con = getattr(self, "conlog", None)
        return bool(con is not None and con.pos_t and self.menu_open() and time.monotonic() - con.pos_t > 1.5)

    def window_open(self) -> bool:
        """A window of the game has the mouse (a round report, the shop, a body's search window):
        the planner works those; never the game's own menu or console."""
        return self.menu_open() and not self.game_menu()

    def turned_since(self, t: float) -> tuple[float, float]:
        """Yaw and pitch turned since time t (to place what a frame of that moment showed)."""
        log_ = list(self.turn_log)
        return sum(y for s, y, _ in log_ if s > t), sum(p for s, _, p in log_ if s > t)

    def fighting(self) -> bool:
        """Firing, or a fire intent is waiting for its target: no crouch-jumping (server rule)."""
        return self.brain.firing or any(i.live and i.kind == "fire" for i in list(self.brain.intents.values()))

    def firing_at(self) -> list[str]:
        """The players a trigger is on right now (the actor's, or the reflex's)."""
        return list(dict.fromkeys(i.target["entity"] for i in list(self.brain.intents.values())
                                  if i.live and i.kind == "fire" and "entity" in i.target))

    # what the models read ---------------------------------------------------------------
    def state_text(self) -> str:
        """Alive or not, health and clip, from the HUD (a scope hides the HUD: that isn't death)."""
        body = getattr(self, "body", None)
        if body is None:
            return "unknown"
        if body.dead:
            return "dead or spectating: the player cannot act"
        h = body.hud
        if h.hp is None:
            return "alive, health not visible (a scope or a menu covers the HUD)"
        return f"alive, health {h.hp}, " + ("no gun in hand" if h.ammo is None else
                                             f"gun in hand, clip {h.ammo:.0%}" if h.ammo else "gun in hand, clip empty")

    def being_shot(self) -> bool:
        """Someone is hurting the body right now: a gunshot, a blade."""
        body = getattr(self, "body", None)
        return body is not None and time.monotonic() - body.last_hit <= NOTE_S and body.last_hurt_kind in ("shot", "attacked")

    def hurt_text(self, on_screen=()) -> str:
        """Being hurt, or not: said either way while the health bar can be read (a small model
        takes "nothing said" for anything). Shot at, it is told what to answer (`on_screen`: the
        numbers on the frame): measured on the recorded looks, it then shoots back in 24 of 24
        with the shooter's side in view (17 without) and turns to look in 12 of 12 with nobody
        in view (0 without)."""
        body = getattr(self, "body", None)
        if body is None:
            return ""
        if time.monotonic() - body.last_hit > NOTE_S:
            return "Nobody is hurting the player." if body.hud.hp is not None else ""
        what = {"shot": "by a gunshot", "attacked": "by a blade or a silenced gun", "fall": "by a fall",
                "hazard": "by fire, lava or a trap", "water": "by drowning"}.get(body.last_hurt_kind, "by something unheard")
        text = f"YOU ARE BEING HURT {what}: lost {body.last_damage} health just now."
        if not self.being_shot():
            return text
        return text + " " + shoot_back(on_screen)

    @staticmethod
    def loud(e: Event) -> str:
        """What a loud sound was, for a model; "" when it wasn't loud or says nothing (ambience)."""
        if e.kind != "sound" or e.data.get("level_db", -99) <= -34:
            return ""
        return " + ".join(x for x in (e.data.get("label") or "").split(" + ")
                          if x.split(":")[0].strip() not in ("silence", "noise", "ambience", "unknown"))

    def heard_text(self) -> str:
        """Loud sounds of the last moments, with their direction (stereo: front and back sound alike)."""
        now = time.monotonic()
        items = [e for e in self.events.since(self.events.next_id - 60) if now - e.t < NOTE_S and self.loud(e)]
        if not items:
            return "HEARD: nothing loud." if self.analyzer is not None else ""
        seen = {}
        for e in items:
            seen[self.loud(e)] = audio.bearing_text(e.data.get("bearing", 0.0))
        return "HEARD: " + "; ".join(f"{k} {v} (or behind)" for k, v in list(seen.items())[-3:])

    def news_text(self) -> str:
        """What players said (voice with who, chat) and what the game announced in the last
        seconds, oldest first: the actor judges what happens right now by it too."""
        now = time.monotonic()
        lines = []
        for e in self.events.since(self.events.next_id - 80):
            if now - e.t > NEWS_S or e.kind not in ("heard", "chat", "game", "status"):
                continue
            who = " or ".join((e.data.get("speakers") or ["someone"])[:2]) + " said" if e.kind == "heard" \
                else "chat" if e.kind == "chat" else "the game"
            lines.append(f"{now - e.t:.0f} seconds ago, {who}: {e.text[:110]}")
        return "NEWS, oldest first:\n" + "\n".join(lines[-4:]) if lines else ""

    def blocked_text(self) -> str:
        if self.blocked is None or time.monotonic() - self.blocked[0] > NOTE_S:
            return ""
        return f"BLOCKED: {self.blocked[1]}"

    def stuck_text(self) -> str:
        """Said while the legs push against something, until the body moves again. Measured on a
        body with its face to a wall: this wording, late in the text, turned its eyes away in 96%
        of looks; "BLOCKED: walking but not moving" among the other lines in 4%."""
        if self.stuck is None or time.monotonic() - self.stuck[0] > NOTE_S:
            return ""
        at = self.pose_tuple()
        if at is not None and self.stuck[1] is not None and math.dist(at[0], self.stuck[1]) > 16:
            self.stuck = None
            return ""
        return STUCK_DOOR if self._door_ahead() else STUCK

    def _door_ahead(self) -> bool:
        """A door a player opens with E, within reach in front of the body (the map has them)."""
        nav = self.maps.nav if getattr(self, "maps", None) else None
        p = self.pose.current(1.0) if self.pose is not None else None
        if nav is None or p is None:
            return False
        h = math.radians(p.yaw)
        door = nav.door_near((p.feet[0] + 48 * math.cos(h), p.feet[1] + 48 * math.sin(h), p.feet[2] + 40), 72.0)
        return door is not None and nav.doors()[door]["usable"] == "use"

    def ground_text(self) -> str:
        """The eyes point so far up that the ground near the feet is out of the picture. Whatever
        the body does, the ground belongs in it: what it steps on and what lies there show only
        there (the user's rule, after it walked into a spike pit looking at a person)."""
        if self.body.dead or self.input.pitch <= GROUND_UP:
            return ""
        return (f"THE GROUND IS NOT IN THE PICTURE: the eyes point {self.input.pitch:.0f} degrees up. "
                "Bring it back: look = down.")

    def floor_text(self) -> str:
        """Where the floor ends in the way of the body (the way it moves; standing, the way it
        looks), how far down it goes and what the fall costs (from the map: the plan where it has
        one, the solid shapes where it has none). The actor checks its own steps; this is what it
        has to check them with. What lies down there (spikes, fire, a body) only its eyes can
        tell: until they have looked down, a drop it could take is said with "look down first"."""
        nav = self.maps.nav if getattr(self, "maps", None) else None
        pose = self.pose.current(1.0) if getattr(self, "pose", None) is not None else None
        view = self.pose.world_yaw() if pose is not None else None
        if nav is None or view is None or self.body.dead:
            return ""
        way = math.degrees(math.atan2(pose.vel[1], pose.vel[0])) if pose.hspeed() > 60 else view
        if nav.locate(pose.feet) is not None:
            pr = nav.probe(pose.feet, way, FLOOR_AHEAD)
            at = pr["safe_dist"]
        else:
            pr, at = next(((p, d) for d in (48.0, 96.0, 144.0) if (p := nav.drop_ahead(pose.feet, way, d))["reason"]), ({}, 0))
        # the answers that exist are named, never "forward": measured on 28 edge frames, a line
        # that said "forward walks over the edge" made it walk on in 14-21% (5% with no line at
        # all); with these it walks on into a deadly fall in 0%, into a costly one in 4%
        why, m, away = pr.get("reason"), f"{at * 0.0254:.0f} m", "Turn away (look = left, right or behind) or go another way"
        if why == "hazard":
            return f"FIRE, LAVA OR A HURT ZONE IS {m} AHEAD. {away}."
        if why == "void":
            return f"THE FLOOR ENDS {m} AHEAD: open air, a deadly fall. {away}."
        if why != "drop" or (pr.get("drop") or 0) < DROP:
            return ""
        from .world.navgrid import ttt_fall_damage

        cost, deep = float(ttt_fall_damage(pr["drop"])), f"a drop of {pr['drop'] * 0.0254:.0f} m"
        if cost >= 100:
            return f"THE FLOOR ENDS {m} AHEAD: {deep}, a deadly fall. {away}."
        harm = f"{deep} that costs about {cost:.0f} health" if cost >= 1 else f"{deep}, no harm in the fall"
        if self.input.pitch > -25:      # the eyes are not on what is down there (measured on 19 edges: with
            # this it stands in 89% and looks down in 82%; told only "look down first" it walked on in 42%)
            return f"THE FLOOR ENDS {m} AHEAD: {harm}. Do not step off yet: go = stay and look = down, to see what is below."
        if cost >= 1:
            return f"THE FLOOR ENDS {m} AHEAD: {harm}. {away}, unless the GOAL is worth the health and nothing bad is below."
        return (f"THE FLOOR ENDS {m} AHEAD: {harm}. Walk on to drop down if nothing bad is below (spikes, fire, water), "
                "or turn away (look = left, right or behind).")

    def hand_text(self) -> str:
        """No gun in the hand (the HUD shows no clip): said with the keys that take one, and once
        both were tried, that there is none to take. Whether to hold one is the actor's call;
        live it walked a round with the crowbar out and never pressed a slot key, having been told
        neither what it held nor which key holds what."""
        h = self.body.hud
        if self.body.dead or h.hp is None or h.ammo is not None:
            return ""
        now, tapped = time.monotonic(), self.executor.tapped
        if all(now - tapped.get(k, -1e9) < TRIED_S for k in ("slot2", "slot3")):
            return "THE PLAYER HAS NO GUN: slot3 and slot2 are empty, so key = -. A gun lying on the floor is picked up by walking over it."
        return "THE PLAYER HOLDS NO GUN (a crowbar or bare hands). key = slot3 takes the big gun, key = slot2 the pistol."

    def body_text(self) -> str:
        """The game prints "Unidentified body" under the crosshair on a body nobody has searched.
        Said to the actor as plainly as blocked legs are: live, it looked at bodies and pressed E
        in 6 of 68 looks."""
        from .worldmodel import unsearched

        w = self.world
        return SEARCH if unsearched(w.crosshair_name) and time.monotonic() - w.crosshair_t < 0.6 else ""

    def note_stuck(self) -> None:
        at = self.pose_tuple()
        self.stuck = (time.monotonic(), at and at[0])
        self.events.add("intent", "walking but not moving: something is in the way")

    def note_blocked(self, what: str) -> None:
        self.blocked = (time.monotonic(), what)
        self.events.add("intent", what)

    def pose_tuple(self):
        p = self.pose.current(1.0) if self.pose is not None else None
        return None if p is None else ([round(v, 1) for v in p.eye], [round(p.pitch, 1), round(p.yaw, 1)])

    def click_at(self, fx: float, fy: float) -> None:
        """A click at a spot of the window (fractions of its size): menus and popups."""
        self.check_overlay_now()
        nx, ny = self.focus.to_desktop(fx, fy)
        self.input.click_at(nx, ny, self.input.code("mouse1"))

    def _on_console(self, kind: str, data) -> None:
        """What the console log tells (map, role, round, position): -condebug, see conlog.py."""
        if kind == "map":
            self.events.add("system", f"Map (from the console): {data}")
            if self.maps is not None:
                self.maps.set_name(str(data))
        elif kind == "role":
            self.events.add("status", f"Your role this round (from the console): {str(data).upper()}")
        elif kind == "round":
            st = int(data)
            self.round_changed()
            if st == 2:
                self.events.add("status", "Round preparing: a new round starts soon")
            elif st == 3:
                self.body.in_round = True
                self.events.add("status", "Round started")
            elif st == 4:
                self.brain.cancel("move", why="round over")
                self.body.round_over(time.monotonic())   # the exact end: compacts the agents once
        elif kind == "renamed":      # names change mid-game: the player stays who they are
            old, new = data
            self.world.rename(old, new)
            if old == self.cfg.player_name:
                self.cfg.player_name = new
            self.events.add("game", f"{old} changed their name to {new}")
        elif kind == "left":
            self.world.gone(str(data))
            self.events.add("game", f"{data} left the game")
        elif kind == "setpos" and self.pose is not None:
            x, y, z, pitch, yaw, t = data if len(data) == 6 else (*data, time.monotonic())
            self.pose.feed((x, y, z), pitch, yaw, t)

    def addressed(self, text: str) -> bool:
        """Whether a voice line uses our in-game name (or a part of it, like "Sonnet")."""
        parts = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", self.cfg.player_name)}
        return bool(parts & {w.lower() for w in re.findall(r"[A-Za-z]+", text)})

    # sounds ------------------------------------------------------------------------
    def _on_sound(self, ev: audio.SoundEvent, kind: str) -> None:
        if not self.cfg.listen:   # deafened from the web UI's settings
            return
        classified = self.analyzer.classify is not None
        if (kind == "classified") or (kind == "end" and not classified):
            if self._ignorable(ev):
                return
            self.events.add("sound", ev.describe(), **ev.as_dict())
            if hasattr(self, "body"):
                self.body.on_sound(ev)

    def _ignorable(self, ev: audio.SoundEvent) -> bool:
        """Sounds not worth logging: very quiet, or speech (voice arrives as transcripts). The model
        trained on the game's sound files has no label for voices and calls them screams: while
        someone talks in voice chat, a scream is that."""
        if ev.level_db < -45 or ev.label in ("silence", "noise", "ambience", "unknown") and ev.level_db < -30:
            return True
        if self.speech is None or not self.speech.can_listen:
            return False
        tr = getattr(self.speech, "transcriber", None)
        talking = tr is not None and (tr.active or time.monotonic() - tr.last_active < 0.5)
        what = {x.split(":")[0].strip() for x in ev.label.split(" + ")} - {"ambience", "noise", "silence", "unknown"}
        return ev.label in ("speech", "speech synthesizer") or talking and what <= {"scream"}


def find_game_dir() -> Path | None:
    """Locate garrysmod/ in the usual Steam library locations, native and Flatpak."""
    home = Path.home()
    roots = [home / ".local/share/Steam", home / ".steam/steam", home / ".steam/root",
             home / ".var/app/com.valvesoftware.Steam/.local/share/Steam"]
    if IS_WINDOWS:
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
                roots.insert(0, Path(winreg.QueryValueEx(k, "SteamPath")[0]))
        except OSError:
            pass
        roots.append(Path(r"C:\Program Files (x86)\Steam"))
    libs: list[Path] = []
    for root in roots:
        vdf = root / "steamapps/libraryfolders.vdf"
        libs.append(root)
        if vdf.exists():
            libs += [Path(p) for p in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(errors="replace"))]
    for lib in libs:
        cand = lib / "steamapps/common/GarrysMod/garrysmod"
        if (cand / "cfg").is_dir():
            return cand
    return None

