"""The running game session: capture, input, focus, audio and events."""

from __future__ import annotations

import logging
import math
import re
import shlex
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from . import audio, view
from .executive import Ch, Prio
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
    image_width: int = 768       # smaller frames = fewer tokens = faster model turns
    look_delay_ms: int = 25     # time for the game to show an action before the frame is taken
    hold_timeout: float = 15.0
    digest_min_db: float = -38.0     # quieter sounds are not reported to the model
    ptt_key: str = "x"
    keyboard_layout: str | None = None  # e.g. "de" or "fr(azerty)"; detected when None
    voice_device: str | None = None     # Windows: playback device for the voice (a virtual cable)
    rvc_model: str | None = None        # Applio voice model name or .pth: converts the TTS voice
    rvc_pitch: int = 0                  # semitones for the voice conversion
    focus_guard: bool = True
    listen: bool = True
    speak: bool = True
    hear_voice: bool = True    # also play the model's voice on the user's default output
    player_name: str = ""      # the in-game name, so the model recognizes itself
    voice: str = "kokoro:am_michael"  # text-to-speech voice, see speech.Voice
    speech_model_dir: Path | None = None
    instincts: bool = True
    always_move: bool = False  # roam on its own between model turns (see roam.py); `roam on|off` toggles it
    compact: str = "auto"      # what to do at each round boundary: auto | opencode | none | a shell command


@dataclass
class Event:
    id: int
    t: float
    kind: str      # action | sound | heard | said | instinct | hit | status | system | note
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

    def since_with_last(self, after_id: int) -> tuple[list[Event], int]:
        """Events after after_id and the id of the newest one, read under one lock, so an event
        added meanwhile is neither lost nor shown twice."""
        with self.cond:
            return [e for e in self.items if e.id > after_id], self.next_id - 1


MODEL_ACTIVE_S = 30.0


def natural_turn_ms(degrees: float) -> float:
    """How long a calm human takes for a turn: small ones are instant, big ones take a moment
    (90° in ~0.25 s, 180° in ~0.45 s) instead of a snap other players notice."""
    d = abs(degrees)
    return 0.0 if d <= 20 else min(450.0, d * 2.5)


class InputBlocked(RuntimeError):
    pass


WEAPON_SLOTS = tuple("123456789")

ACTIONS_HELP = """\
Commands, separated by ';' or newlines, run in order. Movement and shooting keep going in the
background after the call returns, until you change them, so you never stand still while thinking.
  walk <keys> [ms]          hold keys (w, a, s, d, ctrl, space; join with +, e.g. w+a) for ms
                            (moving keys stop by themselves after 2000 ms at most)
  stopmove                  release all movement keys
  roam [on|off]             keep walking on your own between calls: avoids walls, picks open
                            directions, looks around while walking. aim/aimat/goto set its course;
                            walk, stop and fights pause it. Status line shows "roaming, course ..."
  cjump                     crouch jump: jump, then hold crouch 1 s (reaches higher ledges; walk
                            toward the ledge while doing it). Never in a fight: the server bans it
  shoot [ms] [every_ms]     fire for ms (default 1500, max 4000): hold the trigger, or tap every every_ms
                            for semi-automatic guns (pistol ~380, deagle ~600, rifle ~1500)
  attack <x> <y> [ms] [every_ms]   shoot the player at pixel (x,y) of the LAST image: a fast local
                            loop keeps aiming at them and fires while they're under the crosshair
                            (default 3000, max 8000 ms; every_ms for semi-automatic guns). It stops
                            when they're lost and holds fire if another player gets in the way
  track <x> <y> [ms]        follow that player with the crosshair without shooting
  stoptrack                 stop attack/track (aim, aimat, goto and stop end it too)
  stopshoot / stop          stop firing / stop firing and moving
  aim <yaw> [pitch] [ms]    turn by degrees (+yaw right, +pitch up); ms>0 = smooth turn
  aimat <x> <y> [ms]        put pixel (x,y) of the LAST image under the crosshair
  goto <x> <y> [ms]         go to what's at pixel (x,y) of the LAST image (a doorway, a person, a body):
                            a local navigator keeps steering at it, around obstacles, opens doors
                            with E, and stops on arrival, when stuck or hit (default 8000, max
                            15000 ms). Aim, walk or a new goto take over from it
  fire [n] [gap_ms]         click attack n times now (default 1, gap 120 ms)
  click [x y] / rclick [x y] / move x y   click/hover at a pixel of the last image (menus, popups);
                            without x y: click where the cursor is
  tap <key> / hold <keys> <ms>   press a key (e, r, q, c, b, f1, ...) / hold for ms (blocks). Esc is
                            refused: it only opens the main menu; close popups with their X button
  tap <1-9>                 hold the weapon in that slot (2 pistol, 3 heavy); returns the weapon
                            list, which shows everything you carry. Check it before picking weapons up
  down <keys> / up <keys|all>    press and keep / release
  scroll <n>                mouse wheel
  wait <ms>                 pause (blocks; max 5000)
  level                     reset pitch to the horizon
  snap                      also return a frame from this moment (max 3)
  scores                    hold Tab: a sharp image of the scoreboard (who is alive, found dead,
                            missing, spectating, karma, ping); Tab is released right after
  sweep [n]                 look all around in n steps (default 4) and back; returns a frame per
                            heading. Only for a Traitor's witness check: others see you spin
Keys and actions combine; one call can do several things at once, like a player's hands:
  walk w+a 800 (diagonal), walk w+ctrl 1500 (crouch-walk), walk w+space 1200 (hold jump while
  walking: onto ledges, and in water it swims up and climbs out onto the shore), attack x y; walk d
  700; tap space (strafe and jump while fighting). A single jump (tap space) is a crouch jump
  (legs pulled up), except during a fight, where it's a plain jump.
Held keys are released if you make no call for 15 s."""


class Game:
    # commands with which the model takes over the body by hand: they end a running goto
    HANDS_ON = ("aim", "aimat", "sweep", "level", "stop", "stopmove", "walk", "attack", "cjump", "hold",
                "down", "track")

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.events = EventLog()
        self.act_lock = threading.Lock()
        self.paused = False
        self.overlay_open = False   # the Steam overlay covers the game (see steam_overlay.py)
        self.cursors: dict[str, int] = {}   # per agent role: last event each one has seen
        self.orders = {"text": "", "situation": "", "goal": "", "t": 0.0}
        self.last_call = time.monotonic()
        self.speech = None   # set by speech.attach()
        self.listener = None
        self.speaker = None
        self.speaker_error = ""   # why there is no speaker although speaking is on
        self.analyzer = None
        self.links = None
        # what the model saw last
        self.model_image: bytes | None = None
        self.model_image_id = 0
        self.model_frame = None
        self.model_proj: view.Projection | None = None
        self.model_pitch = 0.0
        self.turned_since = [0.0, 0.0]
        self.turn_log: deque = deque(maxlen=400)   # (time, yaw, pitch) of every turn, for the tracker
        self.yaw_total = 0.0                       # all yaw turned since start: a heading reference
        self.navigator = None   # depth-only fallback (nav.py)
        self.mapnav = None      # map navigation (navigator.py), used when position and map are known
        self.maps = None
        self.pose = None
        from .executive import Executive

        self.exe = Executive(self)        # the only way to the view, legs, trigger and hands
        self.typing = threading.Event()   # chat is being typed: nothing else may press keys
        self.model_pose = None            # the exact pose behind the model's last image
        self.interact = None
        self.survival = None
        self.tracker = None
        self.model_markers: list[dict] = []
        self._cvars: dict[str, str] = {}
        self.fast_switch: bool | None = None   # ttt_weaponswitcher_fast; None = game config unknown
        self.notes: list[str] = []          # survive context compaction; see remember()
        self.client_name = ""               # MCP client of the last call (claude-code, opencode, ...)
        self.round_no = 0
        self.calls = 0                      # model tool calls so far
        self.notes_pending = False          # repeat notes in the next digest (after compaction)
        self.runner_seen = 0.0              # last heartbeat from a `gmod-agent play` runner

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
        threading.Thread(target=self._exe_loop, daemon=True, name="executive").start()
        self.body = Body(self, instincts=self.cfg.instincts)
        self.body.start()
        from .depth import DepthSense

        self.depth = DepthSense(self)
        self.depth.start()
        from .track import Tracker

        self.tracker = Tracker(self)
        self.tracker.start()
        from .roam import Roamer

        self.roam = Roamer(self, enabled=self.cfg.always_move)
        self.roam.start()
        from .nav import Navigator

        self.navigator = Navigator(self)
        self.navigator.start()
        from .maps import MapManager
        from .navigator import MapNavigator
        from .pose import PoseTracker
        from .survival import SurvivalGuard

        self.pose = PoseTracker(self)
        self.maps = MapManager(self)
        self.mapnav = MapNavigator(self)
        self.survival = SurvivalGuard(self)
        from .interact import Interactions

        self.interact = Interactions(self)
        self.pose.listeners += [self.maps.on_pose, self.survival.on_pose, self.interact.on_pose]
        self.pose.start()
        self.mapnav.start()
        speech.attach(self)
        threading.Thread(target=self._watchdog, daemon=True, name="watchdog").start()
        self.events.add("system", f"Started: {self.capture.width}x{self.capture.height}, "
                        f"fov {self.fov:g} (hfov {view.Projection(self.fov, 16, 9).hfov:.1f}), "
                        f"{1 / self.yaw_per_count:.1f} counts/deg, focus guard {self.focus.backend}")

    def _load_settings(self) -> None:
        if self.cfg.game_dir is None:
            self.cfg.game_dir = find_game_dir()
        if self.cfg.game_dir:
            self._cvars = view.read_source_cvars(self.cfg.game_dir / "cfg")
            self.fast_switch = self._cvars.get("ttt_weaponswitcher_fast", "0") != "0"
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
        if getattr(self, "depth", None):
            self.depth.stop()
        if self.tracker:
            self.tracker.detector.stop()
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
            self.input.release_all()
            self.events.add("system", "Game lost focus: input paused, keys released")
        else:
            self.events.add("system", "Game focused again")

    OVERLAY_MSG = ("The Steam overlay is open over the game (the user is in Steam): input and frames are "
                   "paused until it closes. Call wait_for_focus.")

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
            if getattr(self, "tracker", None):
                self.tracker.stop()
            self.input.release_all()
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
                "switched away, which pauses you. Call wait_for_focus, or focus_game only if the user asked.")

    # rounds and memory -----------------------------------------------------------------
    def remember(self, note: str) -> None:
        note = " ".join(note.split())[:300]
        if note:
            self.notes.append(note)
            del self.notes[:-40]
            self.events.add("note", f"remembered: {note}")

    def notes_text(self) -> str:
        if not self.notes:
            return ""
        return "Your notes from earlier rounds:\n" + "\n".join(f"- {n}" for n in self.notes)

    def runner_attached(self) -> bool:
        return time.monotonic() - self.runner_seen < 10

    def on_round_boundary(self) -> None:
        """Called by the HUD loop when a round ends: compact the model's context so every round
        starts lean; notes carry over."""
        self.round_no += 1
        self.body.dead = False
        if self.orders.get("t"):
            # keep t non-zero (duo mode stays duo: may_shoot must not fall back to solo rules)
            self.orders = {"text": "", "situation": "", "goal": "", "shoot": "", "t": self.orders["t"]}
        self.events.add("status", "Round over: next round starts soon. Context will be compacted; "
                                  "anything worth keeping should be saved with remember().")
        from . import compact

        threading.Thread(target=compact.run, args=(self,), daemon=True, name="compact").start()

    def input_allowed(self) -> bool:
        return not self.paused and self.focus.focused and not self.overlay_open

    def model_playing(self) -> bool:
        """A model made a call recently. Instincts act only then: with no model connected the
        user is playing, and the daemon must not touch their view."""
        return self.calls > 0 and time.monotonic() - self.last_call < MODEL_ACTIVE_S

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            self.stop_driving("paused")
            self.body.stop_all()
            self.input.release_all()
        self.events.add("system", "Paused from the web UI" if paused else "Resumed from the web UI")

    def _exe_loop(self) -> None:
        """Expired leases let go, and owners waiting for a channel hear it's free."""
        while True:
            time.sleep(0.05)
            try:
                self.exe.tick()
            except Exception:
                log.exception("executive")

    def stop_driving(self, why: str) -> None:
        """Everything that moves us by itself lets go: navigators, tracker, leases."""
        for nav in (self.mapnav, self.navigator):
            if nav is not None and nav.active:
                nav.stop(why)
        if self.tracker is not None and self.tracker.active:
            self.tracker.stop()
        if self.exe is not None:
            self.exe.revoke_all(why)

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
        while True:
            time.sleep(0.1)
            try:
                if self.input.held and (self.paused or not self.focus.focused or self.overlay_open):
                    self.input.release_all()
                elif (self.input.held and not self.act_lock.locked()
                      and time.monotonic() - self.last_call > self.cfg.hold_timeout):
                    names = self.held_names()
                    self.input.release_all()
                    self.events.add("system", f"Released {names} after {self.cfg.hold_timeout:g}s without a call")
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
        y, p = self.input.turn(yaw, pitch, ms / 1000)
        self.turned_since[0] += y
        self.turned_since[1] += p
        self.turn_log.append((time.monotonic(), y, p))
        self.yaw_total += y
        return y, p

    def fighting(self) -> bool:
        t = self.tracker.target if self.tracker else None
        return self.body.shooting or bool(t and t.fire)

    def _jump(self, op: str, keys: list[str], ms: float | None) -> str:
        """Every jump is a crouch jump (jump, then crouch at once: the legs come up and you clear
        more), except in a fight, where this server counts crouch-jumping as an exploit. It runs
        alongside a goto without stopping it."""
        others = [k for k in keys if k != "space"]
        moves = [k for k in others if k in ("w", "a", "s", "d")]
        held = op in ("walk", "hold") and (ms or 0) >= 500
        mask = Ch.HANDS | (Ch.LEGS if moves else 0)
        lease = self.exe.acquire("model-jump", Prio.MODEL, mask, ttl=(ms or 800.0) / 1000 + 0.2, commit=0.0)
        if lease is None:
            return f"{op} {'+'.join(keys)}: refused, busy ({self.exe.text()})"
        if held:
            # Held jump: swims up and climbs out of water, hops up ledges. Only a short crouch at
            # the start (legs up for a ledge): crouching longer sinks you in water.
            if moves:
                lease.walk(moves, ms)
            lease.press("space", ms)
            if not self.fighting():
                time.sleep(0.05)
                lease.press("ctrl", 300)
            return f"{op} {'+'.join(keys)} {ms:g}: holding jump (swims up, climbs out of water, hops onto ledges)"
        if moves:   # e.g. tap w+space: keep walking while jumping
            lease.walk(moves, 700)
        if self.fighting():
            lease.jump()
            return f"{op} {'+'.join(keys)}: jumped (no crouch in a fight)"
        lease.crouch_jump(min(max(ms or 700.0, 400.0), 2000.0))
        return f"{op} {'+'.join(keys)}: crouch jump"

    def _goto(self, op: str, x: float, y: float, ms: float | None) -> str:
        """goto/use/id/follow on pixel (x, y) of the model's last image. With the exact position
        and the map: a planned route to that point; otherwise the depth-only navigator (goto)."""
        ms = max(500.0, min(ms or 12000.0, 20000.0))
        if self.mapnav is not None and self.mapnav.usable() and self.model_pose is not None:
            it = self.interact
            if op == "follow":
                return it.follow(x, y)
            hit = it.world_point(x, y, on_person=(op == "goto"))
            if hit is None:
                raise ValueError(f"({x:g},{y:g}) doesn't hit anything walkable; pick a point on the floor, "
                                 "a doorway, a person or a body")
            target, _ = hit
            self.model_markers.append({"x": x, "y": y})
            pose = self.pose.current(1.0)
            far = f"{math.dist(pose.feet, target) * 0.0254:.0f} m" if pose else "?"
            if op in ("id", "use"):
                it.start(op, target, hit[1])
                return (f"{op} {x:g},{y:g}: walking there ({far}), then " +
                        ("searching the body; the search window comes back as an image" if op == "id"
                         else "pressing E on it") + " (check the events)")
            self.mapnav.go(target, ms, why="goto")
            return (f"goto {x:g},{y:g}: {far} away, driving there on a planned route (around walls, lava and "
                    "deadly drops; opens doors, jumps, climbs ladders); stops on arrival or when stuck")
        if op != "goto":
            why = (self.maps.text() or "map not identified yet") if self.maps else "unavailable"
            raise ValueError(f"{op} needs the exact position (cl_showpos 1) and a known map: {why}")
        ty, tp = self._pixel_turn(x, y)
        if self.navigator is None:
            raise ValueError("navigation is unavailable")
        w, h = self.capture.width or 1920, self.capture.height or 1080
        proj = view.Projection(self.fov, w, h)
        self.navigator.go(self.capture.frame(timeout=0.2), proj.yaw_to_x(ty), proj.pitch_to_y(tp), ty, ms)
        return (f"goto {x:g},{y:g}: navigating there for up to {ms:g} ms without a map (steers around "
                "obstacles it sees, opens doors with E, stops on arrival, when stuck or hit; check the events)")

    def _cover(self) -> str:
        return self.interact.cover()

    def _explore(self) -> str:
        return self.interact.explore()

    def _engage(self, a: list[str], fire: bool) -> str:
        """attack/track: hand the player at pixel (x, y) of the last image to the tracker."""
        if self.tracker is None:
            raise ValueError("tracking is unavailable")
        x, y = float(a[0]), float(a[1])
        ms = max(300.0, min(float(a[2]) if len(a) > 2 else 3000.0, 8000.0))
        every = float(a[3]) if len(a) > 3 else 0.0
        ty, tp = self._pixel_turn(x, y)   # from the current view, corrected for turns since the image
        w, h = self.capture.width or 1920, self.capture.height or 1080
        proj = view.Projection(self.fov, w, h)
        self.tracker.engage(proj.yaw_to_x(ty), proj.pitch_to_y(tp), fire, ms, every)
        what = "attacking" if fire else "tracking"
        return f"{what} the player at {x:g},{y:g} for up to {ms:g} ms (a fast loop aims; check the events)"

    # observation --------------------------------------------------------------------
    def snapshot(self, after: float | None = None, record: bool = True) -> tuple[bytes, view.Projection]:
        if self.overlay_open:   # the user's Steam (chats, friends) is on screen: never send it
            raise InputBlocked(self.OVERLAY_MSG)
        frame = self.capture.frame(after=after, timeout=0.25)
        frame_t = time.monotonic() - min(0.25, getattr(self.capture, "frame_age", 0.0))
        depth = getattr(self, "depth", None)
        space = depth.fresh() if depth else None
        around = depth.around() if depth is not None and hasattr(depth, "around") else None
        data, proj = view.render_for_model(frame, self.cfg.image_width, self.fov, space=space, around=around)
        if record:
            self.model_image = data
            self.model_image_id += 1
            self.model_frame = frame
            self.model_proj = proj
            self.model_pitch = self.input.pitch
            # turns made since the frame arrived are still to be corrected for
            self.turned_since = [sum(y for t, y, _ in list(self.turn_log) if t > frame_t),
                                 sum(p for t, _, p in list(self.turn_log) if t > frame_t)]
            self.model_pitch -= self.turned_since[1]
            self.model_pose = self.pose.at(frame_t) if self.pose is not None else None
            self.model_markers = []
        return data, proj

    def status_line(self) -> str:
        foc = "focused" if self.focus.focused else "NOT FOCUSED"
        if self.overlay_open:
            foc = "STEAM OVERLAY OPEN (paused, no frames)"
        if self.paused:
            foc = "PAUSED"
        parts = [foc]
        if hasattr(self, "body") and self.body.dead:
            parts.append("DEAD: out until the next round, just wait_for")
        hud = self.body.hud.text() if hasattr(self, "body") else ""
        if hud:
            parts.append(hud)
        walking = self.body.walking() if hasattr(self, "body") else []
        parts.append(f"walking {'+'.join(walking)}" if walking else "standing")
        if hasattr(self, "body") and self.body.shooting:
            parts.append("SHOOTING")
        if self.mapnav and (mnav := self.mapnav.text()):
            parts.append(mnav)
        if self.navigator and (nav := self.navigator.text()):
            parts.append(nav)
        if self.tracker and (tracking := self.tracker.text()):
            parts.append(tracking)
        if getattr(self, "roam", None) and (roaming := self.roam.text()):
            parts.append(roaming)
        parts.append(f"pitch {self.input.pitch:+.0f}°")
        if self.pose is not None and (where := self.pose.text()):
            if self.maps is not None and self.maps.nav is not None and (p := self.pose.current(1.0)):
                try:
                    where += f" area {self.maps.nav.region_label(p.feet)}"
                except Exception:
                    pass
            parts.append(where)
        if self.maps is not None and (m := self.maps.text()):
            parts.append(m)
        if getattr(self, "depth", None) and (space := self.depth.text()):
            parts.append(space)
        if self.speech and self.speech.speaking:
            parts.append("speaking")
        return " | ".join(parts)

    def set_orders(self, text: str, situation: str = "", goal: str = "", shoot: str = "") -> None:
        situation = " ".join(situation.split())[:500] or self.orders.get("situation", "")
        goal = " ".join(goal.split())[:300] or self.orders.get("goal", "")
        self.orders = {"text": " ".join(text.split())[:800], "situation": situation, "goal": goal,
                       "shoot": " ".join(shoot.split())[:200], "t": time.monotonic()}
        self.events.add("note", f"orders: {self.orders['text']}", orders=True)

    def orders_text(self) -> str:
        o = self.orders
        if not o["text"]:
            return "ORDERS: none yet. Play on your own by the rules: roam, stay with people, don't shoot."
        age = time.monotonic() - o["t"]
        stale = " (stale: keep playing sensibly on your own)" if age > 30 else ""
        out = f"ORDERS ({age:.0f}s old{stale}): {o['text']}"
        if o.get("goal"):
            out += f"\nGOAL: {o['goal']}"
        if o.get("situation"):
            out += f"\nSITUATION: {o['situation']}"
        out += (f"\nYOU MAY SHOOT: {o['shoot']}" if o.get("shoot") else
                "\nYOU MAY SHOOT: nobody (only someone you hear AND see shooting at you)")
        return out

    def voice_brief(self) -> str:
        """What the voice agent needs of the strategist's picture: the situation and goal."""
        o = self.orders
        parts = [f"SITUATION: {o['situation']}" if o.get("situation") else "SITUATION: not published yet"]
        if o.get("goal"):
            parts.append(f"GOAL: {o['goal']}")
        return "\n".join(parts)

    def may_shoot(self) -> str | None:
        """None when shooting is allowed, else why not. With a strategist (duo), the pilot shoots
        only whom the orders name, or in self-defense: a gunshot heard right before a hit. Damage
        from cacti, fire, falls or water is no reason to shoot anybody."""
        if not self.orders.get("t"):
            return None   # solo play: the model decides by the rules itself
        if self.orders.get("shoot"):
            return None
        if self.body.under_fire():
            return None
        return ("refused: the orders allow shooting nobody, and nobody is shooting at you (no gunshot "
                "right before your last hit: damage without gunshots is the environment, like a cactus, "
                "fire or a fall). Step away from the danger instead")

    def addressed(self, text: str) -> bool:
        """Whether a voice line uses our in-game name (or a part of it, like "Sonnet")."""
        parts = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", self.cfg.player_name)}
        return bool(parts & {w.lower() for w in re.findall(r"[A-Za-z]+", text)})

    def digest(self, mark: bool = True, who: str = "solo") -> str:
        """Everything that happened since the model's previous call, compressed."""
        raw, last_id = self.events.since_with_last(self.cursors.get(who, 0))
        evs = [e for e in raw if e.kind != "action"]
        if who == "pilot":  # the pilot gets its orders separately, and needs little else
            evs = [e for e in evs if not e.data.get("orders") and e.kind != "callout"]
        if mark:
            self.cursors[who] = last_id
        header = ""
        if mark and self.notes_pending:
            self.notes_pending = False
            header = self.notes_text()
        if not evs:
            return header
        now = time.monotonic()
        lines = []
        talk = []   # the conversation in voice chat, shown on its own so it is never buried
        groups: dict[tuple, list[Event]] = {}
        for e in evs:
            if who == "voice" and e.kind == "callout":
                talk.append(f"- CALLOUT from the strategist, say it now: {e.text}")
                continue
            if who != "pilot" and (e.kind == "heard" or (e.kind == "said" and not e.text.startswith(("chat:", "team chat:")))):
                speaker = "YOU" if e.kind == "said" else "player, TO YOU" if self.addressed(e.text) else "player"
                talk.append(f"- {now - e.t:.0f}s ago {speaker}: {e.text}")
                continue
            if e.kind == "sound" and (e.data.get("level_db", -99) < self.cfg.digest_min_db
                                      or (e.data.get("label") == "unknown" and e.data.get("level_db", -99) < -30)):
                continue
            if e.kind == "sound":
                key = (e.data.get("label"), round(e.data.get("bearing", 0) / 15))
                groups.setdefault(key, []).append(e)
            else:
                lines.append((e.t, f"- {now - e.t:.1f}s ago {e.kind}: {e.text}"))
        for (label, _), items in groups.items():
            last = items[-1]
            b = last.data.get("bearing", 0)
            lvl = max(i.data.get("level_db", -99) for i in items)
            count = f" x{len(items)}" if len(items) > 1 else ""
            where = ("straight ahead or behind" if abs(b) < 7 else
                     f"{audio.bearing_text(b)} (or {audio.mirror_behind(b):+.0f}° if behind)")
            lines.append((last.t, f"- {now - last.t:.1f}s ago sound: {label}{count} {where}, {lvl:.0f} dB"))
        lines.sort()
        out = [text for _, text in lines[-14:]]
        if len(lines) > 14:
            out.insert(0, f"- ({len(lines) - 14} older events omitted)")
        text = "Since your last call:\n" + "\n".join(out) if out else ""
        if talk:
            text = ("VOICE CHAT since your last call (reply to it: join the conversation; answer anything "
                    "marked TO YOU first):\n"
                    + "\n".join(talk[-10:]) + ("\n" + text if text else ""))
        return "\n".join(x for x in (header, text) if x)

    # actions ------------------------------------------------------------------------
    def run_commands(self, script: str) -> tuple[list[str], list[bytes]]:
        out: list[str] = []
        snaps: list[bytes] = []
        cmds = [c.strip() for c in re.split(r"[;\n]", script) if c.strip()]
        if len(cmds) > 60:
            raise ValueError("too many commands in one call (max 60)")
        with self.act_lock:
            for raw in cmds:
                self.check_input()
                try:
                    parts = shlex.split(raw)
                except ValueError:
                    parts = raw.split()
                op, args = parts[0].lower(), parts[1:]
                try:
                    msg = self._exec(op, args, snaps)
                except InputBlocked:
                    raise
                except (ValueError, IndexError, TypeError) as exc:
                    out.append(f"{raw}: error: {exc}")
                    break
                if msg:
                    out.append(msg)
        return out, snaps

    def _exec(self, op: str, a: list[str], snaps: list[bytes]) -> str:
        f = lambda i, d=None: float(a[i]) if len(a) > i else d  # noqa: E731
        roam = getattr(self, "roam", None)
        if op == "roam":
            if roam is None:
                return "roam unavailable"
            on = not a or a[0].lower() not in ("off", "0", "false", "stop", "no")
            roam.set(on)
            return "roaming: walking on my own, avoiding walls" if on else "roaming off"
        if roam is not None and roam.enabled:  # the model's own moves come first
            if op == "walk":
                roam.hold(min(f(1) or 2000.0, 4000.0) / 1000)
            elif op == "cjump":
                roam.hold(1.5)
            elif op in ("stop", "stopmove"):
                roam.hold(3.0)
            elif op in ("aim", "aimat"):
                roam.follow_view(1.0)
            elif op in ("goto", "level"):
                roam.follow_view(0.3)
            elif op == "sweep":
                roam.follow_view(1.5)
        keys = a[0].lower().split("+") if op in ("walk", "tap", "hold", "down", "up") and a else []
        if keys:
            a = ["+".join(keys)] + a[1:]
        if (op in ("attack", "shoot", "fire") or "mouse1" in keys) and (why := self.may_shoot()):
            return f"{op}: {why}"
        if {"esc", "escape"} & set(keys):
            # Esc opens Garry's Mod's main menu (and one wrong click there disconnects). Nothing
            # in TTT needs it: popups close with their X or Close button.
            return (f"{op} {a[0]}: refused: Esc only opens the game's main menu. Close popups with "
                    "their X or Close button (click x y), or the key that opened them")
        # Hand-over: the model moves by hand now. A new goto re-targets the drive, and a jump
        # (`tap space`, `walk w+space`) is done during it without stopping it.
        jump_in_drive = "space" in keys
        if op in self.HANDS_ON and not jump_in_drive:
            for nav in (self.mapnav, self.navigator):
                if nav is not None and nav.active:
                    nav.stop()
        if op in ("aim", "aimat", "goto", "sweep", "level", "stop", "use", "id", "follow", "cover", "explore") \
                and self.tracker and self.tracker.active:
            self.tracker.stop()   # the model aims by hand now
        if op in ("walk", "tap", "hold", "down") and "space" in keys:
            return self._jump(op, keys, f(1))
        if op == "walk":
            ms = min(f(1) or 2000.0, 2000.0)
            lease = self.exe.acquire("model", Prio.MODEL, Ch.LEGS | Ch.HANDS, ttl=ms / 1000)
            if lease is None:
                return f"walk {a[0]}: refused, the legs are busy ({self.exe.text()})"
            moves = [k for k in keys if k in ("w", "a", "s", "d")]
            lease.walk(moves, ms)
            for k in keys:
                if k not in ("w", "a", "s", "d"):
                    lease.press(k, ms)
            return f"walking {a[0]} for {ms:g} ms"
        if op == "cjump":
            lease = self.exe.acquire("model", Prio.MODEL, Ch.HANDS, ttl=1.0)
            if lease is None or not lease.crouch_jump(min(f(0, 1000.0), 2000)):
                return "cjump: refused, busy"
            return "crouch jump"
        if op == "stopmove":
            self.exe.release_owner("model")
            self.body.stop_move()
            return "stopped moving"
        if op == "shoot":
            ms, every = f(0, 1500.0), f(1, 0.0)
            self.body.shoot(ms, every)
            return f"shooting for {min(ms, 4000):g} ms" + (f", every {every:g} ms" if every else "")
        if op in ("attack", "track"):
            return self._engage(a, op == "attack")
        if op == "stoptrack":
            self.tracker and self.tracker.stop()
            return "stopped tracking"
        if op == "stopshoot" and self.tracker and self.tracker.active:
            self.tracker.hold_fire()
        if op == "stopshoot":
            self.body.stop_shoot()
            return "stopped shooting"
        if op == "stop":
            self.exe.release_owner("model")
            self.body.stop_all()
            return "stopped"
        if op in ("aim", "aimat"):
            if len(a) < (1 if op == "aim" else 2):
                raise ValueError(f"{op} needs {'a yaw' if op == 'aim' else 'x y'}")
            if op == "aim":
                ty, tp, ms = f(0), f(1, 0.0), f(2, natural_turn_ms(f(0)))
            else:
                (ty, tp), ms = self._pixel_turn(f(0), f(1)), f(2, 0.0)
            lease = self.exe.acquire("model", Prio.MODEL, Ch.VIEW, ttl=ms / 1000 + 0.8)
            if lease is None:
                return f"{op}: the view is busy ({self.exe.text()}); try again in a moment"
            self.body.last_model_aim = time.monotonic()
            before = self.input.pitch
            lease.turn(ty, tp, ms)
            pp = self.input.pitch - before
            if op == "aim":
                return f"aim {ty:+.1f} {pp:+.1f}" + (" (pitch clamped)" if abs(pp - tp) > 0.05 else "")
            return f"aimat {f(0):g},{f(1):g} -> turned {ty:+.1f} {pp:+.1f}"
        if op in ("goto", "use", "id", "follow"):
            if len(a) < 2:
                raise ValueError(f"{op} needs x y")
            return self._goto(op, f(0), f(1), f(2))
        if op == "cover":
            return self._cover()
        if op == "explore":
            return self._explore()
        if op == "fire":
            n, gap = int(f(0, 1)), f(1, 120.0)
            for i in range(max(1, min(n, 30))):
                self.check_input()
                self.body.last_fire = time.monotonic()
                self.input.tap(self.input.code("mouse1"), 0.03)
                if i < n - 1:
                    time.sleep(max(0.0, gap / 1000 - 0.03))
            return f"fire {n}"
        if op in ("click", "rclick", "move"):
            self.check_overlay_now()
            if len(a) >= 2:  # a position on the last image: menus, votes, popups
                if self.model_proj is None:
                    raise ValueError("no image yet; call look first")
                x, y = f(0), f(1)
                fx, fy = x / self.model_proj.width, y / self.model_proj.height
                if not (0 <= fx <= 1 and 0 <= fy <= 1):
                    raise ValueError(f"({x:g},{y:g}) is outside the image")
                try:
                    nx, ny = self.focus.to_desktop(fx, fy)
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from None
                self.model_markers.append({"x": x, "y": y, "click": op != "move"})
                if op == "move":
                    self.input.point(nx, ny)
                else:
                    button = self.input.code(a[2] if len(a) > 2 else ("mouse2" if op == "rclick" else "mouse1"))
                    self.input.click_at(nx, ny, button)
                return f"{op} {x:g},{y:g}"
            self.input.tap(self.input.code(a[0] if a else ("mouse2" if op == "rclick" else "mouse1")), 0.04)
            return f"{op} {a[0] if a else ''}".strip()
        if op in ("down", "up"):
            if op == "up" and a and a[0] == "all":
                self.input.release_all()
                return "up all"
            for k in a[0].split("+"):
                (self.input.press if op == "down" else self.input.release)(self.input.code(k))
            return f"{op} {a[0]}"
        if op == "hold":
            codes = [self.input.code(k) for k in a[0].split("+")]
            ms = min(f(1, 200.0), 5000)
            for c in codes:
                self.input.press(c)
            try:
                self._sleep_checked(ms / 1000)
            finally:
                for c in codes:
                    self.input.release(c)
            return f"hold {a[0]} {ms:g}"
        if op == "tap":
            self.input.tap(self.input.code(a[0]), 0.04)
            if a[0] in WEAPON_SLOTS:
                return self._weapon_slot(a[0], snaps)
            return f"tap {a[0]}"
        if op == "scroll":
            self.input.scroll(int(f(0, 1)))
            return f"scroll {a[0] if a else 1}"
        if op == "wait":
            ms = min(f(0, 100.0), 5000)
            self._sleep_checked(ms / 1000)
            return f"wait {ms:g}"
        if op == "level":
            self.input.level()
            self.turned_since[1] = -self.model_pitch  # pitch is now 0, so the total change is -start
            return "level"
        if op == "sweep":
            # look all the way around and back, one frame per heading: a Traitor's witness check
            n = max(2, min(int(f(0, 4)), 6))
            step = 360 / n
            for _ in range(n - 1):
                self.body.last_model_aim = time.monotonic()
                self.turn(step, 0.0, natural_turn_ms(step))
                time.sleep(0.04)
                if len(snaps) < 6:
                    data, _ = self.snapshot(after=time.monotonic(), record=False)
                    snaps.append(data)
            self.turn(step, 0.0, natural_turn_ms(step))  # back to the starting heading
            self.body.last_model_aim = time.monotonic()
            return f"sweep: {n - 1} frames at {', '.join(f'+{round(step * k)}°' for k in range(1, n))} (view is back where it was)"
        if op in ("scores", "scoreboard"):
            # hold Tab just long enough for one sharp frame of the scoreboard, then let go
            tab = self.input.code("tab")
            self.input.press(tab)
            try:
                self._sleep_checked(0.35)
                frame = self.capture.frame(after=time.monotonic(), timeout=0.3)
            finally:
                self.input.release(tab)
            data, _ = view.render_for_model(frame, max(self.cfg.image_width, 1280), self.fov,
                                            rulers=False, quality=85)
            snaps.append(data)
            return ("scoreboard (image): Terrorists = alive as far as everyone knows; Missing In Action "
                    "only shows if YOU are a Traitor (or dead): never mention who is missing or dead "
                    "before their body is found; Confirmed Dead = bodies found; Spectators = not in "
                    "this round. See guide('scoreboard').")
        if op == "snap":
            if len(snaps) < 6:
                data, _ = self.snapshot(after=time.monotonic(), record=False)
                snaps.append(data)
            return "snap"
        raise ValueError(f"unknown command {op!r}")

    def _weapon_slot(self, key: str, snaps: list[bytes]) -> str:
        """After a number key: attach the weapon list it opens, and confirm the pick when TTT's
        default switcher waits for a click."""
        t = time.monotonic()
        self._sleep_checked(0.1)
        frame = self.capture.frame(after=t, timeout=0.25)
        listed = view.weapon_list_visible(frame)
        if len(snaps) < 6:
            snaps.append(view.weapon_list(frame))
        if not listed:
            if self.fast_switch:
                return (f"tap {key}: switched straight to slot {key} if you carry something there (the "
                        "weapon list is hidden on fast switching); the next frame shows what you hold")
            return (f"tap {key}: no weapon list appeared (a menu may have taken the key); the attached "
                    "corner and the next frame show what you hold")
        msg = (f"tap {key}: the attached weapon list shows every weapon you carry, by slot number; "
               f"the highlighted one is ")
        if self.fast_switch is False:
            # With the list open the click confirms the pick instead of firing (cl_keys.lua).
            self.input.tap(self.input.code("mouse1"), 0.04)
            return msg + "now in your hands"
        if self.fast_switch:
            return msg + "now in your hands"
        return msg + "selected; `fire` once confirms it if your weapon didn't change"

    def _pixel_turn(self, x: float, y: float) -> tuple[float, float]:
        """The turn that puts pixel (x, y) of the last image under the crosshair now."""
        if self.model_proj is None:
            raise ValueError("no image yet; call look first")
        if not (0 <= x <= self.model_proj.width and 0 <= y <= self.model_proj.height):
            raise ValueError(f"({x:g},{y:g}) is outside the {self.model_proj.width}x{self.model_proj.height} image")
        ty, tp = self.model_proj.pixel_to_turn(x, y, self.model_pitch)
        self.model_markers.append({"x": x, "y": y})
        return ty - self.turned_since[0], tp - self.turned_since[1]

    def _sleep_checked(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.check_input()
            time.sleep(min(left, 0.02))

    # sounds ------------------------------------------------------------------------
    def _on_sound(self, ev: audio.SoundEvent, kind: str) -> None:
        classified = self.analyzer.classify is not None
        if (kind == "classified") or (kind == "end" and not classified):
            if self._ignorable(ev):
                return
            self.events.add("sound", ev.describe(), **ev.as_dict())
            if hasattr(self, "body"):
                self.body.on_sound(ev)

    def _ignorable(self, ev: audio.SoundEvent) -> bool:
        """Sounds not worth logging: very quiet, or speech (voice arrives as transcripts)."""
        if ev.level_db < -45 or ev.label in ("silence", "noise", "ambience", "unknown") and ev.level_db < -30:
            return True
        return ev.label in ("speech", "speech synthesizer") and self.speech is not None and self.speech.can_listen

    def wait_for_event(self, kinds: set[str], label_re: str | None, timeout: float,
                       who: str | None = None) -> list[Event]:
        """Matching events since the caller's last result (so one that came in between returns
        at once), else the first one within timeout."""
        start_id = self.cursors.get(who, self.events.next_id - 1) if who else self.events.next_id - 1
        deadline = time.monotonic() + timeout
        with self.events.cond:
            while True:
                hits = [e for e in self.events.items if e.id > start_id and e.kind in kinds
                        and (not label_re or e.kind != "sound" or re.search(label_re, e.text, re.I))]
                if hits:
                    return hits
                left = deadline - time.monotonic()
                if left <= 0:
                    return []
                self.events.cond.wait(left)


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

