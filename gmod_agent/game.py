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
    scout: str = "auto"        # the fast vision callouts: auto (llama.cpp if installed), off, or an endpoint URL
    voice: str = "pocket"      # text-to-speech voice, see speech.Voice (Pocket TTS as MrHat)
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


TURN_RATE_MIN, TURN_RATE_MAX = 15.0, 200.0   # mouse counts per ms (227 counts/deg: 66 to 880 deg/s)
MODEL_ACTIVE_S = 30.0


def natural_turn_ms(degrees: float) -> float:
    """How long a calm human takes for a turn: small ones are instant, big ones take a moment
    (90° in ~0.25 s, 180° in ~0.45 s) instead of a snap other players notice."""
    d = abs(degrees)
    return 0.0 if d <= 20 else min(450.0, d * 2.5)


class InputBlocked(RuntimeError):
    pass


WEAPON_SLOTS = tuple("123456789")

class Game:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.events = EventLog()
        self.act_lock = threading.Lock()
        self.paused = False
        self.overlay_open = False   # the Steam overlay covers the game (see steam_overlay.py)
        self.cursors: dict[str, int] = {}   # per agent role: last event each one has seen
        self.orders = {"text": "", "situation": "", "goal": "", "t": 0.0}
        from .behave import Behaviours
        from .scout import Scout

        self.scout = Scout(self, getattr(self.cfg, "scout", "auto"))
        self.behave = Behaviours(self)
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
        self._mouse_was_free = False
        self.driver_seen = -1e9                   # when a model pilot (or solo) last called
        self.last_turn_t = 0.0
        self.turn_rate = 60.0        # mouse counts per ms at most; tuned from where the cursor drifts
        self._overshoot_t = 0.0
        self._far_t = 0.0
        from .brain import Brain
        from .commands import Commands
        from .evidence import Evidence
        from .interact import Interactions
        from .reflex import Reflexes
        from .worldmodel import WorldModel

        self.world = WorldModel(self)     # one picture of who and what is where (worldmodel.py)
        self.brain = Brain(self)          # the only way to the view, legs, stance, trigger, hands
        self.commands = Commands(self)    # the models' commands as intents (commands.py)
        self.reflexes = Reflexes(self)
        self.interact = Interactions(self)
        self.evidence = Evidence(self)    # who died, KOS calls, proven innocents (evidence.py)
        self.conlog = None                # the console log: map, position, role, chat (conlog.py)
        self.maps = None
        self.pose = None
        self.perception = None
        self.typing = threading.Event()   # chat is being typed: nothing else may press keys
        self.model_pose = None            # the exact pose behind the model's last image
        self.model_frame_t = 0.0
        self._orders_seen = 0.0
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
        from .roam import Roamer

        self.body = Body(self, instincts=self.cfg.instincts)
        self.body.start()
        self.depth = DepthSense(self)
        self.depth.start()
        self.pose = PoseTracker(self)
        self.maps = MapManager(self)
        self.pose.listeners += [self.maps.on_pose, self.reflexes.on_pose, self.interact.on_pose]
        self.pose.start()
        self.perception = Perception(self)
        threading.Thread(target=self.perception.detector.warm_up, daemon=True, name="detector-warmup").start()
        self.perception.start()
        self.roam = Roamer(self, enabled=self.cfg.always_move)
        self.roam.start()
        self.scout.start()
        self.behave.start()
        from .conlog import ConsoleLog

        self.conlog = ConsoleLog(self)
        self.conlog.listeners.append(self._on_console)
        self.conlog.start()
        self.brain.start()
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
        try:
            self.scout.stop()
        except Exception:
            log.exception("scout stop")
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
        self.evidence.new_round()
        if self.maps is not None:
            self.maps.new_round()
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
        while True:
            time.sleep(0.1)
            try:
                if self.input.held and (self.paused or not self.focus.focused or self.overlay_open):
                    self.input.release_all(protected=True)
                elif (self.input.held - self.brain.owned and not self.act_lock.locked()
                      and time.monotonic() - self.last_call > self.cfg.hold_timeout):
                    # keys held by raw commands (down, hold); the brain lets go of its own by
                    # itself when the model stops calling (model_playing)
                    stale = self.input.held - self.brain.owned - set(getattr(self.input, "protected", ()))
                    if stale:
                        names = self.held_names()
                        for code in stale:
                            self.input.release(code)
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
        self.turned_since[0] += y
        self.turned_since[1] += p
        self.turn_log.append((time.monotonic(), y, p))
        self.yaw_total += y
        return y, p

    def turn_fully(self, yaw: float, pitch: float = 0.0, ms: float = 0.0) -> tuple[float, float]:
        """A turn by a set amount (not chasing a target): as many capped turns as it takes. Stops
        early when the game lets go of the mouse or at the pitch limit."""
        dy = dp = 0.0
        deadline = time.monotonic() + 3.0
        while (abs(yaw - dy) > 0.05 or abs(pitch - dp) > 0.05) and time.monotonic() < deadline:
            y, p = self.turn(yaw - dy, pitch - dp, ms)
            if abs(y) < 1e-6 and abs(p) < 1e-6:
                break
            dy, dp = dy + y, dp + p
        return dy, dp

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

    def mouse_free(self) -> bool:
        free = bool(getattr(self.focus, "cursor_free", None) and self.focus.cursor_free())
        if free != self._mouse_was_free:
            self._mouse_was_free = free
            self.events.add("system", "The game let go of the mouse (a menu or the desktop): not turning"
                            if free else "The game holds the mouse again: turning")
        return free

    def fighting(self) -> bool:
        """Firing, or a fire intent is waiting for its target: no crouch-jumping (server rule)."""
        return self.brain.firing or any(i.live and i.kind == "fire" for i in list(self.brain.intents.values()))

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
            self.model_frame_t = frame_t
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
        con = self.conlog
        if con is not None and con.role and con.round_state == 3:
            # the console says it exactly; reading the role box from the picture misreads it
            # (the shop over it, a dark scene)
            parts.append(f"ROLE {con.role.upper()}")
        hud = self.body.hud.text() if hasattr(self, "body") else ""
        if hud:
            parts.append(hud)
        walking = self.body.walking() if hasattr(self, "body") else []
        parts.append(f"walking {'+'.join(walking)}" if walking else "standing")
        if self.brain.firing:
            parts.append("FIRING")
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

    def orders_text(self, full: bool | None = None) -> str:
        """The orders for the pilot: in full when they changed since it last saw them, else one
        short line (70% of results used to repeat the same orders)."""
        o = self.orders
        if not o["text"]:
            return "ORDERS: none yet. Play on your own by the rules: go to people, check rooms, don't shoot."
        age = time.monotonic() - o["t"]
        stale = " (stale: keep playing sensibly on your own)" if age > 30 else ""
        if full is None:
            full = self._orders_seen != o["t"]
            self._orders_seen = o["t"]
        if not full:
            shoot = o.get("shoot") or "nobody (only someone shooting at you)"
            return f"ORDERS unchanged ({age:.0f}s old{stale}). YOU MAY SHOOT: {shoot}"
        out = f"ORDERS ({age:.0f}s old{stale}): {o['text']}"
        if o.get("goal"):
            out += f"\nGOAL: {o['goal']}"
        if o.get("situation"):
            out += f"\nSITUATION: {o['situation']}"
        hunts = self.evidence.hunts()
        hunt = ("LAST-WORDS KOS: " + ", ".join(f"{k.target} ({k.reason})" for k in hunts)
                + " (only them: the brain checks the name under the crosshair)") if hunts else ""
        if o.get("shoot"):
            out += f"\nYOU MAY SHOOT: {o['shoot']}" + (f" + {hunt}" if hunt else "")
        else:
            out += f"\nYOU MAY SHOOT: {hunt}" if hunt else \
                "\nYOU MAY SHOOT: nobody (only someone you hear AND see shooting at you)"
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
        if self.evidence.hunts():
            return None   # a last-words KOS: only that player (shoot_only() names them, the guard checks)
        return ("refused: the orders allow shooting nobody, and nobody is shooting at you (no gunshot "
                "right before your last hit: damage without gunshots is the environment, like a cactus, "
                "fire or a fall). Step away from the danger instead")

    def shoot_only(self) -> list[str] | None:
        """When the only reason we may shoot is a last-words KOS (no orders naming anyone, nobody
        shooting at us): the names that may be shot. None when shooting isn't limited that way."""
        if not self.orders.get("t") or self.orders.get("shoot") or self.body.under_fire():
            return None
        hunts = self.evidence.hunts()
        return [k.target for k in hunts] if hunts else None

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
            if st == 2:
                self.evidence.new_round()
                self.events.add("status", "Round preparing: a new round starts soon (evidence cleared)")
            elif st == 3:
                self.body.in_round = True
                self.events.add("status", "Round started")
            elif st == 4:
                self.brain.cancel("move", why="round over")
                self.body.round_over(time.monotonic())   # the exact end: compacts the agents once
        elif kind == "setpos" and self.pose is not None:
            x, y, z, pitch, yaw, t = data if len(data) == 6 else (*data, time.monotonic())
            self.pose.feed((x, y, z), pitch, yaw, t)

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
                who_ = e.data.get("speakers") or []
                name = who_[0] if len(who_) == 1 else (" or ".join(who_[:3]) if who_ else "player")
                speaker = "YOU" if e.kind == "said" else f"{name}, TO YOU" if self.addressed(e.text) else name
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
    def run_commands(self, script: str, owner: str = "model") -> tuple[list[str], list[bytes]]:
        """Commands separated by ';' or newlines. Body commands (move, look, fire, crouch, ...)
        become intents for the brain (commands.py) and can be chained with '>'; raw input
        (tap, click, hold, ...) runs right here, in order."""
        out: list[str] = []
        snaps: list[bytes] = []
        parts = [c.strip() for c in re.split(r"[;\n]", script) if c.strip()]
        if len(parts) > 60:
            raise ValueError("too many commands in one call (max 60)")
        with self.act_lock:
            for raw in parts:
                self.check_input()
                try:
                    words = shlex.split(raw.split(">")[0])
                except ValueError:
                    words = raw.split(">")[0].split()
                if not words:
                    continue
                op, args = words[0].lower(), words[1:]
                try:
                    if ">" in raw or self.commands.handles(op) or (op in ("tap", "hold") and args
                                                                  and "space" in args[0].lower().split("+")):
                        if op in ("tap", "hold") and ">" not in raw:   # a jump is a body intent too
                            raw = "jump" if args[0].lower() == "space" else f"walk {args[0]} {args[1] if len(args) > 1 else 300}"
                        out.extend(self.commands.run_chain(raw, owner))
                        continue
                    msg = self._exec(op, args, snaps)
                except InputBlocked:
                    raise
                except (ValueError, IndexError, TypeError) as exc:
                    out.append(f"{raw}: error: {exc}")
                    break
                except Exception as exc:   # a broken part (detector, map) mustn't sink the whole call
                    log.exception("command %r", raw)
                    out.append(f"{raw}: failed: {exc}")
                    break
                if msg:
                    out.append(msg)
        return out, snaps

    def _exec(self, op: str, a: list[str], snaps: list[bytes]) -> str:
        """Raw input: keys, clicks and menus that aren't body intents."""
        f = lambda i, d=None: float(a[i]) if len(a) > i else d  # noqa: E731
        roam = getattr(self, "roam", None)
        if op == "roam":
            if roam is None:
                return "roam unavailable"
            on = not a or a[0].lower() not in ("off", "0", "false", "stop", "no")
            roam.set(on)
            return "roaming: walking on my own, avoiding walls" if on else "roaming off"
        if roam is not None and roam.enabled and op in ("level", "sweep"):
            roam.follow_view(1.5)
        keys = a[0].lower().split("+") if op in ("tap", "hold", "down", "up") and a else []
        if keys:
            a = ["+".join(keys)] + a[1:]
        if (op == "fire" or "mouse1" in keys) and (why := self.may_shoot()):
            return f"{op}: {why}"
        if {"esc", "escape"} & set(keys):
            # Esc opens Garry's Mod's main menu (and one wrong click there disconnects). Nothing
            # in TTT needs it: popups close with their X or Close button.
            return (f"{op} {a[0]}: refused: Esc only opens the game's main menu. Close popups with "
                    "their X or Close button (click x y), or the key that opened them")
        if op in ("click", "rclick", "hover"):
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
                self.model_markers.append({"x": x, "y": y, "click": op != "hover"})
                if op == "hover":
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
            # Outside menus the wheel runs the player's binds (here: wheel up = the traitor radio
            # callout, wheel down = jump), so scrolling needs a spot on a menu to scroll.
            if len(a) < 3:
                raise ValueError("scroll <n> <x> <y>: give the spot on the menu list to scroll (n<0 scrolls "
                                 "down, n>0 up). Outside menus the wheel triggers binds")
            self.check_overlay_now()
            if self.model_proj is None:
                raise ValueError("no image yet; call look first")
            x, y = f(1), f(2)
            fx, fy = x / self.model_proj.width, y / self.model_proj.height
            if not (0 <= fx <= 1 and 0 <= fy <= 1):
                raise ValueError(f"({x:g},{y:g}) is outside the image")
            try:
                nx, ny = self.focus.to_desktop(fx, fy)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from None
            self.input.point(nx, ny)
            time.sleep(0.05)
            n = int(f(0, -3))
            self.input.scroll(max(-20, min(20, n)))
            self.model_markers.append({"x": x, "y": y})
            return f"scrolled {'down' if n < 0 else 'up'} {abs(n)} at {x:g},{y:g} (look again to see the list)"
        if op == "wait":
            ms = min(f(0, 100.0), 5000)
            self._sleep_checked(ms / 1000)
            return f"wait {ms:g}"
        if op == "level":
            self.brain.manual(0.3)
            # back to the horizon from the pitch we know (the console keeps it exact), through the
            # same capped turns as everything else. The old trick (slam down past the clamp, then
            # 89 up) lost part of the slam when the game recenters the cursor only every frame,
            # and left the view looking up.
            self.turn_fully(0.0, -self.input.pitch, 150)
            self.turned_since[1] = -self.model_pitch  # pitch is now 0, so the total change is -start
            return "level"
        if op == "sweep":
            # look all the way around and back, one frame per heading: a Traitor's witness check
            n = max(2, min(int(f(0, 4)), 6))
            self.brain.manual(n * 0.6 + 0.5)   # the view is the sweep's alone meanwhile
            step = 360 / n
            for _ in range(n - 1):
                self.turn_fully(step, 0.0, natural_turn_ms(step))
                time.sleep(0.04)
                if len(snaps) < 6:
                    data, _ = self.snapshot(after=time.monotonic(), record=False)
                    snaps.append(data)
            self.turn_fully(step, 0.0, natural_turn_ms(step))  # back to the starting heading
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
        if op in ("where", "mark", "map", "ladder"):
            return self._map_cmd(op, a, snaps)
        if op in ("grab", "push", "drop", "pull"):
            return self._magneto(op, a, snaps)
        if op == "snap":
            if len(snaps) < 6:
                data, _ = self.snapshot(after=time.monotonic(), record=False)
                snaps.append(data)
            return "snap"
        raise ValueError(f"unknown command {op!r}")

    def _map_cmd(self, op: str, a: list[str], snaps: list[bytes]) -> str:
        """where / mark <name> / map [metres] / ladder: what the map knows about where we are."""
        nav = self.maps.nav if self.maps is not None else None
        pose = self.pose.current(1.0) if self.pose is not None else None
        if nav is None or pose is None:
            why = (self.maps.text() if self.maps else "") or "the map isn't known yet"
            raise ValueError(f"{op} needs the exact position and a known map ({why})")
        feet = pose.feet
        if op == "where":
            near = []
            for e in list(self.world.entities.values()):
                if e.pos is not None and e.kind != "player":
                    near.append((math.dist(feet, e.pos), f"{e.label()} {e.kind} {math.dist(feet, e.pos) * 0.0254:.0f} m"
                                                         f" in {nav.region_label(e.pos)}"))
            near.sort()
            return (f"where: {self.maps.name}, area {nav.region_label(feet)}, at ({feet[0]:.0f}, {feet[1]:.0f}, "
                    f"{feet[2]:.0f}); " + ("; ".join(t for _, t in near[:8]) or "no marked places yet"))
        if op == "mark":
            name = " ".join(a).strip()
            if not name:
                raise ValueError("mark <name>")
            e = self.world.add("thing", feet, name=name)
            self.maps.remember_place(name, feet)
            return f"marked {e.label()} here (area {nav.region_label(feet)}); `move {e.id}` comes back"
        if op == "ladder":
            ladders = nav.ladders()
            if not ladders:
                raise ValueError("this map has no ladders")
            best = min(ladders, key=lambda l: min(math.dist(feet, l["bottom"]), math.dist(feet, l["top"])))
            other = best["top"] if math.dist(feet, best["bottom"]) < math.dist(feet, best["top"]) else best["bottom"]
            out = self.commands.run_chain(f"move {other[0]:.0f} {other[1]:.0f} {other[2]:.0f}")
            return "ladder: " + "; ".join(out)
        from .world import render

        around = float(a[0]) / 0.0254 if a and a[0].replace(".", "").isdigit() else None
        snaps.append(render.picture(nav, feet, pose.yaw, self.world, around=around))
        return ("map (image): you are the white arrow, north is up; areas are labelled (use `move area C4`); "
                "players and things you know are drawn with their ids")

    def _magneto(self, op: str, a: list[str], snaps: list[bytes]) -> str:
        """The Magneto-stick (slot 5): right click picks up a prop within ~2 m and under 45 kg
        (heavier ones get pulled toward you), left click pushes one away; holding something,
        either button drops it with a small shove (left click pins a body to a wall, as Traitor)."""
        f = lambda i, d=None: float(a[i]) if len(a) > i else d  # noqa: E731
        if op in ("grab", "push", "pull"):
            self.input.tap(self.input.code("5"), 0.04)
            msg = self._weapon_slot("5", snaps)
            time.sleep(0.25)
            if len(a) >= 2:
                ty, tp = self._pixel_turn(f(0), f(1))
                self.brain.manual(0.6)
                self.turn_fully(ty, tp, 120)
                time.sleep(0.15)
            button = self.input.code("mouse1" if op == "push" else "mouse2")
            for _ in range(1 if op == "grab" else 4):
                self.input.tap(button, 0.05)
                time.sleep(0.12)
            what = {"grab": "picked it up if it's light enough (it floats in front of you now; walk to carry "
                            "it, drop lets go). A heavy one only got pulled a little: pull drags it",
                    "push": "pushed it away from you", "pull": "pulled it toward you"}[op]
            return f"{op}: Magneto-stick out ({msg.split(':')[0]}); {what}"
        self.input.tap(self.input.code("mouse2"), 0.05)
        return "drop: let go of what the Magneto-stick held (with a small shove where you look)"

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

