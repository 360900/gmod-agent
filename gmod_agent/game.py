"""The running game session: capture, input, focus, audio, events, reflexes."""

from __future__ import annotations

import logging
import re
import shlex
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from gi.repository import GLib

from . import audio, view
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
    image_width: int = 1024
    look_delay_ms: int = 40
    hold_timeout: float = 8.0
    digest_min_db: float = -38.0     # quieter sounds are not reported to the model
    ptt_key: str = "x"
    keyboard_layout: str | None = None  # e.g. "de" or "fr(azerty)"; detected when None
    focus_guard: bool = True
    listen: bool = True
    speak: bool = True
    speech_model_dir: Path | None = None


@dataclass
class Event:
    id: int
    t: float
    kind: str      # action | sound | heard | said | reflex | system | note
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


class InputBlocked(RuntimeError):
    pass


@dataclass
class Reflex:
    label: str = ""             # regex on the sound label; empty = any sound
    action: str = "face"        # face | crouch | jump | stop | none
    min_db: float = -35.0       # only sounds at least this loud
    impulsive_only: bool = False
    on_onset: bool = False      # fire at onset (~20 ms, no label yet) instead of after labeling
    cooldown: float = 1.5
    max_bearing: float = 90.0   # ignore sounds further off-centre than this
    last_fired: float = 0.0

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "last_fired"}


ACTIONS_HELP = """\
Commands, separated by ';' or newlines, run in order at full speed:
  aim <yaw> [pitch] [ms]    turn by degrees (+yaw right, +pitch up); ms>0 = smooth turn
  aimat <x> <y> [ms]        put pixel (x,y) of the LAST image under the crosshair
  fire [n] [gap_ms]         click attack n times (default 1, gap 120 ms)
  click [x y]               left-click at pixel (x,y) of the last image (menus, votes, popups);
                            without x y: click where the crosshair/cursor is
  rclick [x y] / move x y   right-click / just hover at a pixel
  down <keys> / up <keys>   press / release and keep (keys joined with +, e.g. w+shift); 'up all'
  hold <keys> <ms>          hold keys for ms, then release
  tap <key>                 press and release (e, r, q, f, 1..9, space, ctrl, tab, ...)
  scroll <n>                mouse wheel, +up / -down (weapon switch)
  wait <ms>                 pause
  level                     reset pitch to the horizon
  snap                      also return a frame from this moment (max 3)
Keys held with 'down' stay held between calls (keep walking while you think) and are
released automatically after a few seconds without a new call."""


class Game:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.events = EventLog()
        self.act_lock = threading.Lock()
        self.paused = False
        self.model_cursor = 0
        self.last_call = time.monotonic()
        self.reflexes: list[Reflex] = []
        self.speech = None   # set by speech.attach()
        self.listener = None
        self.speaker = None
        self.analyzer = None
        self.links = None
        # what the model saw last
        self.model_image: bytes | None = None
        self.model_image_id = 0
        self.model_frame = None
        self.model_proj: view.Projection | None = None
        self.model_pitch = 0.0
        self.turned_since = [0.0, 0.0]
        self.model_markers: list[dict] = []
        self._cvars: dict[str, str] = {}

    # setup --------------------------------------------------------------------------
    def start(self) -> None:
        self._loop = GLib.MainLoop()
        threading.Thread(target=self._loop.run, daemon=True, name="glib").start()
        self._load_settings()
        self.focus = FocusGuard(self.cfg.window_class)
        if self.cfg.focus_guard:
            self.focus.start()
        self.focus.listeners.append(self._on_focus)
        self.capture = WindowCapture()
        self.capture.start()
        self.input = VirtualInput(self.yaw_per_count, self.pitch_per_count, layout=self.cfg.keyboard_layout)
        if self.cfg.listen or self.cfg.speak:
            self.links = audio.LinkKeeper(self.cfg.audio_app)
            if self.cfg.listen:
                self.analyzer = audio.Analyzer(self._on_sound)
                self.listener = audio.Listener(self.analyzer, self.links)
                self.listener.start()
            if self.cfg.speak:
                self.speaker = audio.Speaker(self.links)
                self.speaker.start()
            time.sleep(0.3)
            self.links.sync()
            self.links.start()
        from . import speech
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

    def stop(self) -> None:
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
        self._loop.quit()

    # guards -------------------------------------------------------------------------
    def _on_focus(self, focused: bool) -> None:
        if not focused:
            self.input.release_all()
            self.events.add("system", "Game lost focus: input paused, keys released")
        else:
            self.events.add("system", "Game focused again")

    def check_input(self) -> None:
        if self.paused:
            raise InputBlocked("Paused from the web UI. Wait; do not try to resume yourself.")
        if not self.focus.focused:
            raise InputBlocked(
                f"The game window is not focused (active: {self.focus.active_class or 'unknown'}). The user "
                "switched away, which pauses you. Call wait_for_focus, or focus_game only if the user asked.")

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        if paused:
            self.input.release_all()
        self.events.add("system", "Paused from the web UI" if paused else "Resumed from the web UI")

    def _watchdog(self) -> None:
        while True:
            time.sleep(0.1)
            try:
                if self.input.held and (self.paused or not self.focus.focused):
                    self.input.release_all()
                elif (self.input.held and not self.act_lock.locked()
                      and time.monotonic() - self.last_call > self.cfg.hold_timeout):
                    names = self.held_names()
                    self.input.release_all()
                    self.events.add("system", f"Released {names} after {self.cfg.hold_timeout:g}s without a call")
            except Exception:
                log.exception("watchdog")

    def held_names(self) -> str:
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
        return y, p

    # observation --------------------------------------------------------------------
    def snapshot(self, after: float | None = None, record: bool = True) -> tuple[bytes, view.Projection]:
        frame = self.capture.frame(after=after, timeout=0.25)
        data, proj = view.render_for_model(frame, self.cfg.image_width, self.fov)
        if record:
            self.model_image = data
            self.model_image_id += 1
            self.model_frame = frame
            self.model_proj = proj
            self.model_pitch = self.input.pitch
            self.turned_since = [0.0, 0.0]
            self.model_markers = []
        return data, proj

    def status_line(self) -> str:
        foc = "focused" if self.focus.focused else "NOT FOCUSED"
        if self.paused:
            foc = "PAUSED"
        parts = [foc, f"pitch {self.input.pitch:+.0f}°", f"held {self.held_names()}"]
        if self.speech and self.speech.speaking:
            parts.append("speaking")
        if self.reflexes:
            parts.append(f"{len(self.reflexes)} reflex rule(s)")
        return " | ".join(parts)

    def digest(self, mark: bool = True) -> str:
        """Everything that happened since the model's previous call, compressed."""
        evs = [e for e in self.events.since(self.model_cursor) if e.kind != "action"]
        if mark:
            self.model_cursor = self.events.next_id - 1
        if not evs:
            return ""
        now = time.monotonic()
        lines = []
        groups: dict[tuple, list[Event]] = {}
        for e in evs:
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
        return "Since your last call:\n" + "\n".join(out)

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
                except (ValueError, IndexError) as exc:
                    out.append(f"{raw}: error: {exc}")
                    break
                if msg:
                    out.append(msg)
        return out, snaps

    def _exec(self, op: str, a: list[str], snaps: list[bytes]) -> str:
        f = lambda i, d=None: float(a[i]) if len(a) > i else d  # noqa: E731
        if op == "aim":
            y, p = self.turn(f(0), f(1, 0.0), f(2, 0.0))
            return f"aim {y:+.1f} {p:+.1f}" + (" (pitch clamped)" if abs(p - f(1, 0.0)) > 0.05 else "")
        if op == "aimat":
            if self.model_proj is None:
                raise ValueError("no image yet; call look first")
            x, y = f(0), f(1)
            if not (0 <= x <= self.model_proj.width and 0 <= y <= self.model_proj.height):
                raise ValueError(f"({x:g},{y:g}) is outside the {self.model_proj.width}x{self.model_proj.height} image")
            ty, tp = self.model_proj.pixel_to_turn(x, y, self.model_pitch)
            ty -= self.turned_since[0]
            tp -= self.turned_since[1]
            self.model_markers.append({"x": x, "y": y})
            yy, pp = self.turn(ty, tp, f(2, 0.0))
            return f"aimat {x:g},{y:g} -> turned {yy:+.1f} {pp:+.1f}"
        if op == "fire":
            n, gap = int(f(0, 1)), f(1, 120.0)
            for i in range(max(1, min(n, 30))):
                self.check_input()
                self.input.tap(self.input.code("mouse1"), 0.03)
                if i < n - 1:
                    time.sleep(max(0.0, gap / 1000 - 0.03))
            return f"fire {n}"
        if op in ("click", "rclick", "move"):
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
        if op == "snap":
            if len(snaps) < 3:
                data, _ = self.snapshot(after=time.monotonic(), record=False)
                snaps.append(data)
            return "snap"
        raise ValueError(f"unknown command {op!r}")

    def _sleep_checked(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.check_input()
            time.sleep(min(left, 0.02))

    # sounds and reflexes ------------------------------------------------------------
    def _on_sound(self, ev: audio.SoundEvent, kind: str) -> None:
        classified = self.analyzer.classify is not None
        if kind == "onset":
            self._maybe_reflex(ev, onset=True)
            return
        if (kind == "classified") or (kind == "end" and not classified):
            if self._ignorable(ev):
                return
            self.events.add("sound", ev.describe(), **ev.as_dict())
            self._maybe_reflex(ev, onset=False)

    def _ignorable(self, ev: audio.SoundEvent) -> bool:
        """Sounds not worth logging: very quiet, or speech (voice arrives as transcripts)."""
        if ev.level_db < -45 or ev.label in ("silence", "noise"):
            return True
        return ev.label in ("speech", "speech synthesizer") and self.speech is not None and self.speech.can_listen

    def _maybe_reflex(self, ev: audio.SoundEvent, onset: bool) -> None:
        now = time.monotonic()
        for r in self.reflexes:
            if r.on_onset != onset or ev.level_db < r.min_db or abs(ev.bearing) > r.max_bearing:
                continue
            if r.impulsive_only and not ev.impulsive:
                continue
            if not onset and r.label and not re.search(r.label, ev.label, re.I):
                continue
            if now - r.last_fired < r.cooldown:
                continue
            if self.paused or not self.focus.focused or not self.act_lock.acquire(blocking=False):
                continue
            r.last_fired = now
            threading.Thread(target=self._do_reflex, args=(r, ev), daemon=True).start()
            break

    def _do_reflex(self, r: Reflex, ev: audio.SoundEvent) -> None:
        try:
            if r.action == "face":
                self.turn(ev.bearing, 0.0, 60)
                what = f"turned {ev.bearing:+.0f}°"
            elif r.action == "crouch":
                self.input.tap(self.input.code("ctrl"), 0.6)
                what = "crouched"
            elif r.action == "jump":
                self.input.tap(self.input.code("space"), 0.05)
                what = "jumped"
            elif r.action == "stop":
                for k in ("w", "a", "s", "d", "shift"):
                    self.input.release(self.input.code(k))
                what = "stopped moving"
            else:
                what = "noted"
            self.events.add("reflex", f"{what} on {ev.label} at {audio.bearing_text(ev.bearing)}",
                            action=r.action, bearing=ev.bearing, label=ev.label)
        finally:
            self.act_lock.release()

    def wait_for_event(self, kinds: set[str], label_re: str | None, timeout: float) -> list[Event]:
        start_id = self.events.next_id - 1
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

