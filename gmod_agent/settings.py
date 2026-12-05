"""The bot's settings: what each one is, which can change while playing, checking new values,
and settings.json (remembered between starts, next to the calibration and the maps).

Every option has a command-line flag; a flag given on the command line wins for that run.
The web UI's Settings panel writes settings.json through the daemon (server.py): a live option
also changes the running bot at once (apply), the others apply on the next start."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .game import Config
from .winutil import IS_WINDOWS


@dataclass(frozen=True)
class Option:
    key: str
    group: str
    label: str
    kind: str                  # bool | int | float | str
    default: Any
    help: str = ""
    live: bool = False         # can change while the bot plays (see apply)
    nullable: bool = False     # None (empty in the UI) means "automatic"
    lo: float | None = None
    hi: float | None = None
    max_len: int = 200
    check: Callable[[Any], str] | None = None   # "" when fine, else what is wrong
    suggestions: tuple[str, ...] = ()


def _regex(pattern: str, what: str) -> Callable[[str], str]:
    rx = re.compile(pattern)
    return lambda v: "" if rx.fullmatch(v) else what


def _compiles(v: str) -> str:
    try:
        re.compile(v)
    except re.error as exc:
        return f"not a valid regular expression ({exc})"
    return ""


def _actor(v: str) -> str:
    if v in ("auto", "off") or re.fullmatch(r"https?://[^\s]+", v):
        return ""
    return "auto, off, or an http(s):// URL of an OpenAI-compatible chat server"


def _game_dir(v: str) -> str:
    return "" if Path(v).expanduser().is_dir() else "no such folder"


VOICES = ("pocket", "pocket:MrHat", "pocket:Greggy", "pocket:STONE", "pocket:developer-1",
          "kokoro:am_michael", "piper:0")

OPTIONS: tuple[Option, ...] = (
    # play
    Option("watch", "Play", "Watch only", "bool", False, live=True,
           help="Send no input: the models decide and log what they would do while you play."),
    Option("shoot", "Play", "Shoot", "bool", True, live=True,
           help="Off: the trigger is never pulled, by the actor or by shooting back."),
    Option("instincts", "Play", "Instincts", "bool", True, live=True,
           help="The shoot-back reflex and the safety stops."),
    Option("name", "Play", "Your in-game name", "str", "", live=True, max_len=64,
           help="So the planner recognizes itself."),
    Option("focus_guard", "Play", "Focus guard", "bool", True,
           help="Send input only while the game window is in front."),
    # voice
    Option("speak", "Voice", "Speak", "bool", True, live=True,
           help="The bot talks in voice chat. Turning it on live needs it on at start."),
    Option("listen", "Voice", "Listen", "bool", True, live=True,
           help="Hear game sounds and voice chat. Turning it on live needs it on at start."),
    Option("hear_voice", "Voice", "Hear the bot's voice", "bool", True, live=True,
           help="Also play the bot's voice on your own speakers or headphones."),
    Option("voice", "Voice", "Voice", "str", Config.voice, live=True, suggestions=VOICES,
           check=_regex(r"pocket(:[^\x00-\x1f]+)?|kokoro:\w+|piper:\d+",
                        "pocket, pocket:<name or .wav>, kokoro:<voice> or piper:<speaker id>"),
           help="Text-to-speech voice. A new voice takes a few seconds to load."),
    Option("rvc_model", "Voice", "Voice conversion model", "str", "none", live=True, max_len=260,
           help="Applio model name or a .pth the voice is converted to; none turns it off."),
    Option("rvc_pitch", "Voice", "Conversion pitch", "int", 0, live=True, lo=-24, hi=24,
           help="Semitones for the voice conversion."),
    Option("ptt_key", "Voice", "Push-to-talk key", "str", Config.ptt_key, live=True, max_len=16,
           check=_regex(r"[a-z0-9_]{1,16}", "a key name such as x, v, mouse4 or f"),
           help="The key bound to +voicerecord in the game."),
    Option("voice_device", "Voice", "Voice playback device", "str", None, nullable=True,
           help="Windows: the virtual cable the voice plays into (empty: the first one found)."),
    Option("gpu_voice", "Voice", "Speak with the GPU", "bool", False,
           help="Faster, but a second GPU client next to the game has frozen it (see README)."),
    # models
    Option("planner_model", "Models", "Planner model", "str", Config.planner_model, live=True, max_len=100,
           suggestions=("sonnet", "opus", "haiku", "opencode-go/deepseek-v4.1-flash#low"),
           check=_regex(r"[A-Za-z0-9][A-Za-z0-9._/\[\]#-]*",
                        "a Claude model name or OpenCode provider/model#variant"),
           help="Claude model, or OpenCode provider/model#variant; the next turn uses it."),
    Option("planner_api_key", "Models", "Planner uses ANTHROPIC_API_KEY", "bool", False,
           help="Per-token billing instead of the Claude Code login."),
    Option("actor", "Models", "Actor", "str", Config.actor, suggestions=("auto", "off"), max_len=300,
           check=_actor, help="auto (llama.cpp started by the daemon), off, or an OpenAI-compatible chat URL."),
    Option("actor_model", "Models", "Actor model", "str", Config.actor_model,
           check=_regex(r"[\w.-]+/[\w.-]+(:[\w.-]+)?", "a Hugging Face GGUF such as owner/repo:Q4_K_M"),
           help="Hugging Face GGUF for actor auto."),
    # game
    Option("game_dir", "Game", "garrysmod folder", "str", None, nullable=True, max_len=400, check=_game_dir,
           help="Empty: found through Steam."),
    Option("window_class", "Game", "Game window", "str", Config.window_class, check=_compiles,
           help="Regular expression for the game window class."),
    Option("fov", "Game", "Field of view", "float", None, nullable=True, lo=50, hi=130,
           help="fov_desired. Empty: read from the game config."),
    Option("sensitivity", "Game", "Mouse sensitivity", "float", None, nullable=True, lo=0.01, hi=100,
           help="Empty: read from the game config."),
    Option("keyboard_layout", "Game", "Keyboard layout", "str", None, nullable=True, max_len=32,
           check=_regex(r"[a-z]{2,3}(\([\w-]+\))?", "an XKB layout such as de or fr(azerty)"),
           help="Linux: XKB layout, so letter keys go where the game binds them. Empty: detected."),
    # web ui
    Option("lan", "Web UI", "Open to the network", "bool", False,
           help="Serve on all interfaces so phones and tablets can open the web UI."),
    Option("auth", "Web UI", "Require the access token", "bool", True,
           help="Other devices need the link with the token. Off only on a trusted network."),
    Option("port", "Web UI", "Port", "int", 8765, lo=1024, hi=65535),
    Option("verbose", "Web UI", "Verbose log", "bool", False, help="Debug messages in the daemon's log."),
)
BY_KEY = {o.key: o for o in OPTIONS}
# Saved by the command line too (a flag given once is kept); the others only by the panel.
REMEMBERED_FLAGS = ("name", "voice", "rvc_model", "rvc_pitch", "actor", "actor_model", "planner_model",
                    "auth", "lan")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def check(key: str, value: Any) -> tuple[Any, str]:
    """(the value to keep, "") or (None, what is wrong). Strings are trimmed; "" is None for
    automatic options; ints given as floats with no fraction are ints."""
    opt = BY_KEY.get(key)
    if opt is None:
        return None, "unknown setting"
    if isinstance(value, str):
        value = value.strip()
    if opt.nullable and value in (None, ""):
        return None, ""
    if opt.kind == "bool":
        return (value, "") if isinstance(value, bool) else (None, "must be on or off")
    if opt.kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "must be a number"
        if not math.isfinite(value):
            return None, "must be a number"
        if opt.kind == "int":
            if value != int(value):
                return None, "must be a whole number"
            value = int(value)
        if opt.lo is not None and value < opt.lo or opt.hi is not None and value > opt.hi:
            return None, f"must be between {opt.lo:g} and {opt.hi:g}"
        return value, ""
    if not isinstance(value, str):
        return None, "must be text"
    if key == "rvc_model" and value == "":
        value = "none"
    if key == "ptt_key":
        value = value.lower()
    if len(value) > opt.max_len:
        return None, f"at most {opt.max_len} characters"
    if _CONTROL.search(value):
        return None, "no control characters"
    if opt.check is not None:
        why = opt.check(value)
        if why:
            return None, why
    return value, ""


class Store:
    """settings.json: read, checked changes written atomically (a crash never leaves half a
    file). Keys it doesn't know (the access token) are kept as they are."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def write(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def update(self, changes: dict) -> dict:
        with self.lock:
            data = self.read()
            data.update(changes)
            self.write(data)
            return data


def effective(saved: dict, given: dict) -> dict:
    """The value of every option for a run: the command line, else settings.json, else the default.
    A saved value that no longer passes check is ignored (an old or hand-edited file)."""
    out = {}
    for o in OPTIONS:
        if o.key in given:
            out[o.key] = given[o.key]
            continue
        value, why = check(o.key, saved[o.key]) if o.key in saved else (o.default, "")
        out[o.key] = o.default if why else value
    return out


# the running bot ---------------------------------------------------------------------------
def live_now(game, key: str) -> str:
    """"" when `key` can change in the running bot now, else why it waits for the next start."""
    opt = BY_KEY[key]
    if not opt.live:
        return "applies on next start"
    speech = getattr(game, "speech", None)
    if key in ("speak", "voice", "rvc_model", "rvc_pitch", "hear_voice", "ptt_key") and game.speaker is None:
        return "applies on next start (speaking was off at start)"
    if key in ("voice", "rvc_model", "rvc_pitch") and (speech is None or speech.voice is None):
        return "applies on next start (the voice isn't loaded)"
    if key == "listen" and game.analyzer is None:
        return "applies on next start (listening was off at start)"
    if key == "hear_voice" and not IS_WINDOWS:
        return "applies on next start"
    return ""


def current(game, key: str) -> Any:
    """What the running bot uses for a live option."""
    cfg = game.cfg
    return {"watch": cfg.watch, "shoot": cfg.shoot, "instincts": cfg.instincts, "name": cfg.player_name,
            "speak": cfg.speak, "listen": cfg.listen, "hear_voice": cfg.hear_voice, "voice": cfg.voice,
            "rvc_model": cfg.rvc_model or "none", "rvc_pitch": cfg.rvc_pitch, "ptt_key": cfg.ptt_key,
            "planner_model": getattr(game.planner, "model", cfg.planner_model)}[key]


def apply(game, key: str, value: Any) -> None:
    """Change a live option in the running bot (live_now(game, key) must be "")."""
    cfg = game.cfg
    if key == "watch":
        cfg.watch = value
        if value:   # nothing the body was doing goes on: watching sends no input at all
            game.stop_driving("watching only")
            game.input.release_all(protected=True)
    elif key == "shoot":
        cfg.shoot = value
        if not value:
            game.brain.cancel("fire", why="shooting turned off")
    elif key == "instincts":
        cfg.instincts = value
        game.body.instincts = value
    elif key == "name":
        cfg.player_name = value
    elif key == "speak":
        cfg.speak = value
        if not value and game.speech is not None:
            game.speech.hush()
    elif key == "listen":
        cfg.listen = value
    elif key == "hear_voice":
        cfg.hear_voice = value
        game.speaker.monitor = value
    elif key == "ptt_key":
        cfg.ptt_key = value
    elif key == "planner_model":
        cfg.planner_model = value
        game.planner.model = value
    elif key == "rvc_pitch":
        cfg.rvc_pitch = value
        if game.speech.rvc is not None:
            game.speech.rvc.pitch = value
    elif key in ("voice", "rvc_model"):
        # loading takes seconds (a download the first time): in the background, the old one
        # speaks until the new one is ready
        threading.Thread(target=_reload_voice, args=(game, key, value), daemon=True, name="voice-reload").start()
    else:
        raise KeyError(key)
    game.events.add("system", f"Setting {BY_KEY[key].label.lower()}: {_shown(value)}")


def _shown(value: Any) -> str:
    return "on" if value is True else "off" if value is False else str(value)


def _reload_voice(game, key: str, value: str) -> None:
    sp = game.speech
    try:
        if key == "voice":
            from .speech import load_voice

            voice, warning = load_voice(value)
            sp.voice, game.cfg.voice = voice, value
            if warning:
                game.events.add("system", warning)
        else:
            old = sp.rvc
            if value == "none":
                sp.rvc = None
            else:
                from .rvc import Converter

                sp.rvc = Converter(value, game.cfg.rvc_pitch)
            game.cfg.rvc_model = None if value == "none" else value
            if old is not None:
                old.stop()
        game.events.add("system", f"{BY_KEY[key].label} ready: {value}")
    except Exception as exc:
        game.events.add("system", f"Could not load {BY_KEY[key].label.lower()} {value!r}: {exc}")
