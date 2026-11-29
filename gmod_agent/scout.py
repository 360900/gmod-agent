"""The scout: a small local vision model that looks at every other frame and calls out what
matters right now, so the pilot is prompted constantly instead of waiting for its own turn.

A 2-4B vision model (default Qwen3.5-4B in llama.cpp) answers in under half a second on a
desktop GPU: it sees the frame plus a line of context (role, health, orders, what the body is
doing) and returns a forced JSON callout: threats, people, what's ahead, items, and one short
nudge. Changes become "scout" events, which wake the pilot's wait_for (not the strategist's or
the voice's). The scout only suggests: it never acts, and nothing fires on its word.

Fair play: it sees exactly the frame a player sees, nothing else.

The server: an OpenAI-compatible endpoint (llama.cpp's `llama serve`/`llama-server`, or any
other). With `--scout auto` (the default) the daemon starts llama.cpp itself when it's
installed and nothing answers on the port; without llama.cpp the scout is simply off.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from urllib.parse import urlparse

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:9931/v1/chat/completions"
DEFAULT_MODEL = "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
IMAGE_W = 896                # wide enough to tell a gun from a crowbar at 10 m; ~0.45 s per look
MIN_GAP = 2.5                # seconds between ordinary callouts (urgent ones go out at once)
HEARTBEAT = 8.0              # say something at least this often while playing

SYSTEM = """You are the eyes of a player in Garry's Mod, Trouble in Terrorist Town (TTT). You see their screen right now. Some players are secret killers; you can't tell who. Guns: rifles, shotguns, pistols, SMGs; a crowbar is melee. Dead players lie as ragdolls (bodies).

Call out only what matters in the next few seconds, in very few words. Be literal: describe what is visible, never guess hidden things. Never say anything about anyone's role (Traitor, Innocent, Detective): call them players. The context line is about the player you watch for, not about the people on screen. Positions are left/center/right and near (< 5 m)/mid/far. The crosshair is the screen center; a name printed under it is the player aimed at.

see: first look properly, then say in at most 15 words everything that is in the image.
threat: someone aiming at or shooting at the player, a muzzle flash, a player rushing in with a gun or knife, fire, an explosion, a falling hazard. "none" if nothing.
people: each visible player: name if printed, where, distance, what they hold, facing the player or not. "none" if nobody.
ahead: what is directly in front at walking distance: open, wall, fence, railing, closed door, open door, stairs, ladder, drop, water, crate.
items: guns or ammo on the floor, bodies, buttons, all with where. "none" if nothing.
nudge: one short command for the player (max 10 words), e.g. "turn right, someone behind the crate", "door ahead: press E", "wall ahead: turn left", "body near right: search it", "pick up the shotgun left". Empty if nothing to do.
urgent: true only for a threat to the player's life right now."""

SCHEMA = {
    "type": "object",
    "properties": {
        "see": {"type": "string"},          # describing first makes a small model actually look
        "threat": {"type": "string"},
        "people": {"type": "string"},
        "ahead": {"type": "string"},
        "items": {"type": "string"},
        "nudge": {"type": "string"},
        "urgent": {"type": "boolean"},
    },
    "required": ["see", "threat", "people", "ahead", "items", "nudge", "urgent"],
}


def _port_open(url: str) -> bool:
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=0.5):
            return True
    except OSError:
        return False


class Scout:
    def __init__(self, game, setting: str = "auto"):
        self.game = game
        self.setting = (setting or "auto").strip()
        self.url = DEFAULT_URL if self.setting in ("auto", "on") else self.setting
        self.proc: subprocess.Popen | None = None
        self.enabled = self.setting != "off"
        self.last: dict | None = None          # the latest callout
        self.last_t = 0.0
        self._said: dict | None = None         # the latest one sent to the pilot
        self._said_t = 0.0
        self.latency = 0.0
        self._stop = False

    # the server ----------------------------------------------------------------------------
    def _ensure_server(self) -> bool:
        if _port_open(self.url):
            return True
        if self.setting not in ("auto", "on"):
            log.warning("scout: nothing answers at %s", self.url)
            return False
        exe = shutil.which("llama") or shutil.which("llama-server")
        if exe is None:
            log.info("scout off: llama.cpp isn't installed (needed for the fast vision callouts)")
            return False
        u = urlparse(self.url)
        cmd = [exe] + (["serve"] if exe.endswith("/llama") or exe == "llama" else []) + [
            "-hf", DEFAULT_MODEL, "--reasoning", "off", "-ngl", "99", "--host", u.hostname or "127.0.0.1",
            "--port", str(u.port or 9931), "-c", "8192", "-np", "1"]
        log.info("scout: starting %s (the first start downloads the model, ~3 GB)", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline and not self._stop:
            if self.proc.poll() is not None:
                log.warning("scout: the llama.cpp server exited (%s)", self.proc.returncode)
                return False
            if _port_open(self.url):
                return True
            time.sleep(1.0)
        return False

    def start(self) -> None:
        if self.enabled:
            threading.Thread(target=self._run, daemon=True, name="scout").start()

    def stop(self) -> None:
        self._stop = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    # looking -------------------------------------------------------------------------------
    def _context(self) -> str:
        g = self.game
        parts = []
        # not our role: a small model then sees "a Traitor" in whoever is on screen
        hud = getattr(getattr(g, "body", None), "hud", None)
        if hud is not None and getattr(hud, "hp", None) is not None:
            parts.append(f"My health: {hud.hp}" + (f", clip {hud.ammo:.0%}" if getattr(hud, "ammo", None) is not None else ""))
        orders = (getattr(g, "orders", {}) or {}).get("text", "")
        if orders:
            parts.append(f"Orders: {orders[:200]}")
        try:
            doing = g.brain.text()
            if doing:
                parts.append(f"Doing: {doing[:200]}")
        except Exception:
            pass
        return "\n".join(parts)

    def look(self, frame) -> dict | None:
        im = frame.convert("RGB")
        im = im.resize((IMAGE_W, round(IMAGE_W * im.height / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                        + base64.b64encode(buf.getvalue()).decode()}},
                    {"type": "text", "text": self._context() or "Playing."},
                ]},
            ],
            "max_tokens": 160,
            "temperature": 0.1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "callout", "schema": SCHEMA}},
        }
        t = time.perf_counter()
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.load(r)
        self.latency = time.perf_counter() - t
        try:
            return json.loads(out["choices"][0]["message"]["content"])
        except (KeyError, ValueError, TypeError):
            return None

    @staticmethod
    def _blank(v) -> bool:
        return not v or str(v).strip().lower() in ("none", "nothing", "n/a", "-", "")

    def text(self, c: dict | None = None) -> str:
        """One line for the pilot."""
        c = c or self.last
        if not c:
            return ""
        parts = []
        if not self._blank(c.get("threat")):
            parts.append(f"THREAT {c['threat']}")
        if not self._blank(c.get("people")):
            parts.append(f"people: {c['people']}")
        if not self._blank(c.get("ahead")):
            parts.append(f"ahead: {c['ahead']}")
        if not self._blank(c.get("items")):
            parts.append(f"items: {c['items']}")
        line = "; ".join(parts)
        if not self._blank(c.get("nudge")):
            line += f" -> {c['nudge']}"
        return line[:400]

    def _changed(self, c: dict) -> bool:
        old = self._said
        if old is None:
            return True
        for k in ("threat", "people", "ahead", "nudge"):
            a, b = str(old.get(k, "")).lower(), str(c.get(k, "")).lower()
            if self._blank(a) != self._blank(b):
                return True
            if k in ("threat", "nudge") and a != b:
                return True
        return False

    def consider(self, c: dict, now: float) -> None:
        """A fresh callout: tell the pilot if it's urgent, or new and the last one was a while
        ago, or nothing was said for a long time."""
        self.last, self.last_t = c, now
        urgent = bool(c.get("urgent")) and not self._blank(c.get("threat"))
        due = now - self._said_t >= MIN_GAP and (self._changed(c) or now - self._said_t >= HEARTBEAT)
        line = self.text(c)
        if line and (urgent or due):
            self._said, self._said_t = c, now
            self.game.events.add("scout", ("URGENT " if urgent else "") + line)

    def _run(self) -> None:
        if not self._ensure_server():
            self.enabled = False
            return
        log.info("scout: watching (%s)", self.url)
        g = self.game
        last_frame = None
        errors = 0
        while not self._stop:
            try:
                body = getattr(g, "body", None)
                if (not g.model_playing() or not g.input_allowed() or body is None or body.dead):
                    time.sleep(0.5)
                    continue
                frame = g.capture.frame(after=last_frame, timeout=1.0)
                last_frame = time.monotonic()
                c = self.look(frame)
                errors = 0
                if c is not None:
                    self.consider(c, time.monotonic())
            except Exception as exc:
                errors += 1
                log.debug("scout: %s", exc)
                time.sleep(min(10.0, 0.5 * errors))
