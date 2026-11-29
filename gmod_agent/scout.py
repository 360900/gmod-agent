"""The scout: a small local vision model that looks at the screen several times a second and
calls out what matters, so reactions don't wait for the pilot's next turn.

A 2B vision model (default Qwen3.5-2B in llama.cpp) answers a terse, schema-forced JSON in about
0.2 s on a desktop GPU; two requests in flight, each on the newest frame, give 5-7 looks a
second. Small models slip now and then, so a callout counts only when two of the last three
looks agree (a third of a second at this rate). Then:

- a confirmed threat (someone shooting or aiming at us) goes straight to the defend reflex:
  turn that way and take cover, never fire (nothing fires on the scout's word);
- every confirmed change becomes a "scout" event, which wakes the pilot's wait_for (not the
  strategist's or the voice's), and the latest look is in every pilot result.

Fair play: it sees exactly the frame a player sees, nothing else.

The server: an OpenAI-compatible endpoint (llama.cpp's `llama serve`/`llama-server`, or any
other). With `--scout auto` (the default) the daemon starts llama.cpp itself when it's installed
and nothing answers on the port; without llama.cpp the scout is simply off.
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
from collections import deque
from urllib.parse import urlparse

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:9931/v1/chat/completions"
DEFAULT_MODEL = "unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
IN_FLIGHT = 2                # looks under way at once (the server gets as many slots)
IMAGE_W = 512
MIN_GAP = 0.4                # seconds between callouts to the pilot (changes only)
HEARTBEAT = 4.0              # repeat the picture at least this often while playing
THREAT_GAP = 3.0             # seconds between reflexes started by the scout

SIDE_BEARING = {"L": -40.0, "C": 0.0, "R": 40.0}   # degrees right of the view

SYSTEM = """You are the eyes of a player in Garry's Mod (Trouble in Terrorist Town). This is their screen right now; the crosshair is the centre. Look at the whole image, then fill the JSON:
n: how many other players are visible.
near_side, near_dist, near_gun: the nearest of them: where (L left, C centre, R right), how far, what they hold. All "-" if nobody.
t: a threat to THIS player right now: "shot" (someone is shooting at the camera), "aimed" (a gun points straight at the camera), "rush" (an armed player running at the camera), "fire" (fire or an explosion close), else "none". Someone shooting at something else is "none".
side: where that threat is, "-" if none.
ahead: what is directly in front at walking distance.
item, item_side: a body, gun or ammo lying on the floor and where; "none" and "-" if nothing."""

SCHEMA = {
    "type": "object",
    "properties": {
        "n": {"type": "integer", "minimum": 0, "maximum": 9},
        "near_side": {"enum": ["-", "L", "C", "R"]},
        "near_dist": {"enum": ["-", "near", "mid", "far"]},
        "near_gun": {"enum": ["-", "rifle", "shotgun", "pistol", "smg", "sniper", "knife", "crowbar", "none"]},
        "t": {"enum": ["none", "shot", "aimed", "rush", "fire"]},
        "side": {"enum": ["-", "L", "C", "R"]},
        "ahead": {"enum": ["open", "wall", "fence", "railing", "door", "stairs", "ladder", "drop", "water",
                           "crate", "player"]},
        "item": {"enum": ["none", "body", "gun", "ammo"]},
        "item_side": {"enum": ["-", "L", "C", "R"]},
    },
    "required": ["n", "near_side", "near_dist", "near_gun", "t", "side", "ahead", "item", "item_side"],
}
THREAT_TEXT = {"shot": "SHOOTING AT YOU", "aimed": "AIMING AT YOU", "rush": "RUSHING YOU", "fire": "FIRE/EXPLOSION"}
SIDE_TEXT = {"L": "left", "C": "front", "R": "right"}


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
        self.recent: deque = deque(maxlen=3)   # the latest looks, oldest first
        self.last: dict | None = None          # the latest confirmed picture
        self.last_t = 0.0
        self._said: dict | None = None
        self._said_t = -1e9
        self._threat_t = -1e9
        self.latency = 0.0
        self.looks = 0
        self._lock = threading.Lock()
        self._stop = False
        from .localpilot import LocalPilot

        self.pilot = LocalPilot(game, self)     # drives the body when no model pilot does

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
        cmd = [exe] + (["serve"] if exe.endswith("/llama") else []) + [
            "-hf", DEFAULT_MODEL, "--reasoning", "off", "-ngl", "99", "--host", u.hostname or "127.0.0.1",
            "--port", str(u.port or 9931), "-c", str(4096 * IN_FLIGHT), "-np", str(IN_FLIGHT)]
        log.info("scout: starting %s (the first start downloads the model, ~2 GB)", " ".join(cmd))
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
    def look(self, frame) -> dict | None:
        im = frame.convert("RGB")
        im = im.resize((IMAGE_W, round(IMAGE_W * im.height / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                        + base64.b64encode(buf.getvalue()).decode()}},
                    {"type": "text", "text": "Now."},
                ]},
            ],
            "max_tokens": 90,
            "temperature": 0.1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "look", "schema": SCHEMA}},
        }
        t = time.perf_counter()
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            out = json.load(r)
        self.latency = time.perf_counter() - t
        try:
            return json.loads(out["choices"][0]["message"]["content"])
        except (KeyError, ValueError, TypeError):
            return None

    def text(self, c: dict | None = None) -> str:
        """One terse line for the pilot."""
        c = c or self.last
        if not c:
            return ""
        parts = []
        if c.get("t", "none") != "none" and c.get("side") in SIDE_TEXT:
            parts.append(f"{THREAT_TEXT.get(c['t'], c['t'])} from the {SIDE_TEXT[c['side']]}")
        n = int(c.get("n") or 0)
        who = ""
        if n and c.get("near_side") in SIDE_TEXT:
            gun = c.get("near_gun")
            who = (f", nearest {SIDE_TEXT[c['near_side']]} {c.get('near_dist', '')}"
                   + (f" with a {gun}" if gun not in (None, "-", "none") else "")).rstrip()
        parts.append(f"{n} player{'s' if n != 1 else ''}{who}")
        parts.append(f"ahead {c.get('ahead', '?')}")
        if c.get("item") not in (None, "none") and c.get("item_side") in SIDE_TEXT:
            parts.append(f"{c['item']} on the floor {SIDE_TEXT[c['item_side']]}")
        return "; ".join(parts)

    # deciding what counts ------------------------------------------------------------------
    def _confirmed(self, key: str):
        """A value at least two of the last three looks agree on (the latest one included)."""
        vals = [c.get(key) for c in self.recent]
        if not vals:
            return None
        v = vals[-1]
        return v if vals.count(v) >= 2 else None

    def consider(self, c: dict, now: float) -> None:
        """A fresh look: update the confirmed picture; start a reflex on a confirmed threat; tell
        the pilot about a confirmed change (or after a while, the same picture again)."""
        with self._lock:
            self.recent.append(c)
            prev = self.last or {}
            threat, side = self._confirmed("t"), self._confirmed("side")
            ahead, n = self._confirmed("ahead"), self._confirmed("n")
            pic = dict(c, t=threat or "none", side=side or "-",
                       ahead=ahead if ahead is not None else prev.get("ahead", c.get("ahead")),
                       n=n if n is not None else prev.get("n", c.get("n")))
            self.last, self.last_t = pic, now
            urgent = pic["t"] in ("shot", "aimed", "rush") and pic["side"] in SIDE_BEARING
            if urgent and now - self._threat_t > THREAT_GAP:
                self._threat_t = now
                self._react(pic)
            old = self._said
            changed = old is None or any(old.get(k) != pic.get(k) for k in ("t", "side", "ahead", "n"))
            if (urgent and changed) or (now - self._said_t >= MIN_GAP and (changed or now - self._said_t >= HEARTBEAT)):
                self._said, self._said_t = pic, now
                self.game.events.add("scout", ("URGENT " if urgent else "") + self.text(pic))

    def _react(self, pic: dict) -> None:
        """Seen someone shooting or aiming at us: turn that way and get out of the line of fire,
        like a player would, before any model has its turn. Never fires."""
        rf = getattr(self.game, "reflexes", None)
        if rf is None or not getattr(self.game.body, "instincts", True):
            return
        try:
            rf.defend(SIDE_BEARING[pic["side"]], "gunfire")
        except Exception:
            log.exception("scout reflex")

    # the loop ------------------------------------------------------------------------------
    def _run(self) -> None:
        if not self._ensure_server():
            self.enabled = False
            return
        log.info("scout: watching (%s), %d looks in flight", self.url, IN_FLIGHT)
        for k in range(IN_FLIGHT):
            threading.Thread(target=self._worker, args=(k,), daemon=True, name=f"scout{k}").start()

    def _worker(self, k: int) -> None:
        g = self.game
        time.sleep(0.1 * k)               # staggered: the looks interleave
        last_frame = None
        errors = 0
        while not self._stop:
            try:
                body = getattr(g, "body", None)
                if not g.model_playing() or not g.input_allowed() or body is None or body.dead:
                    time.sleep(0.5)
                    continue
                frame = g.capture.frame(after=last_frame, timeout=1.0)
                last_frame = time.monotonic()
                c = self.pilot.step(frame) if self.pilot.active() else self.look(frame)
                errors = 0
                if c is not None:
                    self.looks += 1
                    self.consider(c, time.monotonic())
            except Exception as exc:
                errors += 1
                log.debug("scout: %s", exc)
                time.sleep(min(10.0, 0.5 * errors))
