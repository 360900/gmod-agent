"""Reading the game's console as it is written (garrysmod/console.log, `-condebug` launch option).

The console says exactly what the screen only hints at:
- where we are: F9 is bound to `getpos` (cfg/gmod-agent.cfg), and a ping loop presses it a few
  times a second; each press prints "setpos x y z;setang pitch yaw roll" (the eye position);
- the map ("Map: ttt_lidl" when joining), our role ("You are: TRAITOR"), the round state;
- chat, word for word, with "(TEAM)" and "*DEAD*" marks, and "(LAST WORDS) name: ...";
- TTT's messages ("TTT:   Bob found the body of Alice. They were Innocent.").

Without -condebug there is no file and nothing here works; the status line says so.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

PING_S = 0.2            # F9 presses: 5 positions a second
EYE_STAND, EYE_CROUCH = 64.0, 28.0

SETPOS = re.compile(r"setpos\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*;\s*setang\s+(-?[\d.]+)\s+(-?[\d.]+)")
CHAT = re.compile(r"^(?P<dead>\*DEAD\*\s+)?(?P<team>\(TEAM\)\s+)?(?P<name>[^:\t]{1,32}?):\s(?P<text>.*\S)\s*$")
LAST_WORDS = re.compile(r"^\(LAST WORDS\)\s+(?P<name>[^:]{1,40}?):\s(?P<text>.*)$")
BODY = re.compile(r"^(?P<finder>.+?) found the body of (?P<victim>.+?)\.\s*(?P<role>They were (?:a |an )?(?P<r>Traitor|Detective|Innocent))?")
CONFIRM = re.compile(r"^(?P<finder>.+?) confirmed the death of (?P<victim>.+?)\.")
# console lines that look like "name: text" but aren't chat
NOT_CHAT = re.compile(
    r"^(?:Host_|SoundEmitter|ServerLog|Server|Network|Map|Gamemode|Players|Build|CHANGE LEVEL|LOAD|PARSE|"
    r"Included|Failed|Attempted|Texture|Unknown|Lua|Clientside|Redownloading|Connection|Public IP|Steam|"
    r"Mounted|Changing|Connected|Disconnect|Couldn't|Can't|Error|ERROR|Warning|WARNING|Server default|JOY_|"
    r"You are|Round state|TTT|BSP|Signon|Spawn|Sending|Requesting|Received|Downloading|Precache|Model|"
    r"Material|Shader|Sound|Particle|Cleaning|Addon|Workshop|GLib|Chromium|x86-64|Assigned|Using|"
    r"Initializing|Loading|Compact|Commentary|Game|Engine|Client|Version|Protocol|Dropped|Kicked)"
    r"(?:\b|(?<=_))|^\s")


class ConsoleLog:
    def __init__(self, game):
        self.game = game
        self.path: Path | None = (game.cfg.game_dir / "console.log") if game.cfg.game_dir else None
        self.ping_t = 0.0                   # when our last F9 (getpos) went out
        self.map_name: str | None = None
        self.role: str | None = None
        self.round_state: int | None = None
        self.pos: tuple[float, float, float] | None = None   # eye position
        self.ang: tuple[float, float] | None = None          # pitch, yaw (Source: yaw 0 = +x, left is +)
        self.pos_t = 0.0
        self.trail: list[tuple[float, float, float, float]] = []   # (t, x, y, z) for speed and progress
        self.lines_t = 0.0                # when the file last grew
        self.pings = 0
        self.answers = 0
        self.typing = False               # set while chat is typed: no F9 then
        self.listeners: list = []         # f(kind, data) for map, role, round, setpos
        self._catchup = False             # reading old lines at start: only the latest state counts
        self._stop = False

    # status ---------------------------------------------------------------------------
    @property
    def live(self) -> bool:
        return self.path is not None and time.monotonic() - self.pos_t < 1.5

    def problem(self) -> str:
        if self.path is None:
            return "position unknown: game folder not found"
        if not self.path.exists() or time.monotonic() - self.lines_t > 120 and not self.live:
            return ("position unknown: no live console.log. Add -condebug to Garry's Mod's launch options "
                    "and restart the game")
        if self.pings > 15 and self.answers == 0:
            return "position unknown: F9 doesn't print getpos (bind missing: cfg/gmod-agent.cfg not executed?)"
        return ""

    def feet(self) -> tuple[float, float, float] | None:
        """Our position now (feet), extrapolated a little from the last reading."""
        if self.pos is None:
            return None
        x, y, z = self.pos
        crouched = False
        try:
            crouched = self.game.input.code("ctrl") in self.game.input.held
        except Exception:
            pass
        z -= EYE_CROUCH if crouched else EYE_STAND
        vx, vy = self.velocity()
        dt = min(0.3, time.monotonic() - self.pos_t)
        return x + vx * dt, y + vy * dt, z

    def velocity(self) -> tuple[float, float]:
        tr = self.trail
        if len(tr) < 2 or tr[-1][0] - tr[-2][0] <= 0 or time.monotonic() - tr[-1][0] > 0.6:
            return 0.0, 0.0
        (t0, x0, y0, _), (t1, x1, y1, _) = tr[-2], tr[-1]
        return (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)

    def yaw_now(self) -> float | None:
        """Source yaw now: the last reading plus our own turns since (ours: + right = Source -)."""
        if self.ang is None:
            return None
        turned = sum(y for when, y, _ in list(self.game.turn_log) if when > self.pos_t)
        return (self.ang[1] - turned + 180) % 360 - 180

    def moved_since(self, seconds: float) -> float | None:
        """Horizontal distance covered in the last `seconds` (None without readings)."""
        now = time.monotonic()
        pts = [p for p in self.trail if now - p[0] <= seconds + 0.25]
        if len(pts) < 2 or now - pts[-1][0] > 0.6:
            return None
        return ((pts[-1][1] - pts[0][1]) ** 2 + (pts[-1][2] - pts[0][2]) ** 2) ** 0.5

    def z_change_since(self, t: float) -> float | None:
        pts = [p for p in self.trail if p[0] >= t]
        before = [p for p in self.trail if p[0] < t]
        if not pts or not before:
            return None
        return max(p[3] for p in pts) - before[-1][3]

    # loops ------------------------------------------------------------------------------
    def ensure_bind(self) -> None:
        """F9 = getpos, in a cfg of our own that autoexec.cfg runs at game start (the game
        has to restart once to pick it up)."""
        cfg = self.game.cfg.game_dir / "cfg" if self.game.cfg.game_dir else None
        if cfg is None or not cfg.is_dir():
            return
        try:
            own = cfg / "gmod-agent.cfg"
            if not own.exists():
                own.write_text('// Written by gmod-agent: F9 prints the position (getpos) for the bot to read from\n'
                               '// console.log (-condebug). Remove "exec gmod-agent" from autoexec.cfg to turn it off.\n'
                               'bind "F9" "getpos"\n', encoding="utf-8")
            auto = cfg / "autoexec.cfg"
            text = auto.read_text(encoding="utf-8", errors="replace") if auto.exists() else ""
            if "exec gmod-agent" not in text:
                auto.write_text(text + ("" if text.endswith("\n") or not text else "\n") + "exec gmod-agent\n",
                                encoding="utf-8")
                log.info("Added 'exec gmod-agent' to %s (F9 = getpos); restart the game once", auto)
        except OSError as exc:
            log.warning("could not set up the F9 getpos bind: %s", exc)

    def start(self) -> None:
        self.ensure_bind()
        threading.Thread(target=self._tail, daemon=True, name="conlog").start()
        threading.Thread(target=self._ping, daemon=True, name="getpos").start()

    def stop(self) -> None:
        self._stop = True

    def _ping(self) -> None:
        g = self.game
        while not self._stop:
            slow = self.pings > 15 and self.answers == 0
            time.sleep(5.0 if slow else PING_S)
            try:
                typing = self.typing or getattr(g, "typing", None) is not None and g.typing.is_set()
                if self.path is None or not g.input_allowed() or typing or not g.model_playing():
                    continue
                if slow and self.answers == 0 and self.pings > 40:
                    continue   # never answered: stop pressing keys for nothing
                # never with a modifier down: Ctrl+F9 etc. are desktop shortcuts (KDE's overview)
                t = time.monotonic()
                if g.input.tap_alone(g.input.code("f9"), 0.015):
                    self.pings += 1
                    self.ping_t = t
            except Exception:
                log.debug("getpos ping", exc_info=True)

    def _tail(self) -> None:
        fh, size = None, 0
        buf = ""
        while not self._stop:
            try:
                if self.path is None or not self.path.exists():
                    time.sleep(1.0)
                    continue
                st = self.path.stat()
                if fh is None or st.st_size < size:   # new file (game restarted): read from its start
                    if fh:
                        fh.close()
                    fh = open(self.path, "rb")
                    if size == 0 and st.st_size > 0 and fh is not None and not buf:
                        fh.seek(max(0, st.st_size - 60000))   # catch up on the recent part only
                        self._catchup = True
                    size = fh.tell()
                chunk = fh.read()
                if not chunk:
                    time.sleep(0.02)
                    continue
                size += len(chunk)
                self.lines_t = time.monotonic()
                buf += chunk.decode("utf-8", "replace")
                *lines, buf = buf.split("\n")
                for line in lines:
                    try:
                        self._line(line.rstrip("\r"))
                    except Exception:
                        log.exception("console line %r", line)
                if self._catchup:   # caught up: now report where things stand
                    self._catchup = False
                    if self.map_name:
                        self._emit("map", self.map_name)
                    else:
                        # the map loaded longer ago than the recent part we read: the game writes
                        # "Map: name" on every map load, so the last one further back is the map
                        # we're on (we only get here while the log is being written)
                        name = self._last_map_line()
                        if name:
                            self.map_name = name
                            self._emit("map", name)
                    if self.role:
                        ev = getattr(self.game, "evidence", None)
                        if ev is not None:
                            ev.set_role(self.role)
                        self._emit("role", self.role)
            except OSError:
                time.sleep(0.5)

    def _last_map_line(self, limit: int = 64 << 20) -> str | None:
        """The last "Map: name" line in the log, searching back up to `limit` bytes."""
        try:
            with open(self.path, "rb") as fh:
                end = fh.seek(0, 2)
                pos, tail = end, b""
                while pos > 0 and end - pos < limit:
                    start = max(0, pos - (1 << 20))
                    fh.seek(start)
                    block = fh.read(pos - start) + tail
                    i = block.rfind(b"\nMap: ")
                    if i >= 0 or start == 0 and block.startswith(b"Map: "):
                        line = block[i + 1 if i >= 0 else 0:].split(b"\n", 1)[0]
                        return line[5:].decode("utf-8", "replace").strip() or None
                    tail = block[:16]   # a match split across blocks
                    pos = start
        except OSError:
            pass
        return None

    # parsing ----------------------------------------------------------------------------
    def _emit(self, kind: str, data) -> None:
        for f in list(self.listeners):
            try:
                f(kind, data)
            except Exception:
                log.exception("console listener")

    def _line(self, line: str) -> None:
        if not line.strip():
            return
        if self._catchup:
            # old lines from before we started: only the latest map, role and round state count
            if line.startswith("Map: "):
                self.map_name = line[5:].strip() or self.map_name
            elif line.startswith("You are: "):
                self.role = line[9:].strip().lower()
            elif line.startswith("Round state: ") and line.split(":")[1].strip().isdigit():
                self.round_state = int(line.split(":")[1])
            return
        m = SETPOS.search(line)
        if m:
            x, y, z, pitch, yaw = (float(v) for v in m.groups())
            now = time.monotonic()
            self.pos, self.ang, self.pos_t = (x, y, z), (pitch, yaw), now
            self.answers += 1
            self.trail.append((now, x, y, z))
            del self.trail[:-80]
            # the game took this reading when it handled our F9, not when we read the line (it
            # gets written and polled 50-100 ms later): turns since then must not be undone
            t = self.ping_t + 0.012 if 0 < now - self.ping_t < 0.5 else now
            self._emit("setpos", (x, y, z, pitch, yaw, t))
            return
        if line.startswith("] "):
            return   # our own console input echoed back
        ev = getattr(self.game, "evidence", None)
        if line.startswith("Map: "):
            name = line[5:].strip()
            if name and name != self.map_name:
                self.map_name = name
                self._emit("map", name)
            return
        if line.startswith("You are: "):
            self.role = line[9:].strip().lower()
            if ev:
                ev.set_role(self.role)
            self._emit("role", self.role)
            return
        if line.startswith("Round state: "):
            try:
                st = int(line.split(":")[1])
            except ValueError:
                return
            old, self.round_state = self.round_state, st
            if st != old:
                self._emit("round", st)
            return
        if line.startswith("TTT:"):
            text = line[4:].strip()
            self.game.events.add("game", text)
            if ev:
                if (b := BODY.match(text)):
                    r = (b.group("r") or "").lower() or None
                    ev.body_found(b.group("finder").strip(), b.group("victim").strip(), r)
                elif (c := CONFIRM.match(text)):
                    ev.see_player(c.group("finder").strip())
                    ev.mark_dead(c.group("victim").strip(), None)
            return
        if (lw := LAST_WORDS.match(line)):
            name, text = lw.group("name").strip(), lw.group("text").strip()
            self.game.events.add("chat", f"(LAST WORDS) {name}: {text}", name=name, last_words=True)
            if ev:
                ev.last_words(name, text)
            return
        if NOT_CHAT.match(line):
            return
        if (c := CHAT.match(line)):
            name, text = c.group("name").strip(), c.group("text")
            own = (self.game.cfg.player_name or "").strip()
            if own and name == own:
                return   # our own lines are already in the log as "said"
            dead, team = bool(c.group("dead")), bool(c.group("team"))
            tag = "*DEAD* " if dead else "(TEAM) " if team else ""
            self.game.events.add("chat", f"{tag}{name}: {text}", name=name, team=team, dead=dead)
            if ev:
                ev.chat(name, text, team=team, dead=dead)
