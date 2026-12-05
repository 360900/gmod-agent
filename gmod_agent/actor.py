"""The actor: a small local vision model that plays the body several times a second.

Every look it gets the newest frame with a number on every person the world model tracks (a
person keeps their number) and the name of each one the eyes
have been on (the game prints it under the crosshair), the planner's GOAL, the player's state
(alive, health, being hurt, sounds, blocked legs), what was just said and announced, and its own
last answers, and answers one fixed JSON: where to walk, where to look, whom to shoot, which key to
press. The executor (executor.py) carries that out 30 times a second until the next answer.
Everything that happens right now is the actor's call; the planner only sets the long-term GOAL.

The model runs in an OpenAI-compatible server: with `--actor auto` (the default) the daemon starts
llama.cpp itself when it is installed (its output goes to actor/llama.log in the data folder).

Fair play: it sees exactly the frame a player sees, plus what the player's own HUD and ears say.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from PIL import ImageDraw, ImageFont

from .winutil import data_dir

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:9932/v1/chat/completions"
DEFAULT_MODEL = "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
DRAFT = ["--spec-type", "draft-mtp"]    # speculative decoding with the model's own draft heads
GIVE_UP = 5              # failed looks in a row before it is reported
IMAGE_W = 768
FRESH_S = 0.05           # a box is of this frame, or it is not drawn (a moment ago the view was another)
GOAL_S = 45.0            # a GOAL the planner hasn't renewed for this long is dropped: the planner is gone
NO_GOAL = "Find the other players and stay near them. Shoot nobody."
SHOTS_KEPT = 3000        # frames of "shoot" answers kept on disk (about 200 MB)
FRAMES_KEPT = 12000      # frames of a run kept (an hour of looks, about 700 MB), of the last
RUNS_KEPT = 3            # runs

SYSTEM = """You control one player in the video game Garry's Mod, game mode Trouble in Terrorist Town.
The image is the player's screen right now. The crosshair is the exact centre of the image.
Every yellow box and number marks a possible person. Posters, statues and other scenery can be marked by mistake. A marked person keeps the same number.
A marked person who lies on the floor and does not move is a dead body. A body nobody has searched is worth searching when nothing else is going on: look and go = its number, and when the text says THE CROSSHAIR IS ON A DEAD BODY, key = use.
MARKED lists the numbers on the screen now, each with the name of that person, how far away they are, and "walking" when they are going somewhere. "name not read" means no name has been read yet: look directly at that possible person once to check. If the game shows no player name under the crosshair, it is scenery, not a player: never follow, watch or shoot it. Look somewhere else.
REMEMBERED lists people who are not on the screen now: the number they keep, how long ago they were seen and where that was from here. "go" with such a number walks to where they were last seen. "look" with it turns the eyes there.
WAYS lists where the legs can walk from here. Each way has a letter (drawn in a circle on the image when that way is in sight), its direction, how far it is, "leaves this room" when it leads out of the room the player is in or "inside this room" when it leads to a far part of that room, and "new" when the player has not been there in this round. "go" with the letter walks there, around things and through doors.
You answer several times every second. Each answer is what the player does now.

GOAL comes from your boss. It is the long-term plan: who is who, where to go, whom to keep in sight.
What happens on the screen right now (a fight, a kill, someone shooting, someone hurt) is YOUR job. Decide it yourself at once. Never wait for the GOAL to change.
Being with people is one of two things, and they are not the same:
- Watching (the GOAL says "watch", "keep in sight", "stay with the group", "stay near people"): the player stands where it sees them. go = stay while a person on the screen is within 10 m; look = the number of one person, of another person the next time. Walk closer (go = a number) only when all of them are farther than 10 m or walking away.
- Following (the GOAL says "follow", "go to", "walk up to", "stay within 3 m of" a person): go = their number. The player walks up to 3 m from them and keeps up.
When the GOAL names nobody to follow, watch.
When nothing happens right now, bring the player closer to the GOAL. If the thing the GOAL needs is not on the screen, find it: walk a way (go = a letter of WAYS, a "new" one first) or a visible floor spot (go = point), and turn the eyes (look = left, right, behind or point). Standing still and looking the same way finds nothing.
STATE says if the player is alive, hurt, blocked, and what it hears. A dead player does nothing.
BLOCKED means the legs did not get where you sent them, and why. When the text says BLOCKED, go another way: another direction, a spot ("point") beside the thing in the way, or jump over it.
NEWS is what other players said in voice or chat and what the game announced in the last seconds.
Everybody in this game carries a gun. A person who only holds or aims a gun is not shooting and is not an enemy.

Fill every field:
see: what is happening right now. At most 6 words.
go: where the legs walk. The ground at the destination and on the way there must be visible and safe. If it is not, stay and look at it first; decide whether to move on the next image. Never walk toward a wall or a place not inspected.
  stay = stand still.
  a number = walk up to the person with that number, to 3 m from them, and keep up with them.
  a letter = walk that way of WAYS.
  point = walk to the visible safe floor spot in "point", never to a wall or object.
look: where the eyes and the gun point. Whatever the player does, the ground has to stay in the picture: what the legs are about to step on (a trap, spikes, a hole, fire) and what lies there (a body, a gun) show only there. Looking up is for a moment.
  Lava, fire, spikes, holes and a floor ending are dangers, whatever the GOAL says. Do not walk into them. To cross one, look at a safe floor landing beyond it, go = point there and key = jump if it is reachable; otherwise go another way.
  keep = keep looking the same way.
  a number = look at the person with that number.
  point = look at the spot in "point".
  left = turn left. right = turn right. behind = turn around. up, down = look up or down.
  After a turn or a look at a spot, inspect that new view (look = keep). Do not turn back immediately or keep rotating.
point: a spot on the image as "x,y". x and y go from 0 (left or top edge) to 1000 (right or bottom edge). "-" if go and look are not point.
shoot: the number of the person to shoot. "-" = shoot nobody.
  Read the text first. When it says "Nobody is hurting the player", nobody is shooting at you, whatever the image looks like: do not say that someone shoots at you.
  There are two cases for shooting, and no other:
  1. Shoot back: the text says YOU ARE BEING HURT by a gunshot or a blade. The person on the screen who aims at you is hurting you: shoot that person.
  2. KOS: the text has a line "KOS" with names. A person named there is shot on sight: shoot = their number.
  Nobody else is shot, whatever they hold or do. When you see a person shoot or kill someone, do not shoot: say who shot whom in "see"; your boss decides.
  Stop shooting when someone else is in front of that person.
key: one key to press now. "-" = no key.
  jump = jump. crouch = crouch. use = press E on what is under the crosshair (a door, a button, a dead body).
  reload = reload the gun. zoom = right mouse button (scope in or out, special weapon action).
  slot1 = take the crowbar in the hand. slot2 = the pistol. slot3 = the big gun (rifle, shotgun). slot4 = a grenade. slot5 = the magneto stick. slot6 = bare hands.
  A gun lying on the floor is picked up by walking over it; it is in the hand only after its slot key. drop = drop the weapon in the hand."""

PLACE = 80.0    # units (2 m): moving less than this is staying in place
GOS = ["stay", "point"]
LOOKS = ["keep", "left", "right", "behind", "up", "down", "point"]
KEYS = ["-", "jump", "crouch", "use", "reload", "zoom", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6",
        "drop"]


def schema(labels: list[str], away: list[str] = (), ways: list[str] = ()) -> dict:
    """The answer's form: the people on the screen (`labels`) can be walked to, looked at and shot;
    the remembered ones (`away`) walked to and looked toward; the `ways` walked."""
    return {"type": "object", "properties": {
        "see": {"type": "string", "maxLength": 40},
        "go": {"enum": GOS + labels + list(away) + list(ways)},
        "look": {"enum": LOOKS + labels + list(away)},
        "point": {"type": "string", "pattern": "^(-|[0-9]{1,4},[0-9]{1,4})$"},
        "shoot": {"enum": ["-"] + labels},
        "key": {"enum": KEYS},
    }, "required": ["see", "go", "look", "point", "shoot", "key"]}


def _port_open(url: str) -> bool:
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=0.5):
            return True
    except OSError:
        return False


class Actor:
    def __init__(self, game, setting: str = "auto", model: str = DEFAULT_MODEL):
        self.game = game
        self.setting = (setting or "auto").strip()
        self.url = DEFAULT_URL if self.setting in ("auto", "on") else self.setting
        self.model = model
        self.enabled = self.setting != "off"
        self.proc: subprocess.Popen | None = None
        self.flags: list[str] = []             # more llama.cpp flags (tools/replay.py tries settings with them)
        self.goal = ""
        self.goal_t = 0.0
        self.last: dict | None = None          # the newest answer
        self.last_t = 0.0
        self.image = None                      # the newest marked image (the planner sees it too)
        self.reports: deque = deque(maxlen=40)   # what it saw in the last ~12 s, for the planner
        self.place: tuple | None = None          # (where, since when) the body has stayed within PLACE
        self.numbers: dict[str, int] = {}        # entity id -> the number that person keeps on the screen
        self.latency = 0.0
        self.timings: dict = {}                  # llama.cpp's own split of the last look
        self.looks = 0
        self._stop = False

    # the server --------------------------------------------------------------------------
    def _ready(self) -> bool:
        """Our own llama.cpp answers /health once the model is loaded (the port opens before)."""
        u = urlparse(self.url)
        try:
            with urlopen(f"{u.scheme}://{u.netloc}/health", timeout=1) as r:
                return r.status == 200
        except OSError:
            return False

    def _ensure_server(self) -> bool:
        if _port_open(self.url):
            return True
        if self.setting not in ("auto", "on"):
            log.warning("actor: nothing answers at %s", self.url)
            return False
        exe = shutil.which("llama") or shutil.which("llama-server")
        if exe is None:
            log.warning("actor off: llama.cpp isn't installed (it runs the small vision model that plays)")
            return False
        u = urlparse(self.url)
        cmd = [exe] + (["serve"] if Path(exe).stem.lower() == "llama" else []) + [
            "-hf", self.model, "--reasoning", "off", "-ngl", "99", "-np", "1", "-c", "8192",
            "--host", u.hostname or "127.0.0.1", "--port", str(u.port or 9932),
            "--image-min-tokens", "256", "--image-max-tokens", "1024"]
        d = data_dir() / "actor"
        d.mkdir(parents=True, exist_ok=True)
        # with the model's own draft heads first: measured, answers come twice as fast. A model without
        # them (or an older llama.cpp) exits on that flag, and it starts again without.
        for draft in (DRAFT, []):
            log.info("actor: starting %s (the first start downloads the model)", " ".join(cmd + self.flags + draft))
            with open(d / "llama.log", "w") as out:
                self.proc = subprocess.Popen(cmd + self.flags + draft, stdout=out, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline and not self._stop and self.proc.poll() is None:
                if self._ready():
                    return True
                time.sleep(1.0)
            if self.proc.poll() is None:
                break
        log.warning("actor: the llama.cpp server did not start, see %s", d / "llama.log")
        return False

    def start(self) -> None:
        if self.enabled:
            threading.Thread(target=self._run, daemon=True, name="actor").start()

    def set_goal(self, text: str) -> None:
        self.goal, self.goal_t = text, time.monotonic()

    def stop(self) -> None:
        self._stop = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def _run(self) -> None:
        if not self._ensure_server():
            self.enabled = False
            self.game.events.add("system", "The actor (small vision model) is unavailable: nothing plays the body")
            return
        log.info("actor: playing (%s)", self.url)
        self._open(data_dir() / "actor")
        self._loop()

    def _open(self, d: Path) -> None:
        """This run's record: a line per look in <run>.jsonl, the frame it saw in <run>/ (what
        tools/replay.py replays), and the frames of "shoot" answers in shots/, kept longer."""
        run = time.strftime("%Y%m%d-%H%M%S")
        self._frames, self._shots = d / run, d / "shots"
        for x in (self._frames, self._shots):
            x.mkdir(parents=True, exist_ok=True)
        for old in sorted(x for x in d.iterdir() if x.is_dir() and re.fullmatch(r"\d{8}-\d{6}", x.name))[:-RUNS_KEPT]:
            shutil.rmtree(old, ignore_errors=True)
        for old in sorted(self._shots.glob("*.jpg"))[:-SHOTS_KEPT]:
            old.unlink(missing_ok=True)
        self._log = open(d / f"{run}.jsonl", "a")

    def _record(self, jpeg: bytes, ctx: str, a: dict, ids: dict, seen: list[str], ways: list[str] = ()) -> None:
        name = f"{self.looks:06d}.jpg"
        (self._frames / name).write_bytes(jpeg)
        (self._frames / f"{self.looks - FRAMES_KEPT:06d}.jpg").unlink(missing_ok=True)
        if a["shoot"] != "-":     # what it saw whenever it wants someone shot: the proof, or the mistake
            (self._shots / f"{time.time():.2f}.jpg").write_bytes(jpeg)
        self._log.write(json.dumps({"t": time.time(), "latency": round(self.latency, 3), **self.timings, "frame": name,
                                    "context": ctx, "answer": a, "ids": ids, "seen": seen, "ways": list(ways),
                                    # whom the crosshair is on and the name the game prints there: what never shows one?
                                    "aim": [self.numbers.get(self.game.world.crosshair), self.game.world.crosshair_name],
                                    "pose": self.game.pose_tuple()}) + "\n")
        self._log.flush()

    # one look ----------------------------------------------------------------------------
    def _marks(self, frame, frame_t: float) -> list[tuple[str, object, tuple]]:
        """(label, entity, box) for the people the world model tracks in this frame. A person keeps
        their number for as long as the world model knows them, so the "2" of the last answer is
        the same person now."""
        world = self.game.world
        seen = [e for e in world.players() if e.box is not None and abs(e.box_t - frame_t) <= FRESH_S]
        seen.sort(key=lambda e: e.box[0] + e.box[2])           # new people are numbered left to right
        known = world.entities
        self.numbers = {i: n for i, n in self.numbers.items() if i in known}
        marks = []
        for e in seen:
            n = self.numbers.get(e.id)
            if n is None:
                free = set(range(1, 10)) - set(self.numbers.values())
                away = [i for i in self.numbers if all(i != x.id for x in seen)]
                if not free and not away:
                    continue                                    # ten on one screen: no number left
                # all nine in use: take the one of whoever has been out of sight the longest
                n = min(free) if free else self.numbers.pop(min(away, key=lambda i: known[i].seen if i in known else 0))
                self.numbers[e.id] = n
            marks.append((n, str(n), e, e.box))
        return [m[1:] for m in sorted(marks, key=lambda m: m[0])]

    def _image(self, frame, marks, ways=()):
        im = frame.convert("RGB").resize((IMAGE_W, round(IMAGE_W * frame.height / frame.width)))
        s = IMAGE_W / frame.width
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=22)
        for w in ways:                              # a way: its letter in a circle where it runs
            if w.pixel is not None:
                x, y = w.pixel[0] * s, w.pixel[1] * s
                d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=(0, 0, 0), outline=(0, 255, 255), width=3)
                d.text((x, y), w.label, fill=(0, 255, 255), font=font, anchor="mm")
        for lab, _, (x1, y1, x2, y2) in marks:      # the number only: the names are in MARKED
            d.rectangle((x1 * s, y1 * s, x2 * s, y2 * s), outline=(255, 230, 0), width=2)
            d.text((x1 * s + 2, max(0, y1 * s - 24)), lab, fill=(255, 230, 0), font=font, stroke_width=2,
                   stroke_fill=(0, 0, 0))
        return im

    def _who(self, lab: str, e, here=None) -> str:
        """One person of the MARKED line: the name the game showed under the crosshair, if the
        eyes have been on them; how far they are and whether they are walking (`here`: our feet,
        for those on the screen); and what the body noted about them ("shot at me")."""
        from .worldmodel import WALKING

        far = ""
        if here is not None and e.pos is not None:
            far = f", {math.dist(here[:2], e.pos[:2]) * 0.0254:.0f} m" + (", walking" if e.speed > WALKING else "")
        return f"{lab} = {e.name or 'name not read'}{far}" + (f" ({'; '.join(e.notes[-2:])})" if e.notes else "")

    def _remembered(self, marks) -> list[tuple[str, object]]:
        """(label, entity) of the people who keep a number but are not on this frame, newest
        first: where each was last seen is a place to go back to, until a walk there found
        nobody (or no way)."""
        on = {e.id for _, e, _ in marks}
        known = self.game.world.entities
        away = [(str(n), known[i]) for i, n in self.numbers.items() if i in known and i not in on
                and not known[i].scenery and known[i].pos is not None and known[i].missed != known[i].seen]
        return sorted(away, key=lambda m: -m[1].seen)[:4]

    def _where(self, e) -> str:
        """How long ago and where from here a remembered person was last seen."""
        g = self.game
        ago = f"{time.monotonic() - e.seen:.0f} seconds ago"
        pose = g.pose.current(1.0) if g.pose is not None else None
        view = g.pose.world_yaw() if pose is not None else None
        if view is None:
            return ago
        dx, dy = e.pos[0] - pose.feet[0], e.pos[1] - pose.feet[1]
        right = (view - math.degrees(math.atan2(dy, dx)) + 180) % 360 - 180     # Source yaw grows to the left
        side = "ahead" if abs(right) < 30 else "behind you" if abs(right) > 150 else \
            ("to the right" if right > 0 else "to the left") + (" behind you" if abs(right) > 100 else "")
        return f"{ago}, {math.hypot(dx, dy) * 0.0254:.0f} m away {side}"

    def in_place(self) -> float:
        """Seconds the body has not left the spot it is on."""
        return time.monotonic() - self.place[1] if self.place else 0.0

    def _scenery_text(self) -> str:
        """A marked thing under the crosshair with no player name is not a player."""
        world = self.game.world
        e = world.under_crosshair(0.5)
        if e is None or world.name_shown or (lab := self.numbers.get(e.id)) is None:
            return ""
        return (f"THE CROSSHAIR IS ON {lab}, AND THE GAME SHOWS NO PLAYER NAME: {lab} is scenery, not a player. "
                "Do not follow, watch or shoot it.")

    def _context(self, marks, away=(), ways=()) -> str:
        g = self.game
        goal = self.goal if time.monotonic() - self.goal_t < GOAL_S else ""
        lines = [f"GOAL: {goal or NO_GOAL}", f"STATE: {g.state_text()}"]
        blocked, stuck = g.blocked_text(), g.stuck_text() or g.executor.still_text()
        lines += [x for x in (g.heard_text(), blocked) if x]
        on = {e.id: lab for lab, e, _ in marks}
        at = [on.get(i, "a person who is not on the screen") for i in g.firing_at()]
        lines.append("SHOOTING: " + (f"the player is shooting at {' and '.join(at)} now." if at else "nobody."))
        con = getattr(g, "conlog", None)
        if con is not None and con.role and con.round_state == 3:
            lines.append(f"ROLE: {con.role}")
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        here = pose.feet if pose is not None else None
        lines.append(f"MARKED: {'; '.join(self._who(lab, e, here) for lab, e, _ in marks) or 'nobody'}")
        if away:
            lines.append("REMEMBERED (not on the screen now): "
                         + "; ".join(f"{self._who(lab, e)}, {self._where(e)}" for lab, e in away))
        if ways:
            lines.append("WAYS: " + "; ".join(w.text for w in ways))
        if g.planner.kos:      # who may be shot on sight, with their number when they are on the screen
            on_screen = {g.planner.cleared(e.name): lab for lab, e, _ in marks if e.name}
            lines.append("KOS (shoot on sight): " + "; ".join(
                k + (f" = {on_screen[k]}, on the screen" if k in on_screen else ", not on the screen") for k in g.planner.kos))
        if news := g.news_text():
            lines.append(news)
        # Its own last answers are not shown: it copies them (measured), which locked in standing
        # still, then lettered ways past people, then one person it walked into. Every look decides
        # anew from what is the case.
        lines += [x for x in (g.hand_text(), g.ground_text(), g.floor_text(), self._scenery_text(), g.body_text(), stuck) if x]
        if hurt := g.hurt_text([lab for lab, *_ in marks]):
            lines.append(hurt)     # last: measured, there it wins over what the picture seems to show
        return "\n".join(lines)

    def ask(self, jpeg: bytes, context: str, labels: list[str], system: str = "", away: list[str] = (),
            ways: list[str] = ()) -> dict | None:
        body = {"messages": [
            {"role": "system", "content": system or SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": context}]}],
            "max_tokens": 80, "temperature": 0.2,
            "response_format": {"type": "json_schema", "json_schema": {"name": "act", "schema": schema(labels, away, ways)}}}
        t = time.perf_counter()
        with urlopen(Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}),
                     timeout=10) as r:
            out = json.load(r)
        self.latency = time.perf_counter() - t
        self.timings = {k: round(v, 1) for k, v in (out.get("timings") or {}).items()
                        if k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")}
        try:
            return json.loads(out["choices"][0]["message"]["content"])
        except (KeyError, ValueError, TypeError):
            return None

    def _loop(self) -> None:
        """Look after look, one at a time: measured, that answers sooner and more often than two at
        once (the server works on both together, so each takes twice as long)."""
        g = self.game
        errors, newest = 0, 0.0
        while not self._stop:
            try:
                body = getattr(g, "body", None)
                if not g.playing() or body is None or body.dead or g.overlay_open or g.paused:
                    time.sleep(0.3)
                    continue
                if g.window_open():      # the planner works the window: no input of ours beside its clicks
                    g.executor.rest()
                    time.sleep(0.2)
                    continue
                frame = g.capture.frame(after=newest, timeout=1.0)
                newest = time.monotonic()
                frame_t = newest - min(0.25, getattr(g.capture, "frame_age", 0.0))
                if g.perception is not None and g.perception.detector.available:
                    g.perception.look(frame, frame_t, full=True)     # the marks are of this very frame
                marks = self._marks(frame, frame_t)
                away = self._remembered(marks)
                ways = g.ways.look(frame, frame_t)
                seen = [lab for lab, _, _ in marks]
                ids = {lab: e.id for lab, e, _ in marks} | {lab: e.id for lab, e in away}
                im = self._image(frame, marks, ways)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                ctx = self._context(marks, away, ways)
                a = self.ask(buf.getvalue(), ctx, seen, away=[lab for lab, _ in away], ways=[w.label for w in ways])
                if errors >= GIVE_UP:
                    g.events.add("system", "The actor answers again")
                errors = 0
                if a is None:
                    continue
                self.looks += 1
                self.last, self.last_t, self.image = a, time.monotonic(), im
                pose = g.pose_tuple()
                if pose is not None and (self.place is None or math.dist(pose[0], self.place[0]) > PLACE):
                    self.place = (pose[0], time.monotonic())
                who = {lab: f"{lab} ({e.name})" for lab, e in [m[:2] for m in marks] + away if e.name}   # the planner thinks in names
                self.reports.append(f"{a['see']} (go {who.get(a['go'], a['go'])}, look {who.get(a['look'], a['look'])}, "
                                    f"shoot {who.get(a['shoot'], a['shoot'])})")
                g.executor.apply(a, ids, frame, frame_t, ways)
                self._record(buf.getvalue(), ctx, a, ids, seen, [w.label for w in ways])
            except Exception as exc:
                if type(exc).__name__ == "PortalError":    # no frame (the game isn't in front): nothing to look at
                    time.sleep(0.4)
                    continue
                errors += 1
                log.debug("actor: %s", exc)
                if errors == GIVE_UP:      # not a hiccup: say so, and start our server again if it died
                    log.warning("actor: not answering (%s)", exc)
                    g.events.add("system", f"The actor is not answering ({exc}): nothing plays the body")
                    if self.proc is not None and self.proc.poll() is not None:
                        self._ensure_server()
                time.sleep(min(10.0, 0.5 * errors))
