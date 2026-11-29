"""Eyes for the world model: who is on screen, where, and who is under the crosshair.

One loop runs the person detector (D-FINE-N, in its own process; see track.Detector) on the
newest frames and hands the boxes to the world model, which places them in the world and keeps
their identities. It looks at the whole view a few times a second (always at the frame the actor
is about to see). A player an intent looks at is followed in every frame between those looks
(follow.py), so aiming keeps up with them; while a trigger is on someone the detector itself looks
at the area around them and under the crosshair in every frame.

Who is under the crosshair: TTT prints the name of the player you aim at under the crosshair.
Each player's printed name is remembered the first time they're alone under the crosshair;
from then on a different name there means a different player, whatever the boxes say, so a
trigger guarded on "p3 under the crosshair" stops within a frame when someone else steps in.
When a text reader is available (ocr.py) the name is also read as text, which ties players to
their names in voice chat and the kill feed.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from . import follow, track
from .view import Projection

log = logging.getLogger(__name__)

FULL_PERIOD = 0.3        # a look at the whole view at least this often (the actor's own looks count)
BRIDGE_S = 1.0           # a follower the detector hasn't shown its player for this long is not believed
CROWD = 0.6              # another person this close (in box widths) to the target: ambiguous


class Perception:
    def __init__(self, game):
        self.game = game
        self.detector = track.Detector()
        self.masks: dict[str, tuple] = {}        # entity id -> (their name then, its printed mask)
        self.last_full = 0.0
        self.reader = None                       # ocr.NameReader when available
        self.talking: list[tuple[float, list[str]]] = []   # (time, names on the voice panels)
        self._last_voice = 0.0
        self._busy = threading.Lock()            # the loop here and the actor both look
        self.followers: dict[str, follow.Follower] = {}   # entity id -> the follower on that player

    def _load_reader(self) -> None:
        try:
            from .ocr import NameReader

            self.reader = NameReader()
        except Exception as exc:
            log.warning("text reader unavailable (names are compared by shape only): %s", exc)

    def speakers(self, since: float) -> list[str]:
        """Who the voice panels showed talking since `since` (most often first)."""
        count: dict[str, int] = {}
        for t, names in self.talking:
            if t >= since:
                for n in names:
                    count[n] = count.get(n, 0) + 1
        return sorted(count, key=lambda n: -count[n])

    def start(self) -> None:
        threading.Thread(target=self._load_reader, daemon=True, name="ocr-load").start()
        threading.Thread(target=self._loop, daemon=True, name="perception").start()

    def _focus(self) -> list:
        """Players that an acting intent aims at or fires on: they get looked at every frame."""
        brain = getattr(self.game, "brain", None)
        if brain is None:
            return []
        ids = {it.target.get("entity") for it in list(brain.intents.values())
               if it.live and it.kind in ("look", "fire") and it.target.get("entity")}
        now = time.monotonic()
        return [e for i in ids if (e := self.game.world.get(i)) is not None and e.fresh(now, 0.7)]

    def _loop(self) -> None:
        last = 0.0
        while True:
            g = self.game
            try:
                if not g.playing() or not self.detector.available or not g.input_allowed():
                    time.sleep(0.2)
                    continue
                if not self._focus() and time.monotonic() - self.last_full < FULL_PERIOD:
                    time.sleep(0.02)   # nobody is aimed at and the whole view was just looked at (by the actor, mostly)
                    continue
                frame = g.capture.frame(after=last, timeout=0.15)
                arrived = time.monotonic() - min(0.15, getattr(g.capture, "frame_age", 0.0))
                if arrived <= last:
                    continue
                last = arrived
                self.look(frame, arrived)
            except Exception as exc:
                if type(exc).__name__ != "PortalError":
                    log.exception("perception")
                time.sleep(0.2)

    def look(self, frame, frame_t: float, full: bool = False) -> None:
        """Find the people in a frame. `full`: the whole view whatever else is going on (the actor
        asks this for the very frame it is about to mark, so every box is where the person is)."""
        with self._busy:
            self._look(frame, frame_t, full)

    def _look(self, frame, frame_t: float, full: bool) -> None:
        W, H = frame.size
        now = time.monotonic()
        g = self.game
        focus = self._focus()
        whole = full or now - self.last_full >= FULL_PERIOD
        regions, boxes, arr = [], [], None
        if g.menu_open():
            pass      # a menu covers the view: what looks like a person there is a picture on it
        elif whole:
            self.last_full = now
            regions.append(((0, 0, W, H), track.FULL))
        elif not focus:
            return
        else:
            firing = g.fighting()
            for e in focus:
                f = self.followers.get(e.id)
                # between the detector's looks the follower keeps their box, cheaply, in every frame;
                # with a trigger on someone the detector itself looks every frame, as it always did
                if f is not None and not firing and frame_t - f.shown < BRIDGE_S:
                    arr = np.asarray(frame) if arr is None else arr
                    b = f.update(arr, frame_t, self._shift(f, frame_t, W, H))
                    if b is not None:
                        boxes.append(b)
                        continue
                b = e.box
                side = min(min(W, H), max(512.0, 3.0 * (b[3] - b[1])))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                regions.append(((max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2)),
                                track.NEAR))
            if firing:    # what's under the crosshair matters to every trigger: always look there too
                regions.append(((W / 2 - 300, H / 2 - 400, W / 2 + 300, H / 2 + 400), (384, 512)))
        for r, size in regions:
            for b in self.detector.detect(frame, r, size):
                if not track.is_viewmodel(b, W, H):
                    boxes.append(b)
        boxes = _dedupe(boxes)
        mask = track.name_mask(frame)
        name = ""
        if mask is not None and self.reader is not None:
            try:
                name = self.reader.read_name(frame)
            except Exception:
                log.exception("name reader")
        world = self.game.world
        world.observe_people(boxes, frame_t, (W, H), name)
        self._identity(world, boxes, mask, W, H)
        while world.renamed:
            self.game.name_changed(*world.renamed.pop())
        if whole:     # the detector just saw them: show each player we follow to their follower anew
            seen = {e.id: e for e in self._focus() if e.box_t == frame_t}
            arr = np.asarray(frame) if seen else None
            self.followers = {i: follow.Follower(arr, e.box, frame_t) for i, e in seen.items()} | {
                i: f for i, f in self.followers.items() if i not in seen and frame_t - f.shown < BRIDGE_S}
        if not full:           # the actor is waiting for its marks: the voice panels are read on our own looks
            self._voices(frame, now)

    def _shift(self, f, frame_t: float, W: int, H: int) -> tuple[float, float]:
        """How far (pixels) our own turn since the follower's last frame moved its player."""
        g = self.game
        (y0, p0), (y1, p1) = g.turned_since(f.t), g.turned_since(frame_t)
        if y0 == y1 and p0 == p1:
            return 0.0, 0.0
        proj = Projection(g.fov, W, H)
        cx, cy = f.box[0] + f.box[2] / 2, f.box[1] + f.box[3] / 2
        yaw, pitch = proj.pixel_to_turn(cx, cy)
        return proj.yaw_to_x(yaw - (y0 - y1)) - cx, proj.pitch_to_y(pitch - (p0 - p1)) - cy

    def _voices(self, frame, now: float) -> None:
        """While someone talks in voice chat, read the names on the voice panels a few times,
        so each transcribed line can say who said it."""
        sp = getattr(self.game, "speech", None)
        tr = getattr(sp, "transcriber", None)
        if self.reader is None or tr is None or now - self._last_voice < 0.4:
            return
        if not tr.active and now - tr.last_active > 0.3:
            return
        self._last_voice = now
        from .ocr import voice_names

        names = voice_names(frame, self.reader.reader)
        own = self.game.cfg.player_name
        names = [n for n in names if not own or n.lower() != own.lower()]
        self.talking.append((now, names))
        del self.talking[:-60]

    def _identity(self, world, boxes, mask, W: int, H: int) -> None:
        """Tie the printed name under the crosshair to the player there; a different name than
        that player's means someone else is there now."""
        with world.lock:
            self._identity_locked(world, boxes, mask, W, H)

    def _identity_locked(self, world, boxes, mask, W: int, H: int) -> None:
        e = world.under_crosshair(0.3)
        world.crowded = False
        if e is None or e.box is None:
            return
        b = e.box
        bw = max(1.0, b[2] - b[0])
        cx = (b[0] + b[2]) / 2
        others = [o for o in boxes if abs((o[0] + o[2]) / 2 - cx) < CROWD * bw and tuple(float(v) for v in o[:4]) != b]
        world.crowded = len(others) > 0
        if mask is None:
            return
        name, known = self.masks.get(e.id, ("", None))
        if known is None or name != e.name:      # not learned yet, or the game announced a new name for them
            if not world.crowded:
                self.masks[e.id] = (e.name, mask)
            return
        if not track.same_name(mask, known):
            # the game prints another name than this player's: whoever is there, it isn't them
            world.crosshair = None
            world.crosshair_name = world.crosshair_name or "(someone else)"


def _dedupe(boxes: list) -> list:
    """Detections from overlapping tiles: keep one per person."""
    out = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(track.iou(b, o) < 0.5 for o in out):
            out.append(b)
    return out
