"""Eyes for the world model: who is on screen, where, and who is under the crosshair.

One loop runs the person detector (YOLOX-Tiny, in its own process; see track.Detector) on the
newest frames and hands the boxes to the world model, which places them in the world and keeps
their identities. It looks at the whole view a few times a second (two overlapping tiles, so far
away players are still big enough to find) and, while an intent aims at or fires on a player,
at the area around that player in every frame, so aiming keeps up with them.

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

from . import track

log = logging.getLogger(__name__)

FULL_PERIOD = 0.2        # a look at the whole view this often
CROWD = 0.6              # another person this close (in box widths) to the target: ambiguous


class Perception:
    def __init__(self, game):
        self.game = game
        self.detector = game.tracker.detector if getattr(game, "tracker", None) else track.Detector()
        self.masks: dict[str, object] = {}       # entity id -> its printed-name mask
        self.last_full = 0.0
        self.reader = None                       # ocr.NameReader when available

    def start(self) -> None:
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
                if not g.model_playing() or not self.detector.available or not g.input_allowed():
                    time.sleep(0.2)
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

    def look(self, frame, frame_t: float) -> None:
        W, H = frame.size
        now = time.monotonic()
        focus = self._focus()
        regions = []
        if now - self.last_full >= FULL_PERIOD or not focus:
            self.last_full = now
            half = W // 2
            regions += [(0, 0, half + W // 10, H), (half - W // 10, 0, W, H)]
        else:
            for e in focus:
                b = e.box
                side = min(min(W, H), max(416.0, 3.0 * (b[3] - b[1])))
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                regions.append((max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2)))
            # what's under the crosshair matters to every trigger: always look there too
            regions.append((W / 2 - 300, H / 2 - 400, W / 2 + 300, H / 2 + 400))
        boxes = []
        for r in regions:
            for b in self.detector.detect(frame, r):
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

    def _identity(self, world, boxes, mask, W: int, H: int) -> None:
        """Tie the printed name under the crosshair to the player there; a different name than
        that player's means someone else is there now."""
        e = world.under_crosshair(0.3)
        world.crowded = False
        if e is None:
            return
        b = e.box
        bw = max(1.0, b[2] - b[0])
        cx = (b[0] + b[2]) / 2
        others = [o for o in boxes if abs((o[0] + o[2]) / 2 - cx) < CROWD * bw and abs(o[1] - b[1]) > 1e-3]
        world.crowded = len(others) > 0
        if mask is None:
            return
        known = self.masks.get(e.id)
        if known is None:
            if not world.crowded:
                self.masks[e.id] = mask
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
