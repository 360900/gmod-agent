"""Reads Source's cl_showpos overlay (top right: "pos:  x y z", "ang:  p y r", "vel:  v"): the
position without the console log.

The text is drawn by the engine's FPS panel (vgui_fpspanel.cpp) with the scheme font
DefaultFixedOutline: monospaced, fixed pixel size (it does not scale with the resolution),
white with a 1 px black outline, in a panel at the top right; one line per 13 pixels. OcrShowpos
reads the lines with the general text reader; ShowposTracker adds a check over time (a position
jump is accepted only when the next frame confirms it). Every field is either the value on
screen or None.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

MAX_VEL = 6100.0                 # sv_maxvelocity 3500 per axis


@dataclass
class Showpos:
    pos: tuple[float, float, float] | None = None
    ang: tuple[float, float, float] | None = None
    vel: float | None = None
    detail: dict = field(default_factory=dict)  # per-line diagnostics (text, reasons)

    def as_dict(self) -> dict:
        return {"pos": self.pos, "ang": self.ang, "vel": self.vel}


def plausible_move(a: Showpos, b: Showpos, dt: float) -> bool:
    """Could the player have gone from a.pos to b.pos in dt seconds?"""
    d = math.dist(a.pos, b.pos)
    speed = max(a.vel or 0.0, b.vel or 0.0)
    if a.vel is None or b.vel is None:
        speed = max(speed, MAX_VEL)
    return d <= (speed * 1.3 + 60.0) * dt + 8.0


class ShowposTracker:
    """Per-stream filter: holds back a position jump until the next frame confirms it."""

    def __init__(self, reader):
        self.reader = reader
        self.last: Showpos | None = None
        self.last_t = 0.0
        self.pending: tuple[Showpos, float] | None = None

    def update(self, frame, t: float) -> Showpos:
        r = self.reader.read(frame)
        if r.pos is None:
            return r
        if self.last is None or t - self.last_t > 2.0:
            self.last, self.last_t, self.pending = r, t, None
            return r
        if plausible_move(self.last, r, t - self.last_t):
            self.last, self.last_t, self.pending = r, t, None
            return r
        if self.pending is not None and plausible_move(self.pending[0], r, t - self.pending[1]):
            # two frames agree on the new place: a teleport, respawn or spectator switch
            self.last, self.last_t, self.pending = r, t, None
            r.detail["jump"] = True
            return r
        self.pending = (r, t)
        return Showpos(None, r.ang, r.vel, dict(r.detail, pos="unconfirmed jump"))


_NUM = r"(-?\d{1,6}\.\d\d)"


class OcrShowpos:
    """Reads the cl_showpos lines with the general text reader (ocr.py, ~5 ms a line). The lines
    sit at a fixed place near the top right; where exactly is found once per window size by
    trying a grid of places (about a second, off the control loop)."""

    LINE_H, PITCH, WIDTH = 12, 13, 200   # pixels: the font doesn't scale with the window

    def __init__(self, reader=None):
        from .ocr import TextReader

        self.reader = reader or TextReader()
        self._anchor: dict[tuple[int, int], tuple[int, int]] = {}   # size -> (x, y) of the pos line

    def _line(self, frame, x: int, y: int) -> str:
        from PIL import Image

        c = frame.crop((x, y, x + self.WIDTH, y + self.LINE_H))
        # the font is ~7 px tall at any window size: too small for the reader unless enlarged
        text, conf = self.reader.read(c.resize((c.width * 3, c.height * 3), Image.LANCZOS))
        return text if conf >= 0.75 else ""

    def _triple(self, text: str):
        import re

        m = re.search(_NUM + r"\s*" + _NUM + r"\s*" + _NUM, text.replace(" ", " "))
        return tuple(float(v) for v in m.groups()) if m else None

    def _find(self, frame) -> tuple[int, int] | None:
        import re

        W, _ = frame.size
        best = None
        for y in range(0, 26, 2):
            for x in range(W - 600, W - 300, 10):
                text = self._line(frame, x, y)
                # scanning from the left, the first place that holds the label and all three
                # numbers is the tightest: least room for the kill feed on the right
                if re.match(r"\W*[pfPF£]?[o0O][s35S]?\s*:", text) and self._triple(text):
                    return x, y
        return best

    def read(self, frame, want_ang: bool | None = None) -> Showpos:
        """pos every time; ang every 4th read unless asked (the yaw between readings comes
        from our own turns anyway)."""
        self._n = getattr(self, "_n", 0) + 1
        if want_ang is None:
            want_ang = self._n % 4 == 1
        res = Showpos()
        size = frame.size
        a = self._anchor.get(size)
        if a is None:
            # finding the lines costs a few hundred readings: at most every few seconds (with
            # cl_showpos off this would otherwise run on every frame)
            now = time.monotonic()
            if now - getattr(self, "_last_find", -1e9) < 5.0:
                res.detail["reason"] = "no pos line found (looking again in a few seconds)"
                return res
            self._last_find = now
            a = self._find(frame)
            if a is None:
                res.detail["reason"] = "no pos line found"
                return res
            self._anchor[size] = a
        x, y = a
        vals = self._triple(self._line(frame, x, y))
        if vals is not None and all(abs(v) <= 65536 for v in vals):
            res.pos = vals
        else:
            res.detail["pos"] = "unreadable (covered by a message, or moved)"
        if want_ang:
            ang = self._triple(self._line(frame, x, y + self.PITCH))
            if ang is not None and -90.01 <= ang[0] <= 90.01 and -360.01 <= ang[1] <= 360.01:
                res.ang = ang
        return res
