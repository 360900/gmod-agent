"""Reads Source's cl_showpos overlay (top right: "pos:  x y z", "ang:  p y r", "vel:  v").

The text is drawn by the engine's FPS panel (vgui_fpspanel.cpp) with the scheme font
DefaultFixedOutline: monospaced, fixed pixel size (it does not scale with the resolution),
white with a 1 px black outline, in a panel at the top right; one line per `pitch` pixels.
The format is "pos:  %.02f %.02f %.02f", "ang:  %.02f %.02f %.02f", "vel:  %.2f".

How it reads (well under a millisecond per frame on one core):
- only a small strip at the top right is converted to grey;
- each line's label ("pos:", "ang:", "vel:") is checked at the cached anchor. The label's own
  fill and outline levels give the line's contrast, which undoes translucent overlays (an alpha
  box over the text is an affine change of brightness) and tells when the line is hidden;
- every character cell after the label is scored against the glyph templates (digits, '-',
  '.', blank): per-pixel Gaussians learned from captured frames, so fill, outline and the
  variable background each get the weight they deserve;
- the line is decoded under its printf format ("%.2f" numbers, single blanks): the best two
  layouts are compared, every digit must beat the runner-up digit clearly, and every cell must
  look like its glyph at all (occluders and garbage fail this);
- values are checked against their ranges. `ShowposTracker` adds checks over time (a position
  jump is accepted only when the next frame confirms it).

Every field is either the value on screen or None.
"""

from __future__ import annotations

import base64
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


LABELS = ("pos:", "ang:", "vel:")
FIELDS = ("pos", "ang", "vel")
COUNTS = (3, 3, 1)               # numbers per line
MAX_INT = (6, 3, 5)              # integer digits: coordinates, angles, speed
SIGNED = (True, True, False)
MAX_CELLS = (40, 26, 10)         # number cells to read per line (enough for the longest text)
MINUS, DOT, BLANK = 10, 11, 12   # class indices after the ten digits

MIN_GAP = 6.0                    # nats: best layout over the runner-up layout
MIN_DIGIT = 5.0                  # nats: every digit over the runner-up digit
MIN_CONTRAST = 80                # label fill minus outline level (grey levels)
MIN_LABEL_FIT = 0.85             # share of label pixels that match fill/outline
MAX_VEL = 6100.0                 # sv_maxvelocity 3500 per axis


@dataclass
class Showpos:
    pos: tuple[float, float, float] | None = None
    ang: tuple[float, float, float] | None = None
    vel: float | None = None
    detail: dict = field(default_factory=dict)  # per-line diagnostics (text, reasons)

    def as_dict(self) -> dict:
        return {"pos": self.pos, "ang": self.ang, "vel": self.vel}


def _unpack(s: str, shape) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(shape).astype(np.float32)


def _art(rows: list[str]) -> np.ndarray:
    """'#' fill (1), 'o' outline (0), anything else background (-1)."""
    a = np.full((len(rows), len(rows[0])), -1, dtype=np.int8)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            a[y, x] = 1 if ch == "#" else 0 if ch == "o" else -1
    return a


class _Font:
    def __init__(self, f: dict):
        for k in ("adv", "pitch", "top", "h", "left", "w", "dx", "dy", "first_cell", "cap"):
            setattr(self, k, f[k])
        n = 13
        P = self.h * self.w
        self.mu = _unpack(f["mu"], (n, P))
        self.sd = _unpack(f["sd"], (n, P))
        self.inv2 = 0.5 / self.sd ** 2
        self.logsd = np.log(self.sd).sum(1)
        self.floor = np.asarray(f["floor"], dtype=np.float32)   # lowest plausible score per class
        self.labels = {lab: _art(f["labels"][lab]) for lab in LABELS}
        self.label_left = f["label_left"]
        self.n_lab_fill = int((self.labels["pos:"] == 1).sum())
        self.n_lab_out = int((self.labels["pos:"] == 0).sum())

    def score(self, X: np.ndarray) -> np.ndarray:
        """X: (N, P) normalised grey -> (N, 13) log-likelihoods (robust: each pixel's penalty
        is capped, so a few odd pixels cannot dominate)."""
        d = X[:, None, :] - self.mu[None]
        return -(np.minimum(d * d * self.inv2[None], self.cap).sum(-1) + self.logsd[None])


_FONT: _Font | None = None


FONT_FILE = Path(__file__).parent / "data" / "showpos_font.json"


def font_available() -> bool:
    return FONT_FILE.exists()


def _font() -> _Font:
    """The glyph templates, learned from real captures with `gmod-agent showpos learn`."""
    global _FONT
    if _FONT is None:
        _FONT = _Font(json.loads(FONT_FILE.read_text()))
    return _FONT


def decode_line(S: np.ndarray, count: int, max_int: int, signed: bool):
    """Best layout of `count` "%.2f" numbers over the cells, given (N, 13) class scores.

    Returns (numbers as strings, layout gap, smallest digit margin, used classes per cell) or
    None. Scores are taken relative to blank, so every layout covers the same cells (cells after
    the last number are blank)."""
    R = S - S[:, BLANK:BLANK + 1]
    n = len(R)
    o = np.argsort(R[:, :10], axis=1)
    rr = np.arange(n)
    dig_arg = o[:, -1]
    dig = R[rr, dig_arg]
    dig_margin = dig - R[rr, o[:, -2]]
    P = np.concatenate(([0.0], np.cumsum(dig))).tolist()
    sm, sd, sb, dg = R[:, MINUS].tolist(), R[:, DOT].tolist(), R[:, BLANK].tolist(), dig.tolist()
    beams = {0: [(0.0, ())]}
    for _ in range(count):
        nxt: dict[int, list] = {}
        for s, cands in beams.items():
            for neg in ((0, 1) if signed else (0,)):
                for nint in range(1, max_int + 1):
                    e = s + neg + nint + 3          # the blank after the number
                    if e >= n:
                        break
                    sc = ((sm[s] if neg else 0.0) + P[e - 3] - P[s + neg] + sd[e - 3]
                          + dg[e - 2] + dg[e - 1] + sb[e])
                    lst = nxt.setdefault(e + 1, [])
                    for base, lay in cands:
                        lst.append((base + sc, lay + ((s, e, neg),)))
        # the global best two layouts keep their prefixes among the best two of each state
        beams = {k: sorted(v, key=lambda t: -t[0])[:2] for k, v in nxt.items()}
    cands = sorted((c for v in beams.values() for c in v), key=lambda t: -t[0])
    if not cands:
        return None
    best = cands[0]
    gap = best[0] - cands[1][0] if len(cands) > 1 else math.inf
    nums, dmin = [], math.inf
    cls = np.full(n, BLANK)
    for s, e, neg in best[1]:
        t = "-" if neg else ""
        if neg:
            cls[s] = MINUS
        for k in range(s + neg, e):
            if k == e - 3:
                t += "."
                cls[k] = DOT
            else:
                t += str(int(dig_arg[k]))
                cls[k] = dig_arg[k]
                dmin = min(dmin, float(dig_margin[k]))
        nums.append(t)
    return nums, gap, dmin, cls


class ShowposReader:
    """Reads frames independently; only the anchor (where the text sits) is cached per size."""

    def __init__(self):
        self.f = _font()
        self._anchor: dict[tuple[int, int], tuple[int, int]] = {}

    # -- geometry -------------------------------------------------------------------------
    def _strip(self, frame):
        """Grey strip of the top right, its x origin in the frame, and the frame size."""
        f = self.f
        if isinstance(frame, np.ndarray):
            H, W = frame.shape[:2]
        else:
            W, H = frame.size
        x0 = max(0, W - f.dx - 40)
        y1 = min(H, f.dy + 3 * f.pitch + f.h + 12)
        if isinstance(frame, np.ndarray):
            a = frame[0:y1, x0:W]
            if a.ndim == 3:   # RGB -> grey with PIL's weights
                a = (a[..., 0].astype(np.uint32) * 19595 + a[..., 1].astype(np.uint32) * 38470
                     + a[..., 2].astype(np.uint32) * 7471 + 32768) >> 16
            g = a.astype(np.float32)
        else:
            g = np.asarray(frame.crop((x0, 0, W, y1)).convert("L"), dtype=np.float32)
        return g, x0, W, H

    def _label_fit(self, g: np.ndarray, lab: str, x: int, y: int):
        """(fit share, fill level, outline level) of a label whose text origin is (x, y)."""
        mask = self.f.labels[lab]
        hh, ww = mask.shape
        y0, x0 = y + self.f.top, x + self.f.label_left
        if y0 < 0 or x0 < 0 or y0 + hh > g.shape[0] or x0 + ww > g.shape[1]:
            return 0.0, 0.0, 0.0
        win = g[y0:y0 + hh, x0:x0 + ww]
        fill, out = win[mask == 1], win[mask == 0]
        fl, ol = float(np.median(fill)), float(np.median(out))
        if fl - ol < MIN_CONTRAST:
            return 0.0, fl, ol
        mid = (fl + ol) / 2
        return float(((fill > mid).sum() + (out < mid).sum()) / (fill.size + out.size)), fl, ol

    def _find_anchor(self, g: np.ndarray, W: int, x0: int):
        """Searches "pos:" near its usual place: a contrast map (mean of the label's fill pixels
        minus mean of its outline pixels at every offset) picks candidates, the fit decides."""
        f = self.f
        mask = f.labels["pos:"]
        hh, ww = mask.shape
        ex = W - f.dx - x0 + f.label_left
        ys = (max(0, f.dy + f.top - 6), min(g.shape[0] - hh, f.dy + f.top + 6))
        xs = (max(0, ex - 36), min(g.shape[1] - ww, ex + 36))
        if ys[1] < ys[0] or xs[1] < xs[0]:
            return None
        ny, nx = ys[1] - ys[0] + 1, xs[1] - xs[0] + 1
        cmap = np.zeros((ny, nx), np.float32)
        for (dy, dx), v in np.ndenumerate(mask):
            if v < 0:
                continue
            w = (1.0 / f.n_lab_fill) if v == 1 else (-1.0 / f.n_lab_out)
            cmap += w * g[ys[0] + dy:ys[0] + dy + ny, xs[0] + dx:xs[0] + dx + nx]
        for k in np.argsort(cmap, axis=None)[::-1][:3]:
            y, x = np.unravel_index(k, cmap.shape)
            if cmap[y, x] < MIN_CONTRAST:
                break
            ax, ay = int(x + xs[0] - f.label_left), int(y + ys[0] - f.top)
            if self._label_fit(g, "pos:", ax, ay)[0] >= 0.95:
                return ax + x0, ay
        return None

    # -- reading --------------------------------------------------------------------------
    def read(self, frame) -> Showpos:
        f = self.f
        g, x0, W, H = self._strip(frame)
        res = Showpos()
        ax, ay = self._anchor.get((W, H), (W - f.dx, f.dy))
        ax -= x0
        fits = [self._label_fit(g, lab, ax, ay + i * f.pitch) for i, lab in enumerate(LABELS)]
        if max(t[0] for t in fits) < MIN_LABEL_FIT:
            found = self._find_anchor(g, W, x0)     # another layout? search once for "pos:"
            if found is None:
                res.detail["reason"] = "no labels"
                return res
            ax, ay = found[0] - x0, found[1]
            fits = [self._label_fit(g, lab, ax, ay + i * f.pitch) for i, lab in enumerate(LABELS)]
        self._anchor[(W, H)] = (ax + x0, ay)

        rows, spans, which = [], [], []
        for i in range(3):
            fit, fl, ol = fits[i]
            if fit < MIN_LABEL_FIT:
                res.detail[FIELDS[i]] = f"label hidden ({fit:.2f})"
                continue
            y = ay + i * f.pitch + f.top
            if y < 0 or y + f.h > g.shape[0]:
                continue
            xs = ax + (f.first_cell + np.arange(MAX_CELLS[i])) * f.adv + f.left
            xs = xs[xs + f.w <= g.shape[1]]
            row = (g[y:y + f.h] - ol) * (255.0 / (fl - ol))      # undo the line's contrast
            np.clip(row, 0, 255, out=row)
            X = row[:, xs[:, None] + np.arange(f.w)[None, :]]     # (h, N, w)
            rows.append(X.transpose(1, 0, 2).reshape(len(xs), -1))
            spans.append(len(xs))
            which.append(i)
        if not rows:
            return res
        S_all = f.score(np.concatenate(rows))
        k = 0
        for i, n in zip(which, spans):
            S = S_all[k:k + n]
            k += n
            val = self._line(i, S, res.detail)
            if val is not None:
                setattr(res, FIELDS[i], val)
        return res

    def _line(self, i: int, S: np.ndarray, detail: dict):
        name = FIELDS[i]
        d = decode_line(S, COUNTS[i], MAX_INT[i], SIGNED[i])
        if d is None:
            detail[name] = "no layout fits"
            return None
        nums, gap, dmin, cls = d
        detail[name + "_text"] = " ".join(nums)
        used = np.nonzero(cls != BLANK)[0]
        last = int(used[-1]) + 2 if len(used) else 1          # include the closing blank
        if gap < MIN_GAP:
            detail[name] = f"layout unsure ({gap:.1f})"
            return None
        if dmin < MIN_DIGIT:
            detail[name] = f"digit unsure ({dmin:.1f})"
            return None
        fit = S[np.arange(last), cls[:last]]
        if (fit < self.f.floor[cls[:last]]).any():
            detail[name] = "cell does not look like its glyph"
            return None
        vals = [float(t) for t in nums]
        if i == 0 and any(abs(v) > 65536 for v in vals):
            detail[name] = "out of range"
            return None
        if i == 1 and not (-90.01 <= vals[0] <= 90.01 and -360.01 <= vals[1] <= 360.01
                           and -180.01 <= vals[2] <= 180.01):
            detail[name] = "out of range"
            return None
        if i == 2:
            if not 0 <= vals[0] <= MAX_VEL:
                detail[name] = "out of range"
                return None
            return vals[0]
        return tuple(vals)


_DEFAULT: ShowposReader | None = None


def read_showpos(frame, prev: Showpos | None = None, dt: float | None = None) -> Showpos:
    """One-shot reading. With `prev` and `dt` the position is also checked against motion."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ShowposReader()
    r = _DEFAULT.read(frame)
    if prev is not None and dt is not None and r.pos is not None and prev.pos is not None:
        if not plausible_move(prev, r, dt):
            r.detail["pos"] = "implausible jump"
            r.pos = None
    return r


def plausible_move(a: Showpos, b: Showpos, dt: float) -> bool:
    """Could the player have gone from a.pos to b.pos in dt seconds?"""
    d = math.dist(a.pos, b.pos)
    speed = max(a.vel or 0.0, b.vel or 0.0)
    if a.vel is None or b.vel is None:
        speed = max(speed, MAX_VEL)
    return d <= (speed * 1.3 + 60.0) * dt + 8.0


class ShowposTracker:
    """Per-stream filter: holds back a position jump until the next frame confirms it."""

    def __init__(self, reader: ShowposReader | None = None):
        self.reader = reader or ShowposReader()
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


# --- learning the templates from real captures ----------------------------------------------
# A sample is (grey image, label x, label y, [pos line, ang line, vel line]) where (x, y) is the
# text origin of "pos:" in the image and a line is the full text ("pos:  1.00 2.00 3.00") or
# None when it is unknown or hidden. The geometry dict holds adv (character advance), pitch
# (line spacing), top/h (cell rows), left/w (cell columns), dx/dy (text origin from the top
# right corner) and first_cell (cells before the first number).
from collections import defaultdict  # noqa: E402

from PIL import Image  # noqa: E402

CLASSES = "0123456789-. "
LABEL_CHARS = "posangvel:"


def _grey(img) -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("L"), dtype=np.float32)
    return np.asarray(img, dtype=np.float32)


def label_levels(row: np.ndarray, x: int, adv: int) -> tuple[float, float]:
    """Fill and outline grey levels of a line from its label (bright and dark extremes)."""
    lab = row[:, max(0, x - 1):x + 4 * adv]
    return float(np.percentile(lab, 97)), float(np.percentile(lab, 3))


def collect(samples, g: dict, pad: int = 6) -> dict[str, np.ndarray]:
    """{char: (n, h, w)} contrast-normalised cells, blanks included (`pad` cells after each line)."""
    per = defaultdict(list)
    for img, ax, ay, lines in samples:
        a = _grey(img)
        for i, s in enumerate(lines):
            if s is None:
                continue
            y = ay + i * g["pitch"] + g["top"]
            if y < 0 or y + g["h"] > a.shape[0]:
                continue
            row = a[y:y + g["h"]]
            fl, ol = label_levels(row, ax, g["adv"])
            if fl - ol < 60:
                continue
            row = np.clip((row - ol) * 255.0 / (fl - ol), 0, 255)
            for k, ch in enumerate(s + " " * pad):
                x = ax + k * g["adv"] + g["left"]
                if x < 0 or x + g["w"] > row.shape[1]:
                    continue
                per[ch].append(row[:, x:x + g["w"]])
    return {c: np.stack(v) for c, v in per.items()}


def label_art(cells: dict, g: dict, word: str, fill_t=185, out_t=90, std_t=55) -> list[str]:
    """Fill/outline mask of a label word, from the mean cells of its letters.

    fill: consistently bright; outline: the 8-neighbour ring around the fill (vgui draws the
    outline as a dilation) where it is consistently dark; everything else: background."""
    adv, w, h = g["adv"], g["w"], g["h"]
    width = 3 * adv + w
    mu = np.zeros((h, width))
    sd = np.zeros((h, width))
    cnt = np.zeros((h, width))
    for k, ch in enumerate(word):
        c = cells[ch]
        x0 = k * adv
        mu[:, x0:x0 + w] += c.mean(0)
        sd[:, x0:x0 + w] += c.std(0)
        cnt[:, x0:x0 + w] += 1
    mu /= cnt
    sd /= cnt
    fill = (mu >= fill_t) & (sd <= std_t)
    pad = np.pad(fill, 1)
    ring = np.zeros_like(fill)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ring |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + width]
    out = ring & ~fill & (mu <= out_t)
    return ["".join("#" if fill[y, x] else "o" if out[y, x] else "." for x in range(width))
            for y in range(h)]


def fit(cells: dict, g: dict, sd_floor: float = 14.0, cap: float = 16.0) -> dict:
    """Per-pixel Gaussian templates for the 13 classes, plus each class's score floor."""
    mu = np.stack([cells[c].mean(0).ravel() for c in CLASSES])
    sd = np.stack([np.maximum(cells[c].std(0).ravel(), sd_floor) for c in CLASSES])
    mu8 = np.clip(np.round(mu), 0, 255).astype(np.uint8)
    sd8 = np.clip(np.round(sd), 1, 255).astype(np.uint8)
    font = dict(g)
    font["cap"] = cap
    font["mu"] = base64.b64encode(mu8.tobytes()).decode()
    font["sd"] = base64.b64encode(sd8.tobytes()).decode()
    # score floor: well below the worst training sample of the class
    m, s = mu8.astype(np.float32), sd8.astype(np.float32)
    floors = []
    for ci, c in enumerate(CLASSES):
        X = cells[c].reshape(len(cells[c]), -1)
        d = X - m[ci]
        sc = -(np.minimum(d * d * (0.5 / s[ci] ** 2), cap).sum(1) + np.log(s[ci]).sum())
        floors.append(round(float(np.percentile(sc, 0.5) - 0.5 * sc.std() - 10.0), 1))
    font["floor"] = floors
    font["label_left"] = g["left"]
    font["labels"] = {lab: label_art(cells, g, lab) for lab in ("pos:", "ang:", "vel:")}
    return font




def save_font(font: dict, path: Path = FONT_FILE) -> None:
    global _FONT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(font, indent=1))
    _FONT = None


# --- reading with the text reader: no learned templates needed ---------------------------------
_NUM = r"(-?\d{1,6}\.\d\d)"


class OcrShowpos:
    """Reads the cl_showpos lines with the general text reader (ocr.py): slower than the glyph
    templates (~5 ms a line) but needs no calibration, so the exact position works from the
    first frame. The lines sit at a fixed place near the top right; where exactly is found once
    per window size by trying a grid of places (about a second, off the control loop)."""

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
