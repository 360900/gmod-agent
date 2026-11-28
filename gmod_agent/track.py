"""Keeping a player under the crosshair, fast.

The model needs over a second per turn: far too slow to aim at someone who moves. So the model
only picks the target (`attack x y` or `track x y`, a pixel on that player), and this loop
follows that player in every new frame with a small person detector (YOLOX-Tiny, Apache-2.0,
on the CPU in its own process, away from the GPU the game renders on).

It is meant to aim like a decent human player, not like an aimbot: a reaction delay before the
first turn and after losing sight, a flick that over- or undershoots, tracking that lags behind,
an aim point that wanders over the upper body, shaky hands, capped turn speed. And it must never
shoot the wrong person: TTT shows the name of whoever is under the crosshair, so it remembers
how that name looks when it first gets the target under the crosshair, and fires only while the
same name shows. It holds fire when the name is missing or different, when someone else is too
close to the target to tell apart, and when it loses the target; it never picks a target itself.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .executive import Ch, Prio

log = logging.getLogger(__name__)

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
SIZE = 416                 # detector input (square)
MIN_SCORE = 0.3

REACTION = (0.18, 0.30)    # seconds before the first turn toward a new target
REACQUIRE = (0.12, 0.22)   # ... and after losing sight of it for a moment
FLICK = (0.8, 1.2)         # the first turn covers this share of the way: over- or undershoots
GAIN = (0.25, 0.4)         # then this share of the remaining error per frame: lags behind
MAX_SPEED = 400.0          # degrees per second
JITTER = 0.25              # degrees of hand shake per frame
LOST_AFTER = 0.7           # seconds without seeing the target
FRAME_LAG = 0.03           # a turn shows up in frames this much later


def model_path() -> Path:
    from .winutil import data_dir

    d = data_dir() / "models" / "yolox-tiny"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "yolox_tiny.onnx"
    if p.exists():
        return p
    log.info("Downloading the person detector (20 MB) ...")
    tmp = p.with_suffix(".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    if h.hexdigest() != SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("person detector download is corrupt")
    tmp.rename(p)
    return p


# --- the worker process --------------------------------------------------------------------
def _decode(out: np.ndarray) -> np.ndarray:
    grids, strides = [], []
    for st in (8, 16, 32):
        n = SIZE // st
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), st))
    g, s = np.concatenate(grids), np.concatenate(strides)
    out = out.copy()
    out[:, :2] = (out[:, :2] + g) * s
    out[:, 2:4] = np.exp(out[:, 2:4]) * s
    return out


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def people(raw: np.ndarray) -> np.ndarray:
    """Person boxes (x1, y1, x2, y2, score) from the raw YOLOX output, after NMS."""
    out = _decode(raw)
    score = out[:, 4] * out[:, 5]          # objectness x "person" (COCO class 0)
    keep = score > MIN_SCORE
    b, sc = out[keep], score[keep]
    boxes = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                      b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2, sc], 1)
    chosen: list[np.ndarray] = []
    for i in sc.argsort()[::-1]:
        if all(iou(boxes[i], c) < 0.45 for c in chosen):
            chosen.append(boxes[i])
    return np.array(chosen, np.float32).reshape(-1, 5)


def worker() -> None:
    """stdin: BGR uint8 images of SIZE x SIZE. stdout: a uint16 count, then that many
    float32 boxes (x1, y1, x2, y2, score) in input pixels."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sess = ort.InferenceSession(str(model_path()), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(b"R")
    out.flush()
    n = SIZE * SIZE * 3
    while (img := inp.read(n)) and len(img) == n:
        x = np.frombuffer(img, np.uint8).reshape(SIZE, SIZE, 3).transpose(2, 0, 1)[None].astype(np.float32)
        boxes = people(sess.run(None, {name: x})[0][0])
        out.write(np.uint16(len(boxes)).tobytes() + boxes.tobytes())
        out.flush()


class Detector:
    """The daemon's side of the worker: people in a region of a frame, in frame pixels."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.available = True
        self._lock = threading.Lock()

    def _spawn(self) -> None:
        model_path()
        self.proc = subprocess.Popen([sys.executable, "-m", "gmod_agent.track"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        if self.proc.stdout.read(1) != b"R":
            raise RuntimeError("person detector failed to start")

    def warm_up(self) -> None:
        try:
            with self._lock:
                if self.proc is None:
                    self._spawn()
        except Exception as exc:
            log.warning("person detector unavailable: %s", exc)
            self.available = False

    def detect(self, frame, box: tuple[float, float, float, float]) -> list[tuple]:
        """People inside box (x1, y1, x2, y2) of frame, as frame-pixel boxes with scores."""
        from PIL import Image

        x1, y1, x2, y2 = (int(round(v)) for v in box)
        crop = frame.crop((x1, y1, x2, y2))
        r = min(SIZE / crop.width, SIZE / crop.height)
        small = crop.resize((max(1, round(crop.width * r)), max(1, round(crop.height * r))), Image.BILINEAR)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        a = np.asarray(small)[:, :, ::-1]   # the model was trained on BGR
        pad[:a.shape[0], :a.shape[1]] = a
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._spawn()
            try:
                self.proc.stdin.write(pad.tobytes())
                n = int(np.frombuffer(self.proc.stdout.read(2), np.uint16)[0])
                boxes = np.frombuffer(self.proc.stdout.read(n * 20), np.float32).reshape(-1, 5) if n else []
            except Exception:
                self.proc.kill()
                self.proc = None
                raise
        return [(x1 + b[0] / r, y1 + b[1] / r, x1 + b[2] / r, y1 + b[3] / r, float(b[4])) for b in boxes]

    def stop(self) -> None:
        self.available = False
        if self.proc:
            self.proc.kill()


# --- whose name is under the crosshair ------------------------------------------------------
def name_mask(frame) -> np.ndarray | None:
    """The name TTT draws 30 px below the crosshair for the player you aim at, as a mask of its
    letters: bright pixels with the text's black shadow one pixel down and right, so a bright
    wall behind it doesn't count. None when no name shows. Only the first text line (the name;
    the health label below changes as they get hurt)."""
    w, h = frame.size
    x0, y0 = w // 2 - 260, h // 2 + 24
    a = np.asarray(frame.crop((x0, y0, x0 + 520, y0 + 70)), np.int16).max(-1)
    m = (a[:-1, :-1] > 170) & (a[1:, 1:] < 60)
    rows = np.nonzero(m.sum(1) >= 1)[0]
    runs: list[list[int]] = []
    for r in rows:   # lines of text: rows with letters, small gaps allowed
        if runs and r <= runs[-1][1] + 3:
            runs[-1][1] = r
        else:
            runs.append([r, r])
    line = next(((a, b) for a, b in runs if b - a >= 5), None)   # the first real line: the name
    if line is None:
        return None
    start, end = line
    band = np.zeros((40, m.shape[1]), bool)
    part = m[start:end + 1][:40]
    band[:len(part)] = part
    return band if band.sum() >= 20 else None


def _dilate(m: np.ndarray) -> np.ndarray:
    d = m.copy()
    d[1:] |= m[:-1]
    d[:-1] |= m[1:]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d


def _shift(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def same_name(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two name masks show the same name: centred text, so the same letters in the same
    place, give or take a few pixels of how the line was cut out."""
    da = _dilate(a)
    for dy in range(-3, 4):
        for dx in range(-2, 3):
            s = _shift(b, dy, dx)
            if (s & da).sum() / max(1, s.sum()) > 0.85 and (a & _dilate(s)).sum() / max(1, a.sum()) > 0.85:
                return True
    return False


# --- following a target --------------------------------------------------------------------
def is_viewmodel(b, w: int, h: int) -> bool:
    """Our own hands and gun: they reach the bottom edge on the lower right."""
    return b[3] > h * 0.96 and (b[0] + b[2]) / 2 > w * 0.4


@dataclass
class Target:
    box: tuple[float, float, float, float]   # frame pixels, in the view of frame_t
    frame_t: float
    fire: bool
    until: float
    every_ms: float = 0.0
    started: float = field(default_factory=time.monotonic)
    seen: float = 0.0          # last time the detector found it
    locked: bool = False       # found at least once
    react_at: float = 0.0      # no turning before this
    flicked: bool = False      # the first, coarse turn is done
    gain: float = 0.3
    aim_at: tuple[float, float] = (0.0, 0.3)   # point on the box: x offset from centre, y from top (shares)
    aim_until: float = 0.0     # when the aim point wanders next
    name: np.ndarray | None = None   # the name shown under the crosshair once on the target
    warned: float = 0.0
    lease: object = None       # the executive lease this target drives the view (and trigger) with


class Tracker:
    def __init__(self, game, detector: Detector | None = None):
        self.game = game
        self.detector = detector or Detector()
        self.target: Target | None = None
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self.ambiguous = False

    def start(self) -> None:
        threading.Thread(target=self.detector.warm_up, daemon=True, name="detector-warmup").start()
        threading.Thread(target=self._loop, daemon=True, name="tracker").start()

    # model side ------------------------------------------------------------------------
    def engage(self, fx: float, fy: float, fire: bool, ms: float, every_ms: float = 0.0) -> None:
        """Follow (and with fire, shoot) the player at frame pixel (fx, fy) of the current view."""
        if not self.detector.available:
            raise ValueError("the person detector is unavailable; aim with aimat and shoot instead")
        now = time.monotonic()
        r = self.game.capture.height * 0.04 or 20
        mask = Ch.VIEW | Ch.TRIGGER if fire else Ch.VIEW
        lease = self.game.exe.acquire("attack" if fire else "track", Prio.COMBAT if fire else Prio.MODEL, mask,
                                      ttl=ms / 1000 + 0.5, on_lost=self._lost)
        if lease is None:
            raise ValueError(f"the view is busy ({self.game.exe.text()}); try again in a moment")
        with self._lock:
            old = self.target
            self.target = Target(box=(fx - r, fy - 2 * r, fx + r, fy + 2 * r), frame_t=now, fire=fire,
                                 until=now + ms / 1000, every_ms=every_ms,
                                 react_at=now + random.uniform(*REACTION), gain=random.uniform(*GAIN),
                                 lease=lease)
        if old is not None and old.lease is not lease:
            self.game.exe.release(old.lease, "new target")
        self._wake.set()

    def _lost(self, lease, why: str) -> None:
        """Someone stronger took the view (the shot-at reflex, a hazard): drop the target."""
        t = self.target
        if t is not None and t.lease is lease:
            with self._lock:
                self.target = None
            if t.fire:
                self.game.body.stop_shoot()
            self.game.events.add("instinct", f"{'attack' if t.fire else 'track'} interrupted ({why})")

    # self-defence -----------------------------------------------------------------------
    DEFEND_S = 2.5          # how long return fire lasts after the last hit
    LOOK_OFF = 18.0         # degrees from the crosshair a shooter may stand after we face the shots

    def defend(self, bearing: float, kind: str = "shot") -> None:
        """Hurt by a player (kind "shot": a hit right after a gunshot from `bearing`, + right;
        "attacked": a knife, crowbar or silenced gun heard there) or by something unexplained
        ("unknown"): turn toward it and look for who is there. Fires back only when exactly one
        person is there, and only for "shot", or for "attacked" when they're within melee reach.
        For "unknown" it only looks and reports: a cactus prop must not get anyone shot."""
        now = time.monotonic()
        t = self.target
        if t is not None and t.fire:   # already fighting back: keep at it while the hits come
            t.until = max(t.until, now + self.DEFEND_S)
            return
        if getattr(self, "_defending", False) or not self.detector.available:
            return
        self._defending = True
        sus = getattr(self, "_suspects", None)
        if kind == "shot" and sus is not None and now - sus < self.SUSPECT_S:
            # shot again while we couldn't tell who: the new shot's direction picks one
            threading.Thread(target=self._resolve, args=(bearing,), daemon=True, name="defend").start()
        else:
            threading.Thread(target=self._defend, args=(bearing, kind), daemon=True, name="defend").start()

    def _defend(self, bearing: float, kind: str = "shot") -> None:
        from .audio import bearing_text, mirror_behind
        from .game import natural_turn_ms

        g = self.game
        what = {"shot": "the shots", "attacked": "the attacker", "unknown": "what hurt me"}.get(kind, "it")
        lease = g.exe.acquire("defend", Prio.COMBAT, Ch.VIEW | Ch.LEGS, ttl=1.5)
        if lease is None:
            self._defending = False
            return
        try:
            if kind != "unknown":
                lease.stop_legs()   # standing still to aim; cover is the model's call (`cover`)
            # Stereo can't tell front from back: look where it seems to be, then behind.
            turns = (bearing, mirror_behind(bearing) - bearing) if kind != "unknown" else (bearing,)
            for i, turn in enumerate(turns):
                if not lease.turn(turn, 0.0, natural_turn_ms(turn)):
                    return
                lease.renew(1.0)
                people = self._people_ahead()
                if kind == "attacked":   # a blade: only someone right next to us
                    h = g.capture.height or 1080
                    people = [p for p in people if p[3] - p[1] > 0.45 * h]
                if len(people) == 1 and kind in ("shot", "attacked"):
                    box = people[0]
                    lease.release("handing over to the attack")
                    self.engage((box[0] + box[2]) / 2, box[1] + 0.3 * (box[3] - box[1]), True, self.DEFEND_S * 1000)
                    g.events.add("instinct", f"under attack: turned to {what} ({bearing_text(bearing)}"
                                 + (", from behind" if i else "") + ") and fired back at the one player there")
                    return
                if len(people) == 1:
                    g.events.add("instinct", f"turned to {what}: one player there, NOT shooting (no gunshot or "
                                             "blade heard: be sure before you attack)")
                    return
                if len(people) > 1:
                    self._suspects = time.monotonic()
                    g.events.add("instinct", f"under fire from {bearing_text(bearing)}"
                                 + (" (behind)" if i else "") + f": {len(people)} players there, holding fire "
                                 "(can't tell who shot; if they shoot again I'll go for the one in the line of fire)")
                    return
            g.events.add("instinct", f"turned to {what} ({bearing_text(bearing)}): nobody in sight"
                                     + ("; take cover" if kind != "unknown" else ""))
        except Exception:
            log.exception("defend")
        finally:
            self._defending = False
            g.exe.release(lease)

    SUSPECT_S = 6.0         # how long several players in the line of fire stay suspects
    PICK_WITHIN = 10.0      # the new shot must come from within this many degrees of one of them
    PICK_MARGIN = 8.0       # and the next one must be at least this much farther off

    def _resolve(self, bearing: float) -> None:
        """Shot again while several players stood where the shots came from: we face them now,
        so the new shot's direction is sharp. Fire back at the one it points to, if it clearly
        points to one; otherwise keep holding fire."""
        from .audio import bearing_text

        g = self.game
        lease = g.exe.acquire("defend", Prio.COMBAT, Ch.VIEW | Ch.LEGS, ttl=1.0)
        if lease is None:
            self._defending = False
            return
        try:
            lease.stop_legs()
            frame = g.capture.frame(after=time.monotonic() + 0.02, timeout=0.3)
            proj = self._proj(frame)
            w, h = frame.size
            ranked = []
            for d in self._people_ahead(wider=30.0, frame=frame):
                yaw, _ = proj.pixel_to_turn((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)
                ranked.append((abs(yaw - bearing), d))
            ranked.sort(key=lambda r: r[0])
            if ranked and ranked[0][0] <= self.PICK_WITHIN and (
                    len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= self.PICK_MARGIN):
                box = ranked[0][1]
                self._suspects = None
                lease.release("handing over to the attack")
                self.engage((box[0] + box[2]) / 2, box[1] + 0.3 * (box[3] - box[1]), True, self.DEFEND_S * 1000)
                g.events.add("instinct", f"shot again from {bearing_text(bearing)}: that's the player in the line "
                                         "of fire, fired back at them")
                return
            self._suspects = time.monotonic()
            g.events.add("instinct", f"shot again from {bearing_text(bearing)}: still can't tell which player, "
                                     "holding fire")
        except Exception:
            log.exception("resolve")
        finally:
            self._defending = False
            g.exe.release(lease)

    def _people_ahead(self, wider: float | None = None, frame=None) -> list[tuple]:
        """People within LOOK_OFF (or `wider`) degrees of the crosshair in a fresh frame (not our
        own hands)."""
        g = self.game
        frame = frame or g.capture.frame(after=time.monotonic() + 0.02, timeout=0.3)
        w, h = frame.size
        proj = self._proj(frame)
        limit = wider or self.LOOK_OFF
        half = proj.focal * math.tan(math.radians(limit))
        region = (max(0, w / 2 - half * 1.6), 0, min(w, w / 2 + half * 1.6), h)
        found = []
        for d in self.detector.detect(frame, region):
            if is_viewmodel(d, w, h):
                continue
            yaw, _ = proj.pixel_to_turn((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)
            if abs(yaw) <= limit:
                found.append(d)
        return found

    def stop(self, why: str = "") -> None:
        with self._lock:
            t, self.target = self.target, None
        if t is not None:
            if t.fire:
                self.game.body.stop_shoot()
            self.game.exe.release(t.lease, why or "stopped")
            if why:
                self.game.events.add("instinct", why)

    def hold_fire(self) -> None:
        with self._lock:
            if self.target:
                self.target.fire = False
        self.game.body.stop_shoot()

    @property
    def active(self) -> bool:
        return self.target is not None

    def text(self) -> str:
        t = self.target
        if t is None:
            return ""
        what = "ATTACKING" if t.fire else "TRACKING"
        if not t.locked:
            return f"{what} (looking for the target)"
        return f"{what} (target seen {time.monotonic() - t.seen:.1f}s ago" + (", held: someone close" if self.ambiguous else "") + ")"

    # loop ------------------------------------------------------------------------------
    def _loop(self) -> None:
        last = 0.0
        while True:
            if self.target is None:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            try:
                frame = self.game.capture.frame(after=last, timeout=0.1)
                now = time.monotonic()
                last = now - min(0.1, self.game.capture.frame_age)   # when this frame arrived
                self.tick(frame, now, last)
            except Exception as exc:
                log.exception("tracker")
                self.stop(f"tracking stopped: {exc}")
                time.sleep(0.2)

    def _proj(self, frame):
        from .view import Projection

        return Projection(self.game.fov, frame.width, frame.height)

    def _turned_since(self, t: float) -> tuple[float, float]:
        """Our own view rotation since a frame taken at t (all turns go through game.turn)."""
        yaw = pitch = 0.0
        for when, y, p in list(self.game.turn_log):
            if when > t - FRAME_LAG:
                yaw += y
                pitch += p
        return yaw, pitch

    def predict(self, t: Target, frame, now: float) -> tuple[float, float, float, float]:
        """Where the target's box is in this frame: shifted by how far we turned since."""
        proj = self._proj(frame)
        dyaw, dpitch = self._turned_since(t.frame_t)
        cx, cy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
        ty, tp = proj.pixel_to_turn(cx, cy)
        nx, ny = proj.yaw_to_x(ty - dyaw), proj.pitch_to_y(tp - dpitch)
        hw, hh = (t.box[2] - t.box[0]) / 2, (t.box[3] - t.box[1]) / 2
        return nx - hw, ny - hh, nx + hw, ny + hh

    def tick(self, frame, now: float, frame_t: float | None = None) -> None:
        g = self.game
        with self._lock:
            t = self.target
        if t is None:
            return
        if now >= t.until:
            self.stop(f"{'attack' if t.fire else 'track'} ended (time up)")
            return
        if not g.input_allowed():
            self.stop("tracking stopped: input paused")
            return
        w, h = frame.size
        pb = self.predict(t, frame, now)
        bh = pb[3] - pb[1]
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        # search around the prediction, wider while the target isn't found yet
        side = min(min(w, h), max(SIZE, bh * (3.0 if t.locked else 6.0)))
        region = (max(0, cx - side / 2), max(0, cy - side / 2), min(w, cx + side / 2), min(h, cy + side / 2))
        dets = [d for d in self.detector.detect(frame, region) if not is_viewmodel(d, w, h)]
        best, ambiguous = self.associate(dets, pb, t.locked)
        self.ambiguous = ambiguous
        frame_t = now if frame_t is None else frame_t
        if best is None:
            if t.locked and now - t.seen > LOST_AFTER:
                self.stop(f"{'attack' if t.fire else 'track'}: lost the target"
                          + (" (maybe down)" if t.fire else ""))
            elif not t.locked and now - t.started > 0.6:
                self.stop("attack: no player found there" if t.fire else "track: no player found there")
            elif t.fire:
                g.body.stop_shoot()
            return
        with self._lock:
            if self.target is not t:
                return
            if t.lease is not None and not t.lease.valid:
                self.target = None
                return
            first = not t.locked
            if t.locked and now - t.seen > 0.3:   # out of sight for a moment: react again
                t.react_at = max(t.react_at, now + random.uniform(*REACQUIRE))
            t.box, t.frame_t, t.seen, t.locked = tuple(best[:4]), frame_t, now, True
        if first:
            g.events.add("instinct", f"{'attack' if t.fire else 'track'}: locked on the target")
        self.aim(t, frame, now, ambiguous)
        if t.fire:
            self.fire(t, frame, now, ambiguous)

    @staticmethod
    def associate(dets: list[tuple], pb: tuple, locked: bool) -> tuple[tuple | None, bool]:
        """The detection that is the target: nearest the prediction, of a similar size. Ambiguous
        when another one is nearly as close: then nobody gets shot this frame."""
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        bh = max(1.0, pb[3] - pb[1])
        scored = []
        for d in dets:
            dx, dy = (d[0] + d[2]) / 2 - cx, (d[1] + d[3]) / 2 - cy
            dist = math.hypot(dx, dy)
            dh = d[3] - d[1]
            if locked:
                if not (0.5 < dh / bh < 2.0) or dist > 0.9 * max(bh, dh):
                    continue
                scored.append((dist / max(bh, dh), d))
            else:  # the model's pixel: the person whose box holds it, or the nearest one
                inside = d[0] <= cx <= d[2] and d[1] - 0.2 * dh <= cy <= d[3]
                if not inside and dist > 2.5 * dh:
                    continue
                scored.append((0.0 if inside else dist / dh, d))
        if not scored:
            return None, False
        scored.sort(key=lambda s: s[0])
        ambiguous = len(scored) > 1 and scored[1][0] < scored[0][0] * 1.5 + 0.15
        return scored[0][1], ambiguous

    def aim(self, t: Target, frame, now: float, ambiguous: bool) -> None:
        """Turn toward a point on the target's upper body, the way a person's hand would."""
        g = self.game
        proj = self._proj(frame)
        b = t.box
        bh, bw = b[3] - b[1], b[2] - b[0]
        if now >= t.aim_until:   # where on them we aim wanders a little
            t.aim_at = (random.uniform(-0.15, 0.15), random.uniform(0.15, 0.4))
            t.aim_until = now + random.uniform(0.4, 1.0)
        ax, ay = (b[0] + b[2]) / 2 + t.aim_at[0] * bw, b[1] + t.aim_at[1] * bh
        ty, tp = proj.pixel_to_turn(ax, ay)
        dyaw, dpitch = self._turned_since(t.frame_t)   # turns since this frame are under way
        ey, ep = ty - dyaw, tp - dpitch
        self.on_target = (abs(ey) < math.degrees(math.atan(0.35 * bw / proj.focal))
                          and abs(ep) < math.degrees(math.atan(0.3 * bh / proj.focal)))
        if now < t.react_at or (abs(ey) < 0.2 and abs(ep) < 0.2):
            return
        if not t.flicked:   # one quick, coarse turn: rarely lands exactly
            share, step, t.flicked = random.uniform(*FLICK), 180.0, True
        else:               # then smaller corrections that lag behind a moving target
            share, step = t.gain, MAX_SPEED / 30
        sy = max(-step, min(step, share * ey + random.gauss(0, JITTER)))
        sp = max(-step, min(step, share * ep + random.gauss(0, JITTER)))
        if t.lease is not None:
            t.lease.turn(sy, sp, natural_ms(math.hypot(sy, sp)))
        else:
            g.turn(sy, sp, natural_ms(math.hypot(sy, sp)))

    def fire(self, t: Target, frame, now: float, ambiguous: bool) -> None:
        """Shoot only while the crosshair is on the target and the name under it is theirs."""
        g = self.game
        hold = None
        if not getattr(self, "on_target", False) or now < t.react_at:
            hold = ""
        elif ambiguous:
            hold = "someone else is right next to the target: holding fire"
        else:
            name = name_mask(frame)
            if name is None:
                hold = ""      # no name under the crosshair: not on a player (yet)
            elif t.name is None:
                t.name = name  # the first look at them: this is who we are after
                g.events.add("instinct", "attack: crosshair on the target, its name noted")
            elif not same_name(name, t.name):
                hold = "a different name is under the crosshair: holding fire"
        if hold is None:
            if g.may_shoot() is None:
                t.lease.shoot(250, t.every_ms) if t.lease is not None else g.body.shoot(250, t.every_ms)
            return
        g.body.stop_shoot()
        if hold and now - t.warned > 2:
            t.warned = now
            g.events.add("instinct", f"attack: {hold}")


def natural_ms(degrees: float) -> float:
    """Small corrections are instant; bigger flicks take a few frames."""
    return 0.0 if degrees < 3 else min(250.0, degrees * 4)


if __name__ == "__main__":
    worker()
