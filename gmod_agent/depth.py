"""Free space ahead from monocular depth estimation (Depth Anything V2 Small, Apache-2.0).

The network runs in its own process, on the CPU: that keeps it off the GPU the game renders
on, and keeps its ONNX runtime apart from the one sherpa-onnx loads in the daemon. The daemon
feeds it the newest frame a few times per second while a model is playing and reads back a
coarse depth map, which becomes "how open is it" in five directions across the view.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

W, H = 350, 196                       # model input (multiples of 14)
OUT_DS = 2                            # the worker sends depth at half resolution
URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx"
# Closeness, bigger = closer. Depth Anything gives relative inverse depth (roughly 0..4 on game
# scenes) whose scale drifts from frame to frame; DepthSense calibrates it against the floor so
# that closeness = CLOSENESS_M / distance in metres, which puts NEAR at 2.0 m and WALL at 1.33 m.
NEAR, WALL = 1.6, 2.4
CLOSENESS_M = 3.2
BAND = (0.30, 0.62)                   # rows around eye level: above the floor and the weapon in hand

# Source engine geometry (1 unit = 1 inch): eye height standing / crouched, TTT walk speed.
UNIT_M = 0.0254
EYE_M, CROUCH_EYE_M = 64 * UNIT_M, 28 * UNIT_M
WALK_MPS, CROUCH_FACTOR = 220 * UNIT_M, 0.35
MAX_M = 15.0                          # farther than this counts as open
COLUMNS = 15                          # distance readings across the view, for the 360° memory
MEMORY_S = 4.0                        # how long a reading of a direction is kept
AROUND_NAMES = ("ahead", "ahead-right", "right", "behind-right", "behind", "behind-left", "left", "ahead-left")
DEFAULT_CAL = (5.2, 0.2)              # typical floor fit, used until the first good one


def _tan_half(fov_43: float) -> tuple[float, float]:
    """tan of half the horizontal and vertical view angle for a 16:9 frame (Source's fov is
    defined for 4:3)."""
    import math

    tv = math.tan(math.radians(fov_43) / 2) * 0.75
    return tv * 16 / 9, tv


def floor_inverse_depth(rows: int, pitch: float, fov_43: float, eye_m: float) -> np.ndarray:
    """1/distance (along the view axis) of the floor seen in each image row, or <= 0 where a row
    looks at or above the horizon. The floor's inverse depth is linear in the row."""
    import math

    _, tv = _tan_half(fov_43)
    ys = 1 - 2 * (np.arange(rows) + 0.5) / rows                  # +1 top .. -1 bottom
    p = math.radians(pitch)
    return -(math.sin(p) + ys * tv * math.cos(p)) / eye_m


def calibrate(d: np.ndarray, pitch: float, fov_43: float, eye_m: float) -> tuple[float, float] | None:
    """Fit raw depth = a * (1/metres) + b on the visible floor: rows below the horizon, in the
    columns left of the weapon and right of the HUD. None when there's too little clean floor
    (pressed against a wall, looking up)."""
    h, w = d.shape
    invz = floor_inverse_depth(h, pitch, fov_43, eye_m)
    rows = np.where(invz > 1 / 12.0)[0]                         # floor closer than 12 m
    if len(rows) < 8:
        return None
    med = np.median(d[rows, int(w * 0.18):int(w * 0.58)], axis=1)
    x, y = invz[rows], med
    keep = np.ones(len(x), bool)
    for _ in range(4):                                          # robust line fit
        if keep.sum() < 6:
            return None
        a, b = np.polyfit(x[keep], y[keep], 1)
        resid = np.abs(y - (a * x + b))
        keep = resid < np.median(resid[keep]) * 3 + 1e-3
    spread = np.ptp(y[keep]) if keep.sum() else 0.0
    misfit = float(np.median(np.abs(y[keep] - (a * x[keep] + b))) / (spread + 1e-6))
    # a floor recedes: raw depth falls toward the horizon; a wall in the way gives a flat line
    if a <= 0.5 or keep.mean() < 0.6 or misfit > 0.08 or spread < 0.3:
        return None
    return float(a), float(b)


def metric(d: np.ndarray, a: float, b: float) -> np.ndarray:
    """Raw depth -> distance along the view axis in metres (MAX_M * 10 where it's beyond reach)."""
    return np.where(d - b > 1e-3, a / np.maximum(d - b, 1e-3), MAX_M * 10)


def column_distances(z: np.ndarray, pitch: float, fov_43: float, eye_m: float,
                     n: int = COLUMNS) -> tuple[np.ndarray, np.ndarray]:
    """Nearest obstacle (metres, horizontal) in n columns across the view at about eye level,
    and each column's bearing in degrees (+right). The floor and the weapon in hand don't count."""
    import math

    h, w = z.shape
    tx, _ = _tan_half(fov_43)
    hz = min(max(horizon(pitch, fov_43), 0.2), 0.75)
    top, bottom = int(h * max(0.0, hz - 0.18)), int(h * min(1.0, hz + 0.12))
    band = z[top:bottom]
    floor_inv = floor_inverse_depth(h, pitch, fov_43, eye_m)[top:bottom, None]
    inv = 1 / np.maximum(band, 1e-3)
    is_floor = (floor_inv > 0) & (np.abs(inv - floor_inv) < 0.25 * floor_inv)
    below = (np.arange(top, bottom) / h > hz)[:, None]
    xs = np.linspace(0, 1, w)[None, :]
    viewmodel = below & (xs > 0.5) & (band < 0.5)               # the weapon in hand, lower right
    obstacle = np.where(is_floor | viewmodel, np.inf, band)
    dist, bearing = np.empty(n), np.empty(n)
    for i, cols in enumerate(np.array_split(np.arange(w), n)):
        vals = obstacle[:, cols]
        vals = vals[np.isfinite(vals)]
        zc = float(np.percentile(vals, 25)) if vals.size > max(3, obstacle[:, cols].size // 20) else MAX_M * 10
        xn = (cols.mean() + 0.5) / w * 2 - 1
        dist[i] = min(MAX_M * 10, zc * math.sqrt(1 + (xn * tx) ** 2))
        bearing[i] = math.degrees(math.atan(xn * tx))
    return dist, bearing


class Surroundings:
    """A short memory of obstacles all around, from readings taken while looking in different
    directions. The heading is exact (every turn goes through our own mouse input); the position
    is dead reckoning from the movement keys, good for the few seconds a reading is kept."""

    def __init__(self):
        from collections import deque

        self.rays: deque = deque(maxlen=COLUMNS * 60)  # (t, x, y, heading, dist)
        self.x = self.y = 0.0
        self._t = None

    def move(self, now: float, yaw: float, keys: set[str], crouched: bool, blocked: bool) -> None:
        import math

        dt = 0.0 if self._t is None else min(0.5, now - self._t)
        self._t = now
        if blocked or not keys:
            return
        fwd = ("w" in keys) - ("s" in keys)
        side = ("d" in keys) - ("a" in keys)
        if not fwd and not side:
            return
        speed = WALK_MPS * (CROUCH_FACTOR if crouched else 1.0) * dt / math.hypot(fwd, side)
        h = math.radians(yaw)
        self.x += speed * (fwd * math.sin(h) + side * math.cos(h))
        self.y += speed * (fwd * math.cos(h) - side * math.sin(h))

    def add(self, now: float, yaw: float, dists, bearings) -> None:
        for dist, b in zip(dists, bearings):
            self.rays.append((now, self.x, self.y, yaw + float(b), float(dist)))

    def around(self, now: float, yaw: float) -> list[tuple[str, float | None, float]]:
        """For 8 directions relative to the view: (name, distance in metres or None for unknown,
        age of the reading in seconds). A distance of MAX_M or more means open."""
        import math

        per_bin: list[list[tuple[float, float]]] = [[] for _ in AROUND_NAMES]
        newest = [-1.0] * len(AROUND_NAMES)
        for t, x0, y0, heading, dist in self.rays:
            if now - t > MEMORY_S:
                continue
            r = min(dist, MAX_M)
            hx = x0 + r * math.sin(math.radians(heading)) - self.x
            hy = y0 + r * math.cos(math.radians(heading)) - self.y
            rel = (math.degrees(math.atan2(hx, hy)) - yaw + 180) % 360 - 180
            i = round(rel / 45) % len(AROUND_NAMES)
            d = math.hypot(hx, hy) if dist < MAX_M else MAX_M
            per_bin[i].append((t, d))
            newest[i] = max(newest[i], t)
        out = []
        for i, name in enumerate(AROUND_NAMES):
            recent = [d for t, d in per_bin[i] if t >= newest[i] - 0.5]
            out.append((name, min(recent) if recent else None, now - newest[i] if recent else 0.0))
        return out


def model_path() -> Path:
    from .soundlib import data_dir

    d = data_dir() / "models" / "depth-anything-v2-small"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "model_fp16.onnx"
    if not p.exists():
        log.info("Downloading the depth model (50 MB) ...")
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(p)
    return p


# --- the worker process --------------------------------------------------------------------
def worker() -> None:
    """stdin: RGB frames of W x H (uint8). stdout: float16 depth at half resolution."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model_path()), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    half = "float16" in sess.get_inputs()[0].type
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(b"R")  # ready
    out.flush()
    while frame := inp.read(W * H * 3):
        if len(frame) < W * H * 3:
            break
        x = np.frombuffer(frame, np.uint8).reshape(H, W, 3).transpose(2, 0, 1).astype(np.float32) / 255
        x = ((x - mean) / std)[None]
        d = sess.run(None, {name: x.astype(np.float16) if half else x})[0][0]
        out.write(d[::OUT_DS, ::OUT_DS].astype(np.float16).tobytes())
        out.flush()


# --- the daemon side -----------------------------------------------------------------------
def horizon(pitch: float, fov_43: float) -> float:
    """Where the horizon is in the image (0 top .. 1 bottom) when looking `pitch` degrees up."""
    import math

    tan_half_v = math.tan(math.radians(fov_43) / 2) * 0.75
    return 0.5 + math.tan(math.radians(pitch)) / (2 * tan_half_v)


def sectors(depth: np.ndarray, n: int = 5, horizon_at: float = 0.5) -> list[float]:
    """How close things are around eye level in n directions across the view (higher = closer).
    The band follows the horizon, so looking up or down still measures what's in your way."""
    h = depth.shape[0]
    centre = min(max(horizon_at, 0.2), 0.75)
    top, bottom = centre - (0.5 - BAND[0]), centre + (BAND[1] - 0.5)
    band = depth[max(0, int(h * top)):max(1, int(h * bottom))]
    return [float(np.percentile(c, 70)) for c in np.array_split(band, n, axis=1)]


def label(closeness: float) -> str:
    return "WALL" if closeness >= WALL else "near" if closeness >= NEAR else "open"


class DepthSense:
    """A reading of free space ahead, kept fresh only while somebody asks for it (a walk without the
    map): the model costs more than a core, which the game needs."""

    def __init__(self, game, rate_hz: float = 8.0):  # inference (~140 ms on a CPU) caps it near 7/s
        self.game = game
        self.period = 1 / rate_hz
        self.space: list[float] | None = None   # closeness per sector
        self.t = 0.0
        self.frame_t = 0.0                      # when the frame behind the reading was taken
        self.proc: subprocess.Popen | None = None
        self.available = True
        self.cal = DEFAULT_CAL                  # raw depth -> metres, refitted on the floor
        self.cal_ok = False                     # whether the newest frame gave its own fit
        self.dists: np.ndarray | None = None    # metres per column across the view
        self.memory = Surroundings()
        self.wanted = 0.0                       # when columns() was last asked for

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="depth").start()

    def _spawn(self) -> bool:
        try:
            model_path()
            self.proc = subprocess.Popen([sys.executable, "-m", "gmod_agent.depth"], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            if self.proc.stdout.read(1) != b"R":
                raise RuntimeError("depth worker failed to start")
            return True
        except Exception as exc:
            log.warning("depth sensing unavailable: %s", exc)
            self.available = False
            if self.proc:
                self.proc.kill()
            return False

    def _loop(self) -> None:
        from PIL import Image

        n_out = (H // OUT_DS + H % OUT_DS) * (W // OUT_DS + W % OUT_DS)
        while self.available:
            if not self.game.playing() or time.monotonic() - self.wanted > 2.0:
                time.sleep(0.2)
                continue
            if self.proc is None or self.proc.poll() is not None:
                if not self._spawn():
                    return
            t0 = time.monotonic()
            g = self.game
            pitch, yaw = g.input.pitch, float(getattr(g.input, "yaw", 0.0))
            try:
                frame = g.capture.frame(timeout=0.3).resize((W, H), Image.BILINEAR)
                self.proc.stdin.write(frame.tobytes())
                data = self.proc.stdout.read(n_out * 2)
                d = np.frombuffer(data, np.float16).astype(np.float32).reshape(-(-H // OUT_DS), -(-W // OUT_DS))
                self._update(d, pitch, yaw, t0)
            except Exception as exc:
                log.warning("depth reading failed: %s", exc)
                if self.proc:
                    self.proc.kill()
                self.proc = None
                time.sleep(1)
                continue
            brain = getattr(self.game, "brain", None)
            moving = brain is not None and any(i.live and i.kind == "move" for i in list(brain.intents.values()))
            period = 0.0 if moving else self.period   # as fast as it goes while a route is driven
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _update(self, d: np.ndarray, pitch: float, yaw: float, t0: float) -> None:
        """One depth map: calibrate it on the floor, measure obstacles in metres, remember them."""
        g = self.game
        held = getattr(g.input, "held", set())
        try:
            crouched = g.input.code("ctrl") in held
        except ValueError:
            crouched = False
        eye = CROUCH_EYE_M if crouched else EYE_M
        fit = calibrate(d, pitch, g.fov, eye)
        self.cal_ok = fit is not None
        if fit is not None:  # smooth a little: single frames can be off
            self.cal = fit if self.cal == DEFAULT_CAL else tuple(0.6 * f + 0.4 * c for f, c in zip(fit, self.cal))
        dists, bearings = column_distances(metric(d, *self.cal), pitch, g.fov, eye)
        self.dists, self.bearings = dists, bearings
        # five sectors of closeness, as the rest of the code reads them (CLOSENESS_M / metres)
        self.space = [CLOSENESS_M / max(0.05, float(part.min())) for part in np.array_split(dists, 5)]
        body = getattr(g, "body", None)
        keys = set(body.walking()) if body else set()
        blocked = bool(body and getattr(body, "_still_since", None))
        self.memory.move(t0, yaw, keys, crouched, blocked)
        self.memory.add(t0, yaw, dists, bearings)
        self.t, self.frame_t = time.monotonic(), t0

    def columns(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        """For the navigator: closeness (CLOSENESS_M / metres, so NEAR and WALL hold) in the
        columns across the view, each column's yaw, and when the frame was taken."""
        self.wanted = time.monotonic()
        if getattr(self, "dists", None) is None or time.monotonic() - self.t > 1.0:
            return None
        return CLOSENESS_M / np.maximum(self.dists, 0.05), np.asarray(self.bearings, float), self.frame_t

    def fresh(self) -> list[float] | None:
        return self.space if self.space and time.monotonic() - self.t < 1.0 else None

    def around(self) -> list[tuple[str, float | None, float]] | None:
        """Obstacles in 8 directions around you (see Surroundings.around), or None when stale."""
        if not self.fresh():
            return None
        return self.memory.around(time.monotonic(), float(getattr(self.game.input, "yaw", 0.0)))

    def text(self) -> str:
        around = self.around()
        if not around:
            return ""
        return "space: " + " | ".join(describe(name, dist, age) for name, dist, age in around)

    def stop(self) -> None:
        self.available = False
        if self.proc:
            self.proc.kill()


NEAR_M, WALL_M = CLOSENESS_M / NEAR, CLOSENESS_M / WALL


def describe(name: str, dist: float | None, age: float) -> str:
    """'ahead 1.1m WALL', 'left open', 'behind ?' (unknown), with the age of old readings."""
    if dist is None:
        return f"{name} ?"
    if dist >= MAX_M:
        txt = f"{name} open"
    else:
        txt = f"{name} {dist:.1f}m" + (" WALL" if dist < WALL_M else " near" if dist < NEAR_M else "")
    return txt + (f" ({age:.0f}s ago)" if age >= 1.5 else "")


if __name__ == "__main__":
    worker()

