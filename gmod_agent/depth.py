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
SECTOR_NAMES = ("far left", "left", "ahead", "right", "far right")
# Depth Anything gives relative inverse depth (bigger = closer), roughly 0..4 on game scenes.
NEAR, WALL = 1.6, 2.4                 # tuned on game frames
BAND = (0.30, 0.62)                   # rows around eye level: above the floor and the weapon in hand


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
    """Keeps a fresh reading of free space while a model plays."""

    def __init__(self, game, rate_hz: float = 5.0):
        self.game = game
        self.period = 1 / rate_hz
        self.space: list[float] | None = None   # closeness per sector
        self.t = 0.0
        self.frame_t = 0.0                      # when the frame behind the reading was taken
        self.proc: subprocess.Popen | None = None
        self.available = True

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
            if not self.game.model_playing():
                time.sleep(0.5)
                continue
            if self.proc is None or self.proc.poll() is not None:
                if not self._spawn():
                    return
            t0 = time.monotonic()
            try:
                frame = self.game.capture.frame(timeout=0.3).resize((W, H), Image.BILINEAR)
                self.proc.stdin.write(frame.tobytes())
                data = self.proc.stdout.read(n_out * 2)
                d = np.frombuffer(data, np.float16).astype(np.float32).reshape(-(-H // OUT_DS), -(-W // OUT_DS))
                self.space = sectors(d, horizon_at=horizon(self.game.input.pitch, self.game.fov))
                self.t, self.frame_t = time.monotonic(), t0
            except Exception as exc:
                log.warning("depth reading failed: %s", exc)
                if self.proc:
                    self.proc.kill()
                self.proc = None
                time.sleep(1)
                continue
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    def fresh(self) -> list[float] | None:
        return self.space if self.space and time.monotonic() - self.t < 1.0 else None

    def text(self) -> str:
        s = self.fresh()
        if not s:
            return ""
        return "space: " + ", ".join(f"{name} {label(c)}" for name, c in zip(SECTOR_NAMES, s))

    def stop(self) -> None:
        self.available = False
        if self.proc:
            self.proc.kill()


if __name__ == "__main__":
    worker()

