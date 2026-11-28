"""Seeing players: a small person detector and the name TTT prints under the crosshair.

The detector (YOLOX-Tiny, Apache-2.0) runs on the CPU in its own process, away from the GPU the
game renders on; perceive.py feeds its boxes to the world model, which turns them into players
with world positions and identities. Aiming and firing at them are intents (brain.py: `look`
and `fire`), guarded every tick by who is under the crosshair: TTT prints the name of the player
you aim at below the crosshair, and name_mask/same_name tell when that name changes.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
SIZE = 416                 # detector input (square)
MIN_SCORE = 0.3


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


def natural_ms(degrees: float) -> float:
    """Small corrections are instant; bigger flicks take a few frames."""
    return 0.0 if degrees < 3 else min(250.0, degrees * 4)


if __name__ == "__main__":
    worker()
