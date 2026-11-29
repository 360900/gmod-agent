"""Following one player on the screen from frame to frame, between the detector's looks.

The detector says who is where a few times a second; a lock on someone needs their box in every
frame. VitTrack (OpenCV Zoo, Apache-2.0, 0.7 MB, about 1.5 ms a frame on one core) is shown the
player once (a box from the detector) and finds that patch again in the next frame, in a window
four times the box around where they were. A fast turn of our own carries them out of that
window, so the caller says how far the turn moved the picture and the window goes there first.
It only bridges: every look of the detector shows it the player anew, so it never drifts for long.

A port of OpenCV's TrackerVit (modules/video/src/tracking/tracker_vit.cpp) to numpy and
onnxruntime.
"""

from __future__ import annotations

import hashlib
import logging
import math
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

URL = ("https://huggingface.co/opencv/object_tracking_vittrack/resolve/868e4c941984c6363594ec34ee1c3ba0b75378a3/"
       "object_tracking_vittrack_2023sep.onnx")
SHA256 = "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"
MIN_SCORE = 0.2            # below it the patch isn't there any more
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
HANN = np.outer(*[0.5 * (1 - np.cos(2 * np.pi / 17 * np.arange(1, 17)))] * 2).astype(np.float32)

_session = None


def session():
    """The model, loaded once (downloaded on first use)."""
    global _session
    if _session is None:
        import onnxruntime as ort

        from .winutil import data_dir

        p = data_dir() / "models" / "vittrack" / "vittrack.onnx"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading the follower (1 MB) ...")
            with urllib.request.urlopen(URL, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != SHA256:
                raise RuntimeError("follower download is corrupt")
            p.write_bytes(data)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        _session = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    return _session


def _resize(a: np.ndarray, n: int) -> np.ndarray:
    """Bilinear, as cv::resize does it: H x W x 3 -> n x n x 3."""
    def idx(m):
        f = np.clip((np.arange(n) + 0.5) * m / n - 0.5, 0, m - 1)
        i = np.minimum(f.astype(int), max(m - 2, 0))
        return i, np.minimum(i + 1, m - 1), (f - i).astype(np.float32)

    y0, y1, fy = idx(a.shape[0])
    x0, x1, fx = idx(a.shape[1])
    a = a.astype(np.float32)
    top = a[y0][:, x0] * (1 - fx)[None, :, None] + a[y0][:, x1] * fx[None, :, None]
    bot = a[y1][:, x0] * (1 - fx)[None, :, None] + a[y1][:, x1] * fx[None, :, None]
    return top * (1 - fy)[:, None, None] + bot * fy[:, None, None]


def _crop(img: np.ndarray, box, factor: float, n: int):
    """The square of side sqrt(w h) * factor around a box (x, y, w, h), black beyond the image,
    as the model wants it; and that side."""
    x, y, w, h = box
    s = math.ceil(math.sqrt(w * h) * factor)
    x1, y1 = x + int((w - s) / 2), y + int((h - s) / 2)
    H, W = img.shape[:2]
    out = np.zeros((s, s, 3), img.dtype)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x1 + s, W), min(y1 + s, H)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return ((_resize(out, n) - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32), s


class Follower:
    """One player, from the box the detector gave them in `img` (H x W x 3, RGB)."""

    def __init__(self, img: np.ndarray, box, t: float):
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        self.box = (x1, y1, max(2, x2 - x1), max(2, y2 - y1))
        self.template, _ = _crop(img, self.box, 2, 128)
        self.t = self.shown = t        # the frame it last saw; the frame it was last shown the player

    def update(self, img: np.ndarray, t: float, shift=(0.0, 0.0)):
        """Their box (x1, y1, x2, y2, score) in the next frame, or None when they aren't found.
        `shift`: how far (x, y pixels) our own turn since the last frame moved them."""
        bx, by, bw, bh = self.box
        bx, by = bx + int(round(shift[0])), by + int(round(shift[1]))
        self.t = t
        search, s = _crop(img, (bx, by, bw, bh), 4, 256)
        conf, size, off = session().run(["output1", "output2", "output3"], {"template": self.template, "search": search})
        conf = conf.reshape(16, 16) * HANN
        r, c = np.unravel_index(conf.argmax(), conf.shape)
        score = float(conf[r, c])
        if score < MIN_SCORE:
            self.box = (bx, by, bw, bh)
            return None
        cx, cy = (c + off[0, 0, r, c]) / 16, (r + off[0, 1, r, c]) / 16
        w, h = float(size[0, 0, r, c]), float(size[0, 1, r, c])
        nx, ny = math.floor((cx - w / 2) * s + bx + int((bw - s) / 2)), math.floor((cy - h / 2) * s + by + int((bh - s) / 2))
        H, W = img.shape[:2]
        x1, y1 = min(max(0, nx), W - 10), min(max(0, ny), H - 10)             # kept inside the picture, 10 px at least
        x2, y2 = min(max(10, nx + math.floor(w * s)), W), min(max(10, ny + math.floor(h * s)), H)
        self.box = (x1, y1, max(10, x2 - x1), max(10, y2 - y1))
        return float(x1), float(y1), float(x1 + self.box[2]), float(y1 + self.box[3]), score
