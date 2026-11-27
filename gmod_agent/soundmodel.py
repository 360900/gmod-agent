"""A small neural network that recognizes game sounds, trained on the game's own sound files.

Training (`gmod-agent train-sounds`, see train_sounds.py) runs on a GPU when there is one and
exports the network to ONNX; playing only needs this module, numpy and onnxruntime, on the CPU.
Features are computed here in numpy and identically on the GPU in training.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .soundlib import data_dir

log = logging.getLogger(__name__)

RATE = 16000
N_FFT, HOP = 512, 160
N_MELS = 64
FMIN, FMAX = 60.0, 7800.0
SECONDS = 1.0
SAMPLES = int(RATE * SECONDS)
FRAMES = 1 + (SAMPLES - N_FFT) // HOP           # 97
FLOOR = -8.0                                     # log10 units below the clip's peak (80 dB)
MODEL_FILE = "soundmodel.onnx"
META_FILE = "soundmodel.json"


def mel_filters() -> np.ndarray:
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    hz = mel_to_hz(np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / RATE)
    fb = np.zeros((N_MELS, len(bins)), np.float32)
    for i in range(N_MELS):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None)
    return fb


MEL = mel_filters()
WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def fit_length(wave: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, np.float32)[:SAMPLES]
    return np.pad(wave, (0, SAMPLES - len(wave))) if len(wave) < SAMPLES else wave


def features(wave: np.ndarray) -> np.ndarray:
    """(N_MELS, FRAMES) log-mel, relative to its own peak (so volume doesn't matter)."""
    wave = fit_length(wave)
    frames = np.lib.stride_tricks.sliding_window_view(wave, N_FFT)[::HOP][:FRAMES] * WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = np.log10(power @ MEL.T + 1e-10).T
    mel = np.maximum(mel - mel.max(), FLOOR)
    return (mel / 4.0 + 1.0).astype(np.float32)     # roughly -1..1


WEIGHTS_FILE = "soundmodel.npz"


def convert_onnx(onnx_path: Path, out_path: Path) -> None:
    """Pull the trained weights out of the ONNX export (batch norm is already folded into the
    convolutions there) into a numpy file, so playing needs no ONNX runtime."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    convs = []
    for node in m.graph.node:
        if node.op_type == "Conv":
            w, b = (init[n] for n in node.input[1:3])
            convs.append((w, b))
    pools_after = []  # indices of convs followed by a max-pool
    conv_i = -1
    for node in m.graph.node:
        if node.op_type == "Conv":
            conv_i += 1
        elif node.op_type == "MaxPool":
            pools_after.append(conv_i)
    arrays = {f"w{i}": w for i, (w, _) in enumerate(convs)} | {f"b{i}": b for i, (_, b) in enumerate(convs)}
    np.savez(out_path, head_w=init["head.1.weight"], head_b=init["head.1.bias"],
             pools=np.array(pools_after), n=np.array(len(convs)), **arrays)


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Same-padded 3x3 convolution of x (C, H, W) as one matrix product."""
    c, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))   # (C, H, W, 3, 3)
    cols = cols.transpose(1, 2, 0, 3, 4).reshape(h * wd, c * 9)
    out = cols @ w.reshape(w.shape[0], -1).T + b                               # (H*W, Cout)
    return out.T.reshape(w.shape[0], h, wd)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    x = x[:, : h // 2 * 2, : w // 2 * 2]
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


class SoundModel:
    """The trained network, run in numpy (a few ms per sound on the CPU)."""

    def __init__(self, weights: dict, meta: dict):
        self.n = int(weights["n"])
        self.convs = [(weights[f"w{i}"].astype(np.float32), weights[f"b{i}"].astype(np.float32)) for i in range(self.n)]
        self.pools = set(int(i) for i in weights["pools"])
        self.head_w = weights["head_w"].astype(np.float32)
        self.head_b = weights["head_b"].astype(np.float32)
        self.labels: list[str] = meta["labels"]
        self.meta = meta

    @classmethod
    def load(cls) -> SoundModel | None:
        d = data_dir()
        weights, meta = d / WEIGHTS_FILE, d / META_FILE
        if not meta.exists():
            return None
        try:
            if not weights.exists() and (d / MODEL_FILE).exists():
                convert_onnx(d / MODEL_FILE, weights)
            with np.load(weights) as z:
                return cls(dict(z), json.loads(meta.read_text()))
        except Exception as exc:  # missing or broken files
            log.warning("sound model unavailable: %s", exc)
            return None

    def logits(self, mel: np.ndarray) -> np.ndarray:
        x = mel[None]                                   # (1, N_MELS, FRAMES)
        for i, (w, b) in enumerate(self.convs):
            x = np.maximum(_conv3x3(x, w, b), 0)
            if i in self.pools:
                x = _maxpool2(x)
        h = x.mean(axis=1)                              # over frequency -> (C, T)
        h = np.concatenate([h.mean(axis=1), h.max(axis=1)])
        return self.head_w @ h + self.head_b

    def classify(self, wave16k: np.ndarray, top: int = 3) -> list[tuple[str, float]]:
        """Every sound the model hears in this audio, most likely first (multi-label: a gunshot
        and footsteps at once give both). Empty when nothing is recognized."""
        wave16k = np.asarray(wave16k, np.float32)
        if not len(wave16k) or np.abs(wave16k).max() < 1e-4:   # silence: nothing to recognize
            return []
        logits = self.logits(features(wave16k))
        if self.meta.get("multilabel"):
            p = 1 / (1 + np.exp(-logits))
            threshold = self.meta.get("threshold", 0.4)
        else:
            p = np.exp(logits - logits.max())
            p /= p.sum()
            threshold = 0.35
        found = [(self.labels[i], float(p[i])) for i in np.argsort(-p) if p[i] >= threshold]
        # "gunshot" plus "gunshot: Deagle" is one sound: keep the specific label, with the
        # general one's confidence (it is the more reliable of the two)
        out: list[tuple[str, float]] = []
        for name, prob in found:
            if ":" in name:
                general = name.split(":")[0]
                prob = max(prob, next((q for n, q in found if n == general), 0.0))
                out = [(n, q) for n, q in out if n != general]
            elif any(n.startswith(name + ":") for n, _ in out + found):
                continue
            if not any(n == name for n, _ in out):
                out.append((name, prob))
        out.sort(key=lambda kv: -kv[1])
        return [(n, round(q, 3)) for n, q in out[:top]]
