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


class SoundModel:
    def __init__(self, path: Path, meta: dict):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.labels: list[str] = meta["labels"]
        self.meta = meta

    @classmethod
    def load(cls) -> SoundModel | None:
        d = data_dir()
        model, meta = d / MODEL_FILE, d / META_FILE
        if not (model.exists() and meta.exists()):
            return None
        try:
            return cls(model, json.loads(meta.read_text()))
        except Exception as exc:  # broken file or onnxruntime missing
            log.warning("sound model unavailable: %s", exc)
            return None

    def classify(self, wave16k: np.ndarray, top: int = 3) -> list[tuple[str, float]]:
        """Every sound the model hears in this audio, most likely first (multi-label: a gunshot
        and footsteps at once give both). Empty when nothing is recognized."""
        x = features(wave16k)[None, None]
        logits = self.session.run(None, {"mel": x})[0][0]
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
