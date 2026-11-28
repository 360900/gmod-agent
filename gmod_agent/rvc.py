"""Optional voice conversion of the text-to-speech output through a local Applio install
(RVC). The conversion runs in Applio's own Python as a long-lived worker (rvc_worker.py), so
its GPU stack and models stay separate from ours.

Lines are padded to whole seconds before conversion: GPU kernels are compiled once per input
length (slow on AMD), so a handful of lengths warmed up at start keeps every line fast.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WARM_SECONDS = range(1, 9)  # padded lengths compiled ahead of time


def applio_dir() -> Path | None:
    for cand in (os.environ.get("APPLIO_DIR"), os.path.join(os.environ.get("LOCALAPPDATA", ""), "Applio")):
        if cand and (Path(cand) / "data" / "runtime" / ".venv").is_dir():
            return Path(cand)
    return None


def resolve_model(spec: str, root: Path) -> tuple[Path, Path | None]:
    """A model given as a path to a .pth, or a name under Applio's logs folder (for training
    runs, the checkpoint with the most epochs). Returns (pth, index or None)."""
    p = Path(spec)
    logs = root / "data" / "runtime" / "logs"
    if p.suffix == ".pth" and p.is_file():
        pth = p
    else:
        folder = logs / spec
        if not folder.is_dir():
            names = sorted(d.name for d in logs.iterdir() if d.is_dir() and list(d.glob("*.pth")))
            raise ValueError(f"no Applio model {spec!r}; installed: {', '.join(names)}")
        pths = [f for f in folder.glob("*.pth") if not f.name.startswith(("D_", "G_"))]
        if not pths:
            raise ValueError(f"{folder} has no voice model (.pth)")

        def epochs(f: Path) -> int:
            m = __import__("re").search(r"_(\d+)e_", f.name)
            return int(m.group(1)) if m else 0

        pth = max(pths, key=lambda f: (epochs(f), f.stat().st_mtime))
    name = pth.parent.name.lower()
    indexes = [f for f in pth.parent.glob("*.index")] or [
        f for f in logs.glob("*/*.index") if name in f.parent.name.lower() or name in f.name.lower()]
    return pth, (indexes[0] if indexes else None)


def _write_wav(path: str, samples: np.ndarray, rate: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        data = w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(data, np.int16).astype(np.float32) / 32768
    elif width == 4:
        x = np.frombuffer(data, np.int32).astype(np.float32) / 2**31
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


class Converter:
    def __init__(self, model: str, pitch: int = 0):
        root = applio_dir()
        if root is None:
            raise RuntimeError("Applio not found (set APPLIO_DIR to its install folder)")
        self.pth, self.index = resolve_model(model, root)
        self.pitch = pitch
        self.ready = False
        self.why_not = "starting"
        self._lock = threading.Lock()
        self._tmp = Path(tempfile.mkdtemp(prefix="gmod-agent-rvc-"))
        cmd = [str(root / "data/runtime/.venv/Scripts/python.exe"), str(Path(__file__).with_name("rvc_worker.py")),
               str(root / "app/backend/applio"), str(root / "data/runtime"), str(self.pth)]
        if self.index:
            cmd.append(str(self.index))
        log.info("Voice conversion: %s%s (loading, ~1 min)", self.pth.name,
                 f" + {self.index.name}" if self.index else "")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(self._tmp / "worker.log", "w", encoding="utf-8", errors="replace"),
                                     text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._start, daemon=True, name="rvc-start").start()

    def _ask(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"voice conversion worker exited (log: {self._tmp / 'worker.log'})")
        return json.loads(line)

    def _start(self) -> None:
        try:
            first = json.loads(self.proc.stdout.readline() or '{"ready": false, "error": "worker exited"}')
            if not first.get("ready"):
                self.why_not = first.get("error", "failed")
                log.warning("Voice conversion unavailable: %s", self.why_not)
                return
            rate = 24000
            for secs in WARM_SECONDS:  # compile the GPU kernels for each padded length
                t = np.arange(secs * rate) / rate
                tone = 0.2 * np.sin(2 * np.pi * (120 + 30 * np.sin(t * 3)) * t)
                self._convert_raw(tone.astype(np.float32), rate)
            self.ready = True
            self.why_not = ""
            log.info("Voice conversion ready: %s", self.pth.parent.name)
        except Exception as exc:
            self.why_not = str(exc)
            log.exception("voice conversion start failed")

    def _convert_raw(self, samples: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        with self._lock:
            src, dst = str(self._tmp / "in.wav"), str(self._tmp / "out.wav")
            _write_wav(src, samples, rate)
            res = self._ask({"in": src, "out": dst, "pitch": self.pitch})
            if not res.get("ok"):
                raise RuntimeError(res.get("error", "conversion failed"))
            return _read_wav(dst)

    def convert(self, samples: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        """Convert a line; pads to whole seconds and trims the result back."""
        n = len(samples)
        padded_len = int(math.ceil(n / rate)) * rate
        padded = np.concatenate([samples, np.zeros(padded_len - n, np.float32)])
        out, out_rate = self._convert_raw(padded, rate)
        keep = min(len(out), int(round(n * out_rate / rate)) + out_rate // 20)
        return out[:keep], out_rate

    def stop(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(3)
        except Exception:
            self.proc.kill()
