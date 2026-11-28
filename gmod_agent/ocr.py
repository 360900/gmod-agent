"""Reading short lines of game text: the name under the crosshair, voice chat names, the feed.

PP-OCRv6 small text recognition (PaddlePaddle, Apache-2.0), run on onnxruntime on the CPU with
two threads: about 8 ms for a name, no other dependency. Only recognition: we know where the
text is. It read every real crop from the game exactly in tests (kill feed lines, a voice chat
name over a busy panel, the round timer); on small aliased text it gets about three names in
four exactly, so matches are fuzzy (`name_distance` forgives the usual l/I/1, O/0 confusions)
and a reading only counts once a few frames agree.

The model downloads once (21 MB, pinned revision, checked by SHA-256) into the models folder.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

REPO = "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/"
FILES = {
    "inference.onnx": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    "inference.yml": "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
}
HEIGHT = 48          # the model's input height


def model_dir() -> Path:
    from .winutil import data_dir

    d = data_dir() / "models" / "pp-ocrv6-small-rec"
    d.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        p = d / name
        if p.exists():
            continue
        log.info("Downloading the text reader (%s) ...", name)
        tmp = p.with_suffix(".part")
        h = hashlib.sha256()
        with urllib.request.urlopen(REPO + name, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
        if h.hexdigest() != sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"text reader download {name} is corrupt")
        tmp.rename(p)
    return d


def read_dict(yml: Path) -> list[str]:
    """The CTC character list from the model's inference.yml (PostProcess.character_dict), read
    without a YAML library: one `- item` per line, quoted where YAML needs it."""
    chars, inside = [], False
    for line in yml.read_text(encoding="utf-8").splitlines():
        if line.strip() == "character_dict:":
            inside = True
            continue
        if not inside:
            continue
        stripped = line.lstrip()
        if not stripped.startswith("- "):
            if stripped and not stripped.startswith("-"):
                break   # the next key: the list is over
            continue
        item = stripped[2:]
        if len(item) >= 2 and item[0] == item[-1] == "'":
            item = item[1:-1].replace("''", "'")
        elif len(item) >= 2 and item[0] == item[-1] == '"':
            item = item[1:-1].encode("utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8") \
                if "\\" in item else item[1:-1]
        chars.append(item)
    return chars


class TextReader:
    def __init__(self, threads: int = 2):
        import onnxruntime as ort

        d = model_dir()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3   # the export logs harmless warnings about unused initializers
        self.sess = ort.InferenceSession(str(d / "inference.onnx"), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.chars = np.array(["", *read_dict(d / "inference.yml"), " "], dtype=object)  # 0 = CTC blank
        self._lock = threading.Lock()
        from PIL import Image

        self.read(Image.new("RGB", (96, 24)))   # warm up: the first run allocates

    def read(self, crop) -> tuple[str, float]:
        """A crop tight around one line of text (PIL image) -> (text, confidence 0..1)."""
        from PIL import Image

        img = crop.convert("RGB")
        w = max(8, math.ceil(img.width * HEIGHT / max(1, img.height)))
        x = np.asarray(img.resize((w, HEIGHT), Image.BILINEAR), np.float32)[:, :, ::-1]   # BGR
        x = (x * (1 / 127.5) - 1.0).transpose(2, 0, 1)[None]
        with self._lock:
            p = self.sess.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]
        idx = p.argmax(1)
        keep = idx != 0
        keep[1:] &= idx[1:] != idx[:-1]   # CTC: drop blanks and repeats
        if not keep.any():
            return "", 0.0
        return "".join(self.chars[idx[keep]]), float(p.max(1)[keep].mean())


class NameReader:
    """The name TTT prints under the crosshair for the player you aim at, as text."""

    def __init__(self):
        self.reader = TextReader()
        self._cache: tuple[bytes, str] | None = None

    def read_name(self, frame) -> str:
        """The name line under the crosshair, or "" when none shows or it reads unsure."""
        box = name_box(frame)
        if box is None:
            return ""
        crop = frame.crop(box)
        key = crop.convert("L").resize((64, 8)).tobytes()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        text, conf = self.reader.read(crop)
        text = text.strip()
        name = text if conf >= 0.9 and len(text) >= 3 else ""
        self._cache = (key, name)
        return name


def name_box(frame) -> tuple[int, int, int, int] | None:
    """Where the name line is: bright letters with their dark shadow below the crosshair
    (track.name_mask), padded a little."""
    W, H = frame.size
    x0, y0 = W // 2 - 260, H // 2 + 24
    a = np.asarray(frame.crop((x0, y0, x0 + 520, y0 + 70)), np.int16).max(-1)
    m = (a[:-1, :-1] > 170) & (a[1:, 1:] < 60)
    rows = np.nonzero(m.sum(1) >= 1)[0]
    if len(rows) == 0:
        return None
    runs: list[list[int]] = []
    for r in rows:
        if runs and r <= runs[-1][1] + 3:
            runs[-1][1] = r
        else:
            runs.append([r, r])
    line = next(((s, e) for s, e in runs if e - s >= 5), None)
    if line is None:
        return None
    cols = np.nonzero(m[line[0]:line[1] + 1].any(0))[0]
    if len(cols) == 0:
        return None
    pad = 4
    return (x0 + int(cols[0]) - pad, y0 + line[0] - pad, x0 + int(cols[-1]) + 2 + pad, y0 + line[1] + 2 + pad)


VOICE_X0, VOICE_X1 = 28, 228   # TTT's voice panels, top left (fixed pixel size, not scaled)
VOICE_Y0, VOICE_ROW, VOICE_H = 27, 44, 40
NAME_X0 = 86                    # the name starts right of the avatar


def voice_names(frame, reader: TextReader, rows: int = 5) -> list[str]:
    """Names on the voice chat panels at the top left: who is talking right now, one row per
    talking player."""
    names = []
    for k in range(rows):
        y = VOICE_Y0 + k * VOICE_ROW
        a = np.asarray(frame.crop((VOICE_X0, y, VOICE_X1, y + VOICE_H)).convert("L"), np.float32)
        # a panel is a box: a straight bright edge along its top and bottom rows
        if min((a[0:3].min(0) > 90).mean(), (a[-4:].min(0) > 90).mean()) < 0.8:
            break                 # no panel here, and none below
        # the name's line inside the panel: fixed geometry (textured panels defeat edge finding)
        text, conf = reader.read(frame.crop((NAME_X0 + 2, y + 6, VOICE_X1 - 6, y + 31)))
        text = text.strip()
        if conf < 0.85 or len(text) < 2:
            break
        names.append(text)
    return names


# matching names -----------------------------------------------------------------------------------
_CONFUSED = [set("lI1|i!"), set("O0oQD"), set("5S"), set("8B"), set("2Z"), set("_ -")]


def _cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a.lower() == b.lower():
        return 0.3
    return 0.3 if any(a in g and b in g for g in _CONFUSED) else 1.0


def name_distance(a: str, b: str) -> float:
    """Edit distance per character, where look-alike characters (l/I/1, O/0, case, _/space)
    cost 0.3: how far a reading is from a name, 0 = the same."""
    if not a or not b:
        return 1.0
    prev = [j * 1.0 for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [i * 1.0]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + _cost(ca, cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def same_player(read: str, name: str) -> bool:
    return name_distance(read, name) <= 0.15
