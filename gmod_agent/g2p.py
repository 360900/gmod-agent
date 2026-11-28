"""Pronouncing words no dictionary has, like player names ("Pumbelel", "Destroier").

The letter-to-sound network of g2p_en (Kyubyong Park and Jongseok Kim, Apache-2.0,
https://github.com/Kyubyong/g2p), trained on the CMU pronouncing dictionary, names included. Only
its weights (3.3 MB, from the official release on PyPI) and this port of its numpy prediction are
used; its other dependencies are not needed. The predicted ARPAbet is turned into the phoneme
symbols Kokoro reads.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WHEEL = ("https://files.pythonhosted.org/packages/d7/d9/b77dc634a7a0c0c97716ba97dd0a28cbfa6267c96f359c4f27ed71cbd284/"
         "g2p_en-2.1.0-py3-none-any.whl")
WHEEL_SHA256 = "2a7aabf1fc7f270fcc3349881407988c9245173c2413debbe5432f4a4f31319f"
WEIGHTS_SHA256 = "b8af35e4596d8dd5836dfd3fe9b2ba4f97b9c311efe8879544cbcfcbd566d8c6"

GRAPHEMES = ["<pad>", "<unk>", "</s>"] + list("abcdefghijklmnopqrstuvwxyz")
PHONEMES = ["<pad>", "<unk>", "<s>", "</s>"] + [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0", "AW1", "AW2",
    "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2",
    "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1",
    "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1",
    "UW2", "V", "W", "Y", "Z", "ZH"]

# ARPAbet -> Kokoro (misaki) symbols, American English
VOWELS = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "ER": "ɜ ɹ",
          "EY": "A", "IH": "ɪ", "IY": "i", "OW": "O", "OY": "Y", "UH": "ʊ", "UW": "u"}
CONSONANTS = {"B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ", "K": "k",
              "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
              "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}


def weights_path() -> Path:
    from .winutil import data_dir

    p = data_dir() / "models" / "g2p_en-checkpoint20.npz"
    if p.exists():
        return p
    log.info("Downloading the letter-to-sound model (3 MB) ...")
    tmp = p.with_suffix(".whl.part")
    p.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(WHEEL, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != WHEEL_SHA256:
        raise RuntimeError("letter-to-sound download is corrupt")
    tmp.write_bytes(data)
    try:
        with zipfile.ZipFile(tmp) as z:
            weights = z.read("g2p_en/checkpoint20.npz")
    finally:
        tmp.unlink(missing_ok=True)
    if hashlib.sha256(weights).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError("letter-to-sound weights are corrupt")
    p.write_bytes(weights)
    return p


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class G2P:
    def __init__(self, path: Path | None = None):
        v = np.load(path or weights_path())
        self.v = {k: v[k] for k in v.files}

    def _cell(self, x, h, pre: str):
        v = self.v
        ih = x @ v[f"{pre}_w_ih"].T + v[f"{pre}_b_ih"]
        hh = h @ v[f"{pre}_w_hh"].T + v[f"{pre}_b_hh"]
        k = ih.shape[-1] * 2 // 3
        r, z = np.split(_sigmoid(ih[:, :k] + hh[:, :k]), 2, -1)
        n = np.tanh(ih[:, k:] + r * hh[:, k:])
        return (1 - z) * n + z * h

    def arpabet(self, word: str) -> list[str]:
        """ARPAbet phonemes for a lowercase word, e.g. "pumbelel" -> P AH1 M B AH0 L EH2 L."""
        v = self.v
        ids = [GRAPHEMES.index(c) if c in GRAPHEMES else 1 for c in word] + [2]
        h = np.zeros((1, v["enc_w_hh"].shape[1]), np.float32)
        for i in ids:
            h = self._cell(v["enc_emb"][[i]], h, "enc")
        dec, out = v["dec_emb"][[2]], []
        for _ in range(30):
            h = self._cell(dec, h, "dec")
            pred = int((h @ v["fc_w"].T + v["fc_b"]).argmax())
            if pred == 3:
                break
            out.append(PHONEMES[pred])
            dec = v["dec_emb"][[pred]]
        return out

    def kokoro(self, word: str) -> str | None:
        """The word in Kokoro's phoneme symbols, stress marks before the stressed vowel."""
        out = []
        for ph in self.arpabet(word.lower()):
            base, stress = ph.rstrip("012"), ph[len(ph.rstrip("012")):]
            if base in VOWELS:
                sym = "ə" if base == "AH" and stress == "0" else "ɚ" if base == "ER" and stress == "0" else VOWELS[base]
                out.append({"1": "ˈ ", "2": "ˌ "}.get(stress, "") + sym)
            elif base in CONSONANTS:
                out.append(CONSONANTS[base])
        return " ".join(out) or None
