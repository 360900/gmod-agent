"""Recognize game sounds by matching them against the game's own sound files.

The game plays a finite set of files (gun shots per weapon, footsteps, pain and death sounds,
C4 beeps, ...), all present on disk: Source/GMod VPK archives, loose folders and the server's
workshop add-ons. Each file gets a label from its path and a fingerprint (the log-mel spectrum
of the first 400 ms after its onset, gain-normalized); a heard sound is labeled by its nearest
fingerprints. This identifies the actual weapon fired, which a generic sound model can't.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RATE = 16000
N_FFT, HOP = 512, 160          # 32 ms window, 10 ms hop
N_MELS, FRAMES = 40, 40        # 40 bands, 400 ms
FMIN, FMAX = 80.0, 7600.0
LIB_VERSION = 9
QUERY_SHIFTS = range(-4, 5)  # frames (10 ms) around the attack tried when matching
FLOOR = float(os.environ.get("GMOD_AGENT_FP_FLOOR", 3.0))  # in log10 units: 3.0 = 30 dB below the peak

# CS:S / HL2 weapon folders -> TTT weapon names
WEAPON_NAMES = {
    "deagle": "Deagle", "m4a1": "M16", "mac10": "MAC10", "glock": "Glock", "fiveseven": "Pistol",
    "scout": "Rifle", "m249": "H.U.G.E-249", "xm1014": "Shotgun", "m3": "Shotgun", "usp": "Silenced Pistol",
    "ump45": "UMP Prototype", "knife": "Knife", "crowbar": "Crowbar", "c4": "C4", "hegrenade": "grenade",
}
NOT_A_SHOT = re.compile(r"clip|reload|draw|deploy|bolt|slide|pump|insert|cock|zoom|empty|pin|bounce|"
                        r"hit|impact|swing|stab|slash|boltpull|magin|magout|clipin|clipout|foley|holster|"
                        r"select|switch|unsil|silencer|cloth|ready|beep|plant|disarm|pickup|equip", re.I)


def categorize(path: str) -> tuple[str, str] | None:
    """(category, detail) for a sound file path relative to sound/, or None to skip it."""
    p = path.lower().replace("\\", "/")
    if not p.endswith((".wav", ".mp3", ".ogg")):
        return None
    parts = p.split("/")
    name = parts[-1]
    if parts[0] == "weapons":
        folder = parts[1] if len(parts) > 2 else ""
        weapon = WEAPON_NAMES.get(folder, folder or "weapon")
        if folder == "c4" or "c4" in name:
            if "beep" in name:
                return "C4 beeping", "C4"
            if "explode" in name:
                return "explosion", "C4"
            return "C4 handling", "C4"
        if "explode" in name or "explosion" in name:
            return "explosion", weapon
        if folder in ("knife",) or "knife" in name:
            return "knife", "Knife"
        if folder in ("crowbar", "iceaxe", "stunstick"):
            return "melee", weapon
        if folder in ("flashbang", "smokegrenade", "hegrenade", "grenade"):
            return "grenade", weapon
        if re.search(r"reload|clip|mag|insert|pump|bolt|slide|cock", name):
            return "reloading", weapon
        if folder == "usp" and "unsil" in name:
            return "gunshot", "USP"
        if NOT_A_SHOT.search(name):
            return None
        return "gunshot", weapon
    if parts[0] == "player":
        if len(parts) > 1 and parts[1] == "footsteps":
            return "footsteps", parts[-1].rstrip("0123456789.wav") or "steps"
        if "death" in name or "pain" in name:
            return "scream", "player"
        if "jump" in name or "land" in name:
            return "jump/land", "player"
        return None
    # The game reuses the same voice files for getting hurt and for dying, so these are one
    # category: someone is screaming.
    if parts[0] == "hostage" and "pain" in p:
        return "scream", "player"
    if parts[0] == "vo" and re.search(r"pain|ow\d|death|die", name):
        return "scream", "player"
    if parts[0] == "physics":
        if "body" in p or "flesh" in p:
            return "body falling", "body"
        if "glass" in p and "break" in name:
            return "glass breaking", "glass"
        if "impact" in name or "break" in name:
            return "impact", parts[1] if len(parts) > 2 else "prop"
        return None
    if parts[0] == "doors":
        return "door", "door"
    if parts[0] == "buttons":
        return "button", "button"
    if parts[0] == "items":
        if "medshot" in name or "medkit" in name or "smallmed" in name:
            return "healing", "health"
        if "ammo" in name or "pickup" in name:
            return "pickup", "item"
        return None
    if parts[0] == "ambient":
        if "explosion" in p:
            return "explosion", "explosion"
        return "ambience", parts[1] if len(parts) > 1 else "ambient"
    if parts[0] == "ttt" or "ttt" in parts[:2]:
        return "ttt sound", name.rsplit(".", 1)[0]
    return None


# --- reading the game's archives ----------------------------------------------------------
def _iter_vpks(root: Path):
    import vpk

    for path in glob.glob(str(root / "**" / "*_dir.vpk"), recursive=True):
        try:
            pak = vpk.open(path)
        except Exception as exc:  # corrupt or unsupported archive: skip it
            log.debug("skip %s: %s", path, exc)
            continue
        # vpk drops "english" from archive names (a TF2 convention); GMod keeps it
        pak._make_vpkfile_path = (lambda meta, base=path: base if meta["archive_index"] == 0x7FFF
                                  else base.replace("dir.", "%03d." % meta["archive_index"]))
        for f in pak:
            if f.startswith("sound/"):
                rel = f[6:]
                if categorize(rel):
                    yield rel, (lambda pak=pak, f=f: pak.get_file(f).read())


def _iter_loose(root: Path):
    gm = root / "garrysmod"
    dirs = [gm / "sound", gm / "download" / "sound", *gm.glob("addons/*/sound"),
            *gm.glob("gamemodes/*/content/sound")]
    for d in dirs:
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if f.is_file():
                rel = f.relative_to(d).as_posix()
                if categorize(rel):
                    yield rel, (lambda f=f: f.read_bytes())


def _iter_gmas(root: Path):
    """Garry's Mod addon archives (GMAD), as downloaded from the workshop by servers."""
    for path in sorted((root / "garrysmod" / "cache" / "workshop").glob("*.gma")):
        try:
            with open(path, "rb") as fh:
                if fh.read(4) != b"GMAD":
                    continue
                version = fh.read(1)[0]
                fh.read(16)  # steamid + timestamp

                def cstr():
                    out = bytearray()
                    while (c := fh.read(1)) not in (b"\0", b""):
                        out += c
                    return out.decode("utf-8", "replace")

                if version > 1:
                    while cstr():
                        pass
                cstr(), cstr(), cstr()  # name, description, author
                fh.read(4)
                entries = []
                while True:
                    (num,) = struct.unpack("<I", fh.read(4))
                    if num == 0:
                        break
                    name = cstr()
                    size, _crc = struct.unpack("<qI", fh.read(12))
                    entries.append((name, size))
                base = fh.tell()
            offset = base
            for name, size in entries:
                n = name.lower()
                if n.startswith("sound/") and categorize(n[6:]):
                    yield n[6:], (lambda path=path, offset=offset, size=size: _read_at(path, offset, size))
                offset += size
        except (OSError, struct.error, IndexError) as exc:
            log.debug("skip %s: %s", path, exc)


def _read_at(path, offset, size) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(offset)
        return fh.read(size)


def _ffmpeg() -> str:
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def decode(data: bytes, seconds: float = 1.2) -> np.ndarray:
    out = subprocess.run([_ffmpeg(), "-v", "quiet", "-i", "pipe:0", "-t", str(seconds), "-f", "f32le",
                          "-ac", "1", "-ar", str(RATE), "pipe:1"], input=data, capture_output=True, timeout=20).stdout
    return np.frombuffer(out, np.float32)


# --- fingerprints --------------------------------------------------------------------------
def _mel_filters() -> np.ndarray:
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    hz = mel_to_hz(mels)
    bins = np.fft.rfftfreq(N_FFT, 1 / RATE)
    fb = np.zeros((N_MELS, len(bins)), np.float32)
    for i in range(N_MELS):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None)
    return fb


MEL = _mel_filters()
WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def _mel(wave: np.ndarray) -> np.ndarray:
    if len(wave) < N_FFT:
        wave = np.pad(wave, (0, N_FFT - len(wave)))
    n = 1 + (len(wave) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(wave, N_FFT)[::HOP][:n] * WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log10(power @ MEL.T + 1e-10)                      # (frames, N_MELS)


def _onset(mel: np.ndarray) -> int:
    """The attack: the steepest rise in loudness among frames near the peak level. Anchoring
    on it (rather than on a level threshold) lands on the same frame in the source file and in
    what was heard, whatever the volume and background."""
    energy = mel.max(axis=1)
    loud = energy >= energy.max() - 2.5                         # within 25 dB of the peak
    first_loud = int(np.argmax(loud))
    rise = np.diff(energy, prepend=energy[0])
    lo = max(0, first_loud - 8)                                 # the attack ends where it gets loud
    return lo + int(np.argmax(rise[lo:first_loud + 2]))


def _patch(mel: np.ndarray, start: int, noise_band: np.ndarray, floor_db: float) -> np.ndarray | None:
    start = max(0, start)
    patch = mel[start:start + FRAMES]
    if len(patch) < FRAMES:
        patch = np.vstack([patch, np.full((FRAMES - len(patch), N_MELS), mel.min())])
    floor = np.maximum(patch.max() - floor_db, noise_band + 0.5)  # 30 dB under the peak, 5 dB over noise
    patch = np.maximum(patch, floor)
    v = (patch - patch.mean()).ravel().astype(np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else None


def fingerprints(wave: np.ndarray, shifts: range = range(0, 1)) -> np.ndarray | None:
    """Gain-normalized log-mel patches of the first 400 ms from the attack, at the given frame
    offsets around it (queries use a few, to tolerate timing differences)."""
    mel = _mel(wave)
    if mel.max() < -6:                                          # silence
        return None
    start = _onset(mel)
    # per-band background, measured before the sound starts (library files have none)
    noise_band = np.median(mel[:start - 1], axis=0) if start >= 4 else np.full(N_MELS, -np.inf)
    out = [p for d in shifts if (p := _patch(mel, start + d, noise_band, FLOOR)) is not None]
    return np.stack(out) if out else None


def fingerprint(wave: np.ndarray) -> np.ndarray | None:
    fps = fingerprints(wave)
    return None if fps is None else fps[0]


# --- the library ---------------------------------------------------------------------------
def data_dir() -> Path:
    from .winutil import data_dir as _data_dir

    return _data_dir()


def _sources_signature(root: Path) -> str:
    """Changes when the game updates or the server sends new content."""
    items = []
    for pattern in ("**/*_dir.vpk", "garrysmod/cache/workshop/*.gma"):
        for p in glob.glob(str(root / pattern), recursive=True):
            st = os.stat(p)
            items.append(f"{p}:{st.st_size}:{int(st.st_mtime)}")
    return f"v{LIB_VERSION}|" + "|".join(sorted(items))


class SoundLibrary:
    def __init__(self, vectors: np.ndarray, labels: list[tuple[str, str]], paths: list[str]):
        self.vectors, self.labels, self.paths = vectors, labels, paths

    @classmethod
    def build(cls, game_root: Path, workers: int = 8, progress=None) -> SoundLibrary:
        jobs = [job for it in (_iter_vpks(game_root), _iter_loose(game_root), _iter_gmas(game_root))
                for job in it]
        seen: set[int] = set()  # the same path can hold different audio in different archives
        vectors, labels, paths = [], [], []
        lock = threading.Lock()
        done = 0

        def work(job):
            nonlocal done
            rel, reader = job
            try:
                data = reader()
                key = hash(data)
                with lock:
                    if key in seen:
                        return
                    seen.add(key)
                fp = fingerprint(decode(data))
            except Exception:
                fp = None
            with lock:
                done += 1
                if progress and done % 500 == 0:
                    progress(done, len(jobs))
                if fp is not None:
                    vectors.append(fp)
                    labels.append(categorize(rel))
                    paths.append(rel)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, jobs))
        return cls(np.stack(vectors) if vectors else np.zeros((0, N_MELS * FRAMES), np.float32), labels, paths)

    @classmethod
    def load_or_build(cls, game_root: Path, progress=None) -> SoundLibrary:
        cache = data_dir() / "soundlib.npz"
        sig = _sources_signature(game_root)
        if cache.exists():
            try:
                z = np.load(cache, allow_pickle=False)
                if str(z["signature"]) == sig:
                    labels = [tuple(x.split("\t", 1)) for x in z["labels"]]
                    return cls(z["vectors"], labels, list(z["paths"]))
            except (OSError, KeyError, ValueError):
                pass
        lib = cls.build(game_root, progress=progress)
        np.savez(cache, vectors=lib.vectors, labels=np.array(["\t".join(lab) for lab in lib.labels]),
                 paths=np.array(lib.paths), signature=np.array(sig))
        return lib

    def classify(self, wave16k: np.ndarray, k: int = 32) -> list[tuple[str, float]]:
        """[(label, similarity), ...] best first; label is "category" or "category: detail".
        Each category scores by its single closest file: categories differ hugely in size (map
        ambience alone is half the library), so voting would drown out an exact match."""
        fps = fingerprints(wave16k, QUERY_SHIFTS)
        if fps is None or not len(self.vectors):
            return []
        sims = (self.vectors @ fps.T).max(axis=1)               # best alignment per library sound
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for i in top:
            cat, det = self.labels[i]
            if cat in seen:
                continue
            seen.add(cat)
            label = f"{cat}: {det}" if cat in ("gunshot", "reloading", "melee", "explosion") and det else cat
            out.append((label, round(float(sims[i]), 3)))
        return out
