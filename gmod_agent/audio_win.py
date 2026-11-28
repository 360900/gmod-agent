"""Game audio in and out on Windows (WASAPI through the soundcard package).

Listening: loopback capture of the default output device. Unlike the PipeWire backend this
hears everything playing on that device (Discord, music), not only the game; keep other
audio quiet or on another device for clean sound labels and transcripts.

Speaking: text-to-speech is played into a virtual audio cable (VB-CABLE "CABLE Input", or
Virtual Audio Cable "Line 1"). Garry's Mod records from the Windows default microphone, so
its voice only reaches the game while that cable's recording side is the default mic.
"""

from __future__ import annotations

import ctypes
import logging
import re
import threading
import time
from collections.abc import Callable

import numpy as np

from .audio import RATE, HOP, Analyzer  # noqa: F401  (re-exported for game.py)

log = logging.getLogger(__name__)

# soundcard initializes COM when imported and treats "already initialized" as an error, so it
# must be imported here, on the main thread, before any thread of ours calls CoInitializeEx.
try:
    import soundcard  # noqa: F401
    _SC_ERROR: Exception | None = None
except Exception as _exc:  # no audio stack: listening and voice report it when started
    _SC_ERROR = _exc


def _sc():
    """The soundcard module (looked up each time, so tests can swap in a fake), or None."""
    import sys

    return sys.modules.get("soundcard")

CABLE_PATTERN = r"Dummy Output \(Voicemod\)|CABLE Input|^Line \d+ \(Virtual Audio Cable\)|VoiceMeeter Input"


def _com_init() -> None:
    try:
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    except (AttributeError, OSError):  # AttributeError: not on Windows (tests)
        pass


class LinkKeeper:
    """No graph to maintain on Windows; kept so the rest of the code is the same."""

    def __init__(self, app_pattern: str = "", interval: float = 2.0):
        self.status: dict[str, int] = {}

    def add(self, *_a) -> None:
        pass

    def add_monitor(self, *_a) -> None:
        pass

    def sync(self) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class Listener:
    """Loopback capture of the default speakers, fed to the analyzer in 10 ms blocks."""

    def __init__(self, analyzer: Analyzer, links: LinkKeeper | None = None, device: str | None = None):
        self.analyzer = analyzer
        self.links = links
        self.device = device
        self.muted_until = 0.0  # set while our own voice plays on the speakers
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._read, daemon=True, name="audio-read").start()

    def _read(self) -> None:
        _com_init()
        import warnings

        try:  # a loopback stream warns about a "data discontinuity" on every lost block
            from soundcard.mediafoundation import SoundcardRuntimeWarning

            warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)
        except ImportError:
            pass

        while not self._stop.is_set():
            try:
                sc = _sc()
                if sc is None:
                    raise RuntimeError(f"soundcard unavailable: {_SC_ERROR}")
                spk = sc.get_speaker(self.device) if self.device else sc.default_speaker()
                mic = sc.get_microphone(spk.id, include_loopback=True)  # its loopback shares the id
                log.info("Listening to %s (loopback)", spk.name)
                if self.links is not None:
                    self.links.status["listen"] = 1
                with mic.recorder(samplerate=RATE, channels=2, blocksize=HOP) as rec:
                    while not self._stop.is_set():
                        block = rec.record(numframes=HOP).astype(np.float32, copy=False)
                        if block.ndim == 1:
                            block = np.stack([block, block], axis=1)
                        if time.monotonic() < self.muted_until:
                            block = np.zeros_like(block)
                        try:
                            self.analyzer.feed(np.ascontiguousarray(block[:, :2]))
                        except Exception:
                            log.exception("audio analysis failed")
            except Exception as exc:
                if self.links is not None:
                    self.links.status["listen"] = 0
                log.warning("audio capture stopped (%s); retrying in 3 s", exc)
                self._stop.wait(3)

    def stop(self) -> None:
        self._stop.set()


def _family(name: str) -> str:
    """The driver part of a device name: "Microphone (Voicemod)" -> "voicemod"."""
    m = re.search(r"\(([^()]*)\)\s*$", name)
    return (m.group(1) if m else name).strip().lower()


def find_cable(pattern: str = CABLE_PATTERN):
    """The playback device that feeds the default microphone (so the game, Discord and the
    user's own voice all share it), else the first virtual cable found."""
    sc = _sc()
    rx = re.compile(pattern, re.I)
    candidates = [s for s in sc.all_speakers() if rx.search(s.name)]
    try:
        fam = _family(sc.default_microphone().name)
        same = [s for s in candidates if _family(s.name) == fam]
        if same:
            return same[0]
    except Exception:
        pass
    return candidates[0] if candidates else None


def _play_out(device, data: np.ndarray, rate: int, interrupt=None) -> bool:
    """Play and block until the device has played it all (soundcard's own play() returns once
    the last block is queued and then stops the stream, which cuts off the end of a sentence),
    or until `interrupt` says someone else started talking. Returns whether it was cut off."""
    _com_init()
    with device.player(samplerate=rate) as player:
        step, t0, cut = rate // 10, time.monotonic(), False
        for k in range(0, len(data), step):
            if interrupt is not None and time.monotonic() - t0 > 0.4 and interrupt():
                cut = True   # stop feeding; the last chunk (0.1 s) still plays out, no click
                break
            player.play(data[k:k + step])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and getattr(player, "currentpadding", 0) > 0:
            time.sleep(0.01)
    return cut


class Speaker:
    """Plays mono audio into a virtual cable (the game's microphone side)."""

    def __init__(self, links: LinkKeeper | None = None, rate: int = RATE, monitor: bool = False,
                 device: str | None = None, listener: Listener | None = None):
        self.rate = rate
        self.monitor = monitor
        self.device = device
        self.listener = listener
        self.cable = None
        self.links = links
        self._lock = threading.Lock()

    def start(self) -> None:
        sc = _sc()
        if sc is None:
            raise RuntimeError(f"soundcard unavailable: {_SC_ERROR}")
        self.cable = sc.get_speaker(self.device) if self.device else find_cable()
        if self.cable is None:
            raise RuntimeError("no virtual audio cable found (install VB-CABLE, or pass --voice-device)")
        default_mic = sc.default_microphone().name
        log.info("Voice goes to %s; the game hears it while the default microphone is its recording "
                 "side (now: %s)", self.cable.name, default_mic)
        if self.links is not None:
            self.links.status["voice"] = 1

    def play(self, samples: np.ndarray, rate: int, before: Callable[[], None] | None = None,
             after: Callable[[], None] | None = None, interrupt: Callable[[], bool] | None = None) -> float:
        _com_init()
        if rate != self.rate:
            n = int(len(samples) * self.rate / rate)
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
        samples = np.clip(samples, -1, 1).astype(np.float32)
        pad = np.zeros(int(self.rate * 0.05), np.float32)
        data = np.concatenate([pad, samples, pad])
        dur = len(data) / self.rate
        with self._lock:
            if before:
                before()
            if self.listener is not None and self.monitor:
                self.listener.muted_until = time.monotonic() + dur + 0.3
            threads = []
            if self.monitor:
                spk = _sc().default_speaker()
                threads.append(threading.Thread(target=_play_out, args=(spk, data, self.rate), daemon=True))
            for t in threads:
                t.start()
            try:
                self.interrupted = _play_out(self.cable, data, self.rate, interrupt)
            finally:
                for t in threads:
                    t.join(timeout=dur + 1)
                time.sleep(0.15)
                if after:
                    after()
        return dur

    def stop(self) -> None:
        pass
