"""Game audio in and out on Windows (WASAPI through the soundcard package).

Listening: loopback capture of the default output device. Unlike the PipeWire backend this
hears everything playing on that device (Discord, music), not only the game; keep other
audio quiet or on another device for clean sound labels and transcripts. With --hear-voice
(the default) our own voice plays there too; an echo canceller takes it back out of the
capture, so other players are still heard (and can interrupt us) while we talk.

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


class EchoCanceller:
    """Takes our own voice out of the loopback capture, so other players stay audible (and can
    interrupt us) while we talk with --hear-voice on.

    Loopback records the mix the speakers get, our monitor copy included. That copy reaches the
    capture through the audio engine only: a delay, the volume, maybe resampling. The delay is
    measured on each line (GCC-PHAT of the capture against our line), and a short adaptive
    filter around it learns the rest: partitioned-block frequency-domain NLMS (overlap-save), one
    filter per channel. The path is the same for every line, so after the first line the filter
    is ready at once. Two filters: a background one always adapts; the foreground one, which
    makes the output, takes its coefficients only while they cancel better, so another player
    talking over us can't spoil it.

    A gate catches what the filter misses. Until the delay of a line is confirmed (its first
    0.35-0.7 s) and until the filter has learned the path once (the first second of the first
    line), blocks that may hold our voice are silenced. After that, a block whose residual is no
    louder than the usual leftover of our voice is silenced, and a louder one (someone else
    talking) passes. When another player is louder than our echo from the very first line on,
    the filter can't learn, and the capture stays silenced during our lines: the least bad
    choice, since our own voice must never reach the transcriber."""

    MAX_DELAY_S = 0.5      # longest delay from playing a block to capturing it
    SPAN = 10              # filter length in blocks (100 ms around the delay)
    MARGIN = 2             # blocks of the filter before the measured delay
    MU = 0.6
    GATE_DB = 6.0          # residual this far above our own leftover counts as someone else
    CONVERGED_DB = 12.0    # echo reduction that shows the filter has learned the path
    CHECKS_S = (0.35, 0.7, 1.4, 2.8)   # when (seconds into a line) the delay is measured

    def __init__(self, block: int = HOP, rate: int = RATE, channels: int = 2):
        self.B, self.rate, self.ch = block, rate, channels
        self.P = self.SPAN
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Forget the learned path (another output device)."""
        with self._lock:
            self.W_bg = np.zeros((self.ch, self.P, self.B + 1), np.complex128)
            self.W_fg = self.W_bg.copy()
            self.delay: int | None = None   # samples from our line to its echo in the capture
            self.trained = False            # the filter has cancelled well at this delay
            self.leftover = 1.0             # residual / echo-estimate power after cancelling (a floor)
            self.erle_db = 0.0              # how far the last line's echo was turned down
            self._start_line(None)

    def _start_line(self, ref) -> None:
        self.ref = None if ref is None else np.asarray(ref, np.float64)
        # running energy of the line, to tell whether any of our voice can be in a block
        self._energy = None if ref is None else np.concatenate([[0.0], np.cumsum(self.ref ** 2)])
        self.pos = 0
        self.X = np.zeros((self.P, self.B + 1), np.complex128)   # reference block spectra, newest first
        self.xpow = np.zeros(self.B + 1)
        self.aligned = False      # the delay of this line is confirmed
        self.gain = 0.0
        self._cap: list[np.ndarray] = []
        self._checks = list(self.CHECKS_S)
        self._s = {"d": 0.0, "fg": 0.0, "bg": 0.0, "y": 0.0}     # smoothed block powers
        self._line = [0.0, 0.0]                                   # this line's capture and residual energy

    def start(self, ref: np.ndarray) -> None:
        """Our line (mono, at the capture rate) starts playing on the speakers now."""
        with self._lock:
            self._start_line(ref)

    def truncate(self, samples: int) -> None:
        """The speakers' copy stopped after `samples` (the line was cut off)."""
        with self._lock:
            if self.ref is not None and samples < len(self.ref):
                self.ref = self.ref[:samples]

    @property
    def active(self) -> bool:
        return self.ref is not None

    # alignment ----------------------------------------------------------------------
    def _voice_in_reach(self) -> bool:
        """Whether any of our line can be in the block just captured, whatever the delay."""
        hi = min(self.pos, len(self.ref))
        lo = max(0, min(hi, self.pos - self.B - int(self.MAX_DELAY_S * self.rate) - self.P * self.B))
        return float(self._energy[hi] - self._energy[lo]) > 1e-7 * max(hi - lo, 1)

    def _ref_at(self, end: int) -> np.ndarray:
        """2B reference samples ending at capture position `end`, shifted by the delay."""
        start = end - 2 * self.B - (self.delay - self.MARGIN * self.B)
        out = np.zeros(2 * self.B)
        lo, hi = max(start, 0), min(start + 2 * self.B, len(self.ref))
        if hi > lo:
            out[lo - start:hi - start] = self.ref[lo:hi]
        return out

    def _rebuild_history(self) -> None:
        """The reference spectra up to the previous block, at the current delay."""
        for p in range(self.P):
            self.X[p] = np.fft.rfft(self._ref_at(self.pos - (p + 1) * self.B))

    def _measure_delay(self) -> tuple[int, float] | None:
        """GCC-PHAT of the capture so far against our line: (delay in samples, peak sharpness)."""
        cap = np.concatenate(self._cap)
        n = len(cap)
        ref = self.ref[:n]
        if float(np.dot(ref, ref)) < 1e-4 * n * 0.01:
            return None
        max_lag = min(int(self.MAX_DELAY_S * self.rate), n - self.B)
        size = 1 << int(np.ceil(np.log2(2 * n)))
        G = np.fft.rfft(cap, size) * np.conj(np.fft.rfft(ref, size))
        G /= np.abs(G) + 1e-3 * float(np.mean(np.abs(G))) + 1e-20
        cc = np.fft.irfft(G, size)[:max_lag]
        lag = int(np.argmax(cc))
        sharp = float(cc[lag] / (np.std(cc) + 1e-12))
        return lag, sharp

    def _check_delay(self) -> None:
        t = self.pos / self.rate
        if not self._checks or t < self._checks[0]:
            return
        self._checks.pop(0)
        res = self._measure_delay()
        if res is None or res[1] < 8:
            # Someone louder than our echo talks over the line's start: after two tries, trust
            # the delay of earlier lines (it rarely moves by more than a few ms).
            if self.trained and len(self._checks) <= len(self.CHECKS_S) - 2:
                self.aligned = True
                self._rebuild_history()
            return
        lag = res[0]
        if self.delay is None or abs(lag - self.delay) > 2:   # within 2: GCC's own wobble
            self.delay = lag       # (a path that only moved keeps its learned shape)
        self.aligned = True
        self._checks = []
        self._rebuild_history()

    # processing ---------------------------------------------------------------------
    def _filter(self, W: np.ndarray) -> np.ndarray:
        return np.fft.irfft(np.einsum("cpk,pk->ck", W, self.X), 2 * self.B)[:, self.B:]

    def process(self, block: np.ndarray) -> np.ndarray:
        """One captured block (B, channels) in, the same block without our voice out."""
        with self._lock:
            if self.ref is None or block.shape != (self.B, self.ch):
                return block
            B = self.B
            self.pos += B
            if self.pos > len(self.ref) + int(self.MAX_DELAY_S * self.rate) + self.P * B:
                if self._line[1] > 0:   # the line and its echo are over
                    self.erle_db = float(10 * np.log10(self._line[0] / self._line[1]))
                self.ref = None
                return block
            d = block.T.astype(np.float64)                                    # (ch, B)
            if self.pos <= 4 * self.rate:
                self._cap.append(d.mean(0))
            self._check_delay()
            if not self.aligned:    # this line's delay isn't measured yet: silence, if our voice may be in it
                return np.zeros_like(block) if self._voice_in_reach() else block
            Xk = np.fft.rfft(self._ref_at(self.pos))
            self.X = np.roll(self.X, 1, axis=0)
            self.X[0] = Xk
            y_fg = self._filter(self.W_fg)
            e_fg = d - y_fg
            if float(np.sum(np.abs(self.X) ** 2)) < 1e-6:                    # no voice of ours in reach
                return block
            e_bg = d - self._filter(self.W_bg)
            s = self._s
            for k, v in (("d", d), ("fg", e_fg), ("bg", e_bg), ("y", y_fg)):
                s[k] = 0.7 * s[k] + 0.3 * float(np.sum(v * v))
            self._line[0] += float(np.sum(d * d))
            self._line[1] += float(np.sum(e_fg * e_fg))

            # background filter: NLMS, normalized per frequency bin by the reference power the
            # filter spans (smoothed, so a word starting or ending doesn't jolt the step)
            self.xpow = 0.5 * self.xpow + 0.5 * np.sum(np.abs(self.X) ** 2, axis=0)
            norm = self.xpow + 1e-2 * float(np.mean(self.xpow)) + 1e-12
            E = np.fft.rfft(np.concatenate([np.zeros((self.ch, B)), e_bg], axis=1))
            G = self.MU * np.conj(self.X)[None] * E[:, None, :] / norm[None, None, :]
            g = np.fft.irfft(G, 2 * B)[..., :B]                               # gradient constraint
            self.W_bg += np.fft.rfft(np.concatenate([g, np.zeros_like(g)], axis=-1))
            # the foreground takes over what the background learned while it does better
            if s["bg"] < 0.7 * s["fg"]:
                self.W_fg = self.W_bg.copy()
            elif s["bg"] > 8 * s["fg"] and s["fg"] < 0.1 * s["d"]:
                self.W_bg = self.W_fg.copy()   # the background drifted off (double talk): restart it
            if not self.trained and s["d"] > 10 ** (self.CONVERGED_DB / 10) * s["fg"]:
                self.trained = True
                log.info("Loopback echo canceller ready (our voice reaches the capture after %.0f ms): "
                         "other players stay audible while we talk", self.delay * 1000 / self.rate)

            if not self.trained:
                target = 0.0
            elif s["y"] > 1e-9:
                ratio = s["fg"] / s["y"]
                # the floor follows quiet residuals down at once and rises slowly
                self.leftover = ratio if ratio < self.leftover else min(1.0, self.leftover * 1.02)
                target = 1.0 if ratio > self.leftover * 10 ** (self.GATE_DB / 10) else 0.0
            else:
                target = 1.0
            # open at once, close over a few blocks: no clicks, no chopped words
            self.gain = target if target > self.gain else 0.6 * self.gain + 0.4 * target
            return (e_fg * self.gain).T.astype(np.float32)


class Listener:
    """Loopback capture of the default speakers, fed to the analyzer in 10 ms blocks. While
    our voice plays on the same speakers (--hear-voice), `echo` takes it out of the capture."""

    def __init__(self, analyzer: Analyzer, links: LinkKeeper | None = None, device: str | None = None):
        self.analyzer = analyzer
        self.links = links
        self.device = device
        self.echo = EchoCanceller()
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
                self.echo.reset()   # maybe another device: its path is learned anew
                if self.links is not None:
                    self.links.status["listen"] = 1
                with mic.recorder(samplerate=RATE, channels=2, blocksize=HOP) as rec:
                    while not self._stop.is_set():
                        block = rec.record(numframes=HOP).astype(np.float32, copy=False)
                        if block.ndim == 1:
                            block = np.stack([block, block], axis=1)
                        block = np.ascontiguousarray(block[:, :2])
                        try:
                            if self.echo.active:
                                block = self.echo.process(block)
                            self.analyzer.feed(block)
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


def _play_out(device, data: np.ndarray, rate: int, interrupt=None, started=None) -> tuple[bool, int]:
    """Play and block until the device has played it all (soundcard's own play() returns once
    the last block is queued and then stops the stream, which cuts off the end of a sentence),
    or until `interrupt` returns true (checked every 0.1 s). `started` is called once the stream
    is open, right before the first samples go out. Returns (cut off, samples played)."""
    _com_init()
    written = 0
    with device.player(samplerate=rate) as player:
        if started is not None:
            started()
        step, cut = rate // 10, False
        for k in range(0, len(data), step):
            if interrupt is not None and interrupt():
                cut = True   # stop feeding; the last chunk (0.1 s) still plays out, no click
                break
            player.play(data[k:k + step])
            written = min(len(data), k + step)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and getattr(player, "currentpadding", 0) > 0:
            time.sleep(0.01)
    return cut, written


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
        """Play samples (float32 mono) into the cable, and with `monitor` on the speakers too;
        block until done or until `interrupt` returns true (checked about every 0.1 s).
        `after` runs however playback ends."""
        self.interrupted = False
        if len(samples) == 0 or rate <= 0:
            return 0.0
        _com_init()
        if rate != self.rate:
            n = int(len(samples) * self.rate / rate)
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
        samples = np.clip(samples, -1, 1).astype(np.float32)
        pad = np.zeros(int(self.rate * 0.05), np.float32)
        data = np.concatenate([pad, samples, pad])
        dur = len(data) / self.rate
        with self._lock:
            monitor, echo, stop = None, None, threading.Event()
            played = len(data)
            try:
                if before:
                    before()
                if self.monitor:
                    # The loopback capture hears the speakers' copy: the listener cancels it,
                    # from the moment that stream opens. It stops when the cable's copy does.
                    echo = self.listener.echo if self.listener is not None else None
                    spk = _sc().default_speaker()
                    res = {}

                    def run_monitor():
                        res["out"] = _play_out(spk, data, self.rate, stop.is_set,
                                               (lambda: echo.start(data)) if echo is not None else None)

                    monitor = threading.Thread(target=run_monitor, daemon=True, name="voice-monitor")
                    monitor.start()
                self.interrupted, played = _play_out(self.cable, data, self.rate, interrupt)
                if self.interrupted:
                    stop.set()
            except BaseException:
                stop.set()
                self.interrupted = True
                raise
            finally:
                if monitor is not None:
                    monitor.join(timeout=dur + 1)
                    if echo is not None and self.interrupted:
                        echo.truncate(res.get("out", (True, 0))[1])
                time.sleep(0.15)
                if after:
                    after()
        return played / self.rate

    def stop(self) -> None:
        pass
