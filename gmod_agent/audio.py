"""Game audio in and out through PipeWire, without touching the user's default devices.

Listening: a private capture node is linked to every output stream of the game.
Speaking: a private playback node is linked into the game's microphone input stream (next
to the real microphone, which stays linked), and push-to-talk is held while it plays.

Direction: Source pans sounds by level only (left gain 1 - d, right gain 1 + d, with d the
dot product of the listener's right vector and the direction to the sound), so for every
time-frequency bin, (R - L) / (R + L) gives sin(azimuth). Bins are pooled into a direction
histogram; separate peaks are separate sources, each tracked and classified on its own.
Stereo cannot tell front from back: a bearing of +40 means 40 degrees right of the
crosshair, or 140 (behind on the right).
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import queue
import re
import select
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

RATE = 48000
HOP = 480            # 10 ms analysis hop
NFFT = 1920          # 40 ms window, Hann at 1/4 overlap reconstructs exactly
RATE16 = 16000
BINS16 = NFFT * 8000 // RATE  # spectrum bins below 8 kHz -> 16 kHz signal
DIR_EDGES = np.linspace(-90, 90, 19)  # 10 degree direction bins
DIR_CENTERS = (DIR_EDGES[:-1] + DIR_EDGES[1:]) / 2
MASK_FLOOR = 0.15     # gain for other directions in a sound's own audio
PREROLL_HOPS = 6      # audio kept from before an onset (50 ms) for recognition


# PipeWire graph helpers ---------------------------------------------------------------
def pw_dump() -> list[dict]:
    out = subprocess.run(["pw-dump", "--no-colors"], capture_output=True, text=True, timeout=5).stdout
    return json.loads(out or "[]")


def _nodes_ports(dump: list[dict]):
    nodes, ports, links = {}, {}, set()
    for o in dump:
        t = o.get("type", "")
        info = o.get("info") or {}
        props = info.get("props") or {}
        if t.endswith("Node"):
            nodes[o["id"]] = props
        elif t.endswith("Port"):
            ports[o["id"]] = props
        elif t.endswith("Link"):
            links.add((info.get("output-port-id"), info.get("input-port-id")))
    return nodes, ports, links


def _ports_of(ports: dict, node_id: int, direction: str) -> dict[str, int]:
    """channel -> port id, monitor ports excluded."""
    res = {}
    for pid, p in ports.items():
        if p.get("node.id") == node_id and p.get("port.direction") == direction and not p.get("port.monitor"):
            res[p.get("audio.channel") or p.get("port.name", "")] = pid
    return res


STEAM_APP = r"^steam$"


class LinkKeeper(threading.Thread):
    """Keeps our private nodes linked to the game's streams as the game opens and closes them."""

    def __init__(self, app_pattern: str, interval: float = 2.0):
        super().__init__(daemon=True, name="pw-links")
        self.app = re.compile(app_pattern, re.I)
        self.interval = interval
        # (our node name, game media.class, "in"/"out", application regex or None for the game's)
        self.rules: list[tuple[str, str, str, re.Pattern | None]] = []
        self.monitors: list[str] = []                # our nodes also played on the default output
        self.status: dict[str, int] = {}
        self._stop = threading.Event()

    def add(self, our_node: str, game_class: str, game_side_direction: str, app: str | None = None) -> None:
        self.rules.append((our_node, game_class, game_side_direction, re.compile(app, re.I) if app else None))

    def add_monitor(self, our_node: str) -> None:
        self.monitors.append(our_node)

    def sync(self) -> None:
        try:
            dump = pw_dump()
            nodes, ports, links = _nodes_ports(dump)
        except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
            log.warning("pw-dump failed: %s", exc)
            return
        self._sync_monitors(dump, nodes, ports, links)
        counts: dict[str, int] = {}
        self.by_app: dict[tuple[str, str], int] = {}
        for our_name, game_class, game_dir, app in self.rules:
            ours = [i for i, p in nodes.items() if p.get("node.name") == our_name]
            games = [i for i, p in nodes.items()
                     if p.get("media.class") == game_class and (app or self.app).search(p.get("application.name", ""))]
            count = counts.get(our_name, 0)
            for o in ours:
                our_ports = _ports_of(ports, o, "in" if game_dir == "out" else "out")
                for g in games:
                    game_ports = _ports_of(ports, g, game_dir)
                    for ch, gp in game_ports.items():
                        op = our_ports.get(ch) or our_ports.get("MONO") or next(iter(our_ports.values()), None)
                        if op is None:
                            continue
                        pair = (gp, op) if game_dir == "out" else (op, gp)
                        count += 1
                        if pair not in links:
                            self._pw_link(str(pair[0]), str(pair[1]))
            self.by_app[(our_name, (app or self.app).pattern)] = count - counts.get(our_name, 0)
            counts[our_name] = count
        self.status.update(counts)

    def link_now(self, our_node: str, app: str, timeout: float = 1.0) -> bool:
        """Link our node to a stream that is about to appear (Steam opens its microphone stream
        only once push-to-talk is down), as soon as it does."""
        deadline = time.monotonic() + timeout
        while True:
            self.sync()
            if getattr(self, "by_app", {}).get((our_node, app), 0) > 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.03)

    def _sync_monitors(self, dump, nodes, ports, links) -> None:
        """Link our playback nodes to the default output (followed as the user switches it),
        and drop links to outputs that are no longer the default."""
        if not self.monitors:
            return
        default = None
        for o in dump:
            if o.get("type", "").endswith("Metadata") and (o.get("props") or {}).get("metadata.name") == "default":
                for m in o.get("metadata") or []:
                    if m.get("key") == "default.audio.sink":
                        val = m.get("value")
                        default = val.get("name") if isinstance(val, dict) else None
        sinks = {i for i, p in nodes.items() if p.get("media.class") == "Audio/Sink"}
        target = next((i for i in sinks if nodes[i].get("node.name") == default), None)
        for our_name in self.monitors:
            for o in (i for i, p in nodes.items() if p.get("node.name") == our_name):
                outs = _ports_of(ports, o, "out")
                for out_port in outs.values():
                    for sink in sinks:
                        for ch, in_port in _ports_of(ports, sink, "in").items():
                            linked = (out_port, in_port) in links
                            if sink == target and ch in ("FL", "FR", "MONO") and not linked:
                                self._pw_link(str(out_port), str(in_port))
                            elif sink != target and linked:
                                self._pw_link("-d", str(out_port), str(in_port))

    def _pw_link(self, *args: str) -> bool:
        """One pw-link call. Failures (a busy PipeWire timing out, pw-link missing) are logged,
        and the next sync tries again."""
        try:
            subprocess.run(["pw-link", *args], capture_output=True, timeout=3)
            return True
        except (subprocess.SubprocessError, OSError) as exc:
            now = time.monotonic()
            if now - getattr(self, "_warned", 0.0) > 30:   # at most one warning per 30 s
                self._warned = now
                log.warning("pw-link %s failed: %s", " ".join(args), exc)
            return False

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sync()
            except Exception:   # never let one bad sync end the thread: links would never heal
                log.exception("audio link sync failed")
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


# sound events -------------------------------------------------------------------------
_ids = itertools.count(1)


@dataclass
class SoundEvent:
    id: int
    t_start: float           # time.monotonic()
    bearing: float           # degrees, + right, front hemisphere (mirror for behind)
    level_db: float          # peak level of this source, dBFS
    onset_db: float          # how far above its background it rose
    impulsive: bool          # sharp attack (gunshots, impacts, footsteps)
    duration: float = 0.0
    label: str = "unknown"
    labels: list[tuple[str, float]] = field(default_factory=list)
    done: bool = False

    def describe(self) -> str:
        side = "ahead" if abs(self.bearing) < 7 else (f"{abs(self.bearing):.0f}° {'right' if self.bearing > 0 else 'left'}")
        loud = "very loud" if self.level_db > -12 else "loud" if self.level_db > -22 else "medium" if self.level_db > -34 else "quiet"
        return f"{self.label} {side} ({loud}, {self.level_db:.0f} dB, {self.duration:.1f}s)"

    def as_dict(self) -> dict:
        return {
            "id": self.id, "label": self.label, "labels": self.labels[:3], "bearing": round(self.bearing, 1),
            "level_db": round(self.level_db, 1), "onset_db": round(self.onset_db, 1),
            "impulsive": bool(self.impulsive), "duration": round(self.duration, 2), "done": self.done,
        }


class _Track:
    def __init__(self, ev: SoundEvent, dir_bin: int):
        self.ev = ev
        self.dir_bin = dir_bin
        self.quiet_hops = 0
        self.frames16: list[np.ndarray] = []  # masked 16 kHz spectra for reconstruction
        self.classified = False


class Analyzer:
    """Turns a 48 kHz stereo stream into direction-tagged sound events."""

    def __init__(self, on_event: Callable[[SoundEvent, str], None],
                 classify: Callable[[np.ndarray], list[tuple[str, float]]] | None = None,
                 onset_db: float = 9.0, floor_db: float = -55.0):
        self.on_event = on_event
        self.classify = classify
        self.onset_db = onset_db
        self.floor_db = floor_db
        self.window = np.hanning(NFFT + 1)[:-1].astype(np.float32)
        self.buf = np.zeros((0, 2), np.float32)
        self.bg = np.full(len(DIR_CENTERS), 1e-9)
        self.tracks: dict[int, _Track] = {}
        lo, hi = int(120 * NFFT / RATE), int(12000 * NFFT / RATE)
        self.band = slice(lo, hi)
        self.level_db = -120.0
        self.histogram_db = np.full(len(DIR_CENTERS), -120.0)
        self.mono16 = np.zeros(0, np.float32)  # rolling 16 kHz mono for speech recognition
        self._cls_queue: queue.Queue = queue.Queue(maxsize=16)
        threading.Thread(target=self._classifier_loop, daemon=True, name="audio-classify").start()
        # 16 kHz overlap-add state
        self._ola = np.zeros(NFFT // 3, np.float32)
        self.speech_sink: Callable[[np.ndarray], None] | None = None
        self._t0: float | None = None
        self._samples = 0
        self._hops = 0
        self._recent16: list[np.ndarray] = []

    def feed(self, block: np.ndarray, arrival: float | None = None) -> None:
        """Add samples. Time follows the stream's sample clock, re-anchored to the monotonic
        clock when it drifts, so event times and durations stay exact."""
        arrival = time.monotonic() if arrival is None else arrival
        start = arrival - len(block) / RATE
        if self._t0 is None or abs(self._t0 + self._samples / RATE - start) > 0.25:
            self._t0 = start - self._samples / RATE
        self._samples += len(block)
        self.buf = np.concatenate([self.buf, block])
        while len(self.buf) >= NFFT:
            self._hop(self.buf[:NFFT])
            self.buf = self.buf[HOP:]

    def _hop(self, frame: np.ndarray) -> None:
        self._hops += 1
        # time at the centre of this analysis window
        now = self._t0 + (self._samples - len(self.buf) + NFFT / 2) / RATE
        spec = np.fft.rfft(frame * self.window[:, None], axis=0)  # (bins, 2)
        L, R = spec[:, 0], spec[:, 1]
        ml, mr = np.abs(L), np.abs(R)
        band = self.band
        power = (ml[band] ** 2 + mr[band] ** 2)
        pan = (mr[band] - ml[band]) / (mr[band] + ml[band] + 1e-12)
        az = np.degrees(np.arcsin(np.clip(pan, -1, 1)))
        norm = (self.window.sum() ** 2) / 2
        hist = np.histogram(az, bins=DIR_EDGES, weights=power)[0] / norm + 1e-12
        hist_db = 10 * np.log10(hist)
        self.histogram_db = hist_db
        self.level_db = float(10 * np.log10(power.sum() / norm + 1e-12))

        # mono 16 kHz stream for speech recognition (center/sum channel)
        mid16 = (L[: BINS16 + 1] + R[: BINS16 + 1]) / 2
        self._overlap_add(mid16)
        self._recent16.append(mid16)
        del self._recent16[:-PREROLL_HOPS]

        # onsets: a direction bin rising well above its own background
        ratio_db = hist_db - 10 * np.log10(self.bg)
        smooth = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
        peaks = [i for i in range(len(hist))
                 if smooth[i] >= smooth[max(0, i - 1)] and smooth[i] >= smooth[min(len(hist) - 1, i + 1)]]
        for i in peaks:
            if self._hops < 50 or hist_db[i] < self.floor_db or ratio_db[i] < self.onset_db:
                continue
            if any(abs(t.dir_bin - i) <= 1 for t in self.tracks.values()):
                continue
            # refine bearing: energy-weighted mean of azimuths within this peak's bins
            sel = (az >= DIR_EDGES[max(0, i - 1)]) & (az <= DIR_EDGES[min(len(DIR_EDGES) - 1, i + 2)])
            bearing = float(np.average(az[sel], weights=power[sel])) if sel.any() else float(DIR_CENTERS[i])
            ev = SoundEvent(id=next(_ids), t_start=now, bearing=bearing, level_db=float(hist_db[i]),
                            onset_db=float(ratio_db[i]), impulsive=bool(ratio_db[i] > self.onset_db + 8))
            tr = _Track(ev, i)
            tr.frames16 = list(self._recent16[:-1])  # a little audio from before the onset
            self.tracks[ev.id] = tr
            self.on_event(ev, "onset")

        # continue or end tracks; collect per-track masked audio
        if self.tracks:
            low_l, low_r = ml[: BINS16 + 1], mr[: BINS16 + 1]
            full_az = np.degrees(np.arcsin(np.clip((low_r - low_l) / (low_r + low_l + 1e-12), -1, 1)))
        for tid, tr in list(self.tracks.items()):
            i = tr.dir_bin
            lo_az, hi_az = DIR_EDGES[max(0, i - 1)], DIR_EDGES[min(len(DIR_EDGES) - 1, i + 2)]
            # Soft mask: other directions are turned down (-16 dB), not cut out, so the sound's
            # spectrum keeps its shape for recognition.
            mask = np.where((full_az >= lo_az) & (full_az <= hi_az), 1.0, MASK_FLOOR).astype(np.float32)
            tr.frames16.append(mid16 * mask)
            tr.ev.level_db = max(tr.ev.level_db, float(hist_db[i]))
            tr.ev.duration = now - tr.ev.t_start
            if ratio_db[i] < 3 or hist_db[i] < self.floor_db:
                tr.quiet_hops += 1
            else:
                tr.quiet_hops = 0
            ended = tr.quiet_hops >= 15 or tr.ev.duration > 6
            if not tr.classified and (ended or tr.ev.duration >= 0.5):
                tr.classified = True
                self._submit(tr)
            if ended:
                tr.ev.done = True
                del self.tracks[tid]
                self.on_event(tr.ev, "end")

        # background: follows quickly downwards, slowly upwards (~2 s)
        up = hist > self.bg
        self.bg = np.where(up, self.bg + (hist - self.bg) * 0.005, self.bg + (hist - self.bg) * 0.2)

    def _overlap_add(self, spec16: np.ndarray) -> None:
        n16 = NFFT // 3
        frame = np.fft.irfft(spec16, n=n16).astype(np.float32) / 6  # 1/3 for decimation, Hann at 1/4 hop sums to 2
        self._ola += frame
        hop16 = HOP // 3
        out = self._ola[:hop16].copy()
        self._ola = np.concatenate([self._ola[hop16:], np.zeros(hop16, np.float32)])
        if self.speech_sink is not None:
            self.speech_sink(out)

    def _submit(self, tr: _Track) -> None:
        if self.classify is None:
            return
        n16, hop16 = NFFT // 3, HOP // 3
        frames = tr.frames16
        wave = np.zeros(hop16 * (len(frames) + 4) + n16, np.float32)
        for k, s in enumerate(frames):
            wave[k * hop16: k * hop16 + n16] += np.fft.irfft(s, n=n16).astype(np.float32) / 6
        try:
            self._cls_queue.put_nowait((tr.ev, wave))
        except queue.Full:
            log.debug("classifier busy, dropping event %s", tr.ev.id)

    def _classifier_loop(self) -> None:
        while True:
            ev, wave = self._cls_queue.get()
            try:
                labels = self.classify(wave)
            except Exception:
                log.exception("sound classification failed")
                continue
            ev.labels = labels
            if labels:
                # every sound the classifier names, e.g. "gunshot: Deagle + footsteps"
                ev.label = " + ".join(name for name, _ in labels)
            self.on_event(ev, "classified")


class Listener:
    """Captures the game's audio through a private PipeWire node and feeds the analyzer."""

    NODE = "gmod-agent-listen"

    RETRY = 3.0   # seconds before pw-record is started again after it exits

    def __init__(self, analyzer: Analyzer, links: LinkKeeper):
        self.analyzer = analyzer
        links.add(self.NODE, "Stream/Output/Audio", "out")
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self._stop = threading.Event()

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen(
            ["pw-record", "--raw", "--format", "f32", "--rate", str(RATE), "--channels", "2",
             "--latency", "10ms", "-P",
             f'{{ node.name = "{self.NODE}" node.description = "gmod-agent listening" '
             f'node.autoconnect = false media.role = "Communication" }}', "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )

    def start(self) -> None:
        self.proc = self._spawn()
        threading.Thread(target=self._read, daemon=True, name="audio-read").start()

    def _read(self) -> None:
        """Feed the analyzer; if pw-record exits (PipeWire restarted, the process was killed),
        start it again. LinkKeeper links the new node to the game on its next sync."""
        chunk = HOP * 2 * 4
        while not self._stop.is_set():
            proc = self.proc
            if proc is not None:
                self._pump(proc, chunk)
            if self._stop.is_set():
                break
            code = None
            if proc is not None:
                try:
                    code = proc.wait(timeout=1)
                except subprocess.TimeoutExpired:   # its output closed but it lives on: replace it
                    proc.kill()
            log.warning("pw-record stopped (exit code %s); listening again in %.0f s", code, self.RETRY)
            if self._stop.wait(self.RETRY):
                break
            try:
                self.proc = self._spawn()
                self.restarts += 1
            except OSError as exc:
                self.proc = None
                log.warning("could not start pw-record: %s", exc)

    def _pump(self, proc: subprocess.Popen, chunk: int) -> None:
        rest = b""
        while not self._stop.is_set():
            data = proc.stdout.read(chunk)
            if not data:
                return
            data = rest + data
            n = len(data) // 8 * 8
            rest = data[n:]
            block = np.frombuffer(data[:n], np.float32).reshape(-1, 2)
            try:
                self.analyzer.feed(block)
            except Exception:
                log.exception("audio analysis failed")

    def stop(self) -> None:
        self._stop.set()
        if self.proc:
            self.proc.terminate()
            self.proc = None


class Speaker:
    """Plays mono audio into the game's microphone input through a private node."""

    NODE = "gmod-agent-voice"

    def __init__(self, links: LinkKeeper, rate: int = RATE, monitor: bool = True):
        self.rate = rate
        links.add(self.NODE, "Stream/Input/Audio", "in")
        # Garry's Mod sends voice chat through Steam: the Steam client records the microphone
        # itself, in a stream it opens only while push-to-talk is held (see play).
        links.add(self.NODE, "Stream/Input/Audio", "in", app=STEAM_APP)
        if monitor:
            links.add_monitor(self.NODE)
        self.links = links
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.interrupted = False
        self._lock = threading.Lock()

    STALL = 2.0   # seconds pw-cat may take no audio before the line is given up

    def _spawn(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            ["pw-cat", "--playback", "--raw", "--format", "f32", "--rate", str(self.rate), "--channels", "1",
             "--latency", "20ms", "-P",
             f'{{ node.name = "{self.NODE}" node.description = "gmod-agent voice" node.autoconnect = false }}',
             "-"],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
        )
        os.set_blocking(proc.stdin.fileno(), False)   # writes wait with a deadline, see _write
        return proc

    def start(self) -> None:
        self.proc = self._spawn()

    def _restart(self, why: str) -> None:
        """A fresh pw-cat: after it exited, or when it stopped taking audio (a stalled one still
        holds the rest of the line and would play it later, out of turn)."""
        log.warning("voice output: %s; restarting pw-cat", why)
        old, self.proc = self.proc, None
        if old is not None:
            try:
                old.kill()
            except OSError:
                pass
        self.proc = self._spawn()
        self.restarts += 1

    def _write(self, data: bytes) -> None:
        """Write everything, waiting while the pipe is full. A playback node that PipeWire
        doesn't schedule (no links) stops reading; after STALL seconds without progress this
        raises TimeoutError instead of blocking forever with push-to-talk held."""
        stdin = self.proc.stdin
        try:
            fd = stdin.fileno()
        except (AttributeError, OSError, ValueError):   # not a real pipe (tests)
            stdin.write(data)
            return
        view, progress = memoryview(data), time.monotonic()
        while view:
            try:
                n = os.write(fd, view)
            except BlockingIOError:
                n = 0
            if n:
                view, progress = view[n:], time.monotonic()
                continue
            if time.monotonic() - progress > self.STALL:
                raise TimeoutError(f"the voice output took no audio for {self.STALL:g} s")
            select.select([], [fd], [], 0.05)

    def play(self, samples: np.ndarray, rate: int, before: Callable[[], None] | None = None,
             after: Callable[[], None] | None = None, interrupt: Callable[[], bool] | None = None) -> float:
        """Play samples (float32 mono) and block until done, or until `interrupt` returns true
        (checked about every 0.1 s). Returns seconds played; `interrupted` says whether it was
        cut off. `after` runs however playback ends."""
        self.interrupted = False
        if len(samples) == 0 or rate <= 0:
            return 0.0
        if rate != self.rate:
            n = int(len(samples) * self.rate / rate)
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples)
        samples = np.clip(samples, -1, 1).astype(np.float32)
        with self._lock:
            if self.proc is None or (self.proc.poll() is not None):
                self._restart(f"pw-cat exited (code {self.proc.poll() if self.proc else None})")
            try:
                if before:
                    before()
                # Push-to-talk is down: Steam opens its microphone stream now. Link it before speaking.
                if not self.links.link_now(self.NODE, STEAM_APP, timeout=1.0):
                    log.info("No Steam microphone stream appeared; the voice goes only to the game's own input")
                if getattr(self.links, "status", {}).get(self.NODE) == 0:
                    raise RuntimeError("the voice isn't connected: neither the game nor Steam has a "
                                       "microphone stream open (is push-to-talk bound to +voicerecord?)")
                t0 = time.monotonic()
                pad = np.zeros(int(self.rate * 0.05), np.float32)
                data = np.concatenate([pad, samples, pad]).tobytes()
                step = self.rate // 10 * 4
                written = 0
                for k in range(0, len(data), step):
                    if interrupt is not None and interrupt():
                        self.interrupted = True   # someone talks over us: stop, like a person would
                        break
                    try:
                        self._write(data[k:k + step])
                    except (TimeoutError, OSError) as exc:   # stalled, or pw-cat died (BrokenPipe)
                        self._restart(str(exc))
                        raise RuntimeError(f"voice output failed after {written / 4 / self.rate:.1f} s: {exc}") from exc
                    written = k + step
                    # pace roughly at real time so push-to-talk timing is right
                    ahead = (k + step) / 4 / self.rate - (time.monotonic() - t0)
                    if ahead > 0.25:
                        time.sleep(ahead - 0.25)
                dur = min(len(data), written) / 4 / self.rate
                left = dur - (time.monotonic() - t0) + 0.15
                if left > 0:
                    time.sleep(left)
            finally:
                if after:
                    after()
        return dur

    def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
            self.proc = None


def bearing_text(b: float) -> str:
    if abs(b) < 7:
        return "ahead/behind"
    return f"{abs(b):.0f}° {'right' if b > 0 else 'left'}"


def mirror_behind(b: float) -> float:
    """The other bearing consistent with the same stereo pan (sound behind the player)."""
    return math.copysign(180 - abs(b), b) if b else 180.0
