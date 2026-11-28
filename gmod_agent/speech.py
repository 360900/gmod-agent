"""Local speech and sound models through sherpa-onnx: sound tagging, voice-chat transcription
and text-to-speech. Models download once into ~/.local/share/gmod-agent/models."""

from __future__ import annotations

import logging
import os
import queue
import re
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
MODELS = {
    "vad": ("asr-models/silero_vad.onnx", "silero_vad.onnx"),
    "asr": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
    "tts": ("tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2", "vits-piper-en_US-libritts_r-medium"),
    "kokoro": ("tts-models/kokoro-multi-lang-v1_0.tar.bz2", "kokoro-multi-lang-v1_0"),
    "pocket": ("tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2", "sherpa-onnx-pocket-tts-int8-2026-01-26"),
    "lexicon": ("tts-models/lexicon-en-us.txt", "lexicon-en-us.txt"),
    "tagger": ("audio-tagging-models/sherpa-onnx-ced-small-audio-tagging-2024-04-19.tar.bz2",
               "sherpa-onnx-ced-small-audio-tagging-2024-04-19"),
}


def models_dir() -> Path:
    from .winutil import data_dir

    path = data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure(name: str) -> Path:
    """Download and unpack a model if missing; return its path."""
    url_path, local = MODELS[name]
    root = models_dir()
    target = root / local
    if target.exists():
        return target
    url = BASE + url_path
    tmp = root / (Path(url_path).name + ".part")
    log.info("Downloading %s ...", url)
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last = 0.0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and time.monotonic() - last > 2:
                last = time.monotonic()
                log.info("  %s: %d%%", local, done * 100 // total)
    if url_path.endswith(".tar.bz2"):
        with tarfile.open(tmp) as tar:
            tar.extractall(root, filter="data")
        tmp.unlink()
    else:
        tmp.rename(target)
    if not target.exists():
        raise RuntimeError(f"{url} did not contain {local}")
    return target


# sound tagging ------------------------------------------------------------------------
# AudioSet class -> short game-oriented label. Unlisted classes keep their own name.
SIMPLE = {
    "Gunshot, gunfire": "gunshot", "Machine gun": "gunshot", "Fusillade": "gunshot",
    "Artillery fire": "gunshot", "Cap gun": "gunshot", "Gun": "gunshot",
    "Explosion": "explosion", "Burst, pop": "explosion", "Boom": "explosion",
    "Walk, footsteps": "footsteps", "Run": "footsteps", "Shuffle": "footsteps",
    "Screaming": "scream", "Yell": "scream", "Shout": "scream", "Groan": "pain", "Grunt": "pain",
    "Speech": "speech", "Male speech, man speaking": "speech", "Female speech, woman speaking": "speech",
    "Conversation": "speech", "Narration, monologue": "speech", "Child speech, kid speaking": "speech",
    "Beep, bleep": "beeping", "Alarm": "alarm", "Smoke detector, smoke alarm": "alarm", "Buzzer": "alarm",
    "Music": "music", "Glass": "glass", "Shatter": "glass", "Breaking": "breaking",
    "Door": "door", "Slam": "door", "Knock": "knock", "Thump, thud": "thud",
    "Fire": "fire", "Crackle": "fire", "Ricochet": "ricochet", "Whoosh, swoosh, swish": "whoosh",
    "Mechanisms": "mechanism", "Clicking": "click", "Tick": "tick", "Tick-tock": "tick",
    "Splash, splatter": "splash", "Water": "water", "Vehicle": "vehicle", "Silence": "silence",
    "Clip-clop": "footsteps", "Horse": "footsteps", "Slap, smack": "impact", "Whack, thwack": "impact",
    "Heart murmur": "thud", "Heart sounds, heartbeat": "thud", "Wood": "impact", "Bang": "gunshot",
    "Pink noise": "noise", "Chop": "impact", "Clang": "metal impact", "Ding": "ding", "Jingle, tinkle": "jingle",
}
# Labels that describe the recording rather than the source; the next label is more useful.
GENERIC = {
    "Sound effect", "Inside, small room", "Inside, large room or hall", "Inside, public space",
    "Outside, urban or manmade", "Outside, rural or natural", "Noise", "Environmental noise", "Static",
    "Hum", "Mains hum", "Echo", "Reverberation", "White noise", "Pink noise", "Silence", "Drum machine",
    "Electronic music", "Video game music", "Sampler", "Synthesizer",
}
MIN_PROB = 0.12


class Tagger:
    def __init__(self, threads: int = 2):
        import sherpa_onnx as so

        d = ensure("tagger")
        self.at = so.AudioTagging(so.AudioTaggingConfig(
            model=so.AudioTaggingModelConfig(ced=str(d / "model.onnx"), num_threads=threads),
            labels=str(d / "class_labels_indices.csv"), top_k=5))
        self._lock = threading.Lock()

    def classify(self, wave16k: np.ndarray) -> list[tuple[str, float]]:
        if len(wave16k) < 16000 * 0.5:
            wave16k = np.pad(wave16k, (0, int(16000 * 0.5) - len(wave16k)))
        with self._lock:
            s = self.at.create_stream()
            s.accept_waveform(16000, wave16k.astype(np.float32))
            res = self.at.compute(s)
        out: list[tuple[str, float]] = []
        for e in res:
            if e.name in GENERIC or e.prob < MIN_PROB:
                continue
            name = SIMPLE.get(e.name, e.name.lower())
            if not any(n == name for n, _ in out):
                out.append((name, round(float(e.prob), 2)))
        return out or [("unknown", 0.0)]


# voice chat transcription ---------------------------------------------------------------
class Transcriber:
    """Silero VAD finds utterances; Parakeet transcribes each one (~0.3 s after it ends)."""

    def __init__(self, on_text, threads: int = 4):
        import sherpa_onnx as so

        vc = so.VadModelConfig()
        vc.silero_vad.model = str(ensure("vad"))
        vc.silero_vad.min_silence_duration = 0.3
        vc.silero_vad.min_speech_duration = 0.25
        vc.silero_vad.threshold = 0.5
        vc.sample_rate = 16000
        self.vad = so.VoiceActivityDetector(vc, buffer_size_in_seconds=30)
        d = ensure("asr")
        self.asr = so.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer", num_threads=threads)
        self.on_text = on_text
        self.q: queue.Queue = queue.Queue(maxsize=500)
        self.buf = np.zeros(0, np.float32)
        self.active = False
        self.last_active = 0.0   # when someone in voice chat was last talking
        threading.Thread(target=self._loop, daemon=True, name="asr").start()

    def feed(self, samples: np.ndarray) -> None:
        try:
            self.q.put_nowait(samples)
        except queue.Full:
            pass

    def _loop(self) -> None:
        while True:
            self.buf = np.concatenate([self.buf, self.q.get()])
            while len(self.buf) >= 512:
                self.vad.accept_waveform(self.buf[:512])
                self.buf = self.buf[512:]
            self.active = self.vad.is_speech_detected()
            if self.active:
                self.last_active = time.monotonic()
            while not self.vad.empty():
                seg = np.array(self.vad.front.samples, np.float32)
                self.vad.pop()
                try:
                    s = self.asr.create_stream()
                    s.accept_waveform(16000, seg)
                    self.asr.decode_stream(s)
                    text = s.result.text.strip()
                except Exception:
                    log.exception("transcription failed")
                    continue
                if len(re.sub(r"\W", "", text)) >= 2:
                    self.on_text(text, len(seg) / 16000)


# text to speech -------------------------------------------------------------------------
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    for size, word in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + word + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


GAME_WORDS = {
    "ttt": "T T T", "gmod": "gee mod", "rdm": "R D M", "kos": "K O S", "afk": "A F K", "gg": "G G",
    "lol": "lol", "c4": "C four", "dna": "D N A", "hp": "H P", "traitor": "traitor", "detective": "detective",
    "innocent": "innocent", "kos'd": "K O S'd", "pls": "please", "ty": "thank you", "np": "no problem",
    "wtf": "what the heck", "omg": "oh my god", "idk": "I don't know", "btw": "by the way",
}


# Pronunciations for game words the voices' dictionaries lack, in Kokoro's phoneme notation
# (built from the sounds of words it does know: "Deagle" = dee + gull).
KOKORO_EXTRA = {
    "deagle": "d ˈ i ɡ ə l", "deagles": "d ˈ i ɡ ə l z", "glock": "ɡ l ˈ ɑ k", "famas": "f ˈ æ m ə s",
    "aug": "ˈ ɔ ɡ", "kos": "k ˈ A ˈ O ˈ ɛ s", "rdm": "ˈ ɑ ɹ d ˈ i ˈ ɛ m", "afk": "ˈ A ˈ ɛ f k ˈ A",
    "gmod": "ɡ ˈ i m ˈ ɑ d", "ttt": "t ˈ i t ˈ i t ˈ i",
    "rdm'd": "ˈ ɑ ɹ d ˈ i ˈ ɛ m d", "rdmed": "ˈ ɑ ɹ d ˈ i ˈ ɛ m d", "kos'd": "k ˈ A ˈ O ˈ ɛ s t",
    "kosed": "k ˈ A ˈ O ˈ ɛ s t",
    "id'd": "ˈ I d ˈ i d", "ided": "ˈ I d ˈ i d", "id'ing": "ˈ I d ˈ i ɪ ŋ",
}


VOICELESS = {"p", "t", "k", "f", "θ"}
SIBILANTS = {"s", "z", "ʃ", "ʒ", "ʧ", "ʤ"}


def _last_phone(ph: str) -> str:
    return next((t for t in reversed(ph.split()) if t not in ("ˈ", "ˌ", "ː")), "")


def _s_ending(ph: str) -> str:
    """The -s of plurals, possessives and "is": "ᵻ z" after a hiss, "s" after a voiceless sound."""
    last = _last_phone(ph)
    return "ᵻ z" if last in SIBILANTS else "s" if last in VOICELESS else "z"


def _ed_ending(ph: str) -> str:
    last = _last_phone(ph)
    return "ᵻ d" if last in ("t", "d") else "t" if last in VOICELESS | {"s", "ʃ", "ʧ"} else "d"


def derive(word: str, lex: dict[str, str], depth: int = 0) -> str | None:
    """Phonemes for a word the lexicon lacks, built from words it has: possessives and
    contractions (someone's, they'll), plurals (explosions), -ed and -ing forms, and compounds
    of two known words (danstorm). None when nothing fits: then it gets spelled out."""
    w = word.lower().strip("'")
    if w in lex:
        return lex[w]
    if depth > 1 or len(w) < 3:
        return None

    def base(b: str) -> str | None:
        return lex.get(b) or derive(b, lex, depth + 1)

    for suf, end in (("'s", None), ("s'", None), ("'ll", "l"), ("'re", "ɹ"), ("'ve", "v"), ("'d", "d"), ("'m", "m")):
        if w.endswith(suf) and (b := base(w[:-len(suf)])):
            return f"{b} {end or _s_ending(b)}"
    if w.endswith("ies") and (b := lex.get(w[:-3] + "y")):
        return f"{b} z"
    for cut in (2, 1):   # boxes / explosions
        if w.endswith("es"[-cut:]) and (b := lex.get(w[:-cut])) and (cut == 1 or _last_phone(b) in SIBILANTS):
            return f"{b} {_s_ending(b)}"
    if w.endswith("ied") and (b := lex.get(w[:-3] + "y")):
        return f"{b} d"
    if w.endswith("ed"):
        for stem in (w[:-2], w[:-1], w[:-3] if len(w) > 4 and w[-3] == w[-4] else None):
            if stem and (b := lex.get(stem)):
                return f"{b} {_ed_ending(b)}"
    if w.endswith("ing"):
        for stem in (w[:-3], w[:-3] + "e", w[:-4] if len(w) > 5 and w[-4] == w[-5] else None):
            if stem and (b := lex.get(stem)):
                return f"{b} ɪ ŋ"
    for i in range(len(w) - 3, 2, -1):   # two known words, the longer first part preferred
        left, right = lex.get(w[:i]), lex.get(w[i:])
        if left and right:
            return f"{left} {right.replace('ˈ', 'ˌ')}"
    return None


class Voice:
    """Text to speech through sherpa-onnx: Kokoro (default), Pocket TTS (Kyutai, most natural:
    it speaks in the voice of a short reference recording) or Piper (fastest on CPU).
    `spec` is "kokoro:<voice>" (e.g. kokoro:am_michael), "pocket" (the Kokoro am_michael voice as
    the reference), "pocket:<wav file>" or "piper:<speaker id>". Kokoro and Piper drop unknown
    words silently, so those are derived from known ones or spelled out; game words get
    pronunciations. Pocket TTS reads any word itself."""

    def __init__(self, spec: str = "kokoro:am_michael", speed: float = 1.26, threads: int = 4):
        import sherpa_onnx as so

        self.so = so
        self.speed = speed
        engine, _, voice = spec.partition(":")
        self.engine = engine
        self.reference = None
        if engine == "pocket":
            d = ensure("pocket")
            model = so.OfflineTtsModelConfig(
                pocket=so.OfflineTtsPocketModelConfig(
                    lm_flow=str(d / "lm_flow.int8.onnx"), lm_main=str(d / "lm_main.int8.onnx"),
                    encoder=str(d / "encoder.onnx"), decoder=str(d / "decoder.int8.onnx"),
                    text_conditioner=str(d / "text_conditioner.onnx"), vocab_json=str(d / "vocab.json"),
                    token_scores_json=str(d / "token_scores.json")),
                num_threads=threads, provider=_provider())
            self.reference = _read_wav(Path(voice)) if voice else _kokoro_reference()
            self.sid, lexicons, self.learned = 0, [], None
        elif engine == "kokoro":
            d = ensure("kokoro")
            extra = d / "lexicon-gmod-agent.txt"
            extra.write_text("".join(f"{w} {ph}\n" for w, ph in KOKORO_EXTRA.items()), encoding="utf-8")
            self.learned = d / "lexicon-gmod-agent-learned.txt"   # words derived while playing
            self.learned.touch()
            names = self._kokoro_speakers(d / "model.onnx")
            voice = voice or "am_michael"
            if voice not in names:
                raise ValueError(f"unknown Kokoro voice {voice!r}; male voices: "
                                 + ", ".join(n for n in names if n[1] == "m" and n[0] in "ab"))
            self.sid = names.index(voice)
            model = so.OfflineTtsModelConfig(
                kokoro=so.OfflineTtsKokoroModelConfig(
                    model=str(d / "model.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"),
                    lexicon=f"{extra},{self.learned},{d / 'lexicon-us-en.txt'}", lang="en-us"),
                num_threads=threads, provider=_provider())
            lexicons = [extra, self.learned, d / "lexicon-us-en.txt"]
        else:
            v = ensure("tts")
            lex = ensure("lexicon")
            model = so.OfflineTtsModelConfig(
                vits=so.OfflineTtsVitsModelConfig(model=str(next(v.glob("*.onnx"))), tokens=str(v / "tokens.txt"),
                                                  lexicon=str(lex)),
                num_threads=threads, provider=_provider())
            self.sid = int(voice or 0)
            lexicons = [lex]
            self.learned = None
        self._model = model
        self.tts = so.OfflineTts(so.OfflineTtsConfig(model=model, max_num_sentences=1))
        self.lex: dict[str, str] = {}   # word -> phonemes; earlier files win, as in sherpa-onnx
        for path in lexicons:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        self.lex.setdefault(parts[0].lower(), parts[1].strip().removeprefix("|| "))
        self.words = set(self.lex)

    @staticmethod
    def _kokoro_speakers(model_path: Path) -> list[str]:
        """Speaker names in ID order, from the model's metadata (a few KB at the file's start)."""
        import onnx

        m = onnx.load(str(model_path), load_external_data=False)
        meta = {p.key: p.value for p in m.metadata_props}
        pairs = [p.split("->") for p in meta.get("id2speaker", "").split(",") if "->" in p]
        return [name for _, name in sorted(pairs, key=lambda kv: int(kv[0]))]

    def normalize(self, text: str) -> str:
        text = re.sub(r"H\.?U\.?G\.?E\.?(-?249)?", "huge", text, flags=re.I)
        text = re.sub(r"(\d)\.(\d)", r"\1 point \2", text)   # Sonnet 5.5: "five point five"
        text = re.sub(r"([a-z])([A-Z]{2,})", r"\1 \2", text)   # ChatGPT: "Chat GPT"
        learned: dict[str, str] = {}
        out = []
        for tok in re.findall(r"[A-Za-z']+|\d+|[.,!?;:]", text):
            low = tok.lower()
            if tok.isdigit():
                out.append(number_words(int(tok)))
            elif tok in ("ID", "IDs"):  # identify (a body), not "id"
                out.append("I D" + ("s" if tok.endswith("s") else ""))
            elif self.engine == "pocket" or low in self.words or low.strip("'") in self.words or not tok[0].isalnum():
                out.append(tok)
            elif low in GAME_WORDS:
                out.append(GAME_WORDS[low])
            elif self.learned is not None and not (tok.isupper() and len(tok) <= 4) and (
                    (ph := derive(low, self.lex)) or (ph := self._predict(low))):
                learned[low] = ph   # someone's, danstorm: built from known words; names: predicted
                out.append(low)
            else:
                out.append(" ".join(c for c in tok.upper() if c.isalpha()))  # spell acronyms and gibberish
        if learned:
            self._learn(learned)
        text = " ".join(out)
        return re.sub(r"\s+([.,!?;:])", r"\1", text)

    def _predict(self, word: str) -> str | None:
        """Letter-to-sound for words no dictionary has (player names). None if unavailable."""
        word = word.strip("'")
        if word.endswith("'s") and (base := self._predict(word[:-2])):
            return f"{base} {_s_ending(base)}"   # PUMBELEL's
        if not re.fullmatch(r"[a-z]{2,}", word):
            return None
        if getattr(self, "_g2p", None) is None:
            try:
                from .g2p import G2P

                self._g2p = G2P()
            except Exception as exc:
                log.warning("letter-to-sound unavailable, spelling unknown words: %s", exc)
                self._g2p = False
        return self._g2p.kokoro(word) if self._g2p else None

    def _learn(self, entries: dict[str, str]) -> None:
        """Add derived words to the learned lexicon and reload the engine (~0.7 s, once per word)."""
        with open(self.learned, "a", encoding="utf-8") as f:
            f.writelines(f"{w} {ph}\n" for w, ph in entries.items())
        self.lex.update(entries)
        self.words.update(entries)
        self.tts = self.so.OfflineTts(self.so.OfflineTtsConfig(model=self._model, max_num_sentences=1))
        log.info("Learned to say: %s", ", ".join(entries))

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        g = self.so.GenerationConfig()
        g.sid = self.sid
        g.speed = self.speed
        if self.reference is not None:
            g.reference_audio, g.reference_sample_rate = self.reference
        a = self.tts.generate(self.normalize(text), g)
        return np.asarray(a.samples, np.float32), a.sample_rate


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        return x, w.getframerate()


def _kokoro_reference(voice: str = "am_michael") -> tuple[np.ndarray, int]:
    """A few seconds of a Kokoro voice for Pocket TTS to speak in (made once, then cached)."""
    import wave

    path = models_dir() / f"pocket-reference-{voice}.wav"
    if not path.exists():
        v = Voice(f"kokoro:{voice}", speed=1.0)
        parts = []
        for line in ("Hey everyone, good to see you all here tonight.",
                     "I'll check the building on the left, and then meet you by the stairs.",
                     "That was close! Nice shot, by the way."):
            x, rate = v.synth(line)
            parts += [x, np.zeros(int(rate * 0.3), np.float32)]
        audio = np.clip(np.concatenate(parts), -1, 1)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((audio * 32767).astype(np.int16).tobytes())
    return _read_wav(path)


def _provider() -> str:
    """CPU unless GMOD_AGENT_GPU_VOICE=1 (set by --gpu-voice): a second GPU client next to the
    game has coincided with a GPU driver error that froze it. On the GPU only when this
    sherpa-onnx build supports CUDA and a CUDA device exists."""
    import ctypes.util

    if os.environ.get("GMOD_AGENT_GPU_VOICE") != "1":
        return "cpu"

    try:
        import sherpa_onnx

        libs = Path(sherpa_onnx.__file__).parent
        cuda_build = "cuda" in getattr(sherpa_onnx, "__version__", "") or any(
            "cuda" in p.name.lower() for pat in ("*.so*", "*.dll") for p in libs.rglob(pat))
    except Exception:
        cuda_build = False
    driver = ctypes.util.find_library("nvcuda" if sys.platform == "win32" else "cuda")
    return "cuda" if cuda_build and driver else "cpu"


# glue ----------------------------------------------------------------------------------
LIBRARY_MIN_SCORE = 0.5  # tuned with tools/eval_sounds.py


class SpeechSystem:
    def __init__(self, game):
        self.game = game
        self.tagger = self.transcriber = self.voice = None
        self.rvc = None  # optional voice conversion (Applio), see rvc.py
        self.library = None
        self.model = None
        self.speaking = False
        self.why_not = ""
        self._q: queue.Queue = queue.Queue()

    @property
    def can_speak(self) -> bool:
        return self.voice is not None and self.game.speaker is not None

    @property
    def can_listen(self) -> bool:
        return self.transcriber is not None

    def load(self) -> None:
        g = self.game
        if g.analyzer is not None:
            try:
                self.tagger = Tagger()
                g.analyzer.classify = self.tagger.classify
            except Exception as exc:
                log.exception("sound tagger unavailable")
                g.events.add("system", f"Sound labels unavailable: {exc}")
            # The game's own sound files identify sounds far better; build that library in the
            # background (first time ~20 s) and switch over when it's ready.
            threading.Thread(target=self._load_library, daemon=True, name="soundlib").start()
            try:
                self.transcriber = Transcriber(self._heard)
                g.analyzer.speech_sink = self.transcriber.feed
            except Exception as exc:
                log.exception("transcriber unavailable")
                g.events.add("system", f"Voice chat transcription unavailable: {exc}")
        if g.speaker is not None:
            if getattr(g.cfg, "rvc_model", None):
                try:
                    from .rvc import Converter

                    self.rvc = Converter(g.cfg.rvc_model, g.cfg.rvc_pitch)
                except Exception as exc:
                    log.warning("voice conversion unavailable: %s", exc)
                    g.events.add("system", f"Voice conversion unavailable: {exc}")
            try:
                self.voice = Voice(g.cfg.voice)
                self.voice.synth("Ready.")  # warm up (the GPU's first run takes most of a second)
                threading.Thread(target=self._speak_loop, daemon=True, name="tts").start()
            except Exception as exc:
                self.why_not = str(exc)
                log.exception("TTS unavailable")
        else:
            self.why_not = g.speaker_error or "speaking is disabled (--no-speak)"
        g.events.add("system", "Speech ready: " + ", ".join(
            n for n, ok in (("sound labels", self.tagger), ("listening", self.transcriber), ("voice", self.voice)) if ok))

    def _load_library(self) -> None:
        from . import soundlib

        from .soundmodel import SoundModel

        g = self.game
        if not g.cfg.game_dir:
            return
        model = SoundModel.load()
        if model is not None:
            self.model = model
            g.analyzer.classify = self.classify
            stale = model.meta.get("signature") != soundlib._sources_signature(g.cfg.game_dir.parent)
            g.events.add("system", f"Recognizing sounds with the trained model ({len(model.labels)} labels)"
                         + ("; the game's sound files changed since training, run `gmod-agent train-sounds` "
                            "to include new ones" if stale else ""))
        try:
            lib = soundlib.SoundLibrary.load_or_build(
                g.cfg.game_dir.parent,
                progress=lambda done, total: log.info("Indexing game sounds: %d/%d", done, total))
        except Exception as exc:
            log.exception("sound library unavailable")
            g.events.add("system", f"Game sound library unavailable: {exc}")
            return
        self.library = lib
        if self.model is None:
            g.analyzer.classify = self.classify
            g.events.add("system", f"Recognizing sounds from {len(lib.paths)} game sound files "
                                   "(`gmod-agent train-sounds` trains a more accurate model)")

    def classify(self, wave16k: np.ndarray) -> list[tuple[str, float]]:
        """Game sound library first; the generic model only for sounds that aren't game files."""
        if self.model is not None:
            return self.model.classify(wave16k) or [("unknown", 0.0)]
        hits = self.library.classify(wave16k) if self.library is not None else []
        if hits and hits[0][1] >= LIBRARY_MIN_SCORE:
            return hits[:1]  # the matcher ranks alternatives; only its best guess is a claim
        if self.tagger is not None:
            generic = self.tagger.classify(wave16k)
            if generic and generic[0][1] >= 0.5 and generic[0][0] in ("music", "speech", "alarm", "siren"):
                return generic[:1]
        return [("unknown", 0.0)]

    def _wait_for_quiet(self, gap: float = 0.6, max_wait: float = 6.0) -> None:
        """Don't talk over people: wait until nobody has spoken for `gap` seconds (at most
        `max_wait`, so constant chatter can't silence us forever)."""
        tr = self.transcriber
        if tr is None:
            return
        deadline = time.monotonic() + max_wait
        while time.monotonic() < deadline and (tr.active or time.monotonic() - tr.last_active < gap):
            time.sleep(0.05)

    def _heard(self, text: str, seconds: float) -> None:
        self.game.events.add("heard", text, seconds=round(seconds, 1))
        ev = getattr(self.game, "evidence", None)
        if ev is not None:
            ev.heard(text)

    GAP = 4.0   # seconds of silence between our own lines: no wall of talk (the server bans spam)

    def say(self, text: str, team: bool = False) -> int:
        """Queue a line; returns how many lines are ahead of it. Only the newest two wait:
        older ones are dropped, a stale line is worse than none."""
        while self._q.qsize() >= 2:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        ahead = self._q.qsize() + (1 if self.speaking else 0)
        self._q.put((text, team))
        return ahead

    def _speak_loop(self) -> None:
        g = self.game
        while True:
            text, team = self._q.get()
            pause = self.GAP - (time.monotonic() - getattr(self, "_last_end", 0.0))
            if pause > 0:
                time.sleep(pause)
            # Traitor voice: holding Shift (+speed) as a Traitor talks to Traitors only.
            ptt = g.input.code("shift" if team else g.cfg.ptt_key)
            try:
                samples, rate = self.voice.synth(text)
            except Exception:
                log.exception("TTS failed")
                continue
            if self.rvc is not None and self.rvc.ready:
                try:
                    samples, rate = self.rvc.convert(samples, rate)
                except Exception as exc:
                    log.warning("voice conversion failed, speaking unconverted: %s", exc)

            self._wait_for_quiet()

            def before():
                g.check_input()
                g.check_overlay_now()   # push-to-talk into an open Steam overlay would type there
                g.input.press(ptt)
                time.sleep(0.2)  # the voice channel opens a moment after the key goes down

            def after():
                g.input.release(ptt)

            self.speaking = True
            try:
                tr = self.transcriber
                g.speaker.play(samples, rate, before, after,
                               interrupt=(lambda: tr.active) if tr is not None else None)
                cut = " (cut off: someone started talking, so you stopped)" if getattr(g.speaker, "interrupted", False) else ""
                g.events.add("said", ("(to Traitors) " if team else "") + text + cut)
            except Exception as exc:
                g.input.release(ptt)
                g.events.add("system", f"Could not speak: {exc}")
            finally:
                self.speaking = False
                self._last_end = time.monotonic()

    def stop(self) -> None:
        if self.rvc is not None:
            self.rvc.stop()


def attach(game) -> None:
    system = SpeechSystem(game)
    game.speech = system
    # Loading takes a few seconds (and a download on first run); don't hold up the game.
    threading.Thread(target=system.load, daemon=True, name="speech-load").start()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in (sys.argv[1:] or MODELS):
        print(ensure(name))
