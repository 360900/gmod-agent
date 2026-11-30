"""Local speech and sound models through sherpa-onnx: sound tagging, voice-chat transcription
and text-to-speech. Models download once into ~/.local/share/gmod-agent/models."""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import re
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from .textfold import fold

log = logging.getLogger(__name__)

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
# Pocket TTS english_2026-10 (Kyutai; weights CC-BY-4.0, credit "Pocket TTS by Kyutai") as an int8
# export for sherpa-onnx. sherpa-onnx's own release has only the January model, which garbles
# short lines; this third-party export (Hugging Face user Duf-1) is pinned to one revision and
# checked against its SHA-256.
POCKET_URL = ("https://huggingface.co/Duf-1/pocket-tts-sherpa-onnx/resolve/"
              "d92afeb9a95280981a81ab4af17f5fd665312419/pocket-english-int8.tar.bz2")
# Voices Pocket TTS speaks in: recordings from Kyutai's tts-voices repository, all CC0 (the
# voice-donations set, and developer-1, one of Kyutai's own recordings for unmute.sh).
_TTS_VOICES = "https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a/"
POCKET_VOICES = {   # lowercase name -> (display name, file in tts-voices, sha256)
    "mrhat": ("MrHat", "voice-donations/MrHat_enhanced.wav",
              "4e9ae0d0c761e5e840d7d2eb6bc130967de89ffe3cd5911402fefdd5b32d4e02"),
    "greggy": ("Greggy", "voice-donations/Greggy_enhanced.wav",
               "c9904c47a2755bf052219882e2c2c592b500a16678c3d3d4783711cbbd8d115a"),
    "stone": ("STONE", "voice-donations/STONE_enhanced.wav",
              "f602e360c74da80df23071d53c0b7c21e3303f47e05196b6e91afa990de23781"),
    # unscripted, casual talk; the file is named .mp3 but is a 48 kHz WAV
    "developer-1": ("developer-1", "unmute-prod-website/developer-1.mp3",
                    "5144954e57db23d4ab3d695c0660cbc4f6012fcae434a4de6be51cdc677dc1be"),
}
DEFAULT_VOICE = "pocket"               # Pocket TTS english_2026-10 speaking as MrHat
FALLBACK_VOICE = "kokoro:am_michael"   # when Pocket can't be downloaded or loaded

# name -> (URL, or a path under BASE; local file or folder; SHA-256 of the download or None)
MODELS = {
    "vad": ("asr-models/silero_vad.onnx", "silero_vad.onnx", None),
    "asr": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", None),
    "tts": ("tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2", "vits-piper-en_US-libritts_r-medium", None),
    "kokoro": ("tts-models/kokoro-multi-lang-v1_0.tar.bz2", "kokoro-multi-lang-v1_0", None),
    "pocket": (POCKET_URL, "pocket-tts-english-2026-10-int8",
               "ed60aa4f7ad21c4dd460c5324ba0ee8e2bb3a5dc4acb0dfeb04504c526fabb45"),
    **{f"pocket-voice-{key}": (_TTS_VOICES + file, f"pocket-voices/{name}.wav", sha)
       for key, (name, file, sha) in POCKET_VOICES.items()},
    "lexicon": ("tts-models/lexicon-en-us.txt", "lexicon-en-us.txt", None),
    "tagger": ("audio-tagging-models/sherpa-onnx-ced-small-audio-tagging-2024-04-19.tar.bz2",
               "sherpa-onnx-ced-small-audio-tagging-2024-04-19", None),
}


def models_dir() -> Path:
    from .winutil import data_dir

    path = data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure(name: str) -> Path:
    """Download and unpack a model if missing (once: later starts work offline); return its
    path. Downloads with a known SHA-256 are checked before anything is unpacked."""
    url_path, local, sha256 = MODELS[name]
    root = models_dir()
    target = root / local
    if target.exists():
        return target
    url = url_path if "://" in url_path else BASE + url_path
    archive = url_path.endswith(".tar.bz2")
    tmp = root / (Path(url_path).name + ".part")
    log.info("Downloading %s ...", url)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            last = 0.0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total and time.monotonic() - last > 2:
                    last = time.monotonic()
                    log.info("  %s: %d%%", local, done * 100 // total)
        if sha256 and digest.hexdigest() != sha256:
            raise RuntimeError(f"{url} has SHA-256 {digest.hexdigest()}, expected {sha256}: not using it")
        target.parent.mkdir(parents=True, exist_ok=True)
        if archive:
            # unpack next to the target, then move it in place: an interrupted unpack never
            # looks like a finished model
            unpack = root / (local + ".unpack")
            shutil.rmtree(unpack, ignore_errors=True)
            with tarfile.open(tmp) as tar:
                tar.extractall(unpack, filter="data")
            inner = [p for p in unpack.iterdir()]
            (inner[0] if len(inner) == 1 and inner[0].is_dir() else unpack).rename(target)
            shutil.rmtree(unpack, ignore_errors=True)
        else:
            tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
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


_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def ordinal_words(n: int) -> str:
    """21 -> "twenty first"."""
    *head, last = number_words(n).split()
    last = _ORDINAL.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join([*head, last])


GAME_WORDS = {
    "ttt": "T T T", "gmod": "gee mod", "rdm": "R D M", "kos": "K O S", "afk": "A F K", "gg": "G G",
    "lol": "L O L", "c4": "C four", "dna": "D N A", "hp": "H P", "traitor": "traitor", "detective": "detective",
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
    # plurals of spelled letters the dictionary lacks ("NPCs" is said "N P C's")
    "i's": "ˈ I z", "r's": "ˈ ɑ ɹ z", "v's": "v ˈ i z", "w's": "d ˈ ʌ b ᵊ l j u z", "z's": "z ˈ i z",
}
NOT_ACRONYMS = {"as", "is", "us"}   # capitalized words that look like a letter's plural ("Ts")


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


def pocket_reference(voice: str = "") -> Path:
    """The recording Pocket TTS speaks in: a donated voice by name (MrHat when empty), or a WAV file."""
    key = (voice or "mrhat").lower()
    if key in POCKET_VOICES:
        return ensure(f"pocket-voice-{key}")
    path = Path(voice).expanduser()
    if not path.is_file():
        raise ValueError(f"unknown Pocket TTS voice {voice!r}: use one of "
                         + ", ".join(v[0] for v in POCKET_VOICES.values()) + ", or the path of a WAV file")
    return path


class Voice:
    """Text to speech through sherpa-onnx: Pocket TTS (Kyutai, the default and most natural: it
    speaks in the voice of a short recording), Kokoro or Piper (fastest on CPU).
    `spec` is "pocket" (Pocket TTS english_2026-10 as MrHat, a CC0 donated voice),
    "pocket:<name>" (MrHat, Greggy, STONE or developer-1), "pocket:<wav file>",
    "kokoro:<voice>" (e.g. kokoro:am_michael) or "piper:<speaker id>"; None or "" is the default.
    `speed` applies to Kokoro and Piper; Pocket TTS ignores it (it keeps the pace of the
    recording). Kokoro and Piper drop unknown words silently, so those are derived from known
    ones or spelled out; game words get pronunciations. Pocket TTS reads any word itself, but
    game acronyms are spelled for it (it says KOS as "coss", K O S right)."""

    def __init__(self, spec: str | None = None, speed: float = 1.26, threads: int = 4):
        import sherpa_onnx as so

        self.so = so
        self.speed = speed
        self.spec = spec or DEFAULT_VOICE
        engine, _, voice = self.spec.partition(":")
        self.engine = engine
        self.reference = None
        if engine == "pocket":
            ref = pocket_reference(voice)   # an unknown voice fails before the big download
            d = ensure("pocket")
            decoder = d / "decoder.int8.onnx" if (d / "decoder.int8.onnx").exists() else d / "decoder.onnx"
            model = so.OfflineTtsModelConfig(
                pocket=so.OfflineTtsPocketModelConfig(
                    lm_flow=str(d / "lm_flow.int8.onnx"), lm_main=str(d / "lm_main.int8.onnx"),
                    encoder=str(d / "encoder.onnx"), decoder=str(decoder),
                    text_conditioner=str(d / "text_conditioner.onnx"), vocab_json=str(d / "vocab.json"),
                    token_scores_json=str(d / "token_scores.json")),
                num_threads=threads, provider=_provider())
            # at the model's 24 kHz, so sherpa-onnx doesn't resample (and log it) for every line
            self.reference = _resample(*_read_wav(ref), 24000)
            self.sid, lexicons, self.learned = 0, [], None
        elif engine not in ("kokoro", "piper"):
            raise ValueError(f"unknown voice {self.spec!r}: use pocket, pocket:<name or wav>, "
                             "kokoro:<voice> or piper:<speaker id>")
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
        """The line as the engine should get it: numbers, ordinals and percentages in words,
        game acronyms spelled, accents and typographic quotes folded to ASCII, and (Kokoro,
        Piper) every word in the dictionary, derived from known words, or spelled."""
        text = fold(text)   # I’m -> I'm, José -> Jose, Привет -> Privet
        text = re.sub(r"H\.?U\.?G\.?E\.?(-?249)?", "huge", text, flags=re.I)
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)            # 1,000 HP
        text = re.sub(r"(\d)\.(\d)", r"\1 point \2", text)         # Sonnet 5.5: "five point five"
        text = re.sub(r"(\d)\s*%", r"\1 percent", text).replace("%", " percent ").replace("&", " and ")
        text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ordinal_words(int(m[1])), text, flags=re.I)
        text = re.sub(r"([a-z])([A-Z]{2,})", r"\1 \2", text)      # ChatGPT: "Chat GPT"
        pocket = self.engine == "pocket"
        learned: dict[str, str] = {}
        out = []
        for tok in re.findall(r"'?[A-Za-z]+(?:'[A-Za-z]+)*'?|\d+|[.,!?;:]", text):
            bare = tok.strip("'")     # 'traitor', players': the quotes aren't part of the word
            low = bare.lower()
            if tok.isdigit():
                out.append(number_words(int(tok)))
            elif bare == "ID":        # identify (a body), not "id"
                out.append("I D")
            elif spelled := self._acronym_plural(bare):
                out.append(spelled)   # NPCs, Ts, GPT's: "N P C's"
            elif not bare[0].isalnum():
                out.append(tok)
            elif pocket:
                out.append(GAME_WORDS.get(low, bare))
            elif tok.lower() in self.words:
                out.append(tok)       # 'em, 'cause: the dictionary has them with the quote
            elif low in self.words:
                out.append(bare)
            elif low in GAME_WORDS:
                out.append(GAME_WORDS[low])
            elif self.learned is not None and not (bare.isupper() and len(bare) <= 4) and (
                    (ph := derive(low, self.lex)) or (ph := self._predict(low))):
                learned[low] = ph   # someone's, danstorm: built from known words; names: predicted
                out.append(low)
            else:
                out.append(" ".join(c for c in bare.upper() if c.isalpha()))  # spell acronyms and gibberish
        if learned:
            self._learn(learned)
        text = re.sub(r"\s+([.,!?;:])", r"\1", " ".join(out)).strip(" ,;:")
        if pocket and re.search(r"[A-Za-z0-9]", text):
            # as Pocket TTS's own front end does: a capital first letter and a final stop
            text = text[0].upper() + text[1:]
            if text[-1] not in ".!?":
                text += "."
        return text

    def _acronym_plural(self, word: str) -> str | None:
        """Plurals and possessives of acronyms, spelled with the last letter's plural: "NPCs",
        "GPT's" -> "N P C's", "G P T's"; "Ts" (Traitors) -> "T's". None for other words."""
        m = re.fullmatch(r"([A-Z]{1,5})('?s)", word)
        if not m:
            return None
        core = m[1]
        if len(core) == 1 and (word.lower() in NOT_ACRONYMS or word.lower() in self.words):
            return None   # "Is", "As": a word that starts a sentence
        if len(core) == 5 and core.lower() in self.words:
            return None   # "TRAINs" is shouting, not an acronym
        last = core[-1] + "'s"
        if self.engine != "pocket" and last.lower() not in self.words:
            return None
        return " ".join([*core[:-1], last])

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
        """Samples (float32 mono) and their rate; no samples (rate 0) when nothing in the line
        can be spoken (only emoji, say)."""
        line = self.normalize(text)
        if not re.search(r"[A-Za-z0-9]", line):
            return np.zeros(0, np.float32), 0
        g = self.so.GenerationConfig()
        g.sid = self.sid
        g.speed = self.speed
        if self.reference is not None:
            g.reference_audio, g.reference_sample_rate = self.reference
        if self.engine == "pocket":
            # upstream's default for this model (sherpa-onnx's is 0.7: less steady). `extra` is
            # handed out as a copy, so the whole dict has to be assigned.
            g.extra = {"temperature": "0.3"}
        a = self.tts.generate(line, g)
        return np.asarray(a.samples, np.float32), a.sample_rate


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """A PCM WAV file (8, 16, 24 or 32 bit) as float32 mono samples and their rate."""
    import wave

    try:
        with wave.open(str(path)) as w:
            width, channels, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"{path}: not a PCM WAV file ({exc})") from None
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw[: len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / (1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2 ** 31
    else:
        raise ValueError(f"{path}: {width * 8}-bit samples are not supported")
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(1)
    return x, rate


def _resample(x: np.ndarray, rate: int, to: int) -> tuple[np.ndarray, int]:
    """Band-limited resampling of a short clip through the FFT."""
    if rate == to or len(x) == 0:
        return x, rate
    n = int(round(len(x) * to / rate))
    spec = np.fft.rfft(x)
    keep = min(len(spec), n // 2 + 1)
    y = np.fft.irfft(spec[:keep], n) * (n / len(x))
    return y.astype(np.float32), to


def load_voice(spec: str | None = None) -> tuple[Voice, str]:
    """The voice for `spec`, warmed up. A Pocket TTS voice that can't be downloaded or loaded
    falls back to Kokoro am_michael. Returns (voice, a warning when it fell back, else "")."""
    spec = spec or DEFAULT_VOICE
    try:
        voice = Voice(spec)
        voice.synth("Ready.")   # warm up (the first run takes most of a second)
        return voice, ""
    except Exception as exc:
        if not spec.startswith("pocket"):
            raise
        log.warning("Pocket TTS voice %s unavailable (%s); speaking with %s instead", spec, exc, FALLBACK_VOICE,
                    exc_info=not isinstance(exc, (OSError, ValueError)))
        voice = Voice(FALLBACK_VOICE)
        voice.synth("Ready.")
        return voice, f"Voice {spec} unavailable ({exc}); speaking with {FALLBACK_VOICE} instead"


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
        self.states: dict[int, str] = {}     # ticket -> queued | speaking | spoken | cut off | dropped | failed
        self._tickets = 0
        self._cancelled = 0
        self._current = 0                    # the ticket being spoken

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
                self.voice, warning = load_voice(g.cfg.voice)
                if warning:
                    g.events.add("system", warning)
                focus = getattr(g, "focus", None)
                if focus is not None and hasattr(focus, "listeners"):
                    focus.listeners.append(self._on_focus)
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

    def _wait_for_quiet(self, gap: float = 0.6, max_wait: float = 6.0) -> bool:
        """Don't talk over people: wait until nobody has spoken for `gap` seconds (at most
        `max_wait`, so constant chatter can't silence us forever). Returns whether it got quiet;
        if not, the line goes out over the chatter and isn't cut off by it (see _speak_loop)."""
        tr = self.transcriber
        if tr is None:
            return True
        deadline = time.monotonic() + max_wait
        while tr.active or time.monotonic() - tr.last_active < gap:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def _heard(self, text: str, seconds: float) -> None:
        """A transcribed line, with who said it when the voice panels showed it."""
        if not self._on("listen"):   # deafened from the web UI's settings
            return
        per = getattr(self.game, "perception", None)
        names = per.speakers(time.monotonic() - seconds - 0.5) if per is not None else []
        self.game.events.add("heard", text, seconds=round(seconds, 1), speakers=names)

    GAP = 4.0   # seconds of silence between our own lines: no wall of talk (the server bans spam)

    def say(self, text: str, team: bool = False, urgent: bool = False) -> int:
        """Queue a line; returns how many lines are ahead of it (see say_line)."""
        ahead = 0 if urgent else self._q.qsize() + (1 if self.speaking else 0)
        self.say_line(text, team, urgent)
        return min(ahead, 2)

    def say_line(self, text: str, team: bool = False, urgent: bool = False) -> int:
        """Queue a line and return its ticket: state(ticket) says how it's going (queued,
        speaking, spoken, cut off, dropped, failed) and cancel(ticket) takes it back or stops it
        mid-line. Only the newest two wait: older ones are dropped, a stale line is worse
        than none. An urgent line (a KOS call) goes out at once: what waits is dropped, what is
        being said is cut, and it neither waits for a pause nor stops when talked over."""
        if urgent:
            self._cancelled = self._current
        while self._q.qsize() >= (0 if urgent else 2):
            try:
                old = self._q.get_nowait()
                self.states[old[0]] = "dropped"
            except queue.Empty:
                break
        self._tickets += 1
        t = self._tickets
        if not self._on("speak"):   # muted from the web UI's settings
            self.states[t] = "dropped"
            return t
        self.states[t] = "queued"
        if len(self.states) > 200:
            for k in sorted(self.states)[:100]:
                del self.states[k]
        self._q.put((t, text, team, urgent))
        return t

    def state(self, ticket: int) -> str:
        return self.states.get(ticket, "dropped")

    def cancel(self, ticket: int) -> None:
        """Take a line back: dropped if it hasn't started, stopped at once if it's playing."""
        st = self.states.get(ticket)
        if st == "queued":
            self.states[ticket] = "dropped"
        elif st == "speaking":
            self._cancelled = ticket

    def _on(self, part: str) -> bool:
        """Whether speaking or listening is on in the settings (the web UI turns them off live)."""
        return getattr(getattr(getattr(self, "game", None), "cfg", None), part, True)

    def hush(self) -> None:
        """Speaking was turned off: every waiting line is dropped and the one playing stops."""
        for t, st in list(self.states.items()):
            if st in ("queued", "speaking"):
                self.cancel(t)

    BARGE_IN_AFTER = 0.4  # seconds into a line before someone talking stops it

    def _press_ptt(self, ptt: int) -> None:
        """Push-to-talk down, as a protected key: the hold watchdog leaves it alone."""
        self.game.check_input()
        self.game.input.press(ptt, protected=True)

    def _release_ptt(self, ptt: int) -> None:
        self.game.input.release(ptt, protected=True)

    def _on_focus(self, focused: bool) -> None:
        """The game lost focus: let go of push-to-talk at once (it would type into the other
        window); the line playing stops on its next check."""
        inp = getattr(self.game, "input", None)
        if not focused and inp is not None:
            for code in list(getattr(inp, "protected", ())):
                inp.release(code, protected=True)

    def _speak_loop(self) -> None:
        while True:
            ticket, text, team, urgent = self._q.get()
            if self.states.get(ticket) == "dropped":
                continue
            pause = self.GAP - (time.monotonic() - getattr(self, "_last_end", 0.0))
            if pause > 0 and not urgent:
                time.sleep(pause)
            if self.states.get(ticket) == "dropped":
                continue
            self.states[ticket] = "speaking"
            self._current = ticket
            try:
                self.states[ticket] = self._speak(text, team, ticket, urgent)
            except Exception:
                log.exception("speaking failed")
                self.states[ticket] = "failed"
            finally:
                self.speaking = False
                self._last_end = time.monotonic()

    def _speak(self, text: str, team: bool, ticket: int = 0, urgent: bool = False) -> str:
        """Say one line. The event says how it went: "said" only when all of it went out (or
        "said ... (cut off ...)" with what stopped it), a system event when nothing did."""
        g = self.game
        who = "(to Traitors) " if team else ""
        try:
            samples, rate = self.voice.synth(text)
        except Exception as exc:
            log.exception("TTS failed")
            g.events.add("system", f"Could not say {text!r}: text-to-speech failed ({exc})")
            return "failed"
        if len(samples) == 0 or rate <= 0:
            g.events.add("system", f"Nothing to say in {text!r}: it has no words that can be spoken")
            return "failed"
        if self.rvc is not None and self.rvc.ready:
            try:
                samples, rate = self.rvc.convert(samples, rate)
            except Exception as exc:
                log.warning("voice conversion failed, speaking unconverted: %s", exc)
        # Traitor voice: holding Shift (+speed) as a Traitor talks to Traitors only.
        ptt = g.input.code("shift" if team else g.cfg.ptt_key)
        quiet = False if urgent else self._wait_for_quiet()      # not quiet: it goes out over the talk, uncut
        tr = self.transcriber
        state = {"t0": None, "why": ""}

        def before():
            g.check_overlay_now()   # push-to-talk into an open Steam overlay would type there
            self._press_ptt(ptt)
            time.sleep(0.2)  # the voice channel opens a moment after the key goes down
            state["t0"] = time.monotonic()

        def after():
            self._release_ptt(ptt)

        def interrupt() -> bool:
            if ticket and self._cancelled == ticket:
                state["why"] = "you cancelled the line"
            elif not g.input_allowed():
                state["why"] = "the game lost focus or input was paused"
            elif ptt not in getattr(g.input, "protected", (ptt,)):
                state["why"] = "push-to-talk was released"
            elif (quiet and tr is not None and tr.active and state["t0"] is not None
                  and time.monotonic() - state["t0"] > self.BARGE_IN_AFTER):
                # Someone talks over us: stop, like a person would. Not when the line had to go
                # out over constant chatter: that would cut every line off at once.
                state["why"] = "someone started talking, so you stopped"
            return bool(state["why"])

        self.speaking = True
        total = len(samples) / rate
        try:
            played = g.speaker.play(samples, rate, before, after, interrupt=interrupt)
        except Exception as exc:
            self._release_ptt(ptt)
            g.events.add("system", f"Could not say {who}{text!r}: {exc}")
            return "failed"
        if getattr(g.speaker, "interrupted", False):
            g.events.add("said", f"{who}{text} (cut off after {min(played, total):.1f} of {total:.1f} s: "
                                 f"{state['why'] or 'playback stopped'})")
            return "cut off"
        g.events.add("said", who + text)
        return "spoken"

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
