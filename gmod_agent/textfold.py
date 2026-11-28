"""Folding text to plain ASCII where it has to be typed or spoken: typographic punctuation
(’ “ — …), accented letters (José), Cyrillic names. Used by chat typing and text-to-speech."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable

PUNCT = {
    "’": "'", "‘": "'", "‚": ",", "‛": "'", "ʼ": "'", "′": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"', "″": '"',
    "—": "-", "–": "-", "‐": "-", "‑": "-", "‒": "-", "−": "-", "―": "-",
    "…": "...", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", "​": "",
    "•": "*", "×": "x",
}
LETTERS = {
    "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
    "ł": "l", "Ł": "L", "þ": "th", "Þ": "Th", "ð": "d", "Ð": "D", "ı": "i", "ħ": "h", "Ħ": "H",
}
_CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
                "a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya i yi ye g".split(),
                strict=True))
_CYR = {k: ("" if v == "_" else v) for k, v in _CYR.items()}
_CYR.update({k.upper(): v.capitalize() for k, v in _CYR.items()})


def ascii_of(ch: str) -> str | None:
    """A plain-ASCII stand-in for one character (é -> e, ’ -> ', Ж -> Zh), or None."""
    if ch in PUNCT:
        return PUNCT[ch]
    if ch in LETTERS:
        return LETTERS[ch]
    if ch in _CYR:
        return _CYR[ch]
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
    return base if base and base.isascii() and base.isprintable() else None


def fold(text: str, keep: Callable[[str], bool] = str.isascii) -> str:
    """Replace every character `keep` rejects with its ASCII stand-in, when there is one and
    `keep` accepts all of it. Characters without one stay as they are."""
    out = []
    for ch in text:
        if keep(ch):
            out.append(ch)
            continue
        alt = ascii_of(ch)
        out.append(alt if alt is not None and all(keep(c) for c in alt) else ch)
    return "".join(out)


def droppable(ch: str) -> bool:
    """Emoji, symbols and invisible joiners: fine to leave out of a chat message."""
    cat = unicodedata.category(ch)
    return cat[0] == "S" or cat in ("Mn", "Me", "Cf", "Cs", "Co") or 0xFE00 <= ord(ch) <= 0xFE0F
