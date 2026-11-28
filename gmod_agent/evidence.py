"""What this round has shown: who died, who called whom KOS and why, who is proven innocent.

Fed by the console log (chat, last words, "found the body of" messages, our role), by voice
transcripts, and by the model itself (`evidence` tool: what it saw on a body search, the
scoreboard, with its own eyes). Cleared at every round boundary.

One rule acts on its own: a KOS in someone's LAST WORDS (typed as they died, shown as
"(LAST WORDS) name: ...") names their killer more reliably than anything. As Innocent or
Detective that target becomes fair game until they are proven innocent (a Detective, the
traitor tester, a body search clearing them) or dead. As Traitor it never applies: the
target may be a fellow Traitor or ourselves.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

KOS_RE = re.compile(
    r"\b(?:kos|k\.o\.s|kill on sight)\b[\s:,-]*(?:on\s+|is\s+)?(?P<a>[^\s,.!?;:]+(?:\s+[^\s,.!?;:]+)?)"
    r"|(?P<b>[^\s,.!?;:]+)\s+(?:is\s+)?kos\b"
    r"|(?P<c>[^\s,.!?;:]+)\s+(?:is\s+)?(?:a\s+)?traitor\b(?!\s+(?:buddy|room|trap|weapon))"
    r"|(?:traitor|killer|killed by|shot by|it'?s|its)\s+(?:is\s+)?(?P<d>[^\s,.!?;:]+)"
    r"|(?P<e>[^\s,.!?;:]+)\s+(?:killed|shot|stabbed|rdm'?d|rdmed)\s+me\b", re.I)
STOP_WORDS = {"me", "you", "him", "her", "them", "it", "this", "that", "the", "a", "on", "is", "he",
              "she", "they", "we", "i", "everyone", "anyone", "someone", "nobody", "u", "who", "what", "why",
              "not", "no", "yes", "lol", "guys", "bro", "pls", "please", "now"}


@dataclass
class Kos:
    target: str
    by: str
    reason: str
    t: float
    last_words: bool = False
    source: str = "chat"


@dataclass
class Round:
    started: float = field(default_factory=time.monotonic)
    dead: dict[str, str] = field(default_factory=dict)        # name -> role ("?" unknown)
    found_by: dict[str, str] = field(default_factory=dict)
    kos: list[Kos] = field(default_factory=list)
    innocent: dict[str, str] = field(default_factory=dict)    # proven innocent: name -> how
    traitors: dict[str, str] = field(default_factory=dict)    # proven Traitor: name -> how
    detectives: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)


class Evidence:
    def __init__(self, game):
        self.game = game
        self.round = Round()
        self.players: set[str] = set()     # names seen (chat, bodies, the model)
        self.my_role: str | None = None    # from the console: traitor | innocent | detective
        self._lock = threading.Lock()

    # names ----------------------------------------------------------------------------
    def see_player(self, name: str) -> None:
        name = name.strip()
        if name and len(name) <= 40:
            self.players.add(name)

    def resolve(self, word: str, known_only: bool = False) -> str | None:
        """A player name from a word someone typed or said ("bob" -> "Bobby_123"). Unknown
        words pass as names only when not `known_only`."""
        word = word.strip().strip("\"'-*~")
        w = word.lower()
        if not w or w in STOP_WORDS or len(w) < 2:
            return None
        own = (self.game.cfg.player_name or "").lower()
        names = sorted(self.players, key=len)
        for exact in (True, False):
            for n in names:
                low = n.lower()
                if (low == w) if exact else (low.startswith(w) or w in low.split() or (len(w) >= 3 and w in low)):
                    return n
        if own and (w == own or (len(w) >= 3 and w in own)):
            return self.game.cfg.player_name
        if known_only:
            return None
        return word if len(w) >= 3 else None   # someone we haven't seen named yet

    def _targets(self, text: str) -> list[str]:
        out = []
        for m in KOS_RE.finditer(text):
            raw = next((g for g in m.groups() if g), "")
            explicit = bool(m.group("a") or m.group("b"))   # "kos X" / "X kos": any name goes
            words = raw.split()
            cands = [words[0], raw] if len(words) > 1 else [raw]
            name = next((n for c in cands if (n := self.resolve(c, known_only=True))), None)
            if name is None and explicit and words:
                name = self.resolve(words[0])
            if name:
                out.append(name)
        return list(dict.fromkeys(out))

    # inputs ---------------------------------------------------------------------------
    def new_round(self) -> None:
        with self._lock:
            self.round = Round()

    def set_role(self, role: str) -> None:
        self.my_role = role.lower()

    def chat(self, name: str, text: str, team: bool = False, dead: bool = False) -> None:
        """A chat line from the console log. Dead players' chat is ghosting: never evidence."""
        self.see_player(name)
        if dead:
            return
        for target in self._targets(text):
            if target.lower() == name.lower():
                continue
            self._add_kos(Kos(target, name, f'{name} in chat: "{text[:120]}"', time.monotonic(), source="chat"))

    def heard(self, text: str) -> None:
        """Voice chat transcript (speaker unknown)."""
        if not re.search(r"\b(kos|kill on sight|traitor)\b", text, re.I):
            return
        for target in self._targets(text):
            self._add_kos(Kos(target, "someone (voice)", f'voice: "{text[:120]}"', time.monotonic(), source="voice"))

    def last_words(self, name: str, text: str) -> None:
        self.see_player(name)
        self.mark_dead(name, None)
        targets = [t for t in self._targets(text) if t.lower() != name.lower()]
        for target in targets:
            k = Kos(target, name, f'{name}\'s LAST WORDS: "{text[:120]}"', time.monotonic(), last_words=True,
                    source="last words")
            self._add_kos(k)
        g = self.game
        if targets:
            hunt = [t for t in targets if t in {h.target for h in self.hunts()}]
            if hunt:
                g.events.add("status", f"LAST WORDS KOS: {name} named {', '.join(hunt)} as they died "
                                       f"(\"{text[:80]}\"). You may hunt and shoot {', '.join(hunt)} unless "
                                       "proven innocent; make sure the name under the crosshair matches.",
                             evidence=True)
            elif self.my_role == "traitor":
                g.events.add("status", f"{name}'s last words named {', '.join(targets)} (\"{text[:80]}\"): "
                                       "innocents will hunt them now.", evidence=True)
        else:
            g.events.add("note", f"{name}'s last words: \"{text[:120]}\"", evidence=True)

    def body_found(self, finder: str, victim: str, role: str | None) -> None:
        self.see_player(finder)
        self.see_player(victim)
        with self._lock:
            self.round.found_by[victim] = finder
        self.mark_dead(victim, role)
        if role == "traitor":
            self.mark("traitor", victim, f"body found by {finder}: a Traitor")
        elif role in ("innocent", "detective"):
            self.mark("innocent", victim, f"body found by {finder}: {role}")

    def mark_dead(self, name: str, role: str | None) -> None:
        with self._lock:
            old = self.round.dead.get(name)
            self.round.dead[name] = role or old or "?"

    def mark(self, kind: str, who: str, why: str = "") -> str:
        """From the model or the parsers: innocent | detective | traitor | kos | clear | suspect | dead | note."""
        kind = kind.lower().strip()
        who = (self.resolve(who) or who).strip() if who else ""
        r = self.round
        with self._lock:
            if kind in ("innocent", "detective"):
                r.innocent[who] = why or kind
                if kind == "detective":
                    r.detectives.add(who)
                r.traitors.pop(who, None)
            elif kind == "traitor":
                r.traitors[who] = why or "proven"
                r.innocent.pop(who, None)
            elif kind == "dead":
                r.dead[who] = r.dead.get(who, "?")
            elif kind == "clear":
                r.kos = [k for k in r.kos if k.target.lower() != who.lower()]
                r.traitors.pop(who, None)
            elif kind in ("note", "suspect"):
                r.notes.append(f"{'suspect ' + who + ': ' if kind == 'suspect' else ''}{why or who}"[:200])
                del r.notes[:-12]
            elif kind == "kos":
                pass
            else:
                return f"unknown kind {kind!r}"
        if who:
            self.see_player(who)
        if kind == "kos":
            self._add_kos(Kos(who, "you", why or "your own call", time.monotonic(), source="model"))
        return f"noted: {kind} {who}".strip()

    def _add_kos(self, k: Kos) -> None:
        with self._lock:
            for old in self.round.kos:
                if old.target.lower() == k.target.lower() and old.by == k.by:
                    if k.last_words and not old.last_words:
                        old.last_words, old.reason, old.source = True, k.reason, k.source
                    return
            self.round.kos.append(k)
            del self.round.kos[:-20]
        if not k.last_words and k.source != "model":
            self.game.events.add("note", f"KOS call on {k.target} ({k.reason})", evidence=True)

    # outputs --------------------------------------------------------------------------
    def proven_innocent(self, name: str) -> bool:
        r = self.round
        return name in r.innocent or name in r.detectives

    def hunts(self) -> list[Kos]:
        """Last-words KOS targets we may go after now (Innocent/Detective only)."""
        if self.my_role == "traitor":
            return []
        r = self.round
        own = (self.game.cfg.player_name or "").lower()
        out = []
        for k in r.kos:
            if (k.last_words and not self.proven_innocent(k.target) and k.target not in r.dead
                    and k.target.lower() != own):
                out.append(k)
        return out

    def about(self, name: str) -> list[str]:
        """Short facts on one player, for the brain's KNOWN line ("proven innocent", "KOS by X")."""
        r = self.round
        out = []
        if name in r.dead:
            out.append("dead")
        if name in r.traitors:
            out.append(f"proven Traitor ({r.traitors[name]})")
        if self.proven_innocent(name):
            out.append("proven innocent")
        for k in r.kos:
            if k.target.lower() == name.lower():
                out.append(f"KOS by {k.by}" + (" in LAST WORDS" if k.last_words else ""))
        return out[:3]

    def text(self) -> str:
        r = self.round
        parts = []
        if r.dead:
            parts.append("dead: " + ", ".join(f"{n} ({role})" if role != "?" else n for n, role in r.dead.items()))
        if r.traitors:
            parts.append("proven Traitor: " + ", ".join(f"{n} ({why})" for n, why in r.traitors.items()))
        if r.innocent:
            parts.append("proven innocent: " + ", ".join(f"{n} ({why})" for n, why in r.innocent.items()))
        if r.kos:
            parts.append("KOS calls: " + "; ".join(f"{k.target} by {k.by}" + (" [LAST WORDS]" if k.last_words else "")
                                                     for k in r.kos[-6:]))
        hunts = self.hunts()
        if hunts:
            parts.append("HUNT (last-words KOS, not proven innocent): " + ", ".join(
                f"{k.target} ({k.reason})" for k in hunts))
        if r.notes:
            parts.append("notes: " + "; ".join(r.notes[-5:]))
        return ("EVIDENCE this round: " + " | ".join(parts)) if parts else ""
