"""Who moves the body right now: one gateway to the view, the legs, the trigger and the hands.

Several fast loops want the same body: the navigator, the aim tracker, the shot-at reflex, the
hazard guard, roaming, walk assist, and the model's own commands. Each used to turn the view and
press keys whenever it liked and kept out of the others' way with timeouts ("the model aimed less
than 0.8 s ago"). That let a stopped navigator finish its turn after the stop, a reflex's step
back be cancelled by the next navigation tick, and two loops steer against each other.

Now a loop must hold a lease on the channels it drives before it acts:

- channels: VIEW (mouse look), LEGS (w/a/s/d), TRIGGER (attack), HANDS (use, jump, crouch,
  reload). A lease can cover several, e.g. a fight takes VIEW+TRIGGER while cover takes LEGS.
- priority classes: SURVIVAL (lava, ledges, water) > COMBAT (shot at, attacking) > MODEL (the
  model's explicit aim/walk) > INTERACT (doors, bodies, buttons) > NAV (goto, follow, explore)
  > IDLE (roaming, looking around). A higher class preempts at once.
- commitment: within the same class a newcomer takes over only after the holder's minimum
  commitment, so two behaviours of one class don't flip every tick.
- expiry: a lease runs out unless renewed, so a loop that dies or forgets lets go by itself.
- every act goes through the lease (`lease.turn`, `lease.walk`, ...). A revoked or expired
  lease does nothing, so a tick that was already under way when its owner lost control can't
  move the body any more.

Preempted owners are told (on_lost); when the preemptor lets go, owners that asked for it are
told they may resume (on_free). Whether a goal is still worth resuming is the owner's call: the
executive only says that the body is free again.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable

log = logging.getLogger(__name__)


class Ch(IntEnum):
    VIEW = 1
    LEGS = 2
    TRIGGER = 4
    HANDS = 8


ALL = Ch.VIEW | Ch.LEGS | Ch.TRIGGER | Ch.HANDS
MOVE_KEYS = ("w", "a", "s", "d")
HAND_KEYS = ("space", "ctrl", "e", "r")


class Prio(IntEnum):
    IDLE = 10
    NAV = 20
    INTERACT = 30
    MODEL = 35
    COMBAT = 40
    SURVIVAL = 50


def channels_text(mask: int) -> str:
    return "+".join(c.name.lower() for c in Ch if mask & c) or "none"


@dataclass(eq=False)
class Lease:
    owner: str
    prio: Prio
    mask: int
    exe: "Executive"
    until: float
    since: float = field(default_factory=time.monotonic)
    commit_until: float = 0.0
    on_lost: Callable[["Lease", str], None] | None = None
    on_free: Callable[[], None] | None = None
    revoked: str = ""        # why it ended ("" while it holds)

    # state -------------------------------------------------------------------------------
    @property
    def valid(self) -> bool:
        return not self.revoked and time.monotonic() < self.until

    def holds(self, ch: Ch) -> bool:
        """Whether this lease drives ch now. A channel taken by someone stronger comes back by
        itself once they let go (the lease still covers it and nobody else holds it)."""
        if not self.valid or not self.mask & ch:
            return False
        with self.exe._lock:
            cur = self.exe.holder(ch)
            if cur is None:
                self.exe._holders[ch] = self
                return True
            return cur is self

    def renew(self, ttl: float) -> bool:
        """Keep holding for ttl more seconds; False when the lease was lost meanwhile."""
        with self.exe._lock:
            if not self.valid:
                return False
            self.until = max(self.until, time.monotonic() + ttl)
            return True

    def release(self, why: str = "done") -> None:
        self.exe.release(self, why)

    # acts: each one checks that this lease still holds the channel --------------------------
    def turn(self, yaw: float, pitch: float = 0.0, ms: float = 0.0) -> bool:
        if not self.holds(Ch.VIEW):
            return False
        self.exe.game.turn(yaw, pitch, ms)
        return True

    def walk(self, keys: list[str] | tuple[str, ...], ms: float | None) -> bool:
        """Hold movement keys for ms (refreshed by calling again); other movement keys let go."""
        if not self.holds(Ch.LEGS):
            return False
        body = self.exe.game.body
        keep = [k for k in keys if k in MOVE_KEYS]
        with body._lock:
            for k in MOVE_KEYS:
                if k not in keep:
                    code = self.exe.game.input.code(k)
                    if code in self.exe.game.input.held:
                        body._releases.pop(code, None)
                        self.exe.game.input.release(code)
            if keep:
                body.walk(keep, ms)
        return True

    def stop_legs(self) -> bool:
        if not self.holds(Ch.LEGS):
            return False
        self.exe.game.body.stop_move(keys=MOVE_KEYS)
        return True

    def tap(self, key: str, hold: float = 0.04) -> bool:
        ch = Ch.TRIGGER if key == "mouse1" else Ch.HANDS
        if not self.holds(ch):
            return False
        g = self.exe.game
        g.input.tap(g.input.code(key), hold)
        return True

    def press(self, key: str, ms: float) -> bool:
        """Hold a hand key (crouch, jump) for ms; it lets go by itself."""
        if not self.holds(Ch.HANDS):
            return False
        body = self.exe.game.body
        code = self.exe.game.input.code(key)
        with body._lock:
            self.exe.game.input.press(code)
            body._releases[code] = time.monotonic() + ms / 1000
        return True

    def crouch_jump(self, crouch_ms: float = 700.0) -> bool:
        """Jump, then crouch at once to pull the legs up (+36 u of clearance). Never in a fight:
        the server counts crouch-jumping in combat as an exploit; then it's a plain jump."""
        if not self.holds(Ch.HANDS):
            return False
        g = self.exe.game
        if g.fighting():
            g.input.tap(g.input.code("space"), 0.04)
        else:
            g.body.crouch_jump(crouch_ms)
        return True

    def jump(self) -> bool:
        if not self.holds(Ch.HANDS):
            return False
        g = self.exe.game
        g.input.tap(g.input.code("space"), 0.04)
        return True

    def shoot(self, ms: float, every_ms: float = 0.0) -> bool:
        if not self.holds(Ch.TRIGGER):
            return False
        self.exe.game.body.shoot(ms, every_ms)
        return True

    def stop_shoot(self) -> bool:
        if not self.holds(Ch.TRIGGER):
            return False
        self.exe.game.body.stop_shoot()
        return True


class Executive:
    """Hands out leases on the body's channels by priority; see the module docstring."""

    COMMIT = {Prio.IDLE: 0.6, Prio.NAV: 0.4, Prio.INTERACT: 0.5, Prio.MODEL: 0.0,
              Prio.COMBAT: 0.6, Prio.SURVIVAL: 0.3}

    def __init__(self, game):
        self.game = game
        self._lock = threading.RLock()
        self._holders: dict[Ch, Lease] = {}
        self._waiting: list[Lease] = []   # lost leases whose owners want to hear when it's free
        self.log: list[tuple[float, str]] = []   # recent hand-overs, for the status and tests

    # queries ------------------------------------------------------------------------------
    def holder(self, ch: Ch) -> Lease | None:
        with self._lock:
            lease = self._holders.get(ch)
            if lease is not None and not lease.valid:
                self._drop(lease, lease.revoked or "expired")
                return None
            return lease

    def owner(self, ch: Ch) -> str:
        lease = self.holder(ch)
        return lease.owner if lease else ""

    def free_for(self, prio: Prio, mask: int) -> bool:
        """Whether a lease of this class on these channels would be granted now."""
        now = time.monotonic()
        for ch in Ch:
            if mask & ch and (cur := self.holder(ch)) is not None and not self._beats(prio, cur, now):
                return False
        return True

    def text(self) -> str:
        parts = []
        for ch in Ch:
            lease = self.holder(ch)
            if lease is not None:
                parts.append(f"{ch.name.lower()}:{lease.owner}")
        return " ".join(parts)

    # granting -----------------------------------------------------------------------------
    def _beats(self, prio: Prio, cur: Lease, now: float) -> bool:
        if prio > cur.prio:
            return True
        if prio < cur.prio:
            return False
        return now >= cur.commit_until

    def acquire(self, owner: str, prio: Prio, mask: int, ttl: float = 0.5,
                on_lost: Callable[[Lease, str], None] | None = None,
                on_free: Callable[[], None] | None = None,
                commit: float | None = None) -> Lease | None:
        """A lease on all channels in mask, or None when one of them is held by a stronger or
        still committed lease (nothing is taken then). An owner that asks again gets a fresh
        lease that replaces its old one."""
        now = time.monotonic()
        with self._lock:
            current = {ch: self.holder(ch) for ch in Ch if mask & ch}
            for ch, cur in current.items():
                if cur is not None and cur.owner != owner and not self._beats(prio, cur, now):
                    return None
            lease = Lease(owner, prio, int(mask), self, until=now + ttl, on_lost=on_lost, on_free=on_free,
                          commit_until=now + (self.COMMIT[prio] if commit is None else commit))
            losers: list[Lease] = []
            for ch, cur in current.items():
                if cur is not None and cur not in losers:
                    losers.append(cur)
                self._holders[ch] = lease
            for cur in losers:
                # a lease that lost only some channels keeps the rest; one that lost all ends
                rest = [c for c in Ch if cur.mask & c and self._holders.get(c) is cur]
                if cur.owner == owner:
                    self._end(cur, "replaced", notify=False)
                elif not rest:
                    self._end(cur, f"preempted by {owner}")
            self._note(f"{owner} took {channels_text(mask)}"
                       + (f" from {', '.join(c.owner for c in losers if c.owner != owner)}" if any(
                           c.owner != owner for c in losers) else ""))
        return lease

    def release(self, lease: Lease | None, why: str = "done") -> None:
        if lease is None:
            return
        with self._lock:
            if lease.revoked:
                return
            self._end(lease, why, notify=False)
        self._wake_waiting()

    def release_owner(self, owner: str, why: str = "stopped") -> None:
        with self._lock:
            leases = {lease for lease in self._holders.values() if lease.owner == owner}
            for lease in leases:
                self._end(lease, why, notify=False)
        self._wake_waiting()

    def revoke_all(self, why: str) -> None:
        """Focus lost, paused, died: everybody lets go, and nobody resumes on their own."""
        with self._lock:
            leases = set(self._holders.values())
            self._waiting.clear()
            for lease in leases:
                self._end(lease, why)

    # internals ----------------------------------------------------------------------------
    def _end(self, lease: Lease, why: str, notify: bool = True) -> None:
        lease.revoked = why
        for ch in Ch:
            if self._holders.get(ch) is lease:
                del self._holders[ch]
        if notify:
            if lease.on_free is not None:
                self._waiting.append(lease)
            if lease.on_lost is not None:
                cb = lease.on_lost
                threading.Thread(target=self._safe, args=(cb, lease, why), daemon=True,
                                 name=f"lost-{lease.owner}").start()

    def _drop(self, lease: Lease, why: str) -> None:
        """A lease found expired while looking it up: it lets go quietly."""
        if not lease.revoked:
            lease.revoked = why
        for ch in Ch:
            if self._holders.get(ch) is lease:
                del self._holders[ch]

    def _wake_waiting(self) -> None:
        with self._lock:
            ready = [w for w in self._waiting if all(self.holder(c) is None for c in Ch if w.mask & c)]
            self._waiting = [w for w in self._waiting if w not in ready]
        for w in ready:
            threading.Thread(target=self._safe, args=(w.on_free,), daemon=True, name=f"free-{w.owner}").start()

    @staticmethod
    def _safe(fn, *args) -> None:
        try:
            fn(*args)
        except Exception:
            log.exception("executive callback")

    def _note(self, text: str) -> None:
        self.log.append((time.monotonic(), text))
        del self.log[:-50]
        log.debug("executive: %s", text)

    def tick(self) -> None:
        """Expire stale leases and tell waiting owners when their channels are free again."""
        with self._lock:
            for lease in list(set(self._holders.values())):
                if not lease.valid:
                    self._drop(lease, lease.revoked or "expired")
        self._wake_waiting()
