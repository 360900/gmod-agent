"""One picture of the players around us that every part of the brain reads and writes.

Separate models each see a piece: the person detector sees boxes on the screen, the position
reader knows where we are, the map knows where walls and floors are, the name reader knows who is
under the crosshair. Here those pieces become players with stable ids that everything refers to:
the actor's marks, the reflex, the guards that decide every tick whether an intent may act ("only
while p3 is under the crosshair").

- players (p1, p2, ...): every detection is placed in the world (the bottom of its box cast onto
  the map's floor, or its size when there is no map) and matched to the nearest known player
  that could have moved there; the name is attached when the crosshair is on them and the game
  prints it, read again with every look at them and dropped half a minute after the last one
  (names change). A nameless detection kept under the crosshair is scenery and leaves the player
  model until it moves or shows a name. Seen recently = their screen box is fresh enough to aim at.
- under_crosshair: the player whose box holds the screen centre in the newest frame, with the
  name printed under the crosshair, if any.

Only what the player sees or hears goes in: no positions of players out of sight.
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

PERSON_H = 72.0          # Source player height, units
MATCH_SPEED = 400.0      # u/s a player can plausibly have moved between sightings (+ margin)
RECALL_S = 3.0           # out of sight longer than this, a detection nearby is not taken for them
FORGET_PLAYER_S = 60.0   # unseen players drop out of the picture after this
WALKING = 110.0          # units a second over the floor: faster than this they are walking somewhere
BODY = "Unidentified body"   # what the game prints under the crosshair on a body nobody has searched
BODY_NOTE = "a dead body nobody has searched"
NAME_S = 30.0            # a name not read again for this long is dropped: names change, a look reads it anew


@dataclass
class Entity:
    id: str
    pos: tuple[float, float, float] | None      # world feet position
    seen: float                                 # last observation (monotonic)
    name: str = ""
    box: tuple[float, float, float, float] | None = None   # last screen box (frame pixels)
    box_t: float = 0.0                          # when that frame arrived
    yaw_total_at_box: float = 0.0               # our view (daemon yaw_total) when the box was seen
    pitch_at_box: float = 0.0
    notes: list[str] = field(default_factory=list)
    name_t: float = 0.0                     # when the name was last read off the screen (or announced)
    name_votes: tuple[str, int] = ("", 0)   # a reading that has to repeat before it becomes the name
    speed: float = 0.0                      # how fast they move over the floor, units a second (see WALKING)
    track: tuple | None = None              # (where, when) the speed was last taken from
    missed: float = -1.0                    # `seen` as it was when a walk to where they were found nobody
    scenery: bool = False                   # no player name after a direct look: a poster, statue or prop
    no_name_since: float | None = None      # when the current nameless look at it began

    def __post_init__(self):
        if self.name and not self.name_t:
            self.name_t = time.monotonic()

    def fresh(self, now: float, within: float = 0.25) -> bool:
        return self.box is not None and now - self.box_t <= within

    def label(self) -> str:
        return f"{self.id}" + (f" ({self.name})" if self.name else "")


def unsearched(read: str) -> bool:
    """The text under the crosshair is the game's label for a body nobody has searched."""
    from .ocr import same_player

    return bool(read) and same_player(read, BODY)


class WorldModel:
    def __init__(self, game):
        self.game = game
        self.lock = threading.RLock()
        self.entities: dict[str, Entity] = {}
        self._ids = itertools.count(1)
        self.crosshair: str | None = None        # id of the player under the crosshair
        self.crosshair_t = 0.0
        self.crosshair_name = ""                 # what the game prints there
        self.name_shown = False                  # whether the game shows any name line there
        self.crowded = False                     # someone else stands right at the player under the crosshair

    # lookups --------------------------------------------------------------------------------
    def get(self, ref: str | None) -> Entity | None:
        """An entity by id ("p3", "#p3") or by name: an exact name first, else a prefix that fits
        exactly one entity ("Bob" never picks "Bobby" when there is a Bob, and two that fit is
        no answer: the caller must be precise when it may mean shooting someone)."""
        if not ref:
            return None
        ref = ref.strip().lstrip("#")
        with self.lock:
            if ref in self.entities:
                return self.entities[ref]
            low = ref.lower()
            exact = [e for e in self.entities.values() if e.name and e.name.lower() == low]
            if exact:
                return max(exact, key=lambda e: e.seen)
            named = [e for e in self.entities.values() if e.name and e.name.lower().startswith(low)]
            return named[0] if len(named) == 1 else None

    def under_crosshair(self, within: float = 0.2) -> Entity | None:
        if self.crosshair and time.monotonic() - self.crosshair_t <= within:
            return self.entities.get(self.crosshair)
        return None

    def players(self) -> list[Entity]:
        with self.lock:
            return [e for e in self.entities.values() if not e.scenery]

    def note(self, ref: str, text: str) -> None:
        e = self.get(ref)
        if e is not None and text not in e.notes:
            e.notes.append(text)
            del e.notes[:-5]

    def rename(self, old: str, new: str) -> None:
        """The game announced a new name for a player: they stay who they are."""
        from .ocr import same_player

        with self.lock:
            for e in self.entities.values():
                if e.name and same_player(e.name, old):
                    e.name, e.name_t, e.name_votes = new, time.monotonic(), ("", 0)

    def gone(self, name: str) -> None:
        """A player left the game: nobody to look for where they were."""
        from .ocr import same_player

        with self.lock:
            for e in [e for e in self.entities.values() if e.name and same_player(e.name, name)]:
                del self.entities[e.id]

    def forget_notes(self) -> None:
        """A new round state: what someone did before ("shot at me") says nothing about now."""
        with self.lock:
            for e in self.entities.values():
                e.notes.clear()

    # perception -------------------------------------------------------------------------------
    def observe_people(self, boxes: list[tuple], frame_t: float, frame_size: tuple[int, int],
                       name_under_crosshair: str = "", name_shown: bool = False) -> None:
        """One frame's person detections (frame-pixel boxes, our own hands removed): place each
        in the world, match it to a known player or make a new one, and note who is under the
        crosshair."""
        g = self.game
        W, H = frame_size
        pose = g.pose.at(frame_t) if getattr(g, "pose", None) is not None else None
        turned_yaw = sum(y for t, y, _ in list(g.turn_log) if t > frame_t)
        turned_pitch = sum(p for t, _, p in list(g.turn_log) if t > frame_t)
        yaw_then = g.yaw_total - turned_yaw
        pitch_then = g.input.pitch - turned_pitch
        now = time.monotonic()
        cx, cy = W / 2, H / 2
        rejected = []
        with self.lock:
            taken: set[str] = set()
            centre_id = None
            for b in sorted(boxes, key=lambda b: -(b[3] - b[1])):   # big (near) ones first
                pos = self._place(b, W, H, pose)
                e = self._match(b, pos, frame_t, taken)
                if e is None:
                    e = Entity(f"p{next(self._ids)}", pos, now)
                    self.entities[e.id] = e
                taken.add(e.id)
                if e.scenery and pos is not None and e.pos is not None and math.dist(pos[:2], e.pos[:2]) > 96:
                    e.scenery = False       # scenery stays put; a player can move, or our first match was wrong
                if pos is not None:      # how fast they move: over two thirds of a second at least (a step of the placing is noise)
                    if e.track is None or frame_t - e.track[1] > 3.0:
                        e.speed, e.track = 0.0, (pos, frame_t)
                    elif frame_t - e.track[1] >= 0.65:
                        e.speed, e.track = math.dist(pos, e.track[0]) / (frame_t - e.track[1]), (pos, frame_t)
                e.pos = pos if pos is not None else e.pos
                e.box, e.box_t, e.seen = tuple(float(v) for v in b[:4]), frame_t, now
                e.yaw_total_at_box, e.pitch_at_box = yaw_then, pitch_then
                if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                    if centre_id is None:
                        centre_id = e.id
            self.crosshair, self.crosshair_t = centre_id, frame_t
            self.crosshair_name, self.name_shown = name_under_crosshair, name_shown
            for e in self.entities.values():
                if e.id != centre_id or name_shown:
                    e.no_name_since = None
                    if e.id == centre_id and name_shown:
                        e.scenery = False
                elif not e.name and not e.scenery:
                    e.no_name_since = e.no_name_since or now
                    if now - e.no_name_since >= 0.8:
                        e.scenery = True
                        rejected.append(e.id)
            if centre_id and unsearched(name_under_crosshair):       # not a name: what they are
                e = self.entities[centre_id]
                if BODY_NOTE not in e.notes:
                    e.notes.append(BODY_NOTE)
            elif centre_id and name_under_crosshair:
                e = self.entities[centre_id]
                if BODY_NOTE in e.notes:                             # searched since: it shows whose it was
                    e.notes.remove(BODY_NOTE)
                self._name_reading(e, name_under_crosshair)
            for e in list(self.entities.values()):
                if now - e.seen > FORGET_PLAYER_S:
                    del self.entities[e.id]
                elif e.name and now - e.name_t > NAME_S:
                    e.name, e.name_votes = "", ("", 0)
        for eid in rejected:
            g.brain.cancel("all", entity=eid, why="no player name under the crosshair: scenery")

    def _name_reading(self, e: Entity, read: str) -> None:
        """A name read under the crosshair over this player's box. It becomes their name once two
        readings in a row agree. Another name over a player who has one means another person at
        first (the trigger's guard compares the two); when it stays, someone else stands there:
        whoever is known by that name, or a player of their own. (A player who took a new name
        is told by the game, see rename; unannounced, the old name runs out, see NAME_S.)"""
        from .ocr import same_player

        last, n = e.name_votes
        same = bool(last) and same_player(read, last)
        n = n + 1 if same else 1
        e.name_votes = (read, n)
        if n < 2:
            return
        if not e.name:
            self._name(e, read)
            return
        if same_player(read, e.name):
            e.name_t = time.monotonic()      # still them: the name lives on
            return
        if n < 4:
            return
        # someone else has stood there for several frames: split them off (to the one known by that
        # name, unless that one stands elsewhere in this very frame: then two share a name)
        other = next((o for o in self.entities.values() if o is not e and o.name and same_player(read, o.name)
                      and o.box_t != e.box_t), None)
        if other is None:
            other = Entity(f"p{next(self._ids)}", e.pos, e.seen, read)
            self.entities[other.id] = other
        other.pos, other.box, other.box_t, other.seen = e.pos, e.box, e.box_t, e.seen
        other.yaw_total_at_box, other.pitch_at_box = e.yaw_total_at_box, e.pitch_at_box
        e.box_t = 0.0      # the old player's last box wasn't theirs
        e.name_votes = ("", 0)
        self.crosshair = other.id

    def _name(self, e: Entity, name: str) -> None:
        if e.name == name:
            return
        # the same name on another entity (case and look-alike letters aside, "Xeno"/"xeno"):
        # it was the same person all along
        from .ocr import same_player

        for other in list(self.entities.values()):
            if other is not e and other.name and same_player(other.name, name) and other.box_t != e.box_t:
                # (not on this very frame too: two players can carry one name)
                # they keep the id everything already knows them by (the actor's number, a lock on them)
                other.pos, other.box, other.box_t, other.seen = e.pos, e.box, e.box_t, e.seen
                other.yaw_total_at_box, other.pitch_at_box = e.yaw_total_at_box, e.pitch_at_box
                other.name_t = time.monotonic()
                other.notes += [n for n in e.notes if n not in other.notes]
                del self.entities[e.id]
                if self.crosshair == e.id:
                    self.crosshair = other.id
                return
        e.name, e.name_t = name, time.monotonic()

    def _place(self, b, W: int, H: int, pose) -> tuple[float, float, float] | None:
        """World feet position of a detection: its box bottom cast onto the map's floor, else
        along the ray at the distance its height implies."""
        if pose is None:
            return None
        g = self.game
        from .view import Projection

        proj = Projection(g.fov, W, H)
        fx, fy = (b[0] + b[2]) / 2, b[3]
        nav = g.maps.nav if getattr(g, "maps", None) else None
        if nav is not None:
            try:
                p = nav.goal_from_pixel(fx, fy - 2, pose.eye, pose.yaw, pose.pitch, W, H, g.fov)
                if p is not None:
                    return tuple(float(v) for v in p)
            except Exception:
                pass
        h = max(1.0, b[3] - b[1])
        dist = proj.focal * PERSON_H / h
        dyaw, _ = proj.pixel_to_turn(fx, (b[1] + b[3]) / 2)
        yaw = math.radians(pose.yaw - dyaw)      # turns are + right; Source yaw grows left
        x, y, _ = pose.feet
        return (x + math.cos(yaw) * dist, y + math.sin(yaw) * dist, pose.feet[2])

    def _match(self, b, pos, frame_t: float, taken: set[str]) -> Entity | None:
        """The known player a detection is: where they could have walked to since they were seen
        (for a few seconds: after that it could be anybody, and the name read anew tells), or,
        a moment later, about where they were on the screen (the position can be off, the picture
        is not)."""
        best, best_d = None, 1.0
        for e in self.entities.values():
            if e.id in taken:
                continue
            dt = max(0.05, frame_t - e.box_t)
            d = 1e9
            if pos is not None and e.pos is not None and dt < RECALL_S:
                d = math.dist(pos[:2], e.pos[:2]) / (MATCH_SPEED * dt + 48)
            if e.box is not None and dt < 0.5:
                off = math.hypot((b[0] + b[2] - e.box[0] - e.box[2]) / 2, (b[1] + b[3] - e.box[1] - e.box[3]) / 2)
                d = min(d, off / (0.9 * max(b[3] - b[1], e.box[3] - e.box[1])))
            if d < best_d:
                best, best_d = e, d
        return best

    # for the planner and the web UI -----------------------------------------------------------
    def people(self, limit: int = 8) -> list[str]:
        """The players seen lately, newest first: the name (once the eyes have read it), on screen
        or how long ago, how far, what was noted about them."""
        now = time.monotonic()
        g = self.game
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        out = []
        for e in sorted(self.players(), key=lambda e: -e.seen)[:limit]:
            when = f"last seen {now - e.seen:.0f} s ago"
            if e.fresh(now, 0.4):
                when = "on screen now" + (", under the crosshair" if self.crosshair == e.id else "")
                if pose is not None and e.pos is not None:
                    when += f", {math.dist(pose.feet, e.pos) * 0.0254:.0f} m away"
            out.append(f"{e.name or 'name not read'}: {when}" + "".join(f"; {n}" for n in e.notes[-2:]))
        return out
