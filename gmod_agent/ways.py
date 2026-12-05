"""Ways to walk from where the body stands: what lies beyond the room it is in, each with a letter.

The small model steers badly with raw keys (it walks into walls, measured live) and picks well
among marked things. So where the legs can go from here is offered the way people are: a letter
on the frame where that way runs, and a line saying which way it is, how far, whether it leaves
the room and whether the body has been there this round. The model picks one ("go" = the letter)
and the route driver walks it, around furniture and through doors; at every look the ways are
those of the place the body is in then, so picking again and again is roaming. "forward" takes
the way ahead.

The room is what the body sees around it: the places in sight within 10 m. They are not ways and
count as been there (measured live: offered the corners of the room it stood in, it took letter
A, the nearest new one, in 54 of 92 picks and the way out once in the 37 looks that had it under
another letter). A way leaves the room (its place is out of sight) or leads to a far part of it.

Nothing a player would not know: the floor plan the client has (world/mapnav regions), and the
body's own steps.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

MIN_WAY = 160.0       # a way leads at least this far (4 m): into the next place, not to its door
ROOM = 400.0          # a place in sight and nearer than this (10 m) is the room the body is in, not a way
MAX_WAYS = 5
LETTERS = "ABCDE"
FAILED_S = 20.0       # a way the legs could not walk is not offered again for this long
MARK_AT = (220.0, 110.0)   # the letter sits this far along the way (the nearer one if that is out of sight)
UNIT_M = 0.0254


@dataclass
class Way:
    label: str
    region: int
    point: tuple[float, float, float]    # where it leads (feet)
    text: str
    bearing: float                       # degrees from the view to its first steps (+ left)
    pixel: tuple[float, float] | None    # where its letter goes on the frame, when in sight


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def along(pts: list, d: float) -> tuple[float, float, float]:
    """The point `d` units along a polyline."""
    for a, b in zip(pts, pts[1:]):
        seg = math.dist(a, b)
        if seg >= d and seg > 0:
            return tuple(a[i] + (b[i] - a[i]) * d / seg for i in range(3))
        d -= seg
    return tuple(pts[-1])


def to_pixel(p, eye, yaw: float, pitch: float, w: int, h: int, fov: float) -> tuple[float, float] | None:
    """Where a world point shows on the frame (the inverse of bsp.pixel_ray); None behind the eye."""
    tv = math.tan(math.radians(fov) / 2) * 0.75
    th = tv * w / h
    y, pt = math.radians(yaw), math.radians(pitch)
    v = [p[i] - eye[i] for i in range(3)]
    f = v[0] * math.cos(pt) * math.cos(y) + v[1] * math.cos(pt) * math.sin(y) - v[2] * math.sin(pt)
    if f < 8.0:
        return None
    r = v[0] * math.sin(y) - v[1] * math.cos(y)
    u = v[0] * math.sin(pt) * math.cos(y) + v[1] * math.sin(pt) * math.sin(y) + v[2] * math.cos(pt)
    return (r / f / th + 1) / 2 * w - 0.5, (1 - u / f / tv) / 2 * h - 0.5


def side(bearing: float) -> str:
    return "ahead" if abs(bearing) <= 45 else "behind" if abs(bearing) > 135 else "left" if bearing > 0 else "right"


class Ways:
    def __init__(self, game):
        self.game = game
        self.trail: list[tuple] = []            # where the body has been this round, a point per place
        self.visited: set[int] = set()          # the regions of the trail (on the mesh as it is now)
        self.letters: dict[int, str] = {}       # region -> the letter its way keeps while it is offered
        self.failed: dict[int, float] = {}      # region -> when a walk there failed
        self._nav = None                        # the mesh these region numbers belong to

    def reset(self) -> None:
        """A new round: nowhere has been looked at yet."""
        self.trail.clear()
        self.visited.clear()

    def look(self, frame, frame_t: float) -> list[Way]:
        """The ways from where the body stood in that frame, a letter each (kept from look to look)."""
        g = self.game
        nav = g.maps.nav if getattr(g, "maps", None) else None
        # a reading up to a third of a second from the frame will do (our own turns since are known
        # exactly): with the default every other look had no pose, so no ways, and the letters changed
        pose = g.pose.at(frame_t, 0.35) if getattr(g, "pose", None) is not None else None
        here = nav.region_of(pose.feet) if nav is not None and pose is not None else -1
        if here < 0:
            self.letters = {}
            return []
        now = time.monotonic()
        if nav is not self._nav:     # the mesh grew (or another map): its regions are numbered anew
            self._nav, self.letters, self.failed = nav, {}, {}
            self.visited = {nav.region_of(p) for p in self.trail}
        if here not in self.visited:
            self.visited.add(here)
            self.trail.append(tuple(pose.feet))
        regions, feet = nav.regions(), pose.feet
        found, seen, queue = [], {here}, list(regions[here]["neighbours"])
        while queue:
            r = queue.pop(0)
            if r in seen:
                continue
            seen.add(r)
            res = nav.path(feet, regions[r]["center"])
            if not res.get("ok") or now - self.failed.get(r, -1e9) < FAILED_S:
                continue
            pts = [w["p"] for w in res["waypoints"]]
            length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
            c = regions[r]["center"]
            sight = nav.los(pose.eye, (c[0], c[1], c[2] + 40.0))
            if length < MIN_WAY or sight and length < ROOM:      # a doorway, a step, a corner of this room: what lies beyond
                if r not in self.visited:
                    self.visited.add(r)
                    self.trail.append(tuple(c))
                queue += [n for n in regions[r]["neighbours"] if n not in seen]
                continue
            first = along(pts, 96.0)
            bearing = wrap(math.degrees(math.atan2(first[1] - feet[1], first[0] - feet[0])) - pose.yaw)
            ladder = any(w["action"] == "ladder" for w in res["waypoints"])
            if not ladder:      # this way ends at the ladder's foot; the next look offers the climb
                ladder = any(any(w["action"] == "ladder" for w in nav.path(pts[-1], regions[n]["center"]).get("waypoints", []))
                             for n in regions[r]["neighbours"])
            found.append((r, pts, length, bearing, any(w["action"] == "door" for w in res["waypoints"]), ladder, sight))
        found.sort(key=lambda f: (not f[5], f[0] in self.visited, f[2]))  # ladders, then new places, then near ones
        chosen, per_side = [], {}
        for f in found:
            s = side(f[3])
            if per_side.get(s, 0) < 2 and len(chosen) < MAX_WAYS:
                per_side[s] = per_side.get(s, 0) + 1
                chosen.append(f)
        self.letters = {r: lab for r, lab in self.letters.items() if any(r == f[0] for f in chosen)}
        ways = []
        for r, pts, length, bearing, door, ladder, sight in chosen:
            if r not in self.letters:
                self.letters[r] = next(c for c in LETTERS if c not in self.letters.values())
            lab = self.letters[r]
            dz = regions[r]["center"][2] - feet[2]
            text = (f"{lab} = {side(bearing)}" + (", up" if dz > 40 else ", down" if dz < -40 else "")
                    + (", through a door" if door else "") + (", ladder" if ladder else "") + f", {length * UNIT_M:.0f} m, "
                    + ("inside this room, " if sight else "leaves this room, ") + ("been there" if r in self.visited else "new"))
            ways.append(Way(lab, r, tuple(regions[r]["center"]), text, bearing, self._pixel(nav, pose, pts, length, frame)))
        return sorted(ways, key=lambda w: w.label)

    def _pixel(self, nav, pose, pts, length: float, frame) -> tuple[float, float] | None:
        w, h = frame.size
        for d in MARK_AT:
            p = along(pts, min(d, length))
            px = to_pixel((p[0], p[1], p[2] + 12), pose.eye, pose.yaw, pose.pitch, w, h, self.game.fov)
            if px is not None and 0.04 * w < px[0] < 0.96 * w and 0.06 * h < px[1] < 0.9 * h \
                    and nav.los(pose.eye, (p[0], p[1], p[2] + 24)):
                return px
        return None
