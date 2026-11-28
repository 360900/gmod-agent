"""A walk graph of the map, built from its .bsp: where a player can stand and how to get between
those spots (walking, stepping up, jumping up, dropping down, climbing a ladder), and A* over it.

Floors come from the map's upward faces (and terrain), sampled on a 16-unit grid; a spot counts
when a player fits above it (crouching, if only that fits). Neighbouring spots connect when
nothing solid is in between at body height. Heights follow TTT's movement: steps up to 18 units
walk, a crouch jump clears about 50, falls under 160 don't hurt (fall damage starts at 450 u/s).
Props (crates, barrels, furniture) aren't in the .bsp: the local navigator steers around those.

The graph is cached per map in %LOCALAPPDATA%/gmod-agent/maps.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bsp

log = logging.getLogger(__name__)

CELL = 16.0
STEP = 18.0          # walks up without jumping
JUMP_UP = 50.0       # a crouch jump lands on a ledge this high (TTT: jump power 160, legs tucked)
DROP = 160.0         # falls below this speed-limit height do no damage
STAND, CROUCH = 64.0, 34.0
MAX_LAYERS = 6
VERSION = 4

WALK, UP, JUMP, DROPDOWN, LADDER = 0, 1, 2, 3, 4
KIND_NAMES = {WALK: "walk", UP: "step", JUMP: "jump", DROPDOWN: "drop", LADDER: "ladder"}


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    kind: int          # how this point is reached from the previous one
    ladder: int = -1   # ladder index for LADDER steps


class NavMap:
    def __init__(self, name: str, pos: np.ndarray, crouch: np.ndarray, edges: np.ndarray,
                 ladders: list[dict], places: list[dict], origin: np.ndarray, shape: tuple[int, int]):
        self.name = name
        self.pos = pos            # (N, 3) floor points
        self.crouch = crouch      # (N,) only fits crouching
        self.edges = edges        # (E, 3) src, dst, kind
        self.ladders = ladders    # [{"bottom": [x,y,z], "top": [x,y,z], "normal": [x,y,0] | None, "useable"}]
        self.places = places      # map-defined spots: traitor buttons, doors, ladders
        self.origin = origin
        self.shape = shape
        self._index()

    def _index(self) -> None:
        n = len(self.pos)
        order = np.argsort(self.edges[:, 0], kind="stable") if len(self.edges) else np.zeros(0, int)
        self.edges = self.edges[order]
        self.offsets = np.searchsorted(self.edges[:, 0], np.arange(n + 1)) if len(self.edges) else np.zeros(n + 1, int)
        ij = np.floor((self.pos[:, :2] - self.origin) / CELL).astype(np.int64)
        self.cell_of = {}
        for i, (a, b) in enumerate(ij):
            self.cell_of.setdefault((int(a), int(b)), []).append(i)

    # lookups ----------------------------------------------------------------------------
    def nearest(self, x: float, y: float, z: float, radius: int = 4) -> int | None:
        """The floor spot under a player standing at feet height z (or the closest one around)."""
        ci, cj = int((x - self.origin[0]) // CELL), int((y - self.origin[1]) // CELL)
        best, bd = None, 1e18
        for r in range(radius + 1):
            for a in range(ci - r, ci + r + 1):
                for b in range(cj - r, cj + r + 1):
                    if max(abs(a - ci), abs(b - cj)) != r:
                        continue
                    for i in self.cell_of.get((a, b), ()):
                        p = self.pos[i]
                        dz = z - p[2]
                        if dz < -24:      # floor above the feet: another storey
                            dz = 1000 + -dz
                        d = (p[0] - x) ** 2 + (p[1] - y) ** 2 + (dz * 3) ** 2
                        if d < bd:
                            best, bd = i, d
            if best is not None and r >= 1:
                break
        return best

    def neighbours(self, i: int) -> np.ndarray:
        return self.edges[self.offsets[i]:self.offsets[i + 1]]

    # planning ---------------------------------------------------------------------------
    def route(self, a: int, b: int, avoid: dict[tuple[int, int], float] | None = None,
              max_nodes: int = 400_000) -> list[int] | None:
        """A* from spot a to spot b. `avoid` adds cost to edges (src, dst) that failed before."""
        pos = self.pos
        goal = pos[b]
        h = lambda i: float(np.linalg.norm(pos[i] - goal))  # noqa: E731
        openq = [(h(a), 0.0, a)]
        came = {a: -1}
        cost = {a: 0.0}
        seen = 0
        while openq:
            _, g, i = heapq.heappop(openq)
            if i == b:
                path = [i]
                while came[path[-1]] != -1:
                    path.append(came[path[-1]])
                return path[::-1]
            if g > cost.get(i, 1e18):
                continue
            seen += 1
            if seen > max_nodes:
                return None
            for _, j, kind in self.neighbours(i):
                j = int(j)
                step = float(np.linalg.norm(pos[j] - pos[i]))
                step += {WALK: 0.0, UP: 4.0, JUMP: 60.0, DROPDOWN: 20.0, LADDER: 80.0}[int(kind)]
                if self.crouch[j]:
                    step += 24.0
                if avoid:
                    step += avoid.get((i, j), 0.0)
                ng = g + step
                if ng < cost.get(j, 1e18):
                    cost[j] = ng
                    came[j] = i
                    heapq.heappush(openq, (ng + h(j), ng, j))
        return None

    def edge_kind(self, i: int, j: int) -> int:
        for _, d, kind in self.neighbours(i):
            if d == j:
                return int(kind)
        return WALK

    def waypoints(self, path: list[int]) -> list[Waypoint]:
        """The route as points to walk to: straight stretches thinned out, every jump, drop and
        ladder kept as its own point."""
        out: list[Waypoint] = []
        for k, j in enumerate(path):
            kind = WALK if k == 0 else self.edge_kind(path[k - 1], j)
            p = self.pos[j]
            lad = -1
            if kind == LADDER:
                lad = self._ladder_between(path[k - 1], j)
            out.append(Waypoint(float(p[0]), float(p[1]), float(p[2]), kind, lad))
        thin: list[Waypoint] = []
        for k, w in enumerate(out):
            nxt = out[k + 1] if k + 1 < len(out) else None
            special = w.kind not in (WALK, UP) or (nxt is not None and nxt.kind not in (WALK, UP))
            if k == 0 or k == len(out) - 1 or special or k % 4 == 0:
                thin.append(w)
        return thin

    def _ladder_between(self, i: int, j: int) -> int:
        a, b = self.pos[i], self.pos[j]
        best, bd = -1, 1e18
        for k, lad in enumerate(self.ladders):
            d = min(np.linalg.norm(a - lad["bottom"]) + np.linalg.norm(b - lad["top"]),
                    np.linalg.norm(a - lad["top"]) + np.linalg.norm(b - lad["bottom"]))
            if d < bd:
                best, bd = k, d
        return best

    # persistence ------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, pos=self.pos, crouch=self.crouch, edges=self.edges, origin=self.origin,
                            shape=np.array(self.shape), version=np.array(VERSION),
                            meta=np.array(json.dumps({"ladders": self.ladders, "places": self.places})))

    @classmethod
    def load(cls, path: Path, name: str) -> NavMap | None:
        import json

        try:
            z = np.load(path, allow_pickle=False)
            if int(z["version"]) != VERSION:
                return None
            meta = json.loads(str(z["meta"]))
            return cls(name, z["pos"], z["crouch"], z["edges"], meta["ladders"], meta["places"],
                       z["origin"], tuple(int(v) for v in z["shape"]))
        except (OSError, KeyError, ValueError) as exc:
            log.debug("nav cache %s unusable: %s", path, exc)
            return None


# building -------------------------------------------------------------------------------
def _raster_polys(polys: list[np.ndarray], origin: np.ndarray) -> np.ndarray:
    """Floor heights at grid cell centres covered by the convex polygons: (M, 3) ix, iy, z."""
    out = []
    for poly in polys:
        p = np.asarray(poly, np.float64)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        k = 2
        while np.linalg.norm(n) < 1e-6 and k + 1 < len(p):
            k += 1
            n = np.cross(p[1] - p[0], p[k] - p[0])
        if abs(n[2]) < 1e-6:
            continue
        d = n @ p[0]
        lo = np.floor((p[:, :2].min(0) - origin) / CELL).astype(int)
        hi = np.floor((p[:, :2].max(0) - origin) / CELL).astype(int)
        xs = np.arange(lo[0], hi[0] + 1)
        ys = np.arange(lo[1], hi[1] + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        cx = origin[0] + (gx.ravel() + 0.5) * CELL
        cy = origin[1] + (gy.ravel() + 0.5) * CELL
        inside = np.ones(len(cx), bool)
        sgn = 1.0 if n[2] > 0 else -1.0   # winding seen from above (corners may start collinear)
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            cr = (b[0] - a[0]) * (cy - a[1]) - (b[1] - a[1]) * (cx - a[0])
            inside &= cr * sgn >= -1e-6
        if not inside.any():   # smaller than a cell: keep its middle
            c = p.mean(0)
            cx, cy = np.array([c[0]]), np.array([c[1]])
            gx = np.floor((cx - origin[0]) / CELL)
            gy = np.floor((cy - origin[1]) / CELL)
            inside = np.ones(1, bool)
        else:
            gx, gy = gx.ravel(), gy.ravel()
        z = (d - n[0] * cx - n[1] * cy) / n[2]
        out.append(np.stack([np.asarray(gx)[inside], np.asarray(gy)[inside], z[inside]], 1))
    return np.concatenate(out) if out else np.zeros((0, 3))


def build(m: bsp.Map, progress=None) -> NavMap:
    t0 = time.monotonic()
    origin = np.floor(m.world_mins[:2] / CELL) * CELL - CELL * 2
    span = m.world_maxs[:2] - origin
    shape = (int(span[0] // CELL) + 4, int(span[1] // CELL) + 4)
    polys = list(m.floors) + [t for t in m.floor_tris]
    samples = _raster_polys(polys, origin)
    samples = samples[(samples[:, 0] >= 0) & (samples[:, 1] >= 0)
                      & (samples[:, 0] < shape[0]) & (samples[:, 1] < shape[1])]
    # several floors per cell: keep distinct heights (the top of each)
    order = np.lexsort((-samples[:, 2], samples[:, 1], samples[:, 0]))
    samples = samples[order]
    keep = np.ones(len(samples), bool)
    same = (np.diff(samples[:, 0]) == 0) & (np.diff(samples[:, 1]) == 0) & (np.abs(np.diff(samples[:, 2])) < 24)
    keep[1:] = ~same
    samples = samples[keep]
    pos = np.stack([origin[0] + (samples[:, 0] + 0.5) * CELL, origin[1] + (samples[:, 1] + 0.5) * CELL,
                    samples[:, 2]], 1)
    solid = bsp.SolidIndex(m)
    # a player fits above the spot: test a cross of points at knee, waist and head height
    # (knee height is above a step: a curb or stair beside the spot is walked up, not a wall)
    offs = np.array([[0, 0], [8, 8], [-8, 8], [8, -8], [-8, -8]], np.float64)
    heights = np.array([STEP + 2, CROUCH, 60.0])
    n = len(pos)
    pts = np.repeat(pos[:, None, None, :], len(offs), 1).repeat(len(heights), 2).copy()
    pts[..., 0] += offs[None, :, None, 0]
    pts[..., 1] += offs[None, :, None, 1]
    pts[..., 2] += heights[None, None, :]
    hit = solid.solid(pts.reshape(-1, 3)).reshape(n, len(offs), len(heights))
    low = hit[:, :, :2].any(axis=(1, 2))
    head = hit[:, :, 2].any(axis=1)
    ok = ~low
    pos, crouch, cells = pos[ok], head[ok], samples[ok, :2].astype(np.int64)
    if progress:
        progress(f"{len(pos)} floor spots ({time.monotonic() - t0:.1f}s)")
    edges = _connect(pos, crouch, cells, solid)
    ladders, ladder_edges = _ladder_links(m, pos)
    if len(ladder_edges):
        edges = np.concatenate([edges, ladder_edges])
    nav = NavMap(m.name, pos.astype(np.float32), crouch, edges.astype(np.int32), ladders, _places(m, ladders),
                 origin, shape)
    spawns = [bsp.vec(e.get("origin")) for e in m.entities
               if e.get("classname", "").startswith(("info_player", "ttt_playerspawn"))]
    nav = _reachable_parts(nav, [p for p in spawns if p is not None])
    log.info("nav %s: %d spots, %d links, %d ladders in %.1fs", m.name, len(nav.pos), len(nav.edges),
             len(ladders), time.monotonic() - t0)
    return nav


def _connect(pos: np.ndarray, crouch: np.ndarray, cells: np.ndarray, solid: bsp.SolidIndex) -> np.ndarray:
    lookup: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(cells):
        lookup.setdefault((int(a), int(b)), []).append(i)
    src, dst, kind = [], [], []
    for i, (a, b) in enumerate(cells):
        z = pos[i, 2]
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            best, bdz = -1, 1e9
            for j in lookup.get((int(a) + da, int(b) + db), ()):
                dz = pos[j, 2] - z
                if -DROP <= dz <= JUMP_UP and abs(dz) < abs(bdz):
                    best, bdz = j, dz
            if best >= 0:
                src.append(i)
                dst.append(best)
                kind.append(WALK if abs(bdz) <= 2 else UP if abs(bdz) <= STEP else JUMP if bdz > 0 else DROPDOWN)
    src, dst, kind = np.array(src), np.array(dst), np.array(kind)
    if not len(src):
        return np.zeros((0, 3), np.int64)
    # nothing solid between: points along the way at body height above the higher of the two
    a, b = pos[src], pos[dst]
    base = np.maximum(a[:, 2], b[:, 2])
    fr = np.array([0.25, 0.5, 0.75])
    hts = np.array([STEP + 2, 30.0])
    p = a[:, None, None, :] + (b - a)[:, None, None, :] * fr[None, :, None, None]
    p = np.repeat(p, len(hts), 2)
    p[..., 2] = base[:, None, None] + hts[None, None, :]
    hit = solid.solid(p.reshape(-1, 3)).reshape(len(src), -1).any(axis=1)
    # diagonal moves only when both straight neighbours are open too (no cutting wall corners)
    e = np.stack([src, dst, kind], 1)[~hit]
    return e


def _ladder_links(m: bsp.Map, pos: np.ndarray) -> tuple[list[dict], np.ndarray]:
    ladders, edges = [], []
    for lad in m.ladders:
        mid = (lad.mins + lad.maxs) / 2
        normals = [lad.normal] if lad.normal is not None else [np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]),
                                                               np.array([0, 1.0, 0]), np.array([0, -1.0, 0])]
        best = None
        for nrm in normals:
            foot = np.array([mid[0], mid[1], lad.mins[2]]) + nrm * 24
            top = np.array([mid[0], mid[1], lad.maxs[2]]) - nrm * 24
            db = np.linalg.norm((pos - foot) * [1, 1, 2], axis=1)
            dt = np.linalg.norm((pos - top) * [1, 1, 2], axis=1)
            dt_ok = (pos[:, 2] > lad.maxs[2] - 40) & (pos[:, 2] < lad.maxs[2] + 48)
            dt = np.where(dt_ok, dt, 1e9)
            ib, it = int(db.argmin()), int(dt.argmin())
            score = db[ib] + dt[it]
            if db[ib] < 80 and dt[it] < 96 and (best is None or score < best[0]):
                best = (score, ib, it, nrm)
        if best is None:
            continue
        _, ib, it, nrm = best
        k = len(ladders)
        ladders.append({"bottom": pos[ib].tolist(), "top": pos[it].tolist(), "normal": nrm.tolist(),
                        "mins": lad.mins.tolist(), "maxs": lad.maxs.tolist(), "useable": lad.useable, "id": k})
        edges += [(ib, it, LADDER), (it, ib, LADDER)]
    return ladders, np.array(edges, np.int64).reshape(-1, 3)


def _places(m: bsp.Map, ladders: list[dict]) -> list[dict]:
    out = []
    for e in m.by_class("ttt_traitor_button"):
        o = bsp.vec(e.get("origin"))
        if o is not None:
            desc = e.get("description") or e.get("targetname") or "traitor button"
            out.append({"name": f"traitor button: {desc}", "pos": o.tolist(), "kind": "tbutton"})
    for e in m.entities:
        if e.get("classname") in bsp.DOORS:
            o = m.entity_pos(e)
            if o is None:
                continue
            name = f"door {e.get('targetname', '')}".strip()
            if any(q["kind"] == "door" and q["name"] == name and np.linalg.norm(np.array(q["pos"]) - o) < 128
                   for q in out):
                continue   # double doors: one place
            out.append({"name": name, "pos": o.tolist(), "kind": "door"})
    for lad in ladders:
        out.append({"name": f"ladder {lad['id'] + 1} (bottom)", "pos": lad["bottom"], "kind": "ladder"})
        out.append({"name": f"ladder {lad['id'] + 1} (top)", "pos": lad["top"], "kind": "ladder"})
    return out


def _reachable_parts(nav: NavMap, spawns: list) -> NavMap:
    """Keep the areas players can get to: those with a spawn point (roofs, skybox props and the
    tops of fences go), or without spawns, every area of a fair size."""
    n = len(nav.pos)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, d, _ in nav.edges:
        rs, rd = find(int(s)), find(int(d))
        if rs != rd:
            parent[rs] = rd
    roots = np.array([find(i) for i in range(n)])
    ids, counts = np.unique(roots, return_counts=True)
    seeds = set()
    for p in spawns:
        i = nav.nearest(float(p[0]), float(p[1]), float(p[2]) + 2)
        if i is not None:
            seeds.add(int(roots[i]))
    big = seeds if seeds else set(ids[counts >= 40].tolist())
    keep = np.array([r in big for r in roots])
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(keep.sum())
    e = nav.edges
    e = e[keep[e[:, 0]] & keep[e[:, 1]]]
    e = np.stack([remap[e[:, 0]], remap[e[:, 1]], e[:, 2]], 1).astype(np.int32)
    lads = []
    for lad in nav.ladders:
        lads.append(lad)
    return NavMap(nav.name, nav.pos[keep], nav.crouch[keep], e, lads, nav.places, nav.origin, nav.shape)


def cache_path(name: str, size: int) -> Path:
    from .winutil import state_dir

    return state_dir() / "maps" / f"{name.lower()}-{size}.npz"


def get(game_dir: Path | None, name: str, progress=None) -> NavMap | None:
    """The walk graph for a map: from the cache, else built from its .bsp (a few seconds)."""
    data = bsp.find_map(game_dir, name)
    if data is None:
        return None
    path = cache_path(name, len(data))
    nav = NavMap.load(path, name)
    if nav is not None:
        return nav
    m = bsp.load(data, name)
    nav = build(m, progress)
    try:
        nav.save(path)
    except OSError as exc:
        log.warning("could not cache the walk graph: %s", exc)
    return nav


def heading_to(dx: float, dy: float) -> float:
    """Source yaw (degrees, 0 = +x, counter-clockwise) of a direction."""
    return math.degrees(math.atan2(dy, dx))
