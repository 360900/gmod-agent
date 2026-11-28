"""Reading a Source map (.bsp, version 19-21): what the walk planner needs.

- entities (the text lump): doors, ladders, traitor buttons, weapon spawns, spawn points;
- solid brushes as convex plane sets with their bounds, to test whether a point is in a wall;
- floor surfaces: faces of the world (and of static brush entities) that face up, plus the
  triangles of displacements (terrain);
- ladder volumes (CONTENTS_LADDER brushes, and func_useableladder entities).

Maps come from garrysmod/maps, garrysmod/download/maps or a workshop .gma in the cache.
"""

from __future__ import annotations

import logging
import lzma
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

L_ENTITIES, L_PLANES, L_VERTEXES, L_NODES, L_TEXINFO, L_FACES = 0, 1, 3, 5, 6, 7
L_LEAFS, L_EDGES, L_SURFEDGES, L_MODELS, L_LEAFBRUSHES, L_BRUSHES, L_BRUSHSIDES = 10, 12, 13, 14, 17, 18, 19
L_DISPINFO, L_DISP_VERTS = 26, 33

CONTENTS_SOLID, CONTENTS_WINDOW, CONTENTS_GRATE = 0x1, 0x2, 0x8
CONTENTS_MOVEABLE, CONTENTS_PLAYERCLIP, CONTENTS_LADDER = 0x4000, 0x10000, 0x20000000
MASK_PLAYERSOLID = CONTENTS_SOLID | CONTENTS_WINDOW | CONTENTS_GRATE | CONTENTS_PLAYERCLIP | CONTENTS_MOVEABLE
SURF_SKY2D, SURF_SKY, SURF_NODRAW = 0x2, 0x4, 0x80

# Brush entities that stay where they are and block like walls. Doors, buttons and movers don't:
# a closed door opens with E, so the planner may walk through it.
STATIC_SOLID = {"func_wall", "func_brush", "func_breakable", "func_breakable_surf", "func_detail",
                "func_wall_toggle", "func_physbox_multiplayer"}
DOORS = {"func_door", "func_door_rotating", "prop_door_rotating", "func_movelinear"}


@dataclass
class Ladder:
    mins: np.ndarray
    maxs: np.ndarray
    normal: np.ndarray | None = None   # the side you climb from (horizontal), when known
    useable: bool = False              # func_useableladder: mount and dismount with E


@dataclass
class Map:
    name: str
    entities: list[dict]
    brush_planes: list[np.ndarray]          # per solid brush: (k, 4) rows nx ny nz d (inside: n.p <= d)
    brush_mins: np.ndarray                  # (B, 3)
    brush_maxs: np.ndarray
    floors: list[np.ndarray]                # convex polygons facing up, (k, 3) each
    floor_tris: np.ndarray                  # (T, 3, 3) displacement triangles facing up
    ladders: list[Ladder] = field(default_factory=list)
    world_mins: np.ndarray | None = None
    world_maxs: np.ndarray | None = None
    model_centers: dict[int, np.ndarray] = field(default_factory=dict)

    def entity_pos(self, e: dict) -> np.ndarray | None:
        """Where an entity is: its origin, or for a brush entity the middle of its brushes."""
        m = re.fullmatch(r"\*(\d+)", e.get("model", ""))
        o = vec(e.get("origin"))
        if m and int(m.group(1)) in self.model_centers:
            c = self.model_centers[int(m.group(1))]
            return c + (o if o is not None else 0)
        return o

    def by_class(self, *names: str) -> list[dict]:
        return [e for e in self.entities if e.get("classname") in names]


def parse_entities(text: str) -> list[dict]:
    ents, cur = [], None
    for m in re.finditer(r'\{|\}|"((?:[^"\\]|\\.)*)"\s*"((?:[^"\\]|\\.)*)"', text):
        tok = m.group(0)
        if tok == "{":
            cur = {}
        elif tok == "}":
            if cur is not None:
                ents.append(cur)
            cur = None
        elif cur is not None:
            k = m.group(1)
            if k not in cur:  # outputs repeat keys: keep the first
                cur[k] = m.group(2)
    return ents


def vec(s: str | None) -> np.ndarray | None:
    try:
        v = np.array([float(x) for x in (s or "").split()[:3]])
        return v if v.size == 3 else None
    except ValueError:
        return None


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        if data[:4] != b"VBSP":
            raise ValueError("not a Source map (no VBSP header)")
        self.version = struct.unpack_from("<i", data, 4)[0]
        self.lumps = [struct.unpack_from("<iii4s", data, 8 + 16 * i) for i in range(64)]

    def lump(self, i: int) -> tuple[bytes, int]:
        ofs, ln, ver, _ = self.lumps[i]
        raw = self.data[ofs:ofs + ln]
        if raw[:4] == b"LZMA":   # console and some PC maps compress lumps
            actual, _packed = struct.unpack_from("<II", raw, 4)
            props = raw[12:17]
            d = props[0]
            lc, d = d % 9, d // 9
            lp, pb = d % 5, d // 5
            dict_size = int.from_bytes(props[1:5], "little")
            dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[
                {"id": lzma.FILTER_LZMA1, "dict_size": dict_size, "lc": lc, "lp": lp, "pb": pb}])
            raw = dec.decompress(raw[17:], actual)
        return raw, ver

    def array(self, i: int, dtype) -> np.ndarray:
        raw, _ = self.lump(i)
        dt = np.dtype(dtype)
        return np.frombuffer(raw[: len(raw) // dt.itemsize * dt.itemsize], dt)


PLANE = np.dtype([("n", "<f4", 3), ("d", "<f4"), ("type", "<i4")])
BRUSH = np.dtype([("first", "<i4"), ("num", "<i4"), ("contents", "<i4")])
BRUSHSIDE = np.dtype([("plane", "<u2"), ("texinfo", "<i2"), ("disp", "<i2"), ("bevel", "u1"), ("thin", "u1")])
MODEL = np.dtype([("mins", "<f4", 3), ("maxs", "<f4", 3), ("origin", "<f4", 3), ("head", "<i4"),
                  ("firstface", "<i4"), ("numfaces", "<i4")])
NODE = np.dtype([("plane", "<i4"), ("children", "<i4", 2), ("mins", "<i2", 3), ("maxs", "<i2", 3),
                 ("firstface", "<u2"), ("numfaces", "<u2"), ("area", "<i2"), ("pad", "<i2")])
FACE = np.dtype([("plane", "<u2"), ("side", "u1"), ("onnode", "u1"), ("firstedge", "<i4"), ("numedges", "<i2"),
                 ("texinfo", "<i2"), ("disp", "<i2"), ("fog", "<i2"), ("styles", "u1", 4), ("lightofs", "<i4"),
                 ("area", "<f4"), ("lmmins", "<i4", 2), ("lmsize", "<i4", 2), ("orig", "<i4"),
                 ("numprims", "<u2"), ("firstprim", "<u2"), ("smoothing", "<u4")])
TEXINFO = np.dtype([("vecs", "<f4", 16), ("flags", "<i4"), ("texdata", "<i4")])
DISPINFO = np.dtype([("start", "<f4", 3), ("vertstart", "<i4"), ("tristart", "<i4"), ("power", "<i4"),
                     ("rest", "u1", 176 - 24)])
DISPVERT = np.dtype([("vec", "<f4", 3), ("dist", "<f4"), ("alpha", "<f4")])


def _leaf_dtype(version: int) -> np.dtype:
    base = [("contents", "<i4"), ("cluster", "<i2"), ("areaflags", "<i2"), ("mins", "<i2", 3),
            ("maxs", "<i2", 3), ("firstface", "<u2"), ("numfaces", "<u2"), ("firstbrush", "<u2"),
            ("numbrushes", "<u2"), ("water", "<i2")]
    if version == 0:   # older maps keep ambient light cubes in the leaf
        return np.dtype(base + [("ambient", "u1", 24), ("pad", "<i2")])
    return np.dtype(base + [("pad", "<i2")])


def load(data: bytes, name: str = "") -> Map:
    r = _Reader(data)
    ents = parse_entities(r.lump(L_ENTITIES)[0].decode("latin-1"))
    planes = r.array(L_PLANES, PLANE)
    brushes = r.array(L_BRUSHES, BRUSH)
    sides = r.array(L_BRUSHSIDES, BRUSHSIDE)
    models = r.array(L_MODELS, MODEL)
    nodes = r.array(L_NODES, NODE)
    leaf_raw, leaf_ver = r.lump(L_LEAFS)
    leaves = np.frombuffer(leaf_raw[: len(leaf_raw) // _leaf_dtype(leaf_ver).itemsize * _leaf_dtype(leaf_ver).itemsize],
                           _leaf_dtype(leaf_ver))
    leafbrushes = r.array(L_LEAFBRUSHES, "<u2")

    # Which brushes belong to which brush entity: walk each model's node tree to its leaves.
    def model_brushes(head: int) -> set[int]:
        out, stack = set(), [head]
        while stack:
            n = stack.pop()
            if n < 0:
                lf = leaves[-1 - n]
                out.update(int(b) for b in leafbrushes[lf["firstbrush"]:lf["firstbrush"] + lf["numbrushes"]])
                continue
            stack.extend(int(c) for c in nodes[n]["children"])
        return out

    model_class: dict[int, str] = {}
    for e in ents:
        m = re.fullmatch(r"\*(\d+)", e.get("model", ""))
        if m:
            model_class[int(m.group(1))] = e.get("classname", "")
    entity_brushes: set[int] = set()
    static_models = [0]
    for k in range(1, len(models)):
        cls = model_class.get(k, "")
        if cls in STATIC_SOLID:
            static_models.append(k)
        else:
            entity_brushes |= model_brushes(int(models[k]["head"]))

    brush_planes, bmins, bmaxs, ladders = [], [], [], []
    for bi, b in enumerate(brushes):
        contents = int(b["contents"])
        if bi in entity_brushes or not contents & (MASK_PLAYERSOLID | CONTENTS_LADDER):
            continue
        s = sides[b["first"]:b["first"] + b["num"]]
        pl = planes[s["plane"].astype(np.int64)]
        rows = np.concatenate([pl["n"], pl["d"][:, None]], axis=1).astype(np.float64)
        lo, hi = np.full(3, -1e5), np.full(3, 1e5)
        for n, d in zip(rows[:, :3], rows[:, 3]):   # axial planes bound the brush (vbsp adds them)
            for ax in range(3):
                if abs(n[ax]) > 0.9999 and abs(n).sum() < 1.0001:
                    if n[ax] > 0:
                        hi[ax] = min(hi[ax], d)
                    else:
                        lo[ax] = max(lo[ax], -d)
        if (hi - lo).max() > 1e4:
            continue   # unbounded: not a usable brush
        if contents & CONTENTS_LADDER:   # ladders are grates you climb, not walls
            ladders.append(Ladder(lo, hi))
            continue
        brush_planes.append(rows)
        bmins.append(lo)
        bmaxs.append(hi)
    for e in ents:   # vbsp also writes each ladder's box as info_ladder (for bots)
        if e.get("classname") == "info_ladder":
            lo = vec(" ".join(e.get(f"mins.{a}", "") for a in "xyz"))
            hi = vec(" ".join(e.get(f"maxs.{a}", "") for a in "xyz"))
            if lo is not None and hi is not None and not any(
                    np.all(lo <= lad.maxs + 4) and np.all(hi >= lad.mins - 4) for lad in ladders):
                ladders.append(Ladder(lo, hi))
    ladders = _merge_ladders(ladders)
    _ladder_normals(ladders, brush_planes, bmins, bmaxs)
    for e in ents:
        if e.get("classname") == "func_useableladder":
            p0 = vec(e.get("point0"))
            p1 = vec(e.get("point1"))
            o = vec(e.get("origin"))
            if p0 is not None and p1 is not None:
                if o is not None:
                    p0, p1 = p0 + o, p1 + o
                lo, hi = np.minimum(p0, p1) - [16, 16, 0], np.maximum(p0, p1) + [16, 16, 0]
                ladders.append(Ladder(lo, hi, useable=True))

    floors, tris = _floors(r, planes, models, static_models)
    world = next((e for e in ents if e.get("classname") == "worldspawn"), {})
    wmins, wmaxs = vec(world.get("world_mins")), vec(world.get("world_maxs"))
    if wmins is None and len(bmins):
        wmins, wmaxs = np.min(bmins, axis=0), np.max(bmaxs, axis=0)
    centers = {k: (np.array(models[k]["mins"], np.float64) + np.array(models[k]["maxs"], np.float64)) / 2
               for k in range(1, len(models))}
    return Map(name, ents, brush_planes, np.array(bmins).reshape(-1, 3), np.array(bmaxs).reshape(-1, 3),
               floors, tris, ladders, wmins, wmaxs, centers)


def _merge_ladders(ladders: list[Ladder]) -> list[Ladder]:
    """One ladder is often several stacked brushes: join boxes that overlap side to side and
    touch top to bottom."""
    out: list[Ladder] = []
    for lad in sorted(ladders, key=lambda l: l.mins[2]):
        for o in out:
            if (np.all(lad.mins[:2] <= o.maxs[:2] + 2) and np.all(lad.maxs[:2] >= o.mins[:2] - 2)
                    and lad.mins[2] <= o.maxs[2] + 8):
                o.mins, o.maxs = np.minimum(o.mins, lad.mins), np.maximum(o.maxs, lad.maxs)
                break
        else:
            out.append(Ladder(lad.mins.copy(), lad.maxs.copy(), lad.normal, lad.useable))
    return out


def _ladder_normals(ladders: list[Ladder], planes, mins, maxs) -> None:
    """A ladder volume is a thin slab in front of a wall: its climbing side faces away from the
    wall it touches. Find the thin horizontal axis and which side has solid behind it."""
    if not ladders or not len(mins):
        return
    mins, maxs = np.array(mins), np.array(maxs)
    for lad in ladders:
        size = lad.maxs - lad.mins
        ax = 0 if size[0] < size[1] else 1
        mid = (lad.mins + lad.maxs) / 2
        best = None
        for sign in (1, -1):
            probe = mid.copy()
            probe[ax] = (lad.maxs[ax] + 8) if sign > 0 else (lad.mins[ax] - 8)
            if point_solid(probe[None], planes, mins, maxs)[0]:
                best = -sign   # wall on that side: climb from the other
                break
        n = np.zeros(3)
        n[ax] = best if best is not None else 0
        lad.normal = n if best is not None else None


def _floors(r: _Reader, planes, models, static_models) -> tuple[list[np.ndarray], np.ndarray]:
    verts = r.array(L_VERTEXES, "<f4").reshape(-1, 3).astype(np.float64)
    edges = r.array(L_EDGES, "<u2").reshape(-1, 2)
    surfedges = r.array(L_SURFEDGES, "<i4")
    faces = r.array(L_FACES, FACE)
    texinfo = r.array(L_TEXINFO, TEXINFO)
    dispinfo = r.array(L_DISPINFO, DISPINFO)
    dispverts = r.array(L_DISP_VERTS, DISPVERT)
    polys, tris = [], []
    for k in static_models:
        m = models[k]
        for fi in range(int(m["firstface"]), int(m["firstface"]) + int(m["numfaces"])):
            f = faces[fi]
            if 0 <= f["texinfo"] < len(texinfo) and texinfo[f["texinfo"]]["flags"] & (SURF_SKY | SURF_SKY2D):
                continue
            n = planes[f["plane"]]["n"] * (-1 if f["side"] else 1)
            se = surfedges[f["firstedge"]:f["firstedge"] + f["numedges"]]
            idx = np.where(se >= 0, edges[np.abs(se), 0], edges[np.abs(se), 1])
            poly = verts[idx]
            if f["disp"] >= 0 and f["disp"] < len(dispinfo):
                tris.extend(_disp_tris(poly, dispinfo[f["disp"]], dispverts))
                continue
            if n[2] < 0.7 or len(poly) < 3:
                continue
            polys.append(poly)
    t = np.array(tris).reshape(-1, 3, 3) if tris else np.zeros((0, 3, 3))
    if len(t):
        nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nn = np.linalg.norm(nz, axis=1) + 1e-9
        t = t[np.abs(nz[:, 2] / nn) >= 0.7]
    return polys, t


def _disp_tris(corners: np.ndarray, info, dispverts) -> list[np.ndarray]:
    """Triangles of a displacement: the 4-corner face subdivided 2^power times, each vertex
    moved along its offset vector."""
    if len(corners) != 4:
        return []
    start = np.array(info["start"], np.float64)
    i0 = int(np.argmin(np.linalg.norm(corners - start, axis=1)))
    c = np.roll(corners, -i0, axis=0)
    n = 2 ** int(info["power"]) + 1
    vs = int(info["vertstart"])
    dv = dispverts[vs:vs + n * n]
    if len(dv) < n * n:
        return []
    out = []
    grid = np.zeros((n, n, 3))
    for row in range(n):
        v = row / (n - 1)
        a = c[0] + (c[1] - c[0]) * v
        b = c[3] + (c[2] - c[3]) * v
        for col in range(n):
            u = col / (n - 1)
            d = dv[row * n + col]
            grid[row, col] = a + (b - a) * u + np.array(d["vec"], np.float64) * float(d["dist"])
    for row in range(n - 1):
        for col in range(n - 1):
            p00, p01, p10, p11 = grid[row, col], grid[row, col + 1], grid[row + 1, col], grid[row + 1, col + 1]
            out.append(np.array([p00, p10, p11]))
            out.append(np.array([p00, p11, p01]))
    return out


def point_solid(pts: np.ndarray, planes, mins, maxs) -> np.ndarray:
    """Which points (N, 3) are inside a solid brush (checks every brush: for a few points)."""
    pts = np.asarray(pts, np.float64)
    out = np.zeros(len(pts), bool)
    mins, maxs = np.asarray(mins), np.asarray(maxs)
    for bi in range(len(planes)):
        inb = np.all((pts >= mins[bi] - 0.01) & (pts <= maxs[bi] + 0.01), axis=1) & ~out
        if inb.any():
            pl = planes[bi]
            inside = np.all(pts[inb] @ pl[:, :3].T <= pl[:, 3] + 0.01, axis=1)
            out[np.nonzero(inb)[0][inside]] = True
    return out


class SolidIndex:
    """Point-in-wall tests for many points at once, with the brushes bucketed on a 2D grid."""

    CELL = 128.0

    def __init__(self, m: Map):
        self.planes, self.mins, self.maxs = m.brush_planes, m.brush_mins, m.brush_maxs
        self.buckets: dict[tuple[int, int], list[int]] = {}
        for bi in range(len(self.planes)):
            x0, y0 = np.floor(self.mins[bi, :2] / self.CELL).astype(int)
            x1, y1 = np.floor(self.maxs[bi, :2] / self.CELL).astype(int)
            if (x1 - x0 + 1) * (y1 - y0 + 1) > 4000:
                x1, y1 = min(x1, x0 + 63), min(y1, y0 + 63)   # giant brush: bound the work
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    self.buckets.setdefault((ix, iy), []).append(bi)

    def solid(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        out = np.zeros(len(pts), bool)
        keys = np.floor(pts[:, :2] / self.CELL).astype(np.int64)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        ks = keys[order]
        if not len(ks):
            return out
        breaks = np.nonzero(np.any(np.diff(ks, axis=0) != 0, axis=1))[0] + 1
        for grp in np.split(order, breaks):
            bl = self.buckets.get((int(keys[grp[0], 0]), int(keys[grp[0], 1])))
            if not bl:
                continue
            p = pts[grp]
            hit = np.zeros(len(grp), bool)
            for bi in bl:
                lo, hi = self.mins[bi], self.maxs[bi]
                inb = ~hit & np.all((p >= lo - 0.01) & (p <= hi + 0.01), axis=1)
                if not inb.any():
                    continue
                pl = self.planes[bi]
                idx = np.nonzero(inb)[0]
                inside = np.all(p[idx] @ pl[:, :3].T <= pl[:, 3] + 0.01, axis=1)
                hit[idx[inside]] = True
            out[grp] = hit
        return out


# finding the map file --------------------------------------------------------------------
def find_map(game_dir: Path | None, name: str) -> bytes | None:
    """The .bsp of `name`: loose in maps/ or download/maps/, else inside a workshop .gma."""
    if not game_dir or not name:
        return None
    fname = f"{name.lower()}.bsp"
    for d in (game_dir / "maps", game_dir / "download" / "maps", *game_dir.glob("addons/*/maps")):
        for p in (d / fname, d / f"{name}.bsp"):
            if p.is_file():
                return p.read_bytes()
    for gma in sorted((game_dir / "cache" / "workshop").glob("*.gma"), key=lambda p: -p.stat().st_mtime):
        try:
            data = _from_gma(gma, f"maps/{fname}")
        except (OSError, struct.error, IndexError, ValueError) as exc:
            log.debug("skip %s: %s", gma, exc)
            continue
        if data:
            return data
    return None


def _from_gma(path: Path, want: str) -> bytes | None:
    with open(path, "rb") as fh:
        if fh.read(4) != b"GMAD":
            return None
        version = fh.read(1)[0]
        fh.read(16)

        def cstr():
            out = bytearray()
            while (c := fh.read(1)) not in (b"\0", b""):
                out += c
            return out.decode("utf-8", "replace")

        if version > 1:
            while cstr():
                pass
        cstr(), cstr(), cstr()
        fh.read(4)
        entries = []
        while True:
            (num,) = struct.unpack("<I", fh.read(4))
            if num == 0:
                break
            fname = cstr()
            size, _crc = struct.unpack("<qI", fh.read(12))
            entries.append((fname.lower(), size))
        offset = fh.tell()
        for fname, size in entries:
            if fname == want:
                fh.seek(offset)
                return fh.read(size)
            offset += size
    return None


def load_named(game_dir: Path | None, name: str) -> Map | None:
    data = find_map(game_dir, name)
    if data is None:
        return None
    return load(data, name)


__all__ = ["Map", "Ladder", "load", "load_named", "find_map", "SolidIndex", "parse_entities", "vec",
           "MASK_PLAYERSOLID", "DOORS"]
