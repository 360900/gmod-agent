"""Collision geometry of a map, built from the BSP the client already has.

No existing Python library fits: valvebsp silently misreads LZMA maps, bsp_tool crashes on
compressed game lumps, srctools has no displacements or .phy collision. Every lump needed is a
fixed-size struct, so numpy reads them directly; the real work is what no library does anyway:
turning brushes into polygons, tessellating displacements, reading prop collision from .phy
files and classifying entities and contents the way the engine does.

MapGeometry gives:
  - collision triangles (V, F) tagged per triangle with their source (world brush,
    displacement, static prop, brush entity, dynamic prop), BSP contents, surface flags,
    texture, owning entity/prop, and `solid` (blocks a player at the map's start state);
  - non-solid volumes kept apart as convex brushes: water, slime, ladders, triggers
    (trigger_hurt, trigger_teleport, ...), func_illusionary, ...;
  - the entity lump (every key/value pair kept, outputs included);
  - point_contents (BSP tree + brush planes), hull_blocked (the player box against brushes the
    way the engine's CM_ClipBoxToBrush does it), raycast, door_motion, playable_areas.

Coordinates are Source units, z up. Rules taken from Source SDK 2013 (bspfile.h, bspflags.h,
builddisp.cpp, gamebspfile.h, doors.cpp).
"""

from __future__ import annotations

import hashlib
import io
import itertools
import logging
import lzma
import math
import re
import struct
import time
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from .gamefs import GameFS, MapCatalog, MapFile, find_map

log = logging.getLogger(__name__)


class C:
    """BSP contents bits (bspflags.h)."""
    SOLID, WINDOW, AUX, GRATE, SLIME, WATER = 0x1, 0x2, 0x4, 0x8, 0x10, 0x20
    BLOCKLOS, OPAQUE, TESTFOGVOLUME = 0x40, 0x80, 0x100
    MOVEABLE, AREAPORTAL, PLAYERCLIP, MONSTERCLIP = 0x4000, 0x8000, 0x10000, 0x20000
    ORIGIN, MONSTER, DEBRIS, DETAIL, TRANSLUCENT, LADDER, HITBOX = (
        0x1000000, 0x2000000, 0x4000000, 0x8000000, 0x10000000, 0x20000000, 0x40000000)


MASK_PLAYERSOLID = C.SOLID | C.MOVEABLE | C.PLAYERCLIP | C.WINDOW | C.MONSTER | C.GRATE
MASK_SHOT = C.SOLID | C.MOVEABLE | C.MONSTER | C.WINDOW | C.DEBRIS | C.HITBOX
SEE_THROUGH = C.WINDOW | C.GRATE | C.TRANSLUCENT

SURF_SKY2D, SURF_SKY, SURF_TRIGGER, SURF_NODRAW, SURF_HINT, SURF_SKIP = 0x2, 0x4, 0x40, 0x80, 0x100, 0x200

DISP_NOPHYSICS, DISP_NOHULL, DISP_NORAY = 0x2, 0x4, 0x8   # CCoreDispSurface flags in minTess
DISPTRI_REMOVE = 1 << 5

# where a triangle comes from
SRC_WORLD, SRC_DISP, SRC_PROP, SRC_BRUSHENT, SRC_DYNPROP = 0, 1, 2, 3, 4
SRC_NAMES = ("world", "disp", "static_prop", "brush_entity", "dynamic_prop")

# the player (GMod defaults): hull 32x32x72, ducked 36; eyes 64 / 28 above the feet
HULL_STAND = (np.array([-16.0, -16.0, 0.0]), np.array([16.0, 16.0, 72.0]))
HULL_DUCK = (np.array([-16.0, -16.0, 0.0]), np.array([16.0, 16.0, 36.0]))
EYE_STAND, EYE_DUCK = 64.0, 28.0

L_ENTITIES, L_PLANES, L_TEXDATA, L_VERTEXES, L_NODES, L_TEXINFO, L_FACES = 0, 1, 2, 3, 5, 6, 7
L_LEAFS, L_EDGES, L_SURFEDGES, L_MODELS = 10, 12, 13, 14
L_LEAFBRUSHES, L_BRUSHES, L_BRUSHSIDES, L_AREAS, L_AREAPORTALS = 17, 18, 19, 20, 21
L_DISPINFO, L_DISP_VERTS, L_GAME_LUMP, L_PAKFILE = 26, 33, 35, 40
L_TEXDATA_STRING_DATA, L_TEXDATA_STRING_TABLE, L_DISP_TRIS = 43, 44, 48

DT_PLANE = np.dtype([("n", "<f4", 3), ("d", "<f4"), ("type", "<i4")])
DT_TEXDATA = np.dtype([("refl", "<f4", 3), ("name", "<i4"), ("w", "<i4"), ("h", "<i4"), ("vw", "<i4"),
                       ("vh", "<i4")])
DT_TEXINFO = np.dtype([("tv", "<f4", (2, 4)), ("lv", "<f4", (2, 4)), ("flags", "<i4"), ("texdata", "<i4")])
DT_FACE = np.dtype([("plane", "<u2"), ("side", "u1"), ("onnode", "u1"), ("firstedge", "<i4"),
                    ("numedges", "<i2"), ("texinfo", "<i2"), ("dispinfo", "<i2"), ("fog", "<i2"),
                    ("styles", "u1", 4), ("lightofs", "<i4"), ("area", "<f4"), ("lmmins", "<i4", 2),
                    ("lmsize", "<i4", 2), ("origface", "<i4"), ("nprims", "<u2"), ("firstprim", "<u2"),
                    ("smoothing", "<u4")])
DT_NODE = np.dtype([("plane", "<i4"), ("children", "<i4", 2), ("mins", "<i2", 3), ("maxs", "<i2", 3),
                    ("firstface", "<u2"), ("numfaces", "<u2"), ("area", "<i2"), ("pad", "<i2")])
DT_LEAF1 = np.dtype([("contents", "<i4"), ("cluster", "<i2"), ("areaflags", "<i2"), ("mins", "<i2", 3),
                     ("maxs", "<i2", 3), ("firstleafface", "<u2"), ("numleaffaces", "<u2"),
                     ("firstleafbrush", "<u2"), ("numleafbrushes", "<u2"), ("water", "<i2"), ("pad", "<i2")])
DT_LEAF0 = np.dtype(DT_LEAF1.descr[:-1] + [("ambient", "u1", 24), ("pad", "<i2")])
DT_MODEL = np.dtype([("mins", "<f4", 3), ("maxs", "<f4", 3), ("origin", "<f4", 3), ("headnode", "<i4"),
                     ("firstface", "<i4"), ("numfaces", "<i4")])
DT_BRUSH = np.dtype([("firstside", "<i4"), ("numsides", "<i4"), ("contents", "<i4")])
DT_BRUSHSIDE = np.dtype([("plane", "<u2"), ("texinfo", "<i2"), ("dispinfo", "<i2"), ("bevel", "<i2")])
DT_DISPINFO = np.dtype([("start", "<f4", 3), ("vertstart", "<i4"), ("tristart", "<i4"), ("power", "<i4"),
                        ("mintess", "<i4"), ("smoothing", "<f4"), ("contents", "<i4"), ("mapface", "<u2"),
                        ("pad", "<u2"), ("lmalpha", "<i4"), ("lmsample", "<i4"), ("rest", "u1", 128)])
DT_DISPVERT = np.dtype([("vec", "<f4", 3), ("dist", "<f4"), ("alpha", "<f4")])
DT_AREA = np.dtype([("n", "<i4"), ("first", "<i4")])
DT_AREAPORTAL = np.dtype([("key", "<u2"), ("other", "<u2"), ("fv", "<u2"), ("nv", "<u2"), ("plane", "<i4")])
assert DT_FACE.itemsize == 56 and DT_NODE.itemsize == 32 and DT_LEAF1.itemsize == 32
assert DT_LEAF0.itemsize == 56 and DT_DISPINFO.itemsize == 176 and DT_TEXINFO.itemsize == 72

SPAWN_CLASSES = ("info_player_", "ttt_player_spawn")


# ------------------------------------------------------------------------------------------------
# lumps

class FileRange:
    """A byte range of a file that slices like bytes, so a BSP inside a GMA can be read lump by
    lump without loading the whole archive entry."""

    def __init__(self, path: str | Path, offset: int = 0, size: int | None = None):
        self.path, self.offset = str(path), offset
        self.size = size if size is not None else Path(path).stat().st_size - offset
        self._f = open(self.path, "rb")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, s: slice) -> bytes:
        start, stop, _ = s.indices(self.size)
        self._f.seek(self.offset + start)
        return self._f.read(max(stop - start, 0))

    def close(self) -> None:
        self._f.close()


class Ent(dict):
    """One entity: the last value per key; `pairs` keeps every pair in order (outputs repeat)."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.pairs = pairs

    def vec(self, key: str, default=(0.0, 0.0, 0.0)) -> np.ndarray:
        try:
            v = [float(x) for x in self.get(key, "").split()[:3]]
            return np.array(v if len(v) == 3 else default, dtype=np.float64)
        except ValueError:
            return np.array(default, dtype=np.float64)

    def num(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.get(key, default))
        except (TypeError, ValueError):
            return default

    def outputs(self) -> list[tuple]:
        """(output, target, input, param, delay, times) for every On* key."""
        out = []
        for k, v in self.pairs:
            if k[:2].lower() == "on":
                parts = re.split(r"[,\x1b]", v)
                if len(parts) >= 2:
                    out.append((k, *parts[:5]))
        return out


def parse_entities(text: str) -> list[Ent]:
    ents, cur = [], None
    for m in re.finditer(r'\{|\}|"((?:[^"\\]|\\.)*)"', text):
        t = m.group(0)
        if t == "{":
            cur = []
        elif t == "}":
            if cur is not None:
                ents.append(Ent([(cur[i], cur[i + 1]) for i in range(0, len(cur) - 1, 2)]))
            cur = None
        elif cur is not None:
            cur.append(m.group(1))
    return ents


def _maybe_lzma(raw: bytes) -> bytes:
    """Valve's LZMA lumps: 'LZMA', actual size, compressed size, 5 property bytes. Rewritten as
    an .lzma "alone" header; the stream has no end marker, so decode up to the known size."""
    if raw[:4] != b"LZMA" or len(raw) < 17:
        return raw
    actual, size = struct.unpack_from("<II", raw, 4)
    alone = raw[12:17] + struct.pack("<Q", actual) + raw[17:17 + size]
    return lzma.LZMADecompressor(format=lzma.FORMAT_ALONE).decompress(alone, max_length=actual)


class BSP:
    """The lumps of a VBSP file, each parsed on first use. `data` is bytes or a FileRange."""

    def __init__(self, data, name: str = ""):
        self.data, self.name = data, name
        head = bytes(data[0:8 + 16 * 64 + 4])
        ident, self.version = struct.unpack_from("<4si", head, 0)
        if ident != b"VBSP":
            raise ValueError(f"{name}: not a VBSP file ({ident!r})")
        self.lumps = [struct.unpack_from("<iiii", head, 8 + 16 * i) for i in range(64)]
        self.revision = struct.unpack_from("<i", head, 8 + 16 * 64)[0]

    def lump(self, i: int) -> bytes:
        off, ln, _ver, _cc = self.lumps[i]
        return _maybe_lzma(self.data[off:off + ln]) if ln > 0 else b""

    def arr(self, i: int, dt: np.dtype) -> np.ndarray:
        raw = self.lump(i)
        n = len(raw) // dt.itemsize
        return np.frombuffer(raw, dtype=dt, count=n).copy() if n else np.zeros(0, dtype=dt)

    planes = cached_property(lambda s: s.arr(L_PLANES, DT_PLANE))
    texdata = cached_property(lambda s: s.arr(L_TEXDATA, DT_TEXDATA))
    texinfo = cached_property(lambda s: s.arr(L_TEXINFO, DT_TEXINFO))
    vertexes = cached_property(lambda s: s.arr(L_VERTEXES, np.dtype(("<f4", 3))))
    edges = cached_property(lambda s: s.arr(L_EDGES, np.dtype(("<u2", 2))))
    surfedges = cached_property(lambda s: s.arr(L_SURFEDGES, np.dtype("<i4")))
    faces = cached_property(lambda s: s.arr(L_FACES, DT_FACE))
    nodes = cached_property(lambda s: s.arr(L_NODES, DT_NODE))
    leafbrushes = cached_property(lambda s: s.arr(L_LEAFBRUSHES, np.dtype("<u2")))
    models = cached_property(lambda s: s.arr(L_MODELS, DT_MODEL))
    brushes = cached_property(lambda s: s.arr(L_BRUSHES, DT_BRUSH))
    brushsides = cached_property(lambda s: s.arr(L_BRUSHSIDES, DT_BRUSHSIDE))
    dispinfo = cached_property(lambda s: s.arr(L_DISPINFO, DT_DISPINFO))
    dispverts = cached_property(lambda s: s.arr(L_DISP_VERTS, DT_DISPVERT))
    disptris = cached_property(lambda s: s.arr(L_DISP_TRIS, np.dtype("<u2")))
    areas = cached_property(lambda s: s.arr(L_AREAS, DT_AREA))
    areaportals = cached_property(lambda s: s.arr(L_AREAPORTALS, DT_AREAPORTAL))

    @cached_property
    def leafs(self) -> np.ndarray:
        old = self.lumps[L_LEAFS][2] == 0 and self.version < 20     # v0 leaves carry ambient light
        return self.arr(L_LEAFS, DT_LEAF0 if old else DT_LEAF1)

    @cached_property
    def texnames(self) -> list[str]:
        if not len(self.texdata):
            return []
        strdata = self.lump(L_TEXDATA_STRING_DATA)
        table = self.arr(L_TEXDATA_STRING_TABLE, np.dtype("<i4"))
        return [strdata[o:strdata.index(b"\0", o)].decode("ascii", "replace").lower()
                for o in table[self.texdata["name"]]]

    @cached_property
    def entities(self) -> list[Ent]:
        return parse_entities(self.lump(L_ENTITIES).decode("utf-8", "replace"))

    @cached_property
    def pakfile(self) -> zipfile.ZipFile | None:
        pak = self.lump(L_PAKFILE)
        try:
            return zipfile.ZipFile(io.BytesIO(pak)) if pak else None
        except zipfile.BadZipFile:
            log.warning("%s: unreadable pakfile", self.name)
            return None

    def game_lumps(self) -> dict[bytes, tuple[int, bytes]]:
        raw = self.lump(L_GAME_LUMP)
        if len(raw) < 4:
            return {}
        (count,) = struct.unpack_from("<i", raw, 0)
        heads = [struct.unpack_from("<4sHHii", raw, 4 + 16 * k) for k in range(count)]
        out = {}
        for k, (gid, flags, ver, ofs, ln) in enumerate(heads):
            if flags & 1:   # compressed: filelen is the uncompressed size; the blob ends where the next starts
                nxt = [h[3] for h in heads[k + 1:] if h[3] > ofs]
                ln = (nxt[0] if nxt else self.lumps[L_GAME_LUMP][0] + self.lumps[L_GAME_LUMP][1]) - ofs
            blob = self.data[ofs:ofs + ln]
            out[gid[::-1]] = (ver, _maybe_lzma(blob) if flags & 1 else blob)
        return out

    @cached_property
    def static_props(self) -> tuple[list[str], np.ndarray]:
        """(model names, props with origin/angles/type/solid/scale) from the sprp game lump."""
        dt = np.dtype([("origin", "<f4", 3), ("angles", "<f4", 3), ("type", "<u2"), ("solid", "u1"),
                       ("scale", "<f4")])
        gl = self.game_lumps().get(b"sprp")
        if not gl:
            return [], np.zeros(0, dt)
        ver, raw = gl
        (nd,) = struct.unpack_from("<i", raw, 0)
        names = [raw[4 + 128 * k:4 + 128 * (k + 1)].split(b"\0")[0].decode("ascii", "replace").lower()
                 for k in range(nd)]
        pos = 4 + 128 * nd
        (nl,) = struct.unpack_from("<i", raw, pos)
        pos += 4 + 2 * nl
        (n,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        if n == 0:
            return names, np.zeros(0, dt)
        stride = (len(raw) - pos) // n
        buf = np.frombuffer(raw, dtype=np.uint8, count=n * stride, offset=pos).reshape(n, stride)
        props = np.zeros(n, dt)
        props["origin"] = buf[:, 0:12].copy().view("<f4")
        props["angles"] = buf[:, 12:24].copy().view("<f4")
        props["type"] = buf[:, 24:26].copy().view("<u2")[:, 0]
        props["solid"] = buf[:, 30]           # same offset in v5, v6 and the SDK 2013 v10 layout
        props["scale"] = 1.0
        if ver >= 11 and stride >= 80:        # CS:GO-style uniform scale
            props["scale"] = buf[:, 76:80].copy().view("<f4")[:, 0]
        return names, props

    def leaf_of(self, pts: np.ndarray, headnode: int | None = None) -> np.ndarray:
        """BSP leaf of each point (n, 3), by a vectorised descent of the node tree."""
        pts = np.atleast_2d(np.asarray(pts, np.float64))
        root = int(self.models["headnode"][0]) if headnode is None else headnode
        return descend(self.nodes["plane"], self.nodes["children"], self.planes["n"], self.planes["d"], pts, root)


def descend(node_plane, node_children, plane_n, plane_d, pts, root=0) -> np.ndarray:
    """Leaf index of each point: walk the tree, child 0 in front of the plane, 1 behind."""
    node = np.full(len(pts), root, np.int64)
    active = np.arange(len(pts))
    while len(active):
        nd = node[active]
        pl = node_plane[nd]
        back = (np.einsum("ij,ij->i", pts[active], plane_n[pl].astype(np.float64)) - plane_d[pl]) < 0
        node[active] = node_children[nd, back.astype(np.int64)]
        active = active[node[active] >= 0]
    return -node - 1


# ------------------------------------------------------------------------------------------------
# geometry helpers

def angle_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Source AngleMatrix (degrees): columns forward, left, up; world = M @ local + origin."""
    p, y, r = np.radians([pitch, yaw, roll])
    sp, cp, sy, cy, sr, cr = math.sin(p), math.cos(p), math.sin(y), math.cos(y), math.sin(r), math.cos(r)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def brush_polygons(normals: np.ndarray, dists: np.ndarray, groups: list[np.ndarray], eps: float = 0.02):
    """Faces of convex brushes by vertex enumeration, vectorised per side count.

    normals/dists per side; groups: side indices per brush (bevels removed). Returns
    (V (n, 3), F (m, 3), side index per triangle)."""
    by_k: dict[int, list[np.ndarray]] = {}
    for g in groups:
        if len(g) >= 4:
            by_k.setdefault(len(g), []).append(g)
    Vs, Fs, Ss, base = [], [], [], 0
    for k, gl in by_k.items():
        S = np.stack(gl)                                   # (B, k) side indices
        combos = np.array(list(itertools.combinations(range(k), 3)), dtype=np.int32)
        step = max(1, int(4e6 // (len(combos) * k)))       # bounded temporaries
        for c0 in range(0, len(S), step):
            Sb = S[c0:c0 + step]
            N = normals[Sb].astype(np.float64)             # (B, k, 3)
            D = dists[Sb].astype(np.float64)
            n1, n2, n3 = (N[:, combos[:, j]] for j in range(3))
            d1, d2, d3 = (D[:, combos[:, j], None] for j in range(3))
            c23, c31, c12 = np.cross(n2, n3), np.cross(n3, n1), np.cross(n1, n2)
            det = np.einsum("bcj,bcj->bc", n1, c23)
            ok = np.abs(det) > 1e-6
            X = (d1 * c23 + d2 * c31 + d3 * c12) / np.where(ok, det, 1.0)[..., None]
            dist = np.einsum("bkj,bcj->bck", N, X) - D[:, None, :]
            ok &= (dist <= eps).all(-1)
            on = ok[..., None] & (np.abs(dist) <= eps)
            bi, ci, ki = np.nonzero(on)
            if len(bi) == 0:
                continue
            P = X[bi, ci]
            side = Sb[bi, ki]
            # several plane triples produce the same corner
            q = np.round(P * 8).astype(np.int64)
            _, first = np.unique(np.stack([side, q[:, 0], q[:, 1], q[:, 2]], 1), axis=0, return_index=True)
            P, side = P[first], side[first]
            # order each face's corners by angle around its centre, in the plane's basis
            order = np.argsort(side, kind="stable")
            P, side = P[order], side[order]
            us, start, cnt = np.unique(side, return_index=True, return_counts=True)
            keep = cnt >= 3
            face_of = np.repeat(np.arange(len(us)), cnt)
            cen = np.add.reduceat(P, start, axis=0) / cnt[:, None]
            n = normals[us].astype(np.float64)
            a = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
            u = np.cross(a, n)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            v = np.cross(n, u)
            R = P - cen[face_of]
            ang = np.arctan2(np.einsum("ij,ij->i", R, v[face_of]), np.einsum("ij,ij->i", R, u[face_of]))
            P = P[np.lexsort((ang, face_of))]
            # fan: (first, i, i+1) for i in 1..cnt-2
            pos = np.arange(len(P)) - np.repeat(start, cnt)
            sel = (pos >= 1) & (pos <= np.repeat(cnt, cnt) - 2) & np.repeat(keep, cnt)
            idx = np.nonzero(sel)[0]
            Vs.append(P)
            Fs.append(np.stack([np.repeat(start, cnt)[idx], idx, idx + 1], 1) + base)
            Ss.append(us[face_of[idx]])
            base += len(P)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ss)


def parse_phy(data: bytes) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Convex pieces (V in model space, F, solid index) of a .phy (VPHY/IVP compact surfaces),
    from the leaves of the ledge tree (inner nodes carry coarse hulls). Ragdoll-style files with
    several solids are in bone space, so callers use the hull box for those."""
    out = []
    if len(data) < 16:
        return out
    hsize, _id, nsolids, _ck = struct.unpack_from("<iiii", data, 0)
    off = hsize
    for solid_i in range(nsolids):
        if off + 4 > len(data):
            break
        (size,) = struct.unpack_from("<i", data, off)
        start = off + 4
        off = start + size
        if data[start:start + 4] == b"VPHY":
            _ver, mtype = struct.unpack_from("<hh", data, start + 4)
            if mtype != 0:
                continue
            cs = start + 28
        else:
            cs = start
        (root,) = struct.unpack_from("<i", data, cs + 32)
        stack = [cs + root]
        while stack:
            node = stack.pop()
            if node < cs or node + 8 > off:
                continue
            right, ledge_ofs = struct.unpack_from("<ii", data, node)
            if right != 0:
                stack += [node + 28, node + right]
                continue
            ledge = node + ledge_ofs
            (pt_ofs,) = struct.unpack_from("<i", data, ledge)
            (ntri,) = struct.unpack_from("<h", data, ledge + 12)
            if ntri <= 0:
                continue
            tri = np.frombuffer(data, dtype="<u4", count=ntri * 4, offset=ledge + 16).reshape(ntri, 4)
            idx = (tri[:, 1:4] & 0xFFFF).astype(np.int64)
            npts = int(idx.max()) + 1
            pts = np.frombuffer(data, dtype="<f4", count=npts * 4, offset=ledge + pt_ofs).reshape(npts, 4)
            # IVP axes and metres -> Source axes and inches
            V = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], 1).astype(np.float64) / 0.0254
            out.append((V, idx, solid_i))
    return out


def mdl_hull(data: bytes | None):
    """hull_min/hull_max of a studiohdr_t."""
    if not data or data[:4] != b"IDST":
        return None
    return np.array(struct.unpack_from("<3f", data, 104)), np.array(struct.unpack_from("<3f", data, 116))


def box_tris(mn, mx):
    x0, y0, z0 = mn
    x1, y1, z1 = mx
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=np.float64)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, F


def pixel_ray(px: float, py: float, width: int, height: int, eye, yaw: float, pitch: float,
              fov_desired: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """World ray (origin, unit direction) through pixel (px, py) of a width x height view from
    `eye`. Source conventions: yaw in degrees counter-clockwise from +x, pitch in degrees with
    + looking down, and fov_desired is the horizontal FOV of a 4:3 view (wider screens see more
    to the sides, the vertical FOV stays that of 4:3)."""
    tv = math.tan(math.radians(fov_desired) / 2) * 0.75
    th = tv * width / height
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    up = np.array([math.sin(p) * math.cos(y), math.sin(p) * math.sin(y), math.cos(p)])
    nx = (2 * (px + 0.5) / width - 1) * th
    ny = (1 - 2 * (py + 0.5) / height) * tv
    d = fwd + nx * right + ny * up
    return np.asarray(eye, np.float64), d / np.linalg.norm(d)


# ------------------------------------------------------------------------------------------------
# entity classes -> how a player interacts with their brushes / models

NONSOLID_BRUSH_CLASSES = {
    "func_illusionary", "func_areaportal", "func_areaportalwindow", "func_occluder",
    "func_precipitation", "func_dustmotes", "func_dustcloud", "func_smokevolume", "func_clip_vphysics",
    "func_vehicleclip", "func_buyzone", "func_bomb_target", "func_hostage_rescue", "func_nobuild",
    "func_respawnroom", "func_fish_pool", "func_water_analog", "func_no_defuse", "func_nav_blocker",
    "func_nav_avoid", "func_nav_prefer", "func_nav_prerequisite", "func_combine_ball_spawner",
    "func_ladderendpoint", "env_bubbles", "env_embers", "env_spritetrail", "game_zone_player",
    "ttt_traitor_check", "ttt_logic_role", "func_traincontrols", "func_proprrespawnzone",
}
DOOR_CLASSES = ("func_door", "func_door_rotating", "prop_door_rotating", "func_movelinear")
DYNPROP_CLASSES = {"prop_dynamic", "prop_dynamic_override", "prop_physics", "prop_physics_multiplayer",
                   "prop_physics_override", "prop_door_rotating", "prop_physics_respawnable",
                   "prop_dynamic_ornament", "prop_detail"}


def brush_entity_solid(ent: Ent) -> bool:
    """Does this brush entity block players at the map's start? Unknown classes: yes."""
    cls = ent.get("classname", "")
    sf = int(ent.num("spawnflags"))
    if cls.startswith("trigger_") or cls in NONSOLID_BRUSH_CLASSES:
        return False
    if cls in ("func_door", "func_door_rotating", "func_movelinear"):
        return not (sf & (4 | 8))                      # SF_DOOR_NONSOLID_TO_PLAYER | PASSABLE
    if cls == "func_brush":
        sol = int(ent.num("Solidity", ent.num("solidity", 0)))
        if sol == 1:
            return False
        return sol == 2 or not int(ent.num("StartDisabled", ent.num("startdisabled", 0)))
    if cls == "func_wall_toggle":
        return not (sf & 1)
    if cls == "func_rotating":
        return not (sf & 64)
    if cls == "func_rot_button":
        return not (sf & 1)
    return True


# ------------------------------------------------------------------------------------------------
# the map

@dataclass
class Volume:
    """A non-solid convex brush: kind is water | slime | ladder | playerclip | monsterclip |
    trigger_* | ttt_* | nonsolid:<class>. A point is inside when n.p <= d for all planes."""
    kind: str
    planes: np.ndarray   # (k, 4): n, d in world space
    mins: np.ndarray
    maxs: np.ndarray
    ent: int = -1        # entity index, -1 for world brushes
    brush: int = -1
    contents: int = 0


@dataclass
class MapGeometry:
    name: str
    bsp: BSP
    source: MapFile | None = None
    sha1: str = ""
    V: np.ndarray = None           # (n, 3) float32
    F: np.ndarray = None           # (m, 3) int32
    src: np.ndarray = None         # (m,) uint8 SRC_*
    contents: np.ndarray = None    # (m,) uint32 BSP contents (props: SOLID)
    surf: np.ndarray = None        # (m,) int32 texinfo flags
    tex: np.ndarray = None         # (m,) int32 texdata index, -1 unknown
    owner: np.ndarray = None       # (m,) int32 entity (brush ents, dyn props), prop, disp or brush index
    extra: np.ndarray = None       # (m,) int32 world: brush index; disp: collision flags; props: solid type
    solid: np.ndarray = None       # (m,) bool blocks a player at the start state
    volumes: list[Volume] = field(default_factory=list)
    brush_owner: np.ndarray = None # model index per brush (-1: in no leaf)
    model_ent: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)

    @classmethod
    def load(cls, name_or_path: str, fs: GameFS | None = None, props: bool = True,
             catalog: MapCatalog | None = None) -> MapGeometry:
        """Load a map by name, .bsp path or .gma path. Prop collision needs `fs` (models)."""
        t0 = time.perf_counter()
        mf = find_map(name_or_path, fs.gmod if fs else None, catalog)
        data = mf.read()
        return cls.from_bytes(data, mf.name, fs if props else None, source=mf, t0=t0)

    @classmethod
    def from_bytes(cls, data: bytes, name: str, fs: GameFS | None = None, source: MapFile | None = None,
                   t0: float | None = None) -> MapGeometry:
        t0 = time.perf_counter() if t0 is None else t0
        self = cls(name, BSP(data, name), source=source, sha1=hashlib.sha1(data).hexdigest())
        self._build(fs)
        self.timings["total"] = time.perf_counter() - t0
        return self

    # -- building ------------------------------------------------------------------------------
    def _build(self, fs: GameFS | None) -> None:
        b = self.bsp
        # which model owns each brush: walk each model's node tree to its leaves
        owner = np.full(len(b.brushes), -1, np.int32)
        children = b.nodes["children"]
        for mi in range(len(b.models) - 1, -1, -1):
            stack, leaves = [int(b.models["headnode"][mi])], []
            while stack:
                n = stack.pop()
                if n < 0:
                    leaves.append(-n - 1)
                else:
                    stack.extend(int(c) for c in children[n])
            for lf in leaves:
                L = b.leafs[lf]
                owner[b.leafbrushes[L["firstleafbrush"]:L["firstleafbrush"] + L["numleafbrushes"]]] = mi
        self.brush_owner = owner
        self.model_ent = {int(e["model"][1:]): ei for ei, e in enumerate(b.entities)
                          if e.get("model", "").startswith("*") and e["model"][1:].isdigit()}

        # brush planes in world space (brush entities are placed by their origin and angles)
        sides = b.brushsides
        sn = b.planes["n"][sides["plane"]].astype(np.float64)
        sd = b.planes["d"][sides["plane"]].astype(np.float64)
        ti = sides["texinfo"].astype(np.int64)
        if len(b.texinfo):
            tic = np.clip(ti, 0, len(b.texinfo) - 1)
            sflags = np.where(ti >= 0, b.texinfo["flags"][tic], 0)
            stex = np.where(ti >= 0, b.texinfo["texdata"][tic], -1)
        else:
            sflags, stex = np.zeros(len(sides), np.int64), np.full(len(sides), -1)
        xf = {}
        for mi, ei in self.model_ent.items():
            e = b.entities[ei]
            o, a = e.vec("origin"), e.vec("angles")
            if np.any(o) or np.any(a):
                xf[mi] = (angle_matrix(*a), o)
        wn, wd = sn.copy(), sd.copy()
        groups, groups_all = [], []
        for bi, (fs_, ns, _ct) in enumerate(b.brushes):
            idx = np.arange(fs_, fs_ + ns)
            if owner[bi] in xf:
                R, o = xf[owner[bi]]
                wn[idx] = sn[idx] @ R.T
                wd[idx] = sd[idx] + wn[idx] @ o
            groups.append(idx[sides["bevel"][idx] == 0])
            groups_all.append(idx)
        self.side_n, self.side_d = wn, wd
        self.brush_groups_all = groups_all
        V, F, S = brush_polygons(wn, wd, groups)
        side_to_brush = np.zeros(len(sides), np.int64)
        for bi, g in enumerate(groups_all):
            side_to_brush[g] = bi
        tb = side_to_brush[S]
        bcont = b.brushes["contents"].astype(np.uint32)

        tri_model = owner[tb]
        m2e = np.full(max(len(b.models), 1), -1, np.int64)
        for mi, ei in self.model_ent.items():
            if mi < len(m2e):
                m2e[mi] = ei
        parts = [(V, F, np.where(tri_model > 0, SRC_BRUSHENT, SRC_WORLD).astype(np.uint8), bcont[tb],
                  sflags[S].astype(np.int32), stex[S].astype(np.int32),
                  np.where(tri_model > 0, m2e[np.clip(tri_model, 0, None)], tb).astype(np.int32),
                  tb.astype(np.int32))]

        bmins = np.full((len(b.brushes), 3), np.inf)
        bmaxs = np.full((len(b.brushes), 3), -np.inf)
        if len(F):
            tv = V[F]
            np.minimum.at(bmins, tb, tv.min(1))
            np.maximum.at(bmaxs, tb, tv.max(1))
        self.brush_mins, self.brush_maxs = bmins, bmaxs
        self.brush_has_disp = self._disp_brushes(owner, wn, wd, stex)
        self._volumes(owner, bcont, wn, wd)

        t = time.perf_counter()
        if len(b.dispinfo):
            parts.append(self._displacements())
        self.timings["disps"] = time.perf_counter() - t
        t = time.perf_counter()
        if fs is not None:
            fs.set_pak(b.pakfile)
            parts += self._props(fs)
            fs.set_pak(None)
        self.timings["props"] = time.perf_counter() - t

        Vs, Fs, base = [], [], 0
        cols = [[] for _ in range(6)]
        for (V_, F_, *attrs) in parts:
            if len(F_) == 0:
                continue
            Vs.append(np.asarray(V_, np.float32))
            Fs.append(np.asarray(F_, np.int64) + base)
            base += len(V_)
            for c, a in zip(cols, attrs):
                c.append(np.broadcast_to(a, (len(F_),)))
        if Vs:
            self.V = np.concatenate(Vs)
            self.F = np.concatenate(Fs).astype(np.int32)
            self.src, self.contents, self.surf, self.tex, self.owner, self.extra = (np.concatenate(c) for c in cols)
        else:
            self.V, self.F = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
            self.src, self.contents, self.surf, self.tex, self.owner, self.extra = (
                np.zeros(0, np.int64) for _ in range(6))
        self.src = self.src.astype(np.uint8)
        self.contents = self.contents.astype(np.uint32)

        # which triangles block a player at the start
        solid = (self.contents & MASK_PLAYERSOLID) != 0
        world = self.src == SRC_WORLD
        # brushes a displacement was made from, and brushes in no leaf (areaportals, buried
        # brushes): the engine's traces never reach them
        solid[world] &= ~self.brush_has_disp[self.extra[world]] & (owner[self.extra[world]] >= 0)
        bent = self.src == SRC_BRUSHENT
        if bent.any():
            ent_ok = np.array([True] + [brush_entity_solid(e) for e in b.entities])
            solid[bent] &= ent_ok[self.owner[bent] + 1]
        disp = self.src == SRC_DISP
        solid[disp] &= (self.extra[disp] & DISP_NOHULL) == 0
        prop = (self.src == SRC_PROP) | (self.src == SRC_DYNPROP)
        solid[prop] = self.extra[prop] != 0
        self.solid = solid
        self._grid = None

    def _disp_brushes(self, owner, wn, wd, stex) -> np.ndarray:
        """Brushes a displacement was made from. The engine drops them (only the displaced surface
        collides), but vbsp sometimes keeps them and never fills brushside.dispinfo, so they are
        found by geometry: a side coplanar with the disp's base face, holding its corners, with
        the same texture."""
        b = self.bsp
        has = np.zeros(len(b.brushes), bool)
        for d in b.dispinfo:
            f = b.faces[int(d["mapface"])]
            fn = b.planes["n"][f["plane"]].astype(np.float64) * (-1.0 if f["side"] else 1.0)
            c = self.face_verts(int(d["mapface"]))
            ftex = int(b.texinfo["texdata"][f["texinfo"]]) if f["texinfo"] >= 0 else -2
            near = np.nonzero((owner <= 0) & (self.brush_mins <= c.min(0) + 0.5).all(1)
                              & (self.brush_maxs >= c.max(0) - 0.5).all(1))[0]
            for bi in near:
                g = self.brush_groups_all[bi]
                r = c @ wn[g].T - wd[g]
                on = (np.abs(r) < 0.5).all(0) & ((wn[g] @ fn) > 0.999) & (stex[g] == ftex)
                if (r <= 0.5).all() and on.any():
                    has[bi] = True
        return has

    def _volumes(self, owner, bcont, wn, wd) -> None:
        """Non-solid volumes: world water/slime/ladder/clip brushes and brush entities that don't
        block (triggers, func_illusionary, ...)."""
        b = self.bsp
        for bi in range(len(b.brushes)):
            ct, mi = int(bcont[bi]), int(owner[bi])
            kind = None
            ei = self.model_ent.get(mi, -1) if mi > 0 else -1
            if mi <= 0:
                if ct & C.LADDER:
                    kind = "ladder"
                elif ct & C.SLIME:
                    kind = "slime"
                elif ct & C.WATER:
                    kind = "water"
                elif ct & (C.PLAYERCLIP | C.MONSTERCLIP) and not ct & C.SOLID:
                    kind = "playerclip" if ct & C.PLAYERCLIP else "monsterclip"
            else:
                e = b.entities[ei] if ei >= 0 else Ent([])
                cls_ = e.get("classname", "")
                if ct & C.LADDER or cls_ == "func_ladder":
                    kind = "ladder"
                elif cls_.startswith(("trigger_", "ttt_")):
                    kind = cls_
                elif ct & (C.WATER | C.SLIME):
                    kind = "slime" if ct & C.SLIME else "water"
                elif ei >= 0 and not brush_entity_solid(e):
                    kind = "nonsolid:" + cls_
            if kind:
                g = self.brush_groups_all[bi]
                self.volumes.append(Volume(kind, np.concatenate([wn[g], wd[g, None]], 1), self.brush_mins[bi],
                                           self.brush_maxs[bi], ei, bi, ct))

    def face_verts(self, fi: int) -> np.ndarray:
        b = self.bsp
        f = b.faces[fi]
        se = b.surfedges[f["firstedge"]:f["firstedge"] + f["numedges"]]
        vi = np.where(se >= 0, b.edges[np.abs(se), 0], b.edges[np.abs(se), 1])
        return b.vertexes[vi].astype(np.float64)

    def _displacements(self):
        """Displacement triangles as in SDK 2013 CCoreDispInfo::GenerateDispSurf / CreateTris."""
        b = self.bsp
        Vs, Fs, conts, surfs, texs, owners, extras, base = [], [], [], [], [], [], [], 0
        for di, d in enumerate(b.dispinfo):
            pos, tris = disp_mesh(self.face_verts(int(d["mapface"])), d, b.dispverts, b.disptris)
            if pos is None:
                continue
            mt = int(d["mintess"])
            flags = (mt & 0x7FFFFFFF) if mt & 0x80000000 else 0
            tinfo = int(b.faces[int(d["mapface"])]["texinfo"])
            m = len(tris)
            Vs.append(pos)
            Fs.append(tris + base)
            base += len(pos)
            conts.append(np.full(m, int(d["contents"]) & 0xFFFFFFFF, np.uint32))
            surfs.append(np.full(m, int(b.texinfo["flags"][tinfo]) if tinfo >= 0 else 0, np.int32))
            texs.append(np.full(m, int(b.texinfo["texdata"][tinfo]) if tinfo >= 0 else -1, np.int32))
            owners.append(np.full(m, di, np.int32))
            extras.append(np.full(m, flags, np.int32))
        if not Vs:
            return np.zeros((0, 3)), np.zeros((0, 3), int), 0, 0, 0, 0, 0, 0
        return (np.concatenate(Vs), np.concatenate(Fs), SRC_DISP, np.concatenate(conts), np.concatenate(surfs),
                np.concatenate(texs), np.concatenate(owners), np.concatenate(extras))

    def _props(self, fs: GameFS) -> list[tuple]:
        """Static and dynamic prop collision: .phy for SOLID_VPHYSICS, the .mdl hull box for
        SOLID_BBOX and multi-solid .phy files; props with SOLID_VPHYSICS but no .phy are
        counted and left non-solid."""
        cache: dict[tuple, tuple] = {}
        stats = {"phy": 0, "bbox": 0, "nonsolid": 0, "missing_model": 0, "no_phy": 0}
        dstats = dict(stats)
        missing: set[str] = set()

        def collision(model: str, solid: int):
            key = (model, solid)
            if key not in cache:
                mdl = fs.read(model)
                hull = mdl_hull(mdl)
                if mdl is None:
                    res = ("missing_model", None, None)
                    missing.add(model)
                elif solid == 6:
                    phy = fs.read(model[:-4] + ".phy")
                    pieces = parse_phy(phy) if phy else []
                    if len({p[2] for p in pieces}) > 1 and hull is not None:
                        res = ("bbox", *box_tris(*hull))
                    elif pieces:
                        offs = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
                        res = ("phy", np.concatenate([p[0] for p in pieces]),
                               np.concatenate([p[1] + o for p, o in zip(pieces, offs)]))
                    else:
                        res = ("no_phy", None, None)
                elif solid == 2 and hull is not None:
                    res = ("bbox", *box_tris(*hull))
                else:
                    res = ("nonsolid", None, None)
                cache[key] = res
            return cache[key]

        out = []
        names, props = self.bsp.static_props
        for pi, pr in enumerate(props):
            model = names[pr["type"]] if pr["type"] < len(names) else ""
            kind, Vm, Fm = collision(model, int(pr["solid"]))
            stats[kind] += 1
            if Vm is not None:
                R = angle_matrix(*pr["angles"]) * float(pr["scale"])
                out.append((Vm @ R.T + pr["origin"].astype(np.float64), Fm, SRC_PROP, C.SOLID, 0, -1, pi,
                            int(pr["solid"])))
        for ei, e in enumerate(self.bsp.entities):
            cls_ = e.get("classname", "")
            model = e.get("model", "").lower()
            if cls_ not in DYNPROP_CLASSES or not model.endswith(".mdl"):
                continue
            solid = int(e.num("solid", 6))
            if cls_.startswith("prop_dynamic") and int(e.num("spawnflags")) & 256:   # collision disabled
                solid = 0
            if cls_.startswith("prop_physics") or cls_ == "prop_door_rotating":
                solid = 6
            kind, Vm, Fm = collision(model, solid)
            dstats[kind] += 1
            if Vm is not None:
                R = angle_matrix(*e.vec("angles"))
                sc = e.num("modelscale", 1.0) or 1.0
                out.append(((Vm * sc) @ R.T + e.vec("origin"), Fm, SRC_DYNPROP, C.SOLID, 0, -1, ei, solid))
        self.notes.update(static_props=stats, dynamic_props=dstats, missing_models=sorted(missing))
        return out

    # -- queries -------------------------------------------------------------------------------
    def entities_by_class(self, pattern: str) -> list[tuple[int, Ent]]:
        rx = re.compile(pattern)
        return [(i, e) for i, e in enumerate(self.bsp.entities) if rx.fullmatch(e.get("classname", ""))]

    def spawn_points(self) -> np.ndarray:
        """Player spawn origins (feet), (n, 3)."""
        pts = [e.vec("origin") for e in self.bsp.entities if e.get("classname", "").startswith(SPAWN_CLASSES)]
        return np.array(pts, np.float64).reshape(-1, 3)

    def model_bounds(self, ei: int):
        """World AABB of a brush entity (from its brushes or its model), or None."""
        e = self.bsp.entities[ei]
        m = e.get("model", "")
        if not m.startswith("*") or not m[1:].isdigit():
            return None
        mi = int(m[1:])
        sel = (self.brush_owner == mi) & np.isfinite(self.brush_mins).all(1)
        if not sel.any():
            if mi >= len(self.bsp.models):
                return None
            md = self.bsp.models[mi]
            return md["mins"] + e.vec("origin"), md["maxs"] + e.vec("origin")
        return self.brush_mins[sel].min(0), self.brush_maxs[sel].max(0)

    def door_motion(self, ei: int) -> dict | None:
        """How a door moves (doors.cpp rules): 'slide' with a world translation for func_door and
        func_movelinear, 'rotate' about the hinge (entity origin) for func_door_rotating and
        prop_door_rotating. Angles follow Source (+ = counter-clockwise seen from the axis);
        prop doors with opendir 0 open away from whoever uses them."""
        e = self.bsp.entities[ei]
        cls = e.get("classname", "")
        sf = int(e.num("spawnflags"))
        if cls in ("func_door", "func_water_analog"):
            d = angle_matrix(*e.vec("movedir"))[:, 0]
            bb = self.model_bounds(ei)
            size = (bb[1] - bb[0]) - 2.0 if bb is not None else np.zeros(3)
            dist = float(np.abs(d) @ size) - e.num("lip", 0.0)
            return {"kind": "slide", "translation": d * dist, "speed": e.num("speed", 100),
                    "wait": e.num("wait", 4), "start_open": bool(sf & 1) or e.get("spawnpos") == "1"}
        if cls == "func_movelinear":
            d = angle_matrix(*e.vec("movedir"))[:, 0]
            return {"kind": "slide", "translation": d * e.num("movedistance", 100), "speed": e.num("speed", 100),
                    "start_fraction": e.num("startposition", 0.0)}
        if cls in ("func_door_rotating", "prop_door_rotating"):
            R = angle_matrix(*e.vec("angles"))
            axis = R[:, 2]                                   # yaw by default
            if cls == "func_door_rotating" and sf & 64:
                axis = R[:, 0]                               # roll
            elif cls == "func_door_rotating" and sf & 128:
                axis = R[:, 1]                               # pitch
            ang = e.num("distance", 90.0)
            if cls == "func_door_rotating" and sf & 2:
                ang = -ang
            out = {"kind": "rotate", "hinge": e.vec("origin"), "axis": axis, "angle": ang, "speed": e.num("speed", 100)}
            if cls == "prop_door_rotating":
                out["opendir"] = int(e.num("opendir", 0))   # 0 away from the user, 1 forward, 2 backward
                out["spawnpos"] = int(e.num("spawnpos", 0))
            return out
        return None

    def entity_triangles(self, ei: int, open_frac: float = 0.0, sign: float = 1.0) -> np.ndarray:
        """(m, 3, 3) world triangles of a brush entity or dynamic prop, moved along its door
        motion by `open_frac` (0 closed .. 1 open; sign -1 swings the other way)."""
        sel = ((self.src == SRC_BRUSHENT) | (self.src == SRC_DYNPROP)) & (self.owner == ei)
        T = self.V[self.F[sel]].astype(np.float64)
        mo = self.door_motion(ei) if open_frac else None
        if mo is None:
            return T
        if mo["kind"] == "slide":
            return T + mo["translation"] * open_frac
        k = mo["axis"] / np.linalg.norm(mo["axis"])
        th = math.radians(mo["angle"] * open_frac * sign)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rm = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)
        return (T - mo["hinge"]) @ Rm.T + mo["hinge"]

    def leaf_of(self, pts: np.ndarray, model: int = 0) -> np.ndarray:
        return self.bsp.leaf_of(pts, int(self.bsp.models["headnode"][model]))

    def point_contents(self, pts: np.ndarray, model: int = 0, leaf_contents: bool = True) -> np.ndarray:
        """Contents at each point (n, 3): the leaf's (the void outside the map is a SOLID leaf)
        OR'd with every brush of `model` that contains the point. Brush entities are tested
        through `volumes` and the triangles."""
        b = self.bsp
        pts = np.atleast_2d(np.asarray(pts, np.float64))
        leaf = self.leaf_of(pts, model)
        out = b.leafs["contents"][leaf].astype(np.uint32) if leaf_contents else np.zeros(len(pts), np.uint32)
        for lf in np.unique(leaf):
            sel = np.nonzero(leaf == lf)[0]
            L = b.leafs[lf]
            for bi in b.leafbrushes[L["firstleafbrush"]:L["firstleafbrush"] + L["numleafbrushes"]]:
                g = self.brush_groups_all[bi]
                inside = ((pts[sel] @ self.side_n[g].T - self.side_d[g]) <= 0).all(1)
                out[sel[inside]] |= np.uint32(b.brushes["contents"][bi])
        return out

    def leaf_area(self, pts: np.ndarray) -> np.ndarray:
        return (self.bsp.leafs["areaflags"][self.leaf_of(pts)] & 0x1FF).astype(np.int32)

    def playable_areas(self) -> set[int]:
        """BSP areas reachable from player spawns (and teleport destinations) through area
        portals: drops the 3D skybox and other sealed-off rooms."""
        b = self.bsp
        names = {e.get("targetname", "").lower(): e for e in b.entities if e.get("targetname")}
        seeds = [p + (0, 0, 32) for p in self.spawn_points()]
        seeds += [names[e.get("target", "").lower()].vec("origin") + (0, 0, 32) for e in b.entities
                  if e.get("classname") == "trigger_teleport" and e.get("target", "").lower() in names]
        if not seeds:
            return set(range(1 << 9))
        return reachable_areas(set(self.leaf_area(np.array(seeds)).tolist()), b.areas, b.areaportals)

    def hull_blocked(self, origins: np.ndarray, hull=HULL_STAND, mask: int = MASK_PLAYERSOLID,
                     world_only: bool = False) -> np.ndarray:
        """True where a player box at `origins` (feet) overlaps a brush in `mask`: brush planes
        pushed out by the box support, bevels included (CM_ClipBoxToBrush). Brush entities count
        when they block players at the start. Props and displacements are not tested here."""
        o = np.atleast_2d(np.asarray(origins, np.float64))
        mn, mx = hull
        lo, hi = o.min(0) + mn, o.max(0) + mx
        b = self.bsp
        cont = b.brushes["contents"].astype(np.int64)
        cand = np.nonzero(((cont & mask) != 0) & (self.brush_mins <= hi).all(1) & (self.brush_maxs >= lo).all(1))[0]
        out = np.zeros(len(o), bool)
        for bi in cand:
            mi = self.brush_owner[bi]
            if mi < 0 or self.brush_has_disp[bi]:
                continue
            if mi > 0 and (world_only or not brush_entity_solid(b.entities[self.model_ent.get(int(mi), 0)])):
                continue
            sel = np.nonzero(~out & (o + mn <= self.brush_maxs[bi]).all(1) & (o + mx >= self.brush_mins[bi]).all(1))[0]
            if not len(sel):
                continue
            g = self.brush_groups_all[bi]
            n = self.side_n[g]
            off = np.where(n > 0, n * mn, n * mx).sum(1)        # min over the box of n.q
            out[sel[((o[sel] @ n.T - (self.side_d[g] - off)) < 0).all(1)]] = True
        return out

    # -- masks ---------------------------------------------------------------------------------
    def visible_mask(self) -> np.ndarray:
        """Triangles you can see: not nodraw/tool textures (clips, triggers), not sky;
        displacements unless no-ray; props always."""
        names = np.array(self.bsp.texnames + [""], dtype=object)
        tool = np.array([n.startswith("tools/") for n in names])
        t = np.where(self.tex >= 0, self.tex, len(names) - 1)
        brushy = (self.src == SRC_WORLD) | (self.src == SRC_BRUSHENT)
        hidden_flags = SURF_NODRAW | SURF_SKY | SURF_SKY2D | SURF_HINT | SURF_SKIP | SURF_TRIGGER
        hidden = brushy & (((self.surf & hidden_flags) != 0) | tool[t])
        hidden |= (self.src == SRC_DISP) & ((self.extra & DISP_NORAY) != 0)
        return ~hidden

    def sky_mask(self) -> np.ndarray:
        return (self.surf & (SURF_SKY | SURF_SKY2D)) != 0

    def shot_mask(self) -> np.ndarray:
        """Triangles that stop bullets (MASK_SHOT): not clips or ladder-only brushes;
        displacements unless no-ray; solid props. Brush entities as at the start."""
        m = (self.contents & MASK_SHOT) != 0
        brushy = (self.src == SRC_WORLD) | (self.src == SRC_BRUSHENT)
        m[brushy] &= self.solid[brushy] | ((self.contents[brushy] & C.WINDOW) != 0)
        d = self.src == SRC_DISP
        m[d] = (self.extra[d] & DISP_NORAY) == 0
        p = (self.src == SRC_PROP) | (self.src == SRC_DYNPROP)
        m[p] = self.solid[p]
        return m

    # -- ray casting on a uniform grid ---------------------------------------------------------
    def build_grid(self, cell: float = 128.0) -> dict:
        """Uniform grid over all triangles for raycast (35-50 ms on a typical map)."""
        tv = self.V[self.F].astype(np.float64)
        lo, hi = tv.min(1), tv.max(1)
        g0 = (lo.min(0) if len(tv) else np.zeros(3)) - 1.0
        dims = np.maximum(1, np.ceil(((hi.max(0) if len(tv) else np.zeros(3)) + 1.0 - g0) / cell)).astype(np.int64)
        a = np.floor((lo - g0) / cell).astype(np.int64)
        span = np.floor((hi - g0) / cell).astype(np.int64) - a + 1
        cnt = span.prod(1)
        tri = np.repeat(np.arange(len(tv)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sy, sz = np.repeat(span[:, 1], cnt), np.repeat(span[:, 2], cnt)
        cx = np.repeat(a[:, 0], cnt) + k // (sy * sz)
        cy = np.repeat(a[:, 1], cnt) + (k // sz) % sy
        cz = np.repeat(a[:, 2], cnt) + k % sz
        key = (cx * dims[1] + cy) * dims[2] + cz
        order = np.argsort(key, kind="stable")
        v0 = tv[:, 0]
        self._grid = {"cell": cell, "g0": g0, "dims": dims, "tris": tri[order].astype(np.int32),
                      "starts": np.searchsorted(key[order], np.arange(dims.prod() + 1)),
                      "v0": v0, "e1": tv[:, 1] - v0, "e2": tv[:, 2] - v0}
        return self._grid

    def raycast(self, origin, direction, max_dist: float = 16384.0, select: np.ndarray | None = None):
        """First triangle hit along a ray: (t, triangle) or (inf, -1). `select` (bool per
        triangle) says what counts, e.g. self.solid or self.visible_mask()."""
        g = self._grid if self._grid is not None else self.build_grid()
        o = np.asarray(origin, np.float64)
        d = np.asarray(direction, np.float64)
        d = d / np.linalg.norm(d)
        cell, g0, dims = g["cell"], g["g0"], g["dims"]
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        lo_t = (g0 - o) * inv
        hi_t = (g0 + dims * cell - o) * inv
        t0 = max(np.minimum(lo_t, hi_t).max(), 0.0)
        t1 = min(np.maximum(lo_t, hi_t).min(), max_dist)
        if t0 > t1:
            return math.inf, -1
        # cells along the ray: every axis-plane crossing between t0 and t1
        ts = [np.array([t0, t1])]
        for ax in range(3):
            if abs(d[ax]) < 1e-12:
                continue
            c0 = (o[ax] + d[ax] * t0 - g0[ax]) / cell
            c1 = (o[ax] + d[ax] * t1 - g0[ax]) / cell
            ks = np.arange(math.ceil(min(c0, c1)), math.floor(max(c0, c1)) + 1)
            ts.append((g0[ax] + ks * cell - o[ax]) * inv[ax])
        ts = np.unique(np.concatenate(ts))
        ts = ts[(ts >= t0) & (ts <= t1)]
        mid = (ts[:-1] + ts[1:]) / 2 if len(ts) > 1 else ts
        cidx = np.clip(np.floor((o + d * mid[:, None] - g0) / cell).astype(np.int64), 0, dims - 1)
        keys = (cidx[:, 0] * dims[1] + cidx[:, 1]) * dims[2] + cidx[:, 2]
        st, en = g["starts"][keys], g["starts"][keys + 1]
        if (en - st).sum() == 0:
            return math.inf, -1
        cand = np.unique(np.concatenate([g["tris"][a:b_] for a, b_ in zip(st, en) if b_ > a]))
        if select is not None:
            cand = cand[select[cand]]
        if not len(cand):
            return math.inf, -1
        e1, e2, v0 = g["e1"][cand], g["e2"][cand], g["v0"][cand]
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > 1e-9
        idet = 1.0 / np.where(ok, det, 1.0)
        tv_ = o - v0
        u = np.einsum("ij,ij->i", tv_, pv) * idet
        qv = np.cross(tv_, e1)
        v = (qv @ d) * idet
        t = np.einsum("ij,ij->i", e2, qv) * idet
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t <= max_dist)
        if not hit.any():
            return math.inf, -1
        k = np.argmin(np.where(hit, t, np.inf))
        return float(t[k]), int(cand[k])

    def triangle_normal(self, tri: int) -> np.ndarray:
        a, b, c = self.V[self.F[tri]].astype(np.float64)
        n = np.cross(b - a, c - a)
        return n / max(np.linalg.norm(n), 1e-9)


def disp_mesh(corners: np.ndarray, d, dispverts: np.ndarray, disptris: np.ndarray):
    """(vertices, triangles) of one displacement, or (None, None) when its face isn't a quad.
    Starts at the base-face corner nearest startPosition, interpolates the grid and adds
    vec * dist; triangles alternate their diagonal and the ones tagged removed are dropped."""
    if len(corners) != 4:
        return None, None
    s = int(np.argmin(((corners - d["start"].astype(np.float64)) ** 2).sum(1)))
    p = np.roll(corners, -s, axis=0)
    n = (1 << int(d["power"])) + 1
    t_ = np.linspace(0.0, 1.0, n)
    e0 = p[0] + (p[1] - p[0]) * t_[:, None]
    e1 = p[3] + (p[2] - p[3]) * t_[:, None]
    flat = e0[:, None, :] + (e1 - e0)[:, None, :] * t_[None, :, None]
    dv = dispverts[d["vertstart"]:d["vertstart"] + n * n]
    pos = flat.reshape(-1, 3) + dv["vec"].astype(np.float64) * dv["dist"][:, None]
    iv, iu = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    ndx = (iv * n + iu).ravel()
    odd = (ndx % 2) == 1
    t1 = np.where(odd[:, None], np.stack([ndx, ndx + n, ndx + 1], 1), np.stack([ndx, ndx + n, ndx + n + 1], 1))
    t2 = np.where(odd[:, None], np.stack([ndx + 1, ndx + n, ndx + n + 1], 1), np.stack([ndx, ndx + n + 1, ndx + 1], 1))
    tris = np.stack([t1, t2], 1).reshape(-1, 3)
    tags = disptris[d["tristart"]:d["tristart"] + len(tris)] if len(disptris) else np.zeros(0, np.uint16)
    if len(tags) == len(tris):
        tris = tris[(tags & DISPTRI_REMOVE) == 0]
    return pos, tris


def reachable_areas(seed: set[int], areas: np.ndarray, portals: np.ndarray) -> set[int]:
    """BSP areas connected to `seed` through area portals."""
    seen, todo = set(seed), list(seed)
    while todo:
        a = todo.pop()
        if a >= len(areas):
            continue
        for k in range(areas["first"][a], areas["first"][a] + areas["n"][a]):
            o = int(portals["other"][k])
            if o not in seen:
                seen.add(o)
                todo.append(o)
    return seen
