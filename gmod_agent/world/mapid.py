"""Which map are we on? Identified from eye positions alone (cl_showpos while alive).

The map name isn't reliably on screen, but every map's BSP is on disk, and a handful of real
eye positions rule out almost every other map: on the wrong map they land inside walls, in the
void (a solid BSP leaf), in the 3D skybox, or in open air with no floor below. Per candidate:

  1. the eye must lie inside the world model's bounds;
  2. the eye and points of the player box (body and head corners, inside the box crouched or
     standing) must be in an open
     BSP leaf of a playable area (reachable from the spawns through area portals) and in no
     player-solid brush;
  3. a floor (solid leaf, player-solid brush or displacement) must be 20-168 units below the
     eye (standing, crouched or mid-jump); water counts as support.

Tests 1-2 are hard (a few failures allowed for misread samples), 3 is soft (props are floors
too but aren't loaded here). Only the lumps these tests need are read, and the small "probe"
arrays are cached per map as .npz in <data dir>/world/mapid, rebuilt when the map file changes.

identify() returns low confidence instead of guessing when several maps fit (versions of the
same map often have identical geometry) or none does. Thread-safe.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bsp as B
from .gamefs import MapCatalog, MapFile, cache_dir

log = logging.getLogger(__name__)

PROBE_VERSION = 1
BODY_DROP = 24.0            # eye - 24: inside the player box whether crouched (eye 28) or standing
HEAD_RISE = 6.0             # eye + 6: the head is at eye + 8 both standing and crouched
# points inside the player box whatever its pose: the eye, and the corners (1 u in) at body and
# head height; on the right map none of them is in solid
BOX_POINTS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -BODY_DROP]]
                      + [[sx * 15.0, sy * 15.0, z] for z in (-BODY_DROP, HEAD_RISE) for sx in (-1, 1) for sy in (-1, 1)])
FLOOR_MIN, FLOOR_MAX, FLOOR_STEP = 20.0, 168.0, 4.0
HARD_FAIL_MAX = 0.1         # misread samples allowed per map
MIN_SAMPLES = 8             # below this the confidence is scaled down
PREFER_BONUS = 0.15         # the last map played wins ties with confidence ~0.6
TTT_BONUS = 0.03
MARGIN = 0.25               # score gap to the runner-up for full confidence
AMBIGUOUS = 0.2             # below this no name is returned


@dataclass
class Probe:
    """The few BSP arrays the tests need."""
    name: str
    mins: np.ndarray
    maxs: np.ndarray
    pn: np.ndarray            # (nodes, 3) float32 splitting plane normal
    pd: np.ndarray            # (nodes,) float32
    ch: np.ndarray            # (nodes, 2) int32 children (leaf = -1 - index)
    root: int
    leaf_contents: np.ndarray # int32
    leaf_ok: np.ndarray       # bool: open leaf of a playable area
    leaf_fb: np.ndarray       # int32 first leaf brush
    leaf_nb: np.ndarray       # int32 number of leaf brushes
    leafbrushes: np.ndarray   # int32
    brush_fs: np.ndarray      # int32 first side, player-solid brushes only (others: 0 sides)
    brush_ns: np.ndarray
    side_n: np.ndarray        # (sides, 3) float32
    side_d: np.ndarray
    disp: np.ndarray          # (m, 3, 3) float32 collidable displacement triangles

    ARRAYS = ("mins", "maxs", "pn", "pd", "ch", "leaf_contents", "leaf_ok", "leaf_fb", "leaf_nb", "leafbrushes",
              "brush_fs", "brush_ns", "side_n", "side_d", "disp")

    @classmethod
    def build(cls, mf: MapFile) -> Probe:
        src = B.FileRange(mf.path, mf.offset, mf.size)
        try:
            b = B.BSP(src, mf.name)
            nodes, planes, leafs = b.nodes, b.planes, b.leafs
            root = int(b.models["headnode"][0])
            # playable areas: what the spawns and teleport destinations reach through portals
            ents = b.entities
            names = {e.get("targetname", "").lower(): e for e in ents if e.get("targetname")}
            seeds = [e.vec("origin") + (0, 0, 32) for e in ents if e.get("classname", "").startswith(B.SPAWN_CLASSES)]
            seeds += [names[e.get("target", "").lower()].vec("origin") + (0, 0, 32) for e in ents
                      if e.get("classname") == "trigger_teleport" and e.get("target", "").lower() in names]
            pn = planes["n"][nodes["plane"]].astype(np.float32)
            pd = planes["d"][nodes["plane"]].astype(np.float32)
            ch = nodes["children"].astype(np.int32)
            area = (leafs["areaflags"] & 0x1FF).astype(np.int32)
            if seeds:
                lf = B.descend(nodes["plane"], nodes["children"], planes["n"], planes["d"], np.array(seeds), root)
                playable = B.reachable_areas(set(area[lf].tolist()), b.areas, b.areaportals)
            else:
                playable = set(area.tolist())
            leaf_contents = leafs["contents"].astype(np.int32)
            leaf_ok = ((leaf_contents & B.C.SOLID) == 0) & np.isin(area, np.array(sorted(playable)))
            brushes, sides = b.brushes, b.brushsides
            solid = (brushes["contents"] & B.MASK_PLAYERSOLID) != 0
            ns = np.where(solid, brushes["numsides"], 0).astype(np.int32)
            fs_old = brushes["firstside"].astype(np.int64)
            fs = (np.cumsum(ns) - ns).astype(np.int32)
            sid = np.repeat(fs_old, ns) + (np.arange(ns.sum()) - np.repeat(fs, ns))
            side_n = planes["n"][sides["plane"][sid]].astype(np.float32)
            side_d = planes["d"][sides["plane"][sid]].astype(np.float32)
            disp = _disp_triangles(b)
            m = b.models[0]
            return cls(mf.name, m["mins"].astype(np.float32), m["maxs"].astype(np.float32), pn, pd, ch, root,
                       leaf_contents, leaf_ok, leafs["firstleafbrush"].astype(np.int32),
                       leafs["numleafbrushes"].astype(np.int32), b.leafbrushes.astype(np.int32), fs, ns,
                       side_n, side_d, disp)
        finally:
            src.close()

    def save(self, f: Path) -> None:
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, root=np.array(self.root), **{k: getattr(self, k) for k in self.ARRAYS})
        os.replace(tmp, f)

    @classmethod
    def read(cls, f: Path, name: str) -> Probe:
        with np.load(f, allow_pickle=False) as z:
            return cls(name, root=int(z["root"]), **{k: z[k] for k in cls.ARRAYS})

    # -- tests ---------------------------------------------------------------------------------
    def leaf(self, pts: np.ndarray) -> np.ndarray:
        return B.descend(np.arange(len(self.pn)), self.ch, self.pn, self.pd, pts, self.root)

    def in_brush(self, pts: np.ndarray, leaf: np.ndarray) -> np.ndarray:
        """Is each point inside a player-solid brush of its leaf?"""
        nb = self.leaf_nb[leaf]
        out = np.zeros(len(pts), bool)
        if not nb.sum():
            return out
        pid = np.repeat(np.arange(len(pts)), nb)
        br = self.leafbrushes[np.repeat(self.leaf_fb[leaf], nb) + (np.arange(nb.sum()) - np.repeat(np.cumsum(nb) - nb, nb))]
        ns = self.brush_ns[br]
        keep = ns > 0
        pid, br, ns = pid[keep], br[keep], ns[keep]
        if not len(br):
            return out
        starts = np.cumsum(ns) - ns
        sid = np.repeat(self.brush_fs[br], ns) + (np.arange(ns.sum()) - np.repeat(starts, ns))
        pp = np.repeat(pid, ns)
        dist = np.einsum("ij,ij->i", pts[pp], self.side_n[sid]) - self.side_d[sid]
        inside = np.maximum.reduceat(dist, starts) <= 0
        out[pid[inside]] = True
        return out

    def solid_at(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(solid, water) per point: solid leaf or player-solid brush; water or slime leaf."""
        lf = self.leaf(pts)
        c = self.leaf_contents[lf]
        return ((c & B.C.SOLID) != 0) | self.in_brush(pts, lf), (c & (B.C.WATER | B.C.SLIME)) != 0

    def disp_floor(self, eyes: np.ndarray) -> np.ndarray:
        """Distance from each eye down to the highest displacement surface below it (inf)."""
        out = np.full(len(eyes), np.inf)
        if not len(self.disp):
            return out
        T = self.disp
        lo, hi = T.min(1), T.max(1)
        for k, e in enumerate(eyes):
            c = np.nonzero((lo[:, 0] <= e[0]) & (hi[:, 0] >= e[0]) & (lo[:, 1] <= e[1]) & (hi[:, 1] >= e[1])
                           & (lo[:, 2] <= e[2] - FLOOR_MIN))[0]
            if not len(c):
                continue
            a, b_, c_ = T[c, 0], T[c, 1], T[c, 2]
            v0, v1 = b_[:, :2] - a[:, :2], c_[:, :2] - a[:, :2]
            v2 = e[:2] - a[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-9
            den = np.where(ok, den, 1.0)
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            ok &= (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1 + 1e-4)
            z = a[:, 2] + u * (b_[:, 2] - a[:, 2]) + v * (c_[:, 2] - a[:, 2])
            d = e[2] - z
            d = d[ok & (d >= FLOOR_MIN)]
            if len(d):
                out[k] = d.min()
        return out

    def score(self, eyes: np.ndarray) -> tuple[float, float, float]:
        """(score 0..1, hard failure fraction, floor fraction) of eye positions on this map."""
        n = len(eyes)
        hard = ~((eyes >= self.mins - 1).all(1) & (eyes <= self.maxs + 1).all(1))
        idx = np.nonzero(~hard)[0]
        if len(idx):
            pts = (eyes[idx, None, :] + BOX_POINTS[None]).reshape(-1, 3)
            lf = self.leaf(pts)
            bad = ~self.leaf_ok[lf]
            bad[~bad] = self.in_brush(pts[~bad], lf[~bad])
            hard[idx] = bad.reshape(len(idx), -1).any(1)
        hfrac = float(hard.mean())
        if hfrac > HARD_FAIL_MAX:
            return 0.0, hfrac, 0.0
        ok = np.nonzero(~hard)[0]
        offs = np.arange(FLOOR_MIN, FLOOR_MAX + 1e-6, FLOOR_STEP)
        pts = (eyes[ok, None, :] - np.stack([np.zeros_like(offs), np.zeros_like(offs), offs], 1)[None]).reshape(-1, 3)
        solid, water = self.solid_at(pts)
        solid = solid.reshape(len(ok), -1)
        # distance to the first solid below the eye (inf: none within FLOOR_MAX)
        dist = np.where(solid.any(1), offs[np.argmax(solid, axis=1)], np.inf)
        dist = np.minimum(dist, self.disp_floor(eyes[ok]))
        wet = water.reshape(len(ok), -1)[:, :8].any(1)          # within ~48 u: swimming or wading
        # a floor where the feet are (standing, with up to 18 u of stair smoothing, or
        # crouched) is what samples taken while walking show; higher means mid-jump
        posed = (np.abs(dist - B.EYE_STAND) <= 20) | (np.abs(dist - B.EYE_DUCK) <= 6) | wet
        floor = (dist <= FLOOR_MAX) | wet
        per = np.zeros(n)
        per[ok] = np.where(posed, 1.0, np.where(floor, 0.5, 0.1))
        return float(per.mean()), hfrac, float(floor.mean()) if len(floor) else 0.0


def _disp_triangles(b: B.BSP) -> np.ndarray:
    """Displacement triangles that collide with players (not no-hull), (m, 3, 3) float32."""
    if not len(b.dispinfo):
        return np.zeros((0, 3, 3), np.float32)
    faces, se, edges, verts = b.faces, b.surfedges, b.edges, b.vertexes
    out = []
    for d in b.dispinfo:
        mt = int(d["mintess"])
        if mt & 0x80000000 and (mt & 0x7FFFFFFF) & B.DISP_NOHULL:
            continue
        f = faces[int(d["mapface"])]
        s = se[f["firstedge"]:f["firstedge"] + f["numedges"]]
        corners = verts[np.where(s >= 0, edges[np.abs(s), 0], edges[np.abs(s), 1])].astype(np.float64)
        pos, tris = B.disp_mesh(corners, d, b.dispverts, b.disptris)
        if pos is not None and len(tris):
            out.append(pos[tris].astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, 3, 3), np.float32)


class MapIdentifier:
    """Catalog of every map on disk plus cached probes; identify() is thread-safe."""

    def __init__(self, game_dir: Path | None = None, cache: Path | None = None):
        self.game_dir = game_dir
        self.dir = Path(cache) if cache else cache_dir("mapid")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._catalog: MapCatalog | None = None
        self._index: dict[str, dict] = {}
        self._mem: dict[str, Probe] = {}        # small LRU of loaded probes
        self._dirty = False
        try:
            data = json.loads((self.dir / "index.json").read_text())
            if data.get("version") == PROBE_VERSION:
                self._index = data["maps"]
        except (OSError, ValueError, KeyError):
            pass

    def catalog(self, refresh: bool = True) -> MapCatalog:
        with self._lock:
            if self._catalog is None:
                self._catalog = MapCatalog(self.game_dir, self.dir / "catalog.json")
            elif refresh:
                self._catalog.refresh()
            return self._catalog

    def _entry(self, mf: MapFile) -> dict | None:
        """Index entry of a map, building its probe when missing or stale."""
        try:
            key = mf.stat_key()
        except OSError:
            return None
        with self._lock:
            ent = self._index.get(mf.name)
            if ent and ent["key"] == key and (self.dir / ent["file"]).exists():
                return ent
        try:
            pr = Probe.build(mf)
        except (OSError, ValueError, IndexError, KeyError, EOFError) as exc:
            log.debug("no probe for %s: %s", mf.name, exc)
            ent = {"key": key, "file": "", "bad": True}
        else:
            fname = f"{mf.name}.npz"
            pr.save(self.dir / fname)
            ent = {"key": key, "file": fname, "mins": pr.mins.tolist(), "maxs": pr.maxs.tolist()}
            with self._lock:
                self._mem[mf.name] = pr
        with self._lock:
            self._index[mf.name] = ent
            self._dirty = True
        return ent

    def _probe(self, name: str, ent: dict) -> Probe | None:
        with self._lock:
            pr = self._mem.get(name)
        if pr is None:
            try:
                pr = Probe.read(self.dir / ent["file"], name)
            except (OSError, ValueError, KeyError) as exc:
                log.debug("probe %s unreadable: %s", name, exc)
                return None
        with self._lock:
            self._mem.pop(name, None)
            self._mem[name] = pr
            while len(self._mem) > 8:
                self._mem.pop(next(iter(self._mem)))
        return pr

    def prepare(self, workers: int = 4) -> int:
        """Build every missing probe (the first run takes ~10 s); returns how many maps."""
        cat = self.catalog()
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            list(ex.map(self._entry, cat.maps.values()))
        self._save_index()
        return len(cat.maps)

    def _save_index(self) -> None:
        with self._lock:
            data = json.dumps({"version": PROBE_VERSION, "maps": self._index})
            self._dirty = False
        tmp = self.dir / "index.json.tmp"
        try:
            tmp.write_text(data)
            os.replace(tmp, self.dir / "index.json")
        except OSError as exc:
            log.warning("could not write %s: %s", self.dir / "index.json", exc)

    def rank(self, samples, prefer: str | None = None, exclude=(), candidates=None) -> list[tuple]:
        """[(adjusted score, name, score, hard failure fraction, floor fraction)], best first,
        for every candidate map (default: all on disk) that the samples don't rule out."""
        eyes = np.atleast_2d(np.asarray(samples, np.float64))
        cat = self.catalog()
        names = [n for n in (candidates or cat.names()) if n not in set(exclude)]
        names.sort(key=lambda n: (n != prefer, not n.startswith("ttt_"), n))
        mfs = [cat.get(n) for n in names]
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            ents = list(ex.map(lambda m: self._entry(m) if m else None, mfs))
        if self._dirty:
            self._save_index()
        out = []
        for name, ent in zip(names, ents):
            if not ent or ent.get("bad"):
                continue
            # most maps fail on their bounds alone, without opening the probe
            mn, mx = np.asarray(ent["mins"]) - 1, np.asarray(ent["maxs"]) + 1
            inside = ((eyes >= mn) & (eyes <= mx)).all(1).mean()
            if 1 - inside > HARD_FAIL_MAX:
                continue
            pr = self._probe(name, ent)
            if pr is None:
                continue
            s, h, f = pr.score(eyes)
            if s <= 0:
                continue
            adj = s + (PREFER_BONUS if name == prefer else 0.0) + (TTT_BONUS if name.startswith("ttt_") else 0.0)
            out.append((adj, name, s, h, f))
        out.sort(key=lambda r: -r[0])
        return out

    def identify(self, samples, prefer: str | None = None, exclude=()) -> tuple[str | None, float, str]:
        eyes = np.atleast_2d(np.asarray(samples, np.float64))
        if not len(eyes) or eyes.shape[1] != 3:
            return None, 0.0, "no samples"
        ranked = self.rank(eyes, prefer, exclude)
        if not ranked:
            return None, 0.0, f"no map on disk fits the {len(eyes)} samples"
        adj1, name, s1, h1, f1 = ranked[0]
        adj2 = ranked[1][0] if len(ranked) > 1 else 0.0
        conf = s1 * min(max((adj1 - adj2) / MARGIN, 0.0), 1.0) * min(1.0, len(eyes) / MIN_SAMPLES)
        others = ", ".join(f"{r[1]} {r[2]:.2f}" for r in ranked[1:4])
        why = (f"{name} fits {len(eyes)} samples (score {s1:.2f}, {h1:.0%} in solid, floor under {f1:.0%})"
               + (f"; next: {others}" if others else "; no other map fits"))
        if conf < AMBIGUOUS:
            return None, round(conf, 3), "ambiguous: " + why
        return name, round(conf, 3), why


_default: MapIdentifier | None = None
_default_lock = threading.Lock()


def identify(samples, game_dir: Path | None = None, prefer: str | None = None,
             exclude=()) -> tuple[str | None, float, str]:
    """(map name | None, confidence 0..1, why) for EYE positions (x, y, z) collected while alive.
    prefer: the last map played (wins ties); exclude: names already rejected. The first call
    indexes every map on disk (~10 s); later calls take well under a second."""
    global _default
    with _default_lock:
        if _default is None or (game_dir is not None and _default.game_dir != game_dir):
            _default = MapIdentifier(game_dir)
        ident = _default
    return ident.identify(samples, prefer, exclude)
