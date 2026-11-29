"""The navigator's view of one map: where you are, how to get somewhere, what is dangerous.

    nav = MapNav.load("ttt_magma_v2b", progress=print)   # builds (2-16 s) or loads the cache (<1 s)
    fut = MapNav.load_async("ttt_magma_v2b")              # same, in a background thread
    nav.fits(eye)                       # is this eye position plausible here? (~3 us)
    nav.locate(feet)                    # Loc(node, area, feet, flags, wall_dist, region, label) | None
    nav.path(feet, goal)                # {"ok", "waypoints": [{"p", "action", ...}], "cost"}
    nav.probe(feet, yaw_or_velocity)    # hard safety check: {"safe_dist", "reason", "drop", "lethal"}
    nav.environment_at(feet)            # "hazard" | "water" | ""
    nav.escape(feet)                    # nearest safe walkable point out of a hurt volume
    nav.block(pos, 24, ttl=20)          # learned obstacle; the mesh around it is re-cut
    nav.set_door(door, "open" | "closed" | "locked")
    nav.exposure(shooter_eye)           # shooter's sight lines cost more (background thread)
    nav.cover(shooter_eye, feet)        # nearest reachable spot out of its sight
    nav.los(a, b) / nav.visible_from(src, points) / nav.raycast(origin, direction)
    nav.goal_from_pixel(px, py, eye, yaw, pitch, width, height, fov)
    nav.regions() / nav.region_of(feet) / nav.region_label(feet)
    nav.hazards() / nav.doors() / nav.door_near(pos) / nav.ladders() / nav.water_at(feet)

Conventions: Source units, z up. Positions are FEET positions unless named eye: cl_showpos
gives the eye, feet = eye - 64 standing, eye - 28 crouched (eye_to_feet). Yaw is in degrees
counter-clockwise from +x, pitch in degrees with + looking down, fov is fov_desired (the
horizontal FOV of a 4:3 view).

Waypoints: the first is the start ("start"); each later one says how to get TO it from the one
before. Actions: walk, crouch, swim (mode changes), door (door id, door_center, usable: how it
opens), drop (from, height, damage), jump (from, height, crouch_jump; gap: horizontal distance
for jumps over a gap), ladder (from, entity, up), teleport (from, entity), swim from a link
(climbing out of deep water onto a ledge: hold jump).

Only what a player can see: traps that start switched off are ordinary floor, doors opened by
traitor buttons or hidden logic are locked, and rooms behind them are not part of the mesh.

Built data is cached per map in <data dir>/world/nav as .npz arrays plus JSON (no pickle),
keyed by map name, BSP size and SHA-1 and the format version.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import bsp as B
from . import navgrid as NG
from . import navmesh as NM
from . import navvis as NV
from .gamefs import GameFS, MapCatalog, cache_dir

log = logging.getLogger(__name__)

FORMAT_VERSION = 3
REGION_EXTENT = 768.0          # big open spaces are cut into regions of about this size
LABEL_CELLS = 12               # the label grid has at most this many columns/rows

Progress = Callable[[str], None]


def eye_to_feet(eye, crouched: bool = False) -> np.ndarray:
    e = np.asarray(eye, np.float64)
    return e - (0.0, 0.0, B.EYE_DUCK if crouched else B.EYE_STAND)


pixel_ray = B.pixel_ray


@dataclass
class Loc:
    node: int
    area: int                 # -1 next to a wall (the planner keeps a cell away)
    feet: tuple               # the node's feet position (column centre)
    flags: int                # navgrid F_* bits
    wall_dist: int            # cells (8 u) to the nearest wall, capped at 6
    region: int
    label: str


class MapNav:
    def __init__(self, g: B.MapGeometry, G: NG.NavGrid, V: NV.VisGrid):
        self.g, self.G, self.V = g, G, V
        self.name = g.name
        self._lock = threading.RLock()
        self.M = NM.NavMesh(G)
        self._build_regions()
        self.M.set_regions(self._node_region, [r["center"] for r in self._regions])
        self._prepare_queries()
        self._exposure_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._exposure_job: concurrent.futures.Future | None = None
        self.load_info: dict = {}

    # ------------------------------------------------------------------------------------------
    # loading and the disk cache
    @classmethod
    def load(cls, name: str, progress: Progress | None = None, *, fs: GameFS | None = None,
             catalog: MapCatalog | None = None, cache: Path | None = None, use_cache: bool = True,
             geometry: B.MapGeometry | None = None) -> MapNav:
        """Build or load the nav data of a map (a name, .bsp or .gma path). progress(text) gets
        short human-readable updates. `cache` overrides the cache directory."""
        say = progress or (lambda s: None)
        t0 = time.perf_counter()
        if geometry is None:
            say(f"reading {name}")
            fs = fs or GameFS()
            geometry = B.MapGeometry.load(name, fs=fs, catalog=catalog)
        g = geometry
        t_geom = time.perf_counter() - t0
        f = Path(cache or cache_dir("nav")) / f"{cache_key(g)}.npz"
        G = V = None
        how = "built"
        if use_cache and f.exists():
            try:
                say("loading cached nav data")
                G, V = read_cache(f)
                how = "cache"
            except (OSError, ValueError, KeyError) as exc:
                log.warning("nav cache %s unreadable, rebuilding: %s", f, exc)
                G = V = None
        if G is None:
            G = NG.build(g, progress=lambda x: say(f"building walkable grid {x * 100:.0f}%"))
            say("building sight voxels")
            V = NV.VisGrid.build(g, G)
            if use_cache:
                try:
                    write_cache(f, G, V)
                except OSError as exc:
                    log.warning("could not write the nav cache %s: %s", f, exc)
        say("cutting areas")
        t1 = time.perf_counter()
        self = cls(g, G, V)
        self.load_info = {"how": how, "geometry_s": t_geom, "mesh_s": time.perf_counter() - t1,
                          "total_s": time.perf_counter() - t0, "cache_file": str(f)}
        say(f"{g.name} ready ({how}, {self.load_info['total_s']:.1f} s)")
        return self

    @classmethod
    def load_async(cls, name: str, progress: Progress | None = None, **kw) -> concurrent.futures.Future:
        """MapNav.load in a daemon thread; the Future gives the MapNav or the exception."""
        fut: concurrent.futures.Future = concurrent.futures.Future()

        def run():
            if not fut.set_running_or_notify_cancel():
                return
            try:
                fut.set_result(cls.load(name, progress, **kw))
            except BaseException as exc:        # handed to the caller through the future
                fut.set_exception(exc)

        threading.Thread(target=run, name=f"mapnav-{name}", daemon=True).start()
        return fut

    def close(self) -> None:
        if self._exposure_pool is not None:
            self._exposure_pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------------------------------
    # where am I
    def _prepare_queries(self) -> None:
        b = self.g.bsp
        nd = b.nodes
        pl = b.planes
        # plain Python lists: a single-point tree descent is ~20 us this way, ~10x faster than numpy
        self._tree = (pl["n"][nd["plane"]].astype(float).tolist(), pl["d"][nd["plane"]].astype(float).tolist(),
                      nd["children"].tolist())
        self._root = int(b.models["headnode"][0])
        self._leaf_solid = ((b.leafs["contents"] & B.C.SOLID) != 0).tolist()
        self._leaf_area = (b.leafs["areaflags"] & 0x1FF).tolist()
        self._playable = self.g.playable_areas()
        # player-solid world brushes per leaf (detail brushes don't make solid leaves)
        g = self.g
        solid = (((b.brushes["contents"] & B.MASK_PLAYERSOLID) != 0) & (g.brush_owner == 0) & ~g.brush_has_disp)
        fb, nb = b.leafs["firstleafbrush"].tolist(), b.leafs["numleafbrushes"].tolist()
        lb = b.leafbrushes.tolist()
        sl = solid.tolist()
        self._leaf_brushes = [[bi for bi in lb[f:f + n] if sl[bi]] for f, n in zip(fb, nb)]
        self._brush_planes = {}
        for bi in {bi for lst in self._leaf_brushes for bi in lst}:
            s = g.brush_groups_all[bi]
            self._brush_planes[bi] = [tuple(v) for v in np.c_[g.side_n[s], g.side_d[s]].tolist()]
        self._water = [(v.planes, v.mins, v.maxs) for v in self.g.volumes if v.kind in ("water", "slime")]
        self._shot_sel = None
        self._vis_sel = None

    def fits(self, eye) -> bool:
        """Is this eye position plausible on this map: inside the world, in an open BSP leaf of
        a playable area and in no world brush (not in a wall, the void or the 3D skybox)?
        Displacements and props aren't tested, so a point under terrain still fits. ~3 us."""
        x, y, z = float(eye[0]), float(eye[1]), float(eye[2])
        pn, pd, ch = self._tree
        n = self._root
        while n >= 0:
            a = pn[n]
            n = ch[n][1 if a[0] * x + a[1] * y + a[2] * z - pd[n] < 0 else 0]
        leaf = -n - 1
        if self._leaf_solid[leaf] or self._leaf_area[leaf] not in self._playable:
            return False
        for bi in self._leaf_brushes[leaf]:
            if all(a * x + b_ * y + c * z - d <= 0 for a, b_, c, d in self._brush_planes[bi]):
                return False
        return True

    def locate(self, feet) -> Loc | None:
        """The grid node under a feet position (12 us), or None off the mesh."""
        with self._lock:
            n = self.M.locate(feet)
            if n < 0:
                return None
            r = int(self._node_region[n])
            return Loc(n, int(self.M.area_of[n]), tuple(float(v) for v in self.M.P[n]), int(self.G.flags[n]),
                       min(int(self.G.wall_dist[n]), 6), r, self._regions[r]["label"])

    def nearest_walkable(self, pos, radius: float = 160.0) -> np.ndarray | None:
        """The closest walkable feet position to any world point, within radius."""
        with self._lock:
            n = self.M.nearest_walkable(pos, radius)
            return None if n < 0 else self.M.P[n].copy()

    def environment_at(self, feet, hurting: bool = False, crouched: bool = False) -> str:
        """"hazard" when the feet are in an active hurt volume (lethal ones with the planning
        margin), "water" when the eye is under water, else "". Traps that start switched off
        count only with hurting=True (we are being hurt right now)."""
        if self._hurt_at(feet, include_traps=hurting, lethal_only=False):
            return "hazard"
        if self.water_at(feet, crouched) is not None:
            return "water"
        return ""

    def _hurt_at(self, feet, include_traps: bool = False, lethal_only: bool = False) -> bool:
        """Does the player box at feet touch a hurt volume (lethal ones with the planning margin,
        painful ones with 8 u)? Switched-off traps only with include_traps."""
        p = np.asarray(feet, np.float64)[None]
        for hv in self.G.hurt_vols:
            lethal = hv["dps"] >= NG.LETHAL_DPS
            if not (hv["active"] or include_traps) or (lethal_only and not lethal):
                continue
            m = NG.HURT_MARGIN if lethal else 8.0
            mn, mx = hv["mins"], hv["maxs"]
            if (p[0, :2] < mn[:2] - NG.HALF - m).any() or (p[0, :2] > mx[:2] + NG.HALF + m).any() \
                    or p[0, 2] > mx[2] or p[0, 2] + NG.H_STAND < mn[2]:
                continue
            if NG._volume_hits(hv["planes"], p, m)[0]:
                return True
        return False

    def water_at(self, feet, crouched: bool = False) -> float | None:
        """Water surface z when the eye is under water, else None."""
        eye = np.asarray(feet, np.float64) + (0.0, 0.0, B.EYE_DUCK if crouched else B.EYE_STAND)
        for planes, mn, mx in self._water:
            if (eye >= mn).all() and (eye <= mx).all() and NG._point_in(planes, eye[None])[0]:
                return float(NG._surface_z(planes, eye[None])[0])
        return None

    def escape(self, feet, max_dist: float = 256.0, hurting: bool = False) -> tuple | None:
        """The nearest walkable feet point out of every active hurt volume (traps too with
        hurting=True) that a straight run reaches (nothing solid in between at waist height):
        for jumping out of lava. None when there is none within max_dist."""
        p = np.asarray(feet, np.float64)
        with self._lock:
            G, P = self.G, self.M.P
            cand = G.nodes_in_box(p - (max_dist, max_dist, 96.0), p + (max_dist, max_dist, NG.JUMP_UP))
            bad = NG.F_HURT | NG.F_PAIN | NG.F_EDGE | (NG.F_TRAP if hurting else 0)
            cand = cand[((G.flags[cand] & bad) == 0) & ~self.M.blocked[cand]]
            if not len(cand):
                return None
            d = np.hypot(P[cand, 0] - p[0], P[cand, 1] - p[1])
            keep = d <= max_dist
            cand, d = cand[keep], d[keep]
            order = np.argsort(d + np.abs(P[cand, 2] - p[2]) * 0.5)[:64]
            cand = cand[order]
        if not len(cand):
            return None
        clear = self.V.los(p + (0, 0, 40.0), P[cand] + (0, 0, 40.0), skip=4.0)
        clear &= self.V.los(p + (0, 0, 60.0), P[cand] + (0, 0, 60.0), skip=4.0)
        k = np.nonzero(clear)[0]
        return tuple(float(v) for v in P[cand[k[0]]]) if len(k) else None

    # ------------------------------------------------------------------------------------------
    # paths
    def path(self, start, goal, use_exposure: bool = True) -> dict:
        """Waypoints from feet position `start` to `goal` (snapped to the mesh); see the module
        docs for the actions. {"ok": False, "reason": "off-mesh" | "no path"} when there is none."""
        with self._lock:
            self.M.expire()
            return self.M.path(start, goal, use_exposure=use_exposure)

    def distances(self, start, max_cost: float = math.inf, use_exposure: bool = True) -> dict:
        """Path cost from a feet position to every area: {area: (cost, entry point)}."""
        with self._lock:
            sn = self.M.start_node(start)
            if sn < 0 or self.M.area_of[sn] < 0:
                return {}
            return self.M.distances(sn, max_cost, use_exposure)

    def block(self, pos, radius: float = 24.0, ttl: float = 20.0) -> int:
        """A learned obstacle (stuck there, a prop, a player): avoided for ttl seconds."""
        with self._lock:
            return self.M.block(pos, radius, ttl)

    def clear_blocks(self) -> None:
        """Forget every learned obstacle (e.g. at a new round)."""
        with self._lock:
            self.M.blocks = [(p, r, -math.inf, n) for p, r, _, n in self.M.blocks]
            self.M.expire()

    def set_door(self, door: int, state: str) -> None:
        """'open', 'closed' or 'locked', as seen in game. A locked door is never planned through."""
        if state not in ("open", "closed", "locked"):
            raise ValueError(f"door state {state!r}")
        with self._lock:
            self.M.set_door(int(door), state)
            self.M._adjc = {}

    # ------------------------------------------------------------------------------------------
    # safety guard for the fast controller
    def probe(self, feet, heading, dist: float | None = None, step: float = 4.0) -> dict:
        """Walk a straight line over the grid from the feet along `heading` (yaw in degrees, or a
        velocity (vx, vy[, vz]); dist defaults to 64, or speed * 0.3 + 32 for a velocity).
        Returns {"safe_dist", "reason", "drop", "lethal"}: how far the line stays on floor within
        a step of the current height and off hazards; reason None | "wall" | "drop" | "void" |
        "hazard" | "off-mesh"; drop: the height of the drop met. Pure grid lookups, ~100 us."""
        G = self.G
        x, y, z = (float(v) for v in feet[:3])
        if np.ndim(heading):
            vx, vy = float(heading[0]), float(heading[1])
            speed = math.hypot(vx, vy)
            if dist is None:
                dist = speed * 0.3 + 32.0
            if speed < 1e-6:
                return {"safe_dist": dist, "reason": None, "drop": None, "lethal": False}
            dx, dy = vx / speed, vy / speed
        else:
            dx, dy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
            dist = 64.0 if dist is None else dist
        colstart, Z, flags = G.colstart, G.z, G.flags
        cur_z = z
        for k in range(1, int(dist / step) + 1):
            qx, qy = x + dx * step * k, y + dy * step * k
            safe = step * (k - 1)
            c = int(G.column_of(qx, qy))
            if c < 0:
                return {"safe_dist": safe, "reason": "off-mesh", "drop": None, "lethal": False}
            best, bz = -1, -math.inf
            for n in range(colstart[c], colstart[c + 1]):
                zz = float(Z[n])
                if bz < zz <= cur_z + NG.STEP + 0.5:
                    best, bz = n, zz
            if best < 0:
                # nothing to stand on at or below our height: a wall (something higher, or solid
                # at the box's leading edge), else open air over nothing walkable
                edge = np.array([[qx + dx * NG.HALF, qy + dy * NG.HALF, cur_z + h] for h in (8.0, 36.0, 64.0)]
                                + [[qx, qy, cur_z + 36.0]])
                # floor removed because it is in (or eroded next to) a lethal hurt volume
                ahead = [(qx + dx * s, qy + dy * s, cur_z) for s in (0.0, NG.CS, 2 * NG.CS)]
                if any(self._hurt_at(a, lethal_only=True) for a in ahead):
                    return {"safe_dist": safe, "reason": "hazard", "drop": None, "lethal": True}
                if colstart[c + 1] > colstart[c] or bool(self.V.solid(edge).any()):
                    return {"safe_dist": safe, "reason": "wall", "drop": None, "lethal": False}
                # floor right under it, just no room for the whole box (a corridor one grid cell
                # wide, the foot of a wall): too tight, not open air
                under = np.array([[qx, qy, cur_z - d] for d in (4.0, 12.0, 20.0)])
                if bool(self.V.solid(under).any()):
                    return {"safe_dist": safe, "reason": "wall", "drop": None, "lethal": False}
                return {"safe_dist": safe, "reason": "void", "drop": None, "lethal": True}
            if cur_z - bz > NG.STEP + 0.5:
                h = cur_z - bz
                lethal = bool(flags[best] & NG.BLOCKING) or float(NG.ttt_fall_damage(h)) >= 50
                return {"safe_dist": safe, "reason": "drop", "drop": h, "lethal": lethal}
            if flags[best] & NG.BLOCKING:
                return {"safe_dist": safe, "reason": "hazard", "drop": None, "lethal": True}
            cur_z = bz
        return {"safe_dist": dist, "reason": None, "drop": None, "lethal": False}

    # ------------------------------------------------------------------------------------------
    # threats
    def exposure(self, source_eye, weight: float = 4.0, radius: float = 2500.0, ttl: float = 8.0,
                 wait: bool = False):
        """Areas a shooter at source_eye sees (standing eye height at up to 3 points per area)
        cost (1 + weight * seen fraction) times more for ttl seconds. Runs in a background
        thread so a 30 Hz loop never waits (10-75 ms on big open maps); a newer call replaces a
        pending one. Returns a Future of the number of areas exposed, or the number itself with
        wait=True."""
        if wait:
            return self._exposure(np.asarray(source_eye, float), weight, radius, ttl)
        with self._lock:
            if self._exposure_pool is None:
                self._exposure_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="exposure")
            if self._exposure_job is not None:
                self._exposure_job.cancel()
            self._exposure_job = self._exposure_pool.submit(self._exposure, np.asarray(source_eye, float),
                                                            weight, radius, ttl)
            return self._exposure_job

    def _exposure(self, src, weight, radius, ttl) -> int:
        with self._lock:
            S = self._area_samples()
        near = np.hypot(S["c"][:, 0] - src[0], S["c"][:, 1] - src[1]) <= radius
        sel = near[S["owner"]]
        if not sel.any():
            return 0
        vis = self.V.los(src, S["p"][sel] + (0, 0, B.EYE_STAND), step=8.0)
        owner = S["owner"][sel]
        na = len(S["ids"])
        frac = np.bincount(owner, vis, minlength=na) / np.maximum(np.bincount(owner, minlength=na), 1)
        now = time.monotonic()
        with self._lock:
            ex = {k: v for k, v in self.M.exposure.items() if v[1] > now}
            seen = np.nonzero(frac > 0)[0]
            for k in seen.tolist():
                aid = S["ids"][k]
                m = 1.0 + weight * float(frac[k])
                old = ex.get(aid)
                ex[aid] = (max(m, old[0]) if old else m, now + ttl)
            self.M.exposure = ex
        return len(seen)

    def _area_samples(self) -> dict:
        """Per live area: centre and up to 3 sample nodes, cached until the mesh is re-cut."""
        M = self.M
        if getattr(self, "_samples_key", None) is M._adjc and self._samples is not None:
            return self._samples
        ids, cs, pts, owner = [], [], [], []
        for a in M.areas:
            if not a.alive:
                continue
            k = len(ids)
            ids.append(a.id)
            cs.append(a.center())
            nodes = a.nodes
            pick = nodes[[0, len(nodes) // 2, len(nodes) - 1]] if len(nodes) >= 3 else nodes
            pts.append(M.P[pick])
            owner += [k] * len(pick)
        self._samples = {"ids": ids, "c": np.array(cs).reshape(-1, 3), "p": np.concatenate(pts) if pts else np.zeros((0, 3)),
                         "owner": np.array(owner, np.int64)}
        self._samples_key = M._adjc
        return self._samples

    def clear_exposure(self) -> None:
        with self._lock:
            if self._exposure_job is not None:
                self._exposure_job.cancel()
            self.M.exposure = {}

    def cover(self, threat_eye, near, max_cost: float = 1200.0, crouch_ok: bool = True) -> dict | None:
        """Nearest reachable spot (by path cost from feet position `near`) hidden from
        threat_eye (one point, or several where the shooter may be: hidden from all of them):
        at standing eye height, or crouched if crouch_ok. {"p", "cost", "crouch", "area"} or None."""
        dist = self.distances(near, max_cost, use_exposure=False)
        if not dist:
            return None
        with self._lock:
            ids = list(dist)
            P = np.array([self.M.P[self.M.areas[a].nodes[len(self.M.areas[a].nodes) // 2]] for a in ids])
        srcs = np.atleast_2d(np.asarray(threat_eye, float))
        vis_s = np.zeros(len(P), bool)
        vis_c = np.zeros(len(P), bool)
        for src in srcs:
            s_ = self.V.los(src, P + (0, 0, B.EYE_STAND))
            vis_s |= s_
            vis_c |= self.V.los(src, P + (0, 0, B.EYE_DUCK)) if crouch_ok else s_
        best = None
        for k, aid in enumerate(ids):
            c = dist[aid][0]
            if not vis_s[k]:
                cand = (c, False)
            elif crouch_ok and not vis_c[k]:
                cand = (c * 1.3 + 40, True)
            else:
                continue
            if best is None or cand[0] < best[0]:
                best = (cand[0], cand[1], k)
        if best is None:
            return None
        return {"p": P[best[2]].tolist(), "cost": best[0], "crouch": best[1], "area": ids[best[2]]}

    # ------------------------------------------------------------------------------------------
    # sight and rays
    def los(self, a, b, exact: bool = False) -> bool:
        """Clear sight (and shot) line between two points: voxels (~0.05 ms) or exact triangles."""
        if not exact:
            return bool(self.V.los(a, np.asarray(b, float)[None])[0])
        d = np.asarray(b, float) - np.asarray(a, float)
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            return True
        if self._shot_sel is None:
            self._shot_sel = self.g.shot_mask() & ((self.g.contents & B.SEE_THROUGH) == 0)
        t, _ = self.g.raycast(a, d, max_dist=ln - 1.0, select=self._shot_sel)
        return not math.isfinite(t)

    line_of_sight = los

    def visible_from(self, src, points) -> np.ndarray:
        return self.V.los(src, points)

    def raycast(self, origin, direction, max_dist: float = 16384.0, what: str = "visible") -> dict | None:
        """First surface along a ray: {"p", "dist", "normal", "source", "entity"} or None.
        what: "visible" (what you see), "solid" (blocks players) or "shot" (stops bullets)."""
        g = self.g
        if what == "visible":
            if self._vis_sel is None:
                self._vis_sel = g.visible_mask()
            sel = self._vis_sel
        elif what == "solid":
            sel = g.solid
        elif what == "shot":
            if self._shot_sel is None:
                self._shot_sel = g.shot_mask() & ((g.contents & B.SEE_THROUGH) == 0)
            sel = self._shot_sel
        else:
            raise ValueError(f"raycast what={what!r}")
        o = np.asarray(origin, float)
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        t, tri = g.raycast(o, d, max_dist, select=sel)
        if not math.isfinite(t):
            return None
        src = int(g.src[tri])
        ent = int(g.owner[tri]) if src in (B.SRC_BRUSHENT, B.SRC_DYNPROP) else -1
        return {"p": (o + d * t).tolist(), "dist": t, "normal": g.triangle_normal(tri).tolist(),
                "source": B.SRC_NAMES[src], "entity": ent}

    def goal_from_pixel(self, px, py, eye, yaw, pitch, width: int = 2560, height: int = 1440,
                        fov: float = 100.0, radius: float = 160.0) -> np.ndarray | None:
        """A screen point (e.g. the model's `goto x y`) to a walkable goal: the pixel's ray hits
        the map, the hit is snapped to the mesh."""
        o, d = B.pixel_ray(px, py, width, height, eye, yaw, pitch, fov)
        hit = self.raycast(o, d)
        if hit is None:
            return None
        return self.nearest_walkable(np.asarray(hit["p"]) - d * 2.0, radius)

    # ------------------------------------------------------------------------------------------
    # map knowledge
    def hazards(self) -> list[dict]:
        """Active hurt volumes: {"index", "dps", "lethal", "mins", "maxs", "type"}."""
        return [{"index": k, "dps": hv["dps"], "lethal": hv["dps"] >= NG.LETHAL_DPS, "type": hv["type"],
                 "mins": list(map(float, hv["mins"])), "maxs": list(map(float, hv["maxs"]))}
                for k, hv in enumerate(self.G.hurt_vols) if hv["active"]]

    def doors(self) -> dict[int, dict]:
        """Doors by entity id: {"usable", "center", "state", "class"}; usable is how a player
        opens it: use (E), touch, auto (opens as you come near), button, locked."""
        with self._lock:
            return {ei: {"usable": d["usable"], "center": d.get("center"), "class": d["class"],
                         "state": self.M.door_state.get(ei, "closed")} for ei, d in self.G.doors.items()}

    def door_near(self, pos, radius: float = 96.0) -> int | None:
        p = np.asarray(pos, float)
        best, bd = None, radius
        for ei, d in self.G.doors.items():
            if d.get("center") is None:
                continue
            dd = float(np.linalg.norm(np.asarray(d["center"]) - p))
            if dd <= bd:
                best, bd = ei, dd
        return best

    def ladders(self) -> list[dict]:
        """{"id", "kind", "bottom", "top"} with feet positions of the ends."""
        P = self.M.P
        return [{"id": lad["id"], "kind": lad["kind"], "bottom": P[lad["bottom"]].tolist(), "top": P[lad["top"]].tolist()}
                for lad in self.G.ladders]

    def spawns(self) -> np.ndarray:
        return self.M.P[self.G.spawns].copy()

    # ------------------------------------------------------------------------------------------
    # regions: rooms, corridors and open spaces with a stable short label
    def regions(self) -> list[dict]:
        """[{"id", "label", "center" (feet, the most open spot), "size" (u^2), "z", "narrow",
        "door", "neighbours"}], for exploring ("go to the room next door")."""
        return self._regions

    def region_of(self, feet) -> int:
        with self._lock:
            n = self.M.locate(feet)
        return -1 if n < 0 else int(self._node_region[n])

    def region_label(self, feet) -> str:
        """Short stable name for where someone stands: the grid cell over the map ("B3"), with
        a letter when several regions share the cell ("B3b"); the bare cell off the mesh."""
        r = self.region_of(feet)
        return self._regions[r]["label"] if r >= 0 else self._cell_label(feet[0], feet[1])

    def _cell_label(self, x, y) -> str:
        i = int(np.clip((x - self._lab0[0]) // self._lab_cell, 0, self._lab_n[0] - 1))
        j = int(np.clip((y - self._lab0[1]) // self._lab_cell, 0, self._lab_n[1] - 1))
        return f"{chr(ord('A') + i)}{j + 1}"

    def _build_regions(self) -> None:
        """Wide spaces (not narrow, not doors) joined by walk edges; narrow passages and doorways
        become their own regions; big components are cut on a REGION_EXTENT grid; small regions
        join their largest neighbour."""
        G, P = self.G, self.M.P
        usable = (G.flags & NG.BLOCKING) == 0
        nar = NG.passage_width_below(G.nbr, 8, 8)       # up to 64 u in config space (96 u wide)
        door = G.door >= 0
        wide = ~nar & ~door & usable
        lab = np.where(wide, NG.components(G.nbr, wide), NG.components(G.nbr, ~wide & usable) + G.N)
        cell = (np.floor(P[:, 0] / REGION_EXTENT).astype(np.int64) * 100003
                + np.floor(P[:, 1] / REGION_EXTENT).astype(np.int64))
        _, inv = np.unique(lab * 1_000_003 + (cell % 1_000_003), return_inverse=True)
        lab2 = NG.components(G.nbr[:, :4], np.ones(G.N, bool), label=inv.astype(np.int64))
        _, reg = np.unique(lab2, return_inverse=True)
        cnt = np.bincount(reg) if len(reg) else np.zeros(0, np.int64)
        for _ in range(8):
            small = cnt[reg] < 64
            if not small.any():
                break
            best = reg.copy()
            bestc = np.where(small, 0, cnt[reg])
            for d in range(4):
                nb = G.nbr[:, d]
                v = small & (nb >= 0)
                cand = np.where(v, reg[np.where(nb >= 0, nb, 0)], reg)
                better = v & (cnt[cand] > bestc)
                best[better], bestc[better] = cand[better], cnt[cand][better]
            _, reg = np.unique(best, return_inverse=True)
            cnt = np.bincount(reg)
        self._node_region = reg.astype(np.int32)
        nreg = int(reg.max()) + 1 if len(reg) else 0
        nbr_sets: list[set] = [set() for _ in range(nreg)]
        for d in range(4):
            nb = G.nbr[:, d]
            v = nb >= 0
            a, b = reg[v], reg[nb[v]]
            diff = a != b
            for x, y in set(zip(a[diff].tolist(), b[diff].tolist())):
                nbr_sets[x].add(y)
        order = np.argsort(reg, kind="stable")
        starts = np.r_[0, np.nonzero(np.diff(reg[order]))[0] + 1] if len(reg) else np.zeros(0, np.int64)
        ends = np.r_[starts[1:], len(order)]
        wd = G.wall_dist.astype(np.float64)
        out = []
        for r, (s, e) in enumerate(zip(starts, ends)):
            idx = order[s:e]
            c = P[idx].mean(0)
            k = idx[int((np.hypot(P[idx, 0] - c[0], P[idx, 1] - c[1]) - 24.0 * wd[idx]).argmin())]
            out.append({"id": r, "label": "", "center": P[k].tolist(), "size": float(len(idx) * NG.CS * NG.CS),
                        "z": float(np.median(P[idx, 2])), "narrow": bool(nar[idx].mean() > 0.5),
                        "door": int(np.bincount(np.maximum(G.door[idx], 0)).argmax()) if door[idx].any() else -1,
                        "neighbours": sorted(nbr_sets[r])})
        # labels: a coarse letter/number grid over the walkable extent, a suffix when shared
        lo = P[:, :2].min(0) if len(P) else np.zeros(2)
        hi = P[:, :2].max(0) if len(P) else np.ones(2)
        span = float(max(hi - lo)) if len(P) else 1.0
        self._lab_cell = max(512.0, math.ceil(span / LABEL_CELLS / 128.0) * 128.0)
        self._lab0 = lo
        self._lab_n = np.maximum(np.ceil((hi - lo + 1) / self._lab_cell).astype(int), 1)
        by_cell: dict[str, list[dict]] = {}
        for rg in out:
            by_cell.setdefault(self._cell_label(rg["center"][0], rg["center"][1]), []).append(rg)
        for lab_, rs in by_cell.items():
            rs.sort(key=lambda q: (round(q["z"] / 64.0), q["center"][0], q["center"][1]))
            for k, rg in enumerate(rs):
                rg["label"] = lab_ if len(rs) == 1 else lab_ + _suffix(k)
        self._regions = out


def _suffix(k: int) -> str:
    s = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s = chr(ord("a") + r) + s
    return s


# ----------------------------------------------------------------------------------------------
# cache files: numpy arrays plus a JSON document, no pickle

def cache_key(g: B.MapGeometry) -> str:
    size = g.source.size if g.source else len(g.bsp.data)
    missing = hashlib.sha1(",".join(g.notes.get("missing_models", [])).encode()).hexdigest()[:6]
    return f"{g.name}-{size}-{g.sha1[:16]}-v{FORMAT_VERSION}-{missing}"


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def write_cache(f: Path, G: NG.NavGrid, V: NV.VisGrid) -> None:
    arrays = {k: getattr(G, k) for k in NG.GRID_ARRAYS}
    arrays.update({"link_" + k: v for k, v in G.links.items()})
    arrays["vis_bits"] = V.bits
    meta = {"format": FORMAT_VERSION, "name": G.name, "x0": G.x0, "y0": G.y0, "nx": G.nx, "ny": G.ny,
            "doors": G.doors, "hurt_vols": G.hurt_vols, "ladders": G.ladders, "stats": G.stats,
            "timings": G.timings, "vis": {"z0": V.z0, "nz": V.nz}}
    arrays["meta_json"] = np.frombuffer(json.dumps(_jsonable(meta)).encode(), np.uint8)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, f)


def read_cache(f: Path) -> tuple[NG.NavGrid, NV.VisGrid]:
    with np.load(f, allow_pickle=False) as z:
        meta = json.loads(z["meta_json"].tobytes().decode())
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(f"format {meta.get('format')}")
        G = NG.NavGrid(meta["name"], meta["x0"], meta["y0"], meta["nx"], meta["ny"])
        for k in NG.GRID_ARRAYS:
            setattr(G, k, z[k])
        G.links = {k[5:]: z[k] for k in z.files if k.startswith("link_")}
        G.doors = {int(k): v for k, v in meta["doors"].items()}
        G.hurt_vols = [dict(h, mins=np.array(h["mins"]), maxs=np.array(h["maxs"]), planes=np.array(h["planes"]))
                       for h in meta["hurt_vols"]]
        G.ladders, G.stats, G.timings = meta["ladders"], meta["stats"], meta["timings"]
        V = NV.VisGrid(G.x0, G.y0, G.nx, G.ny, meta["vis"]["z0"], meta["vis"]["nz"], z["vis_bits"])
    return G, V
