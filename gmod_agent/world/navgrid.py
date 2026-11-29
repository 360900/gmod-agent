"""Exact walkable grid for a Source player, built from a MapGeometry.

No maintained Recast binding ships Linux and Windows wheels, and Recast approximates the player
as a cylinder over voxels, while Source tests an axis-aligned box against convex brushes that
the BSP already gives exactly. So this works in configuration space: for every column centre
(x, y) on an 8-unit grid it computes the exact feet heights z at which the player's 32x32 box
touches each obstacle.

  - Brushes: each side plane is pushed out by the box support (as the engine's
    CM_ClipBoxToBrush does, bevel planes included) and intersected with the vertical line
    through the column centre: one z interval per brush and column.
  - Triangles (displacements, prop collision): the box-triangle separating-axis test (normal,
    3 box axes, 9 edge x axis products) on the same line.

An interval [lo, hi] is for a flat 32x32 square: hi is the feet height of the box resting on
the obstacle (a floor), lo the lowest point it reaches. A box of height h is blocked on
[lo - h, hi], so standing (72) and crouched (36) clearance come from the same intervals, and the
constraint binding at hi gives the floor normal (walkable when normal.z >= 0.7).

From the floors come nodes, walk edges to the 8 neighbours (step 18, head room on both sides,
no corner cutting), drops (TTT fall damage), crouch-jumps, horizontal gap jumps, ladders,
teleports, doors, water, trigger_hurt volumes with a margin, erosion next to lethal ledges, and
a flood fill from the spawns.

Intervals are produced and merged one slab of columns at a time, which bounds the build's
memory (the whole-map merge peaked at 1.1 GB on large maps).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from . import bsp as B

log = logging.getLogger(__name__)

# player and planning constants (GMod/TTT; see the mechanics notes in the module docs)
CS = 8.0                 # cell size (xy)
EPS = 0.25               # overlap needed to count as contact (coincident faces are not)
HALF = 16.0              # hull half width
H_STAND, H_DUCK = 72.0, 36.0
STEP = 18.0              # sv_stepsize
SLOPE_NZ = 0.7           # walkable ground normal.z
JUMP_APEX = 20.0         # plain jump rise (jump power 160, gravity 600: 21.3)
JUMP_UP = 52.0           # planned crouch-jump ledge height (theory ~56)
JUMP_TOP = 92.0          # head room needed above the take-off floor for a crouch-jump
GAP_PLAIN = 100.0        # planned horizontal jump, centre travel (airtime 0.53 s at 220 u/s: 117)
GAP_CROUCH = 140.0       # crouched in the air the feet rise 36 u, so the flight lasts longer
GAP_DOWN = 64.0          # a gap jump may land this much lower
DROP_MAX = 300.0         # planned dry drops (47 HP); the cost grows with the damage
DROP_WATER_MAX = 1000.0  # into deep water (TTT: no fall damage in water)
LETHAL_DPS = 20.0        # trigger_hurt at or above this damage/s is a no-go zone
HURT_MARGIN = 24.0       # extra xy margin around hurt volumes
LEDGE_ERODE = 1          # cells removed next to a lethal ledge
LEDGE_COST_CELLS = 4     # cells near a lethal ledge or hazard that cost extra
NARROW_CELLS = 3         # passages this wide (cells) keep their wall ring
WALL_COST_CELLS = 1      # the ring of cells touching a wall: planned around when there is room
SLAB = 96                # columns per slab of the interval stage

DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], np.int64)
DLEN = np.array([1, 1, 1, 1] + [math.sqrt(2)] * 4) * CS
OPPOSITE = np.array([2, 3, 0, 1, 6, 7, 4, 5])

# node flags
F_CROUCH = 1 << 0        # standing does not fit: crouch here
F_WADE = 1 << 1          # feet in water
F_SWIM = 1 << 2          # waist in water: swimming
F_HURT = 1 << 3          # inside a lethal hurt volume (+margin): never
F_PAIN = 1 << 4          # inside a non-lethal hurt volume: costly
F_TRAP = 1 << 5          # inside a hurt volume that starts disabled (traitor trap)
F_DOOR = 1 << 6          # a closed door occupies this spot
F_TELE = 1 << 7          # touching a trigger_teleport: entering teleports
F_LEDGE = 1 << 8         # next to a lethal drop or a hazard: costly
F_EDGE = 1 << 9          # eroded away next to a lethal drop: never
F_MOVER = 1 << 10        # standing on a moving brush entity (lift, trap door)
F_WALL = 1 << 11         # within WALL_COST_CELLS of a wall
F_SLIME = 1 << 12

BLOCKING = F_HURT | F_EDGE

# link kinds
K_WALK, K_CROUCH, K_DROP, K_JUMP, K_LADDER, K_TELE, K_DOOR, K_SWIM, K_GAP = range(9)
KIND_NAMES = ("walk", "crouch", "drop", "jump", "ladder", "teleport", "door", "swim", "gap")

# what a floor is (obstacle tags)
T_WORLD, T_BRUSHENT, T_DISP, T_PROP, T_DYNPROP, T_MOVER = range(6)

GRID_ARRAYS = ("col", "z", "head", "nz", "tag", "flags", "door", "hurt", "water_z", "colstart", "nbr", "nbk",
               "wall_dist", "spawns")


def ttt_fall_damage(h):
    """TTT damage for a drop of h units from rest (gravity 600): (0.05 (v - 420))^1.75 for
    impact speeds v >= 450."""
    v = np.sqrt(2 * 600.0 * np.maximum(h, 0.0))
    return np.where(v >= 450, (0.05 * np.maximum(v - 420.0, 0.0)) ** 1.75, 0.0)


# ------------------------------------------------------------------------------------------------
# configuration-space intervals on vertical lines

def _columns_for_boxes(mins, maxs, x0, y0, nx, ny, pad, cs=CS, i_lo=0, i_hi=None):
    """(owner, ix, iy) for every column centre within each xy box [min - pad, max + pad],
    limited to columns i_lo <= ix < i_hi."""
    i_hi = nx if i_hi is None else i_hi
    i0 = np.clip(np.ceil((mins[:, 0] - pad - x0) / cs - 0.5), i_lo, i_hi - 1).astype(np.int64)
    i1 = np.clip(np.floor((maxs[:, 0] + pad - x0) / cs - 0.5), i_lo - 1, i_hi - 1).astype(np.int64)
    j0 = np.clip(np.ceil((mins[:, 1] - pad - y0) / cs - 0.5), 0, ny - 1).astype(np.int64)
    j1 = np.clip(np.floor((maxs[:, 1] + pad - y0) / cs - 0.5), -1, ny - 1).astype(np.int64)
    wx = np.maximum(i1 - i0 + 1, 0)
    wy = np.maximum(j1 - j0 + 1, 0)
    cnt = wx * wy
    own = np.repeat(np.arange(len(mins)), cnt)
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    wyr = np.maximum(np.repeat(wy, cnt), 1)
    return own, np.repeat(i0, cnt) + k // wyr, np.repeat(j0, cnt) + k % wyr


def _empty5():
    z = np.zeros(0)
    return z.astype(np.int64), z.astype(np.int64), z, z, z


def brush_intervals(planes_n, planes_d, mins, maxs, grid, half=HALF, i_lo=0, i_hi=None):
    """Intervals of a flat (2 half)^2 square against convex brushes on the column lines.
    planes_n (nb, P, 3), planes_d (nb, P), padded with n = 0, d = +1. Returns
    (brush, col, lo, hi, nz)."""
    x0, y0, nx, ny, cs = grid
    # push the planes out by the square's support: min over the square of n.b = -half (|nx| + |ny|)
    dpush = planes_d + half * (np.abs(planes_n[..., 0]) + np.abs(planes_n[..., 1]))
    own, ix, iy = _columns_for_boxes(mins, maxs, x0, y0, nx, ny, half, cs, i_lo, i_hi)
    out = []
    chunk = max(8192, 1_500_000 // planes_n.shape[1])     # bounded temporaries
    for s in range(0, len(own), chunk):
        o, i, j = own[s:s + chunk], ix[s:s + chunk], iy[s:s + chunk]
        x = x0 + (i + 0.5) * cs
        y = y0 + (j + 0.5) * cs
        n = planes_n[o]
        r = dpush[o] - n[..., 0] * x[:, None] - n[..., 1] * y[:, None]
        nz = n[..., 2]
        up = nz > 1e-6
        dn = nz < -1e-6
        flat = ~(up | dn)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = r / np.where(flat, 1.0, nz)
        hi_all = np.where(up, q, np.inf)
        hi_k = hi_all.argmin(1)
        hi = hi_all[np.arange(len(o)), hi_k]
        lo = np.where(dn, q, -np.inf).max(1)
        # Coincident faces (common: map faces and column centres both sit on round numbers) are
        # not contact, the engine needs real overlap. Brushes whose bevel planes slightly
        # contradict each other are empty for the flat square but still block a tall box: test
        # them with the crouched box and keep lo > hi intervals as blockers whose top is no floor.
        # Zero-thickness sheets (lo == hi) still block.
        ok = (lo - H_DUCK <= hi) & (np.where(flat, r, 1.0) > EPS).all(1) & np.isfinite(hi) & np.isfinite(lo)
        if ok.any():
            nzb = np.where(lo <= hi, nz[np.arange(len(o)), hi_k], 0.0)
            out.append((o[ok], (i * ny + j)[ok], lo[ok], hi[ok], nzb[ok]))
    return tuple(np.concatenate(c) for c in zip(*out)) if out else _empty5()


def triangle_axes(T):
    """SAT axes of triangles T (m, 3, 3) against an axis-aligned box: 13 unit axes (m, 13, 3),
    degenerate ones zero."""
    e = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1)
    nrm = np.cross(e[:, 0], e[:, 1])
    I = np.eye(3)
    cr = np.cross(e[:, :, None, :], I[None, None, :, :]).reshape(len(T), 9, 3)
    A = np.concatenate([nrm[:, None], np.broadcast_to(I, (len(T), 3, 3)), cr], 1)
    ln = np.linalg.norm(A, axis=2, keepdims=True)
    return np.where(ln > 1e-9, A / np.where(ln > 1e-9, ln, 1.0), 0.0)


class TriangleSet:
    """Triangles prepared once for interval queries (axes and the box-extended projections)."""

    def __init__(self, T: np.ndarray, half: float):
        self.lo, self.hi = T.min(1), T.max(1)
        self.A = triangle_axes(T)
        proj = np.einsum("mav,mkv->mak", self.A, T)
        sup = half * (np.abs(self.A[..., 0]) + np.abs(self.A[..., 1]))
        self.slo = proj.min(2) - sup
        self.shi = proj.max(2) + sup
        deg = np.linalg.norm(self.A, axis=2) < 0.5
        self.slo[deg], self.shi[deg] = -np.inf, np.inf
        self.half = half

    def __len__(self):
        return len(self.lo)

    def intervals(self, grid, i_lo=0, i_hi=None, chunk=60_000):
        """(tri, col, lo, hi, nz) of the square on the column lines i_lo <= ix < i_hi."""
        x0, y0, nx, ny, cs = grid
        i_hi = nx if i_hi is None else i_hi
        xa, xb = x0 + i_lo * cs - self.half, x0 + i_hi * cs + self.half
        sel = np.nonzero((self.hi[:, 0] >= xa) & (self.lo[:, 0] <= xb))[0]
        own, ix, iy = _columns_for_boxes(self.lo[sel], self.hi[sel], x0, y0, nx, ny, self.half, cs, i_lo, i_hi)
        out = []
        for s in range(0, len(own), chunk):
            o, i, j = sel[own[s:s + chunk]], ix[s:s + chunk], iy[s:s + chunk]
            x = x0 + (i + 0.5) * cs
            y = y0 + (j + 0.5) * cs
            a = self.A[o]
            sxy = a[..., 0] * x[:, None] + a[..., 1] * y[:, None]
            az = a[..., 2]
            lo_s, hi_s = self.slo[o] - sxy, self.shi[o] - sxy
            vert = np.abs(az) < 1e-6
            with np.errstate(divide="ignore", invalid="ignore"):
                za = lo_s / np.where(vert, 1.0, az)
                zb = hi_s / np.where(vert, 1.0, az)
            zl = np.where(vert, -np.inf, np.minimum(za, zb))
            zh = np.where(vert, np.inf, np.maximum(za, zb))
            okv = np.where(vert, (lo_s < -EPS) & (hi_s > EPS), True).all(1)
            k = zh.argmin(1)
            hi = zh[np.arange(len(o)), k]
            lo = zl.max(1)
            ok = okv & (lo <= hi) & np.isfinite(hi) & np.isfinite(lo)
            if ok.any():
                out.append((o[ok], (i * ny + j)[ok], lo[ok], hi[ok], np.abs(az[np.arange(len(o)), k])[ok]))
        return tuple(np.concatenate(c) for c in zip(*out)) if out else _empty5()


class BrushSet:
    """Convex brushes bucketed by side count (less padding), planes padded once."""

    BUCKETS = ((0, 8), (8, 12), (12, 18), (18, 26), (26, 40), (40, 10_000))

    def __init__(self, groups, side_n, side_d, mins, maxs, half: float):
        sizes = np.array([len(g) for g in groups], np.int64)
        self.half = half
        self.buckets = []
        for lo_s, hi_s in self.BUCKETS:
            sel = np.nonzero((sizes > lo_s) & (sizes <= hi_s))[0]
            if not len(sel):
                continue
            P = int(sizes[sel].max())
            n = np.zeros((len(sel), P, 3))
            d = np.ones((len(sel), P))
            for k, bi in enumerate(sel):
                g = groups[bi]
                n[k, :len(g)] = side_n[g]
                d[k, :len(g)] = side_d[g]
            self.buckets.append((sel, n, d, mins[sel], maxs[sel]))

    def intervals(self, grid, i_lo=0, i_hi=None):
        """(brush, col, lo, hi, nz) on the column lines i_lo <= ix < i_hi."""
        x0, _, nx, _, cs = grid
        i_hi = nx if i_hi is None else i_hi
        xa, xb = x0 + i_lo * cs - self.half, x0 + i_hi * cs + self.half
        res = []
        for sel, n, d, mn, mx in self.buckets:
            k = np.nonzero((mx[:, 0] >= xa) & (mn[:, 0] <= xb))[0]
            if not len(k):
                continue
            b, c, lo, hi, nz = brush_intervals(n[k], d[k], mn[k], mx[k], grid, self.half, i_lo, i_hi)
            res.append((sel[k[b]], c, lo, hi, nz))
        return tuple(np.concatenate(c) for c in zip(*res)) if res else _empty5()


def slab_ranges(nx: int, slab: int = SLAB) -> Iterator[tuple[int, int]]:
    for s in range(0, nx, slab):
        yield s, min(s + slab, nx)


# ------------------------------------------------------------------------------------------------
# the grid

@dataclass
class NavGrid:
    name: str
    x0: float
    y0: float
    nx: int
    ny: int
    # nodes, sorted by column, then z
    col: np.ndarray = None       # int64 column index ix * ny + iy
    z: np.ndarray = None         # float32 feet height
    head: np.ndarray = None      # float32 free height above the feet (inf: open sky)
    nz: np.ndarray = None        # float32 floor normal z
    tag: np.ndarray = None       # uint8 what the floor is (T_*)
    flags: np.ndarray = None     # uint16 F_*
    door: np.ndarray = None      # int32 door entity blocking this spot when closed, -1
    hurt: np.ndarray = None      # int32 hurt volume (index into hurt_vols), -1
    water_z: np.ndarray = None   # float32 water surface above the node (nan: none)
    colstart: np.ndarray = None  # int64 (nx*ny + 1) first node of each column
    nbr: np.ndarray = None       # int32 (N, 8) walk neighbour per direction, -1
    nbk: np.ndarray = None       # uint8 (N, 8) K_WALK / K_CROUCH / K_SWIM
    links: dict = None           # src, dst (int32), kind (uint8), cost (float32), info (int32)
    wall_dist: np.ndarray = None # uint8 cells to the nearest wall (capped)
    spawns: np.ndarray = None    # int64 nodes at the player spawns
    hurt_vols: list = field(default_factory=list)
    doors: dict = field(default_factory=dict)
    ladders: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return len(self.z)

    def ij(self, nodes=None):
        c = self.col if nodes is None else self.col[nodes]
        return c // self.ny, c % self.ny

    def xyz(self, nodes=None) -> np.ndarray:
        i, j = self.ij(nodes)
        z = self.z if nodes is None else self.z[nodes]
        return np.stack([self.x0 + (i + 0.5) * CS, self.y0 + (j + 0.5) * CS, z], -1)

    def nodes_in_box(self, mins, maxs) -> np.ndarray:
        """Nodes whose column centre and feet z lie in the box."""
        i0 = max(int(math.ceil((mins[0] - self.x0) / CS - 0.5)), 0)
        i1 = min(int(math.floor((maxs[0] - self.x0) / CS - 0.5)), self.nx - 1)
        j0 = max(int(math.ceil((mins[1] - self.y0) / CS - 0.5)), 0)
        j1 = min(int(math.floor((maxs[1] - self.y0) / CS - 0.5)), self.ny - 1)
        if i1 < i0 or j1 < j0:
            return np.zeros(0, np.int64)
        ii = np.arange(i0, i1 + 1)
        s = self.colstart[ii * self.ny + j0]
        e = self.colstart[ii * self.ny + j1 + 1]
        cnt = e - s
        idx = np.repeat(s - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
        zz = self.z[idx]
        return idx[(zz >= mins[2]) & (zz <= maxs[2])]

    def column_of(self, x, y):
        i = np.floor((np.asarray(x) - self.x0) / CS).astype(np.int64)
        j = np.floor((np.asarray(y) - self.y0) / CS).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.where(ok, i * self.ny + j, -1)


def _merge_floors(col, lo, hi, nz, tag, h_ext):
    """Union of [lo - h_ext, hi] per column. Per group: col, top, nz and tag of the top, head
    (free height above the top up to the next group's raw lo, inf at the top) and raw lo."""
    if not len(col):
        z = np.zeros(0)
        return z.astype(np.int64), z, z, z.astype(np.uint8), z, z
    BIG = 1 << 17
    key = col * BIG + (lo - h_ext)
    order = np.argsort(key, kind="stable")
    col, lo, hi, nz, tag = col[order], lo[order], hi[order], nz[order], tag[order]
    run = np.maximum.accumulate(col * BIG + hi)
    start = np.ones(len(col), bool)
    start[1:] = (col[1:] != col[:-1]) | (col[1:] * BIG + lo[1:] - h_ext > run[:-1])
    gid = np.cumsum(start) - 1
    o2 = np.lexsort((hi, gid))
    gi = o2[np.r_[np.nonzero(np.diff(gid[o2]))[0], len(gid) - 1]]
    gcol, gtop, gnz, gtag = col[gi], hi[gi], nz[gi], tag[gi]
    glo = np.minimum.reduceat(lo, np.nonzero(start)[0])
    head = np.full(len(gcol), np.inf)
    same = gcol[1:] == gcol[:-1]
    head[:-1][same] = glo[1:][same] - gtop[:-1][same]
    return gcol, gtop, gnz, gtag, head, glo


def _volume_hits(planes, P, margin_xy=0.0, height=H_STAND):
    """Does the player box at feet points P (n, 3), grown by margin_xy, overlap the convex
    volume (planes (k, 4))?"""
    n, d = planes[:, :3], planes[:, 3]
    mn = np.array([-HALF - margin_xy, -HALF - margin_xy, 0.0])
    mx = np.array([HALF + margin_xy, HALF + margin_xy, height])
    off = np.where(n > 0, n * mn, n * mx).sum(1)
    return ((P @ n.T - (d - off)) < 0).all(1)


def _point_in(planes, P):
    return ((P @ planes[:, :3].T - planes[:, 3]) <= 0).all(1)


def _surface_z(planes, P):
    """Top of a convex volume on the vertical lines through P (n, 3)."""
    n, d = planes[:, :3], planes[:, 3]
    up = n[:, 2] > 1e-6
    if not up.any():
        return np.full(len(P), np.nan)
    return ((d[up] - P[:, :2] @ n[up, :2].T) / n[up, 2]).min(1)


def _swept_hits_hazard(G: NavGrid, x0, y0, x1, y1, zlo, zhi) -> np.ndarray:
    """Does the player box swept over the xy segment (x0, y0)-(x1, y1) and the feet heights
    [zlo, zhi] touch an active lethal hurt volume? (a kill zone above a pool, a lava layer)"""
    out = np.zeros(len(x0), bool)
    if not len(x0):
        return out
    bx0, bx1 = np.minimum(x0, x1) - HALF, np.maximum(x0, x1) + HALF
    by0, by1 = np.minimum(y0, y1) - HALF, np.maximum(y0, y1) + HALF
    top = zhi + H_STAND
    for hv in G.hurt_vols:
        if not hv["active"] or hv["dps"] < LETHAL_DPS:
            continue
        mn, mx = hv["mins"], hv["maxs"]
        c = (bx1 >= mn[0]) & (bx0 <= mx[0]) & (by1 >= mn[1]) & (by0 <= mx[1]) & (top >= mn[2]) & (zlo <= mx[2])
        if not c.any():
            continue
        k = np.nonzero(c)[0]
        n, d = hv["planes"][:, :3], hv["planes"][:, 3]
        lo = np.stack([bx0[k], by0[k], zlo[k]], 1)
        hi = np.stack([bx1[k], by1[k], top[k]], 1)
        mins = np.minimum(lo[:, None, :] * n[None], hi[:, None, :] * n[None]).sum(2)
        out[k[(mins < d[None]).all(1)]] = True
    return out


def hurt_info(e: B.Ent) -> tuple[float, bool, bool]:
    """(damage per second, active at start, hurts players) of a trigger_hurt."""
    sf = int(e.num("spawnflags"))
    return (e.num("damage", 10.0), not int(e.num("StartDisabled", e.num("startdisabled", 0))),
            bool(sf & (1 | 64 | 512)))


def is_door_like(g: B.MapGeometry, ei: int) -> str | None:
    """'door' for doors that swing or slide sideways (walked through when open), 'mover' for
    lifts, platforms and trap doors (kept as floors), None otherwise."""
    e = g.bsp.entities[ei]
    cls = e.get("classname", "")
    if cls not in B.DOOR_CLASSES:
        return None
    mo = g.door_motion(ei)
    if mo is None:
        return "mover"
    bb = g.model_bounds(ei) if cls != "prop_door_rotating" else None
    tall = True if bb is None else (bb[1][2] - bb[0][2]) >= 40
    if mo["kind"] == "slide":
        t = mo["translation"]
        horiz = abs(t[2]) < 0.3 * (np.linalg.norm(t) + 1e-9)
        return "door" if horiz and tall else "mover"
    return "door" if abs(mo["axis"][2]) > 0.9 and tall else "mover"


OPEN_INPUTS = {"open", "toggle", "unlock", "setposition", "setanimation"}


def door_drivers(g: B.MapGeometry) -> dict:
    """targetname (lower case) -> [(entity, class, output, input)] of the outputs aimed at it."""
    out: dict = {}
    for j, x in enumerate(g.bsp.entities):
        for o in x.outputs():
            out.setdefault(o[1].lower(), []).append((j, x.get("classname", ""), o[0], o[2].lower()))
    return out


PASSABLE_DOORS = ("use", "touch", "auto")


def door_usable(g: B.MapGeometry, ei: int, drivers: dict) -> str:
    """How a player opens a door: 'use' (E on it), 'touch' (walk into it), 'auto' (an unfiltered
    trigger_multiple/once opens it as you come near), 'button' (a func_button elsewhere) or
    'locked'. Only what a player can see: doors behind traitor buttons, role checks or filtered
    triggers count as locked."""
    e = g.bsp.entities[ei]
    cls = e.get("classname", "")
    sf = int(e.num("spawnflags"))
    if cls == "prop_door_rotating":
        if not (sf & 32768 or sf & 2048):          # ignore use, locked
            return "use"
    elif cls != "func_movelinear" and not sf & 2048:
        if sf & 256:
            return "use"
        if sf & 1024:
            return "touch"
    nm = e.get("targetname", "").lower()
    openers = [(g.bsp.entities[j], c) for j, c, _out, inp in (drivers.get(nm, []) if nm else [])
               if inp in OPEN_INPUTS]
    kinds = {c for _, c in openers}
    if kinds & {"ttt_traitor_button", "ttt_logic_role", "ttt_traitor_check"}:
        return "locked"
    if any(c in ("trigger_multiple", "trigger_once") and not x.get("filtername") for x, c in openers):
        return "auto"
    if kinds & {"func_button", "func_rot_button", "momentary_rot_button"}:
        return "button"
    return "locked"


def build(g: B.MapGeometry, progress=None, stood=()) -> NavGrid:
    """The walkable grid of a map. progress(fraction) is called during the slow stages. `stood`:
    places (feet) the body has stood on; the floor there is in the grid whatever else says."""
    T0 = time.perf_counter()
    tm: dict[str, float] = {}
    b = g.bsp
    ents = b.entities
    report = progress or (lambda f: None)

    # ---- extent: leaves of the playable BSP areas (drops the 3D skybox)
    pa = np.array(sorted(g.playable_areas()))
    lf = b.leafs
    ok = np.isin(lf["areaflags"] & 0x1FF, pa) & ((lf["contents"] & B.C.SOLID) == 0)
    if not ok.any():
        raise ValueError(f"{g.name}: no playable leaves")
    mn = lf["mins"][ok].min(0).astype(np.float64) - 32
    mx = lf["maxs"][ok].max(0).astype(np.float64) + 32
    x0, y0 = math.floor(mn[0] / CS) * CS, math.floor(mn[1] / CS) * CS
    nx, ny = int(math.ceil((mx[0] - x0) / CS)), int(math.ceil((mx[1] - y0) / CS))
    grid = (x0, y0, nx, ny, CS)
    G = NavGrid(g.name, x0, y0, nx, ny)

    # ---- doors (walked through when open) and movers (floors)
    door_kind = {ei: k for ei in range(len(ents)) if (k := is_door_like(g, ei))}
    drv = door_drivers(g)
    doors = {ei: door_usable(g, ei, drv) for ei, k in door_kind.items() if k == "door"}
    door_ents = np.array(sorted(doors) or [-2])
    mover_ents = np.array(sorted(ei for ei, k in door_kind.items() if k == "mover") or [-2])

    # ---- obstacles: player-solid brushes and triangles
    t = time.perf_counter()
    cont = b.brushes["contents"].astype(np.int64)
    bent_solid: dict[int, bool] = {}
    sel_b, ent_b = [], []
    for bi in range(len(b.brushes)):
        mi = int(g.brush_owner[bi])
        if (not cont[bi] & B.MASK_PLAYERSOLID or mi < 0 or g.brush_has_disp[bi]
                or not np.isfinite(g.brush_mins[bi]).all()):
            continue
        ei = -1
        if mi > 0:
            ei = g.model_ent.get(mi, -1)
            if ei < 0:
                continue
            if mi not in bent_solid:
                bent_solid[mi] = B.brush_entity_solid(ents[ei])
            if not bent_solid[mi]:
                continue
        sel_b.append(bi)
        ent_b.append(ei)
    sel_b = np.array(sel_b, np.int64)
    ent_b = np.array(ent_b, np.int64)
    brushes = BrushSet([g.brush_groups_all[bi] for bi in sel_b], g.side_n, g.side_d,
                       g.brush_mins[sel_b], g.brush_maxs[sel_b], HALF)
    btag_all = np.where(ent_b >= 0, T_BRUSHENT, T_WORLD).astype(np.uint8)
    btag_all[np.isin(ent_b, mover_ents)] = T_MOVER
    bdoor_all = np.isin(ent_b, door_ents)

    ti = np.nonzero(g.solid & np.isin(g.src, (B.SRC_DISP, B.SRC_PROP, B.SRC_DYNPROP)))[0]
    tris = TriangleSet(g.V[g.F[ti]].astype(np.float64), HALF)
    tsrc = g.src[ti]
    ttag_all = np.select([tsrc == B.SRC_DISP, tsrc == B.SRC_PROP], [T_DISP, T_PROP], T_DYNPROP).astype(np.uint8)
    tent_all = np.where(tsrc == B.SRC_DYNPROP, g.owner[ti], -1)
    tdoor_all = np.isin(tent_all, door_ents)
    tm["prepare"] = time.perf_counter() - t

    # ---- intervals and floors, one slab of columns at a time
    t = time.perf_counter()
    floors, door_iv = [], []
    n_iv = 0
    slabs = list(slab_ranges(nx))
    for k, (i_lo, i_hi) in enumerate(slabs):
        bo, bc, blo, bhi, bnz = brushes.intervals(grid, i_lo, i_hi)
        to, tc, tlo, thi, tnz = tris.intervals(grid, i_lo, i_hi)
        bd, td = bdoor_all[bo], tdoor_all[to]
        door_iv.append((np.concatenate([bc[bd], tc[td]]), np.concatenate([blo[bd], tlo[td]]),
                        np.concatenate([bhi[bd], thi[td]]), np.concatenate([ent_b[bo[bd]], tent_all[to[td]]])))
        kb, kt = ~bd, ~td
        n_iv += len(bo) + len(to)
        floors.append(_merge_floors(np.concatenate([bc[kb], tc[kt]]), np.concatenate([blo[kb], tlo[kt]]),
                                    np.concatenate([bhi[kb], thi[kt]]), np.concatenate([bnz[kb], tnz[kt]]),
                                    np.concatenate([btag_all[bo[kb]], ttag_all[to[kt]]]), H_DUCK))
        report(0.6 * (k + 1) / len(slabs))
    del brushes, tris
    gcol, gtop, gnz, gtag, ghead, glo = (np.concatenate(c) for c in zip(*floors))
    del floors
    G.stats["intervals"] = n_iv
    # every blocked group of every column: walls versus open air later
    G_all = (gcol, glo, gtop, np.searchsorted(gcol, np.arange(nx * ny + 1)))
    keep = (gnz >= SLOPE_NZ) & (ghead >= H_DUCK) & (gtop > mn[2] - 64) & (gtop < mx[2])
    # floors in the void (on top of the map's shell) or in the 3D skybox: the BSP leaf just
    # above the floor is solid or in an area no spawn reaches
    k = np.nonzero(keep)[0]
    gi, gj = gcol[k] // ny, gcol[k] % ny
    lf_ = g.leaf_of(np.stack([x0 + (gi + 0.5) * CS, y0 + (gj + 0.5) * CS, gtop[k] + 1.0], 1))
    bad = ((lf["contents"][lf_] & B.C.SOLID) != 0) | ~np.isin(lf["areaflags"][lf_] & 0x1FF, pa)
    keep[k[bad]] = False
    G.stats["void_floors"] = int(bad.sum())
    G.col, G.z, G.nz, G.tag = gcol[keep], gtop[keep].astype(np.float32), gnz[keep].astype(np.float32), gtag[keep]
    G.head = ghead[keep].astype(np.float32)
    N = len(G.col)
    G.colstart = np.searchsorted(G.col, np.arange(nx * ny + 1))
    G.flags = np.zeros(N, np.uint16)
    G.flags[G.head < H_STAND] |= F_CROUCH
    G.flags[G.tag == T_MOVER] |= F_MOVER
    tm["floors"] = time.perf_counter() - t
    P = G.xyz().astype(np.float64)

    # ---- doors: spots a closed door occupies
    t = time.perf_counter()
    G.door = np.full(N, -1, np.int32)
    dcol, dlo, dhi, dent = (np.concatenate(c) for c in zip(*door_iv))
    if len(dcol):
        for k in range(int((G.colstart[dcol + 1] - G.colstart[dcol]).max(initial=0))):
            ni = G.colstart[dcol] + k
            v = ni < G.colstart[dcol + 1]
            ni = np.where(v, ni, 0)
            zz = G.z[ni]
            hit = v & (zz > dlo - H_STAND) & (zz < dhi)
            G.door[ni[hit]] = dent[hit]
        G.flags[G.door >= 0] |= F_DOOR
    G.doors = {int(ei): {"usable": u, "class": ents[ei].get("classname"), "state": "closed"}
               for ei, u in doors.items()}
    for ei, d in G.doors.items():
        sel = G.door == ei
        d["nodes"] = int(sel.sum())
        if sel.any():
            d["center"] = P[sel].mean(0).tolist()
    tm["doors"] = time.perf_counter() - t

    # ---- volumes: hurt, water, teleports
    t = time.perf_counter()
    G.hurt = np.full(N, -1, np.int32)
    G.water_z = np.full(N, np.nan, np.float32)
    names: dict[str, int] = {}
    for ei, e in enumerate(ents):
        if e.get("targetname"):
            names.setdefault(e["targetname"].lower(), ei)
    tele = []
    for v in g.volumes:
        if v.kind not in ("trigger_hurt", "water", "slime", "trigger_teleport"):
            continue
        cand = G.nodes_in_box(v.mins - np.array([HALF + HURT_MARGIN, HALF + HURT_MARGIN, H_STAND]),
                              v.maxs + np.array([HALF + HURT_MARGIN, HALF + HURT_MARGIN, 0]))
        if v.kind == "trigger_hurt":
            e = ents[v.ent]
            dps, active, players = hurt_info(e)
            if not players or dps <= 0:
                continue
            hv = len(G.hurt_vols)
            G.hurt_vols.append({"ent": int(v.ent), "dps": float(dps), "active": active, "name": e.get("targetname", ""),
                                "type": int(e.num("damagetype")), "mins": np.asarray(v.mins, float),
                                "maxs": np.asarray(v.maxs, float), "planes": np.asarray(v.planes, float)})
            if not len(cand):
                continue
            hit = cand[_volume_hits(v.planes, P[cand], HURT_MARGIN if dps >= LETHAL_DPS else 8.0)]
            G.hurt[hit] = hv
            if not active:
                G.flags[hit] |= F_TRAP
            elif dps >= LETHAL_DPS:
                G.flags[hit] |= F_HURT
            else:
                G.flags[hit] |= F_PAIN
        elif v.kind in ("water", "slime"):
            if not len(cand):
                continue
            feet = _point_in(v.planes, P[cand] + (0, 0, 2))
            waist = _point_in(v.planes, P[cand] + (0, 0, 36))
            c2 = cand[feet | waist]
            G.water_z[c2] = np.fmax(G.water_z[c2], _surface_z(v.planes, P[c2]))
            G.flags[cand[feet]] |= F_WADE
            G.flags[cand[waist]] |= F_SWIM
            if v.kind == "slime":
                G.flags[c2] |= F_SLIME
        else:
            e = ents[v.ent]
            if int(e.num("StartDisabled", 0)) or not int(e.num("spawnflags", 1)) & (1 | 64 | 512):
                continue
            dst = names.get(e.get("target", "").lower())
            if dst is None or not len(cand):
                continue
            hit = cand[_volume_hits(v.planes, P[cand], CS + 1.0)]   # portals in wall faces: walk into them
            if len(hit):
                G.flags[hit] |= F_TELE
                tele.append((hit, ents[dst].vec("origin"), v.ent))
    tm["volumes"] = time.perf_counter() - t
    report(0.7)

    # ---- walk edges, and the best drop / crouch-jump per direction where there is no walk
    t = time.perf_counter()
    i, j = G.ij()
    nbr = np.full((N, 8), -1, np.int32)
    nbk = np.zeros((N, 8), np.uint8)
    maxf = int(np.diff(G.colstart).max(initial=1))
    ceil = G.z.astype(np.float64) + G.head
    eff = G.z.astype(np.float64)
    swim = (G.flags & F_SWIM) != 0
    eff[swim] = np.maximum(eff[swim], G.water_z[swim] - 36.0)    # floating height in deep water
    drop_best = np.full((N, 8), -1, np.int32)
    jump_best = np.full((N, 8), -1, np.int32)
    for d, (dx, dy) in enumerate(DIRS):
        ii, jj = i + dx, j + dy
        inb = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny)
        c = np.where(inb, ii * ny + jj, 0)
        s, e_ = G.colstart[c], G.colstart[c + 1]
        best = np.full(N, -1, np.int64)
        bestdz = np.full(N, np.inf)
        dbest = np.full(N, -1, np.int64)
        dz_d = np.full(N, -np.inf)
        jbest = np.full(N, -1, np.int64)
        for k in range(maxf):
            ni = s + k
            v = inb & (ni < e_)
            ni = np.where(v, ni, 0)
            dz = eff[ni] - eff
            room = np.minimum(ceil, ceil[ni]) - np.maximum(eff, eff[ni])
            walk = v & (np.abs(dz) <= STEP + np.where(swim[ni] | swim, 30.0, 0.0)) & (room >= H_DUCK)
            better = walk & (np.abs(dz) < bestdz)
            best[better], bestdz[better] = ni[better], np.abs(dz[better])
            # drop: the highest floor below, with room to move over it at our height
            dv = v & (dz < -STEP) & (ceil[ni] >= G.z + H_STAND) & (dz > dz_d)
            dbest[dv], dz_d[dv] = ni[dv], dz[dv]
            # crouch-jump up a ledge
            jv = v & (dz > STEP) & (dz <= JUMP_UP) & (G.head >= JUMP_TOP) & (G.head[ni] >= H_DUCK) & (jbest < 0)
            jbest[jv] = ni[jv]
        nbr[:, d] = best
        hasb = best >= 0
        bb = np.where(hasb, best, 0)
        room = np.minimum(ceil, ceil[bb]) - np.maximum(G.z, G.z[bb])
        kind = np.where(room >= H_STAND, K_WALK, K_CROUCH)
        nbk[:, d] = np.where(hasb, np.where(swim | swim[bb], K_SWIM, kind), 0)
        drop_best[:, d] = np.where(hasb, -1, dbest)
        jump_best[:, d] = np.where(hasb, -1, jbest)
    # no corner cutting: a diagonal needs both orthogonal steps
    for d, (a, c_) in zip(range(4, 8), ((0, 1), (1, 2), (2, 3), (3, 0))):
        okd = (nbr[:, a] >= 0) & (nbr[:, c_] >= 0)
        nbr[~okd, d] = -1
        nbk[~okd, d] = 0
        drop_best[~okd, d] = -1
        jump_best[~okd, d] = -1
    G.nbr, G.nbk = nbr, nbk
    tm["edges"] = time.perf_counter() - t
    report(0.8)

    # ---- links: drops, jumps, gap jumps, teleports, ladders
    t = time.perf_counter()
    src_l, dst_l, kind_l, cost_l, info_l = [], [], [], [], []

    def add(src, dst, kind, cost, info):
        src_l.append(np.asarray(src, np.int64))
        dst_l.append(np.asarray(dst, np.int64))
        kind_l.append(np.broadcast_to(np.asarray(kind, np.int64), np.shape(src)))
        cost_l.append(np.broadcast_to(np.asarray(cost, np.float64), np.shape(src)))
        info_l.append(np.broadcast_to(np.asarray(info, np.int64), np.shape(src)))

    drop_ok = np.zeros((N, 8), bool)
    for d in range(8):
        a = np.nonzero(drop_best[:, d] >= 0)[0]
        bnode = drop_best[a, d]
        h = G.z[a].astype(np.float64) - G.z[bnode]
        wet = (G.flags[bnode] & F_SWIM) != 0
        dmg = np.where(wet, 0.0, ttt_fall_damage(h))
        okd = ((h <= DROP_MAX) | (wet & (h <= DROP_WATER_MAX))) & ~_swept_hits_hazard(
            G, P[bnode, 0], P[bnode, 1], P[bnode, 0], P[bnode, 1], P[bnode, 2], P[a, 2])
        drop_ok[a[okd], d] = dmg[okd] < 50
        # time to fall plus damage (40 units of walking per HP) plus a little per unit of height
        add(a[okd], bnode[okd], K_DROP, DLEN[d] + 40.0 + dmg[okd] * 40.0 + h[okd] * 0.1, np.round(dmg[okd]))
        a = np.nonzero(jump_best[:, d] >= 0)[0]
        wet_a = (G.flags[a] & F_SWIM) != 0          # out of deep water: the engine's water jump
        add(a, jump_best[a, d], np.where(wet_a, K_SWIM, K_JUMP), DLEN[d] + 120.0, 0)
    gaps = _gap_jumps(G, P, G_all, drop_ok, jump_best)
    if gaps is not None:
        add(*gaps)
    G.stats["gap_jumps"] = 0 if gaps is None else int(len(gaps[0]))

    def nearest_node(p, max_xy=64.0, z_below=96.0, z_above=24.0):
        dxy = np.hypot(P[:, 0] - p[0], P[:, 1] - p[1])
        dz = P[:, 2] - p[2]
        okn = (dxy <= max_xy) & (dz <= z_above) & (dz >= -z_below) & ((G.flags & BLOCKING) == 0)
        return int(np.where(okn, dxy + np.abs(dz) * 0.5, np.inf).argmin()) if okn.any() else -1

    for hit, dest, ei in tele:
        dn = nearest_node(dest)
        if dn >= 0:
            add(hit, np.full(len(hit), dn), K_TELE, 64.0, ei)
    G.stats["teleports"] = len(tele)

    # ladders: brush ladders (CONTENTS_LADDER volumes) and func_useableladder endpoints
    ladders = [("brush", v.mins, v.maxs, v.ent if v.ent >= 0 else v.brush) for v in g.volumes if v.kind == "ladder"]
    for ei, e in g.entities_by_class("func_useableladder"):
        p0, p1 = e.vec("point0"), e.vec("point1")
        ladders.append(("useable", np.minimum(p0, p1) - (8, 8, 0), np.maximum(p0, p1) + (8, 8, 0), ei))
    free = (G.flags & BLOCKING) == 0
    for kind_, lmin, lmax, lid in ladders:
        dxy = np.sqrt(np.maximum(np.maximum(lmin[0] - P[:, 0], P[:, 0] - lmax[0]), 0) ** 2
                      + np.maximum(np.maximum(lmin[1] - P[:, 1], P[:, 1] - lmax[1]), 0) ** 2)
        bot = free & (dxy <= 40) & (P[:, 2] >= lmin[2] - 40) & (P[:, 2] <= lmin[2] + 48)
        top = free & (dxy <= 56) & (P[:, 2] >= lmax[2] - 48) & (P[:, 2] <= lmax[2] + 40)
        if not bot.any() or not top.any():
            continue
        bn = int(np.argmin(np.where(bot, dxy + np.abs(P[:, 2] - lmin[2]) * 0.2, np.inf)))
        # the climb stays in one open space: the free height above the ladder's foot reaches the
        # top floor (rejects tops on the other side of a ceiling)
        top &= G.z[bn] + G.head[bn] >= P[:, 2] + H_DUCK - STEP
        if not top.any():
            continue
        tn = int(np.argmin(np.where(top, dxy + np.abs(P[:, 2] - lmax[2]) * 0.2, np.inf)))
        hgt = float(P[tn, 2] - P[bn, 2])
        if hgt < 40:
            continue
        c = 64.0 + hgt * 220.0 / 200.0 * 1.5          # climbing is slower than walking
        add([bn, tn], [tn, bn], K_LADDER, c, int(lid))
        G.ladders.append({"kind": kind_, "id": int(lid), "bottom": bn, "top": tn,
                          "mins": np.asarray(lmin, float).tolist(), "maxs": np.asarray(lmax, float).tolist()})
    G.stats["ladders"] = len(G.ladders)
    G.links = {"src": np.concatenate(src_l).astype(np.int32), "dst": np.concatenate(dst_l).astype(np.int32),
               "kind": np.concatenate(kind_l).astype(np.uint8), "cost": np.concatenate(cost_l).astype(np.float32),
               "info": np.concatenate(info_l).astype(np.int32)}
    tm["links"] = time.perf_counter() - t

    t = time.perf_counter()
    _ledges_and_walls(G, P, G_all, drop_best, jump_best)
    tm["ledges"] = time.perf_counter() - t
    report(0.9)

    # ---- flood fill from the spawns: walk components, then links between components
    t = time.perf_counter()
    seeds = [n for n in (nearest_node(p, 48, 64, 32) for p in g.spawn_points()) if n >= 0]
    G.spawns = np.array(seeds, np.int64)
    # where the body has stood is reachable, whatever the doors and lifts on the way there look like
    seeds += [n for n in (nearest_node(p, 48, 64, 32) for p in stood) if n >= 0]
    # rooms behind doors a player can't open (button, traitor, locked) stay out of the mesh
    shut = np.array([ei for ei, d in G.doors.items() if d["usable"] not in PASSABLE_DOORS] or [-2])
    okn = ((G.flags & BLOCKING) == 0) & ~np.isin(G.door, shut)
    comp = components(nbr, okn)
    ls, ld = G.links["src"], G.links["dst"]
    lok = okn[ls] & okn[ld]
    out: dict[int, set] = {}
    for a, b_ in zip(comp[ls[lok]].tolist(), comp[ld[lok]].tolist()):
        if a != b_:
            out.setdefault(a, set()).add(b_)
    reached = set(comp[np.array(seeds, np.int64)].tolist()) if seeds else set()
    todo = list(reached)
    while todo:
        for c1 in out.get(todo.pop(), ()):
            if c1 not in reached:
                reached.add(c1)
                todo.append(c1)
    reach = okn & np.isin(comp, np.array(sorted(reached), np.int64))
    G.stats["reach_before_compact"] = int(reach.sum())
    _compact(G, reach)
    tm["flood"] = time.perf_counter() - t
    tm["total"] = time.perf_counter() - T0
    G.timings = tm
    G.stats.update(nodes=G.N, columns=nx * ny, extent=[mn.tolist(), mx.tolist()], doors=len(G.doors),
                   hurt_volumes=len(G.hurt_vols), links=int(len(G.links["src"])))
    log.info("%s: grid %dx%d, %.2fM intervals, %d nodes, %d links, %.1f s", g.name, nx, ny, n_iv / 1e6, G.N,
             len(G.links["src"]), tm["total"])
    report(1.0)
    return G


def _column_free(G_all, cols, z, valid) -> np.ndarray:
    """Does the standing box fit at feet height z in each column (blocked groups only)?"""
    acol, alo, atop, astart = G_all
    cols = np.where(valid, cols, 0)
    blocked = np.zeros(len(cols), bool)
    for k in range(int((astart[cols + 1] - astart[cols]).max(initial=0))):
        gi = astart[cols] + k
        v = valid & (gi < astart[cols + 1])
        gi = np.where(v, gi, 0)
        blocked |= v & (alo[gi] - H_STAND < z) & (atop[gi] > z)
    return valid & ~blocked


def _has_floor(G: NavGrid, cols, zlo, zhi, valid) -> np.ndarray:
    """Is there a node with zlo <= z <= zhi in each column?"""
    cols = np.where(valid, cols, 0)
    s, e = G.colstart[cols], G.colstart[cols + 1]
    out = np.zeros(len(cols), bool)
    for m in range(int((e - s)[valid].max(initial=0))):
        v = valid & (s + m < e)
        zz = G.z[np.where(v, s + m, 0)]
        out |= v & (zz >= zlo) & (zz <= zhi)
    return out


def _gap_jumps(G: NavGrid, P, G_all, drop_ok, jump_best):
    """Horizontal jumps over gaps with no safe way down (pits, the void, gaps in bridges): from
    one cell before an edge, over open air, to a floor up to GAP_CROUCH away that is at most a
    step higher or GAP_DOWN lower. Plain jumps up to GAP_PLAIN; beyond that crouched (info 1).
    Returns (src, dst, kind, cost, info) or None."""
    i, j = G.ij()
    nbr = G.nbr
    out = []
    kmax = int(GAP_CROUCH // CS)
    for d, (dx, dy) in enumerate(DIRS):
        back = OPPOSITE[d]
        # at an edge in direction d, with no safe drop or ledge there and a run-up behind
        edge = (nbr[:, d] < 0) & ~drop_ok[:, d] & (jump_best[:, d] < 0) & ((G.flags & (F_HURT | F_SWIM)) == 0)
        edge &= nbr[:, back] >= 0
        edge &= np.where(nbr[:, back] >= 0, nbr[np.maximum(nbr[:, back], 0), back] >= 0, False)
        cand = np.nonzero(edge)[0]
        if not len(cand):
            continue
        z0 = G.z[cand].astype(np.float64)
        alive = np.ones(len(cand), bool)
        found = np.full(len(cand), -1, np.int64)
        found_k = np.zeros(len(cand), np.int64)
        for k in range(1, kmax + 1):
            if (k + 1) * DLEN[d] > GAP_CROUCH:
                break
            ii, jj = i[cand] + dx * k, j[cand] + dy * k
            inb = (ii >= 0) & (ii < G.nx) & (jj >= 0) & (jj < G.ny)
            c = np.where(inb, ii * G.ny + jj, 0)
            look = alive & inb & (found < 0)
            if k >= 2:
                # a landing floor in this column: highest node in [z0 - GAP_DOWN, z0 + STEP]
                # with head room for the arc
                s, e = G.colstart[c], G.colstart[c + 1]
                best = np.full(len(cand), -1, np.int64)
                for m in range(int((e - s)[look].max(initial=0))):
                    ni = np.where(look & (s + m < e), s + m, 0)
                    v = look & (s + m < e)
                    zz = G.z[ni].astype(np.float64)
                    v &= (zz >= z0 - GAP_DOWN) & (zz <= z0 + STEP) & (G.head[ni] >= H_DUCK)
                    v &= zz + G.head[ni] >= z0 + JUMP_APEX + H_STAND
                    v &= (G.flags[ni] & F_HURT) == 0
                    best = np.where(v, ni, best)
                hit = best >= 0
                found[hit] = best[hit]
                found_k[hit] = k
            # the flight passes this column: free at take-off height and at the apex, and no floor
            # near our height (else it is walked or dropped, not jumped)
            pending = look & (found < 0)
            free = _column_free(G_all, c, z0 + 1.0, pending) & _column_free(G_all, c, z0 + JUMP_APEX, pending)
            free &= ~_has_floor(G, c, z0 - GAP_DOWN - CS, z0 + STEP, pending)
            alive &= ~pending | free
        ok = found >= 0
        if not ok.any():
            continue
        a = nbr[cand[ok], back].astype(np.int64)          # take off one cell before the edge
        dst = found[ok]
        dist = (found_k[ok] + 1) * DLEN[d]
        hz = _swept_hits_hazard(G, P[a, 0], P[a, 1], P[dst, 0], P[dst, 1],
                                np.minimum(P[a, 2], P[dst, 2]), P[a, 2] + JUMP_APEX)
        keep = ~hz
        crouch = dist > GAP_PLAIN
        out.append((a[keep], dst[keep], dist[keep] + 150.0 + crouch[keep] * 60.0, crouch[keep].astype(np.int64)))
    if not out:
        return None
    src = np.concatenate([o[0] for o in out])
    dst = np.concatenate([o[1] for o in out])
    cost = np.concatenate([o[2] for o in out])
    info = np.concatenate([o[3] for o in out])
    return src, dst, np.full(len(src), K_GAP), cost, info


def _ledges_and_walls(G: NavGrid, P, G_all, drop_best, jump_best) -> None:
    """Ledge erosion next to lethal drops, hazards and the void; wall distance; the wall ring."""
    N = G.N
    i, j = G.ij()
    nbr = G.nbr
    lethal_side = np.zeros(N, bool)
    blocked = (G.flags & F_HURT) != 0
    za = G.z.astype(np.float64)
    for d in range(4):
        nb_ = nbr[:, d]
        no_walk = nb_ < 0
        dn = drop_best[:, d]
        hasdrop = dn >= 0
        dd = np.where(hasdrop, dn, 0)
        wet = (G.flags[dd] & F_SWIM) != 0
        bad_drop = hasdrop & ~wet & ((ttt_fall_damage(G.z - G.z[dd]) >= 50) | blocked[dd])
        # open air with nothing below to land on: the standing box fits in the neighbour column
        # at our height and that column has no floor below us
        void = no_walk & ~hasdrop & (jump_best[:, d] < 0)
        ii, jj = i + DIRS[d, 0], j + DIRS[d, 1]
        inb = (ii >= 0) & (ii < G.nx) & (jj >= 0) & (jj < G.ny)
        cc = np.where(inb, ii * G.ny + jj, 0)
        void &= _column_free(G_all, cc, za + 1.0, inb)
        lethal_side |= (no_walk & bad_drop) | void | (~no_walk & blocked[np.where(no_walk, 0, nb_)])
    # spread: erode LEDGE_ERODE cells, cost LEDGE_COST_CELLS cells
    dist = np.where(lethal_side | blocked, 0, 255).astype(np.int32)
    for _ in range(LEDGE_COST_CELLS):
        nd = dist.copy()
        for d in range(8):
            v = nbr[:, d] >= 0
            nd[v] = np.minimum(nd[v], dist[nbr[v, d]] + 1)
        dist = nd
    # ladder ends and gap take-offs sit at edges: keep them (they are the way on)
    keep_end = np.zeros(N, bool)
    lk = np.isin(G.links["kind"], (K_LADDER, K_GAP))
    keep_end[G.links["src"][lk]] = True
    keep_end[G.links["dst"][lk]] = True
    G.flags[(dist < LEDGE_ERODE) & lethal_side & ~keep_end] |= F_EDGE
    G.flags[(dist <= LEDGE_COST_CELLS) & ((G.flags & (F_EDGE | F_HURT)) == 0)] |= F_LEDGE
    # walls: distance to a node with a missing 4-neighbour that is not a drop
    wall = np.zeros(N, bool)
    for d in range(4):
        wall |= (nbr[:, d] < 0) & (drop_best[:, d] < 0)
    wd = np.where(wall, 0, 255).astype(np.int32)
    for _ in range(6):
        nd = wd.copy()
        for d in range(4):
            v = nbr[:, d] >= 0
            nd[v] = np.minimum(nd[v], wd[nbr[v, d]] + 1)
        wd = nd
    G.wall_dist = np.minimum(wd, 255).astype(np.uint8)
    # the ring touching a wall is left out of the planner (paths keep a cell from walls), except
    # in passages too narrow to keep two cells free (doorways, thin bridges)
    narrow = passage_width_below(nbr, NARROW_CELLS, 4)
    G.flags[(G.wall_dist < WALL_COST_CELLS) & ~narrow] |= F_WALL


def passage_width_below(nbr: np.ndarray, cells: int, reach: int) -> np.ndarray:
    """Nodes in a passage at most `cells` wide along x or y, counting up to `reach` walk steps
    each way."""
    N = len(nbr)
    width = []
    for a_, b_ in ((0, 2), (1, 3)):
        run_total = np.ones(N, np.int32)
        for d in (a_, b_):
            cur = np.arange(N)
            alive = np.ones(N, bool)
            for _ in range(reach):
                nxt = nbr[cur, d]
                alive &= nxt >= 0
                run_total += alive
                cur = np.where(alive, nxt, cur)
        width.append(run_total)
    return (width[0] <= cells) | (width[1] <= cells)


def components(nbr: np.ndarray, ok: np.ndarray, label: np.ndarray | None = None) -> np.ndarray:
    """Connected components of the walk graph over nodes where ok (hook and compress); with
    `label`, only edges between nodes of the same label count."""
    N = len(nbr)
    u = np.repeat(np.arange(N, dtype=np.int32), nbr.shape[1])
    v = nbr.ravel()
    e = v >= 0
    e[e] = ok[u[e]] & ok[v[e]]
    if label is not None:
        e[e] = label[u[e]] == label[v[e]]
    u, v = u[e], v[e]
    lab = np.arange(N, dtype=np.int32)
    while True:
        lu, lv = lab[u], lab[v]
        if (lu == lv).all():
            break
        np.minimum.at(lab, np.maximum(lu, lv), np.minimum(lu, lv))
        while True:
            nl = lab[lab]
            if (nl == lab).all():
                break
            lab = nl
    return lab


def _compact(G: NavGrid, keep: np.ndarray) -> None:
    """Drop nodes not in `keep`, remapping every index."""
    n_old = G.N
    remap = np.full(n_old + 1, -1, np.int64)        # remap[n_old] = -1: the "no neighbour" slot
    idx = np.nonzero(keep)[0]
    remap[idx] = np.arange(len(idx))
    for a in ("col", "z", "head", "nz", "tag", "flags", "door", "hurt", "water_z", "wall_dist"):
        setattr(G, a, getattr(G, a)[idx])
    G.nbr = remap[np.where(G.nbr[idx] >= 0, G.nbr[idx], n_old)].astype(np.int32)
    G.nbk = np.where(G.nbr >= 0, G.nbk[idx], 0).astype(np.uint8)
    ls, ld = remap[G.links["src"]], remap[G.links["dst"]]
    okl = (ls >= 0) & (ld >= 0)
    G.links = {k: v[okl] for k, v in G.links.items()}
    G.links["src"], G.links["dst"] = ls[okl].astype(np.int32), ld[okl].astype(np.int32)
    G.spawns = remap[G.spawns]
    G.spawns = G.spawns[G.spawns >= 0]
    for lad in G.ladders:
        lad["bottom"], lad["top"] = int(remap[lad["bottom"]]), int(remap[lad["top"]])
    G.ladders = [lad for lad in G.ladders if lad["bottom"] >= 0 and lad["top"] >= 0]
    for ei, d in G.doors.items():
        d["nodes"] = int((G.door == ei).sum())
    G.colstart = np.searchsorted(G.col, np.arange(G.nx * G.ny + 1))
