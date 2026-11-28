"""Batched line of sight on an 8-unit bit voxel grid of what stops sight and bullets.

Exposure to a shooter needs thousands of sight lines per update, far too many for exact ray
casts (0.2 ms each). Every 8x8x8 cell holding solid, opaque geometry (solid world and entity
brushes that aren't glass, grates or clips; displacements unless no-ray; solid props) is set,
built from the same exact column intervals as the nav grid and packed to bits (4-64 MB).

A sight line is clear when no sample along it (every 4-8 units, the last 16 units at each end
skipped) falls in a set voxel. A partly filled voxel counts as full, so "exposed" errs towards
"hidden" by at most a voxel; MapGeometry.raycast is the exact single-ray check. Lines are
marched in blocks and dropped once blocked, so indoor batches stop early.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import bsp as B
from . import navgrid as NG

VS = 8.0


class VisGrid:
    def __init__(self, x0: float, y0: float, nx: int, ny: int, z0: float, nz: int, bits: np.ndarray | None = None):
        self.x0, self.y0, self.nx, self.ny = x0, y0, nx, ny
        self.z0, self.nz = z0, nz
        self.nzb = (nz + 7) // 8
        self.bits = bits if bits is not None else np.zeros(nx * ny * self.nzb, np.uint8)
        self.build_time = 0.0

    @classmethod
    def build(cls, g: B.MapGeometry, G: NG.NavGrid) -> VisGrid:
        t = time.perf_counter()
        zmin, zmax = G.stats["extent"][0][2], G.stats["extent"][1][2]
        z0 = math.floor(zmin / VS) * VS
        self = cls(G.x0, G.y0, G.nx, G.ny, z0, int(math.ceil((zmax + 128 - z0) / VS)))
        grid = (G.x0, G.y0, G.nx, G.ny, VS)
        b = g.bsp
        cont = b.brushes["contents"].astype(np.int64)
        sel = []
        for bi in range(len(b.brushes)):
            ct = cont[bi]
            if (not ct & (B.C.SOLID | B.C.MOVEABLE) or ct & B.SEE_THROUGH or g.brush_owner[bi] < 0
                    or g.brush_has_disp[bi] or not np.isfinite(g.brush_mins[bi]).all()):
                continue
            mi = int(g.brush_owner[bi])
            if mi > 0:
                ei = g.model_ent.get(mi, -1)
                if ei < 0 or not B.brush_entity_solid(b.entities[ei]):
                    continue
            sel.append(bi)
        sel = np.array(sel, np.int64)
        brushes = NG.BrushSet([g.brush_groups_all[bi] for bi in sel], g.side_n, g.side_d,
                              g.brush_mins[sel], g.brush_maxs[sel], VS / 2)
        shot = g.shot_mask() & np.isin(g.src, (B.SRC_DISP, B.SRC_PROP, B.SRC_DYNPROP))
        tris = NG.TriangleSet(g.V[g.F[np.nonzero(shot)[0]]].astype(np.float64), VS / 2)
        for i_lo, i_hi in NG.slab_ranges(self.nx):
            _, bc, blo, bhi, _ = brushes.intervals(grid, i_lo, i_hi)
            _, tc, tlo, thi, _ = tris.intervals(grid, i_lo, i_hi)
            self._fill(np.concatenate([bc, tc]), np.concatenate([blo, tlo]), np.concatenate([bhi, thi]),
                       i_lo * self.ny, i_hi * self.ny)
        self.build_time = time.perf_counter() - t
        return self

    def _fill(self, col, lo, hi, c0, c1) -> None:
        """Set the voxel runs [lo, hi] of columns c0 <= col < c1, with a difference array over
        chunks of columns small enough to keep the temporaries near 16 MB."""
        ok = (hi >= self.z0) & (lo <= self.z0 + self.nz * VS)
        col, lo, hi = col[ok], lo[ok], hi[ok]
        k0 = np.clip(np.floor((lo - self.z0) / VS), 0, self.nz - 1).astype(np.int64)
        k1 = np.clip(np.floor((hi - self.z0) / VS), 0, self.nz - 1).astype(np.int64)
        order = np.argsort(col, kind="stable")
        col, k0, k1 = col[order], k0[order], k1[order]
        step = max(1, (4 << 20) // (self.nz + 1))
        for a in range(c0, c1, step):
            b = min(a + step, c1)
            s, e = np.searchsorted(col, [a, b])
            if s == e:
                continue
            diff = np.zeros((b - a, self.nz + 1), np.int32)
            np.add.at(diff, (col[s:e] - a, k0[s:e]), 1)
            np.add.at(diff, (col[s:e] - a, k1[s:e] + 1), -1)
            pad = np.zeros((b - a, self.nzb * 8), bool)
            pad[:, :self.nz] = np.cumsum(diff[:, :self.nz], axis=1) > 0
            self.bits[a * self.nzb:b * self.nzb] = np.packbits(pad, axis=1, bitorder="little").ravel()

    @property
    def nbytes(self) -> int:
        return self.bits.nbytes

    def solid(self, P: np.ndarray) -> np.ndarray:
        """Is each point (..., 3) inside a set voxel? Points outside the grid count as open."""
        P = np.asarray(P, np.float64)
        i = np.floor((P[..., 0] - self.x0) / VS).astype(np.int64)
        j = np.floor((P[..., 1] - self.y0) / VS).astype(np.int64)
        k = np.floor((P[..., 2] - self.z0) / VS).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny) & (k >= 0) & (k < self.nz)
        c = np.where(ok, i * self.ny + j, 0)
        kk = np.where(ok, k, 0)
        byte = self.bits[c * self.nzb + (kk >> 3)]
        return ok & (((byte >> (kk & 7)) & 1) != 0)

    def los(self, src, dst, skip: float = 16.0, step: float = 4.0, block: int = 32) -> np.ndarray:
        """Clear sight from src (3,) to each dst (n, 3)? Lines are marched `block` samples at a
        time and dropped once blocked."""
        src = np.asarray(src, np.float64)
        dst = np.atleast_2d(np.asarray(dst, np.float64))
        d = dst - src
        ln = np.linalg.norm(d, axis=1)
        n = np.maximum(((ln - 2 * skip) / step).astype(np.int64), 0)
        out = np.ones(len(dst), bool)
        live = np.nonzero(n > 0)[0]
        unit = d / np.maximum(ln, 1e-6)[:, None]
        k0 = 0
        while len(live):
            ks = k0 + np.arange(block)
            t = skip + step * ks                                       # (block,)
            Pm = src + unit[live, None, :] * t[None, :, None]           # (m, block, 3)
            hit = (self.solid(Pm) & (ks[None, :] < n[live, None])).any(1)
            out[live[hit]] = False
            k0 += block
            live = live[~hit & (n[live] > k0)]
        return out
