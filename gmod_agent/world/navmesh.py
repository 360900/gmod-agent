"""Path planner over a NavGrid: rectangles (areas), portals, links, A* and a funnel.

Grid A* over ~300k nodes is too slow for replanning at 30 Hz, so nodes are grouped into greedy
rectangles inside 512-unit tiles. Every node of an area has the same class (crouch, water,
ledge, door, ...) and all neighbouring nodes inside it are walk-connected, so any straight line
inside an area is walkable. The ring of nodes touching a wall is left out, which keeps paths a
cell from walls. Portals are the shared edges between areas; links (drops, jumps, gap jumps,
ladders, teleports) join areas too.

A query runs A* over areas (weighted, with each search node's position being where the portal
was entered), first over regions (rooms, corridors) to narrow the search, then string-pulls the
corridor with Mononen's funnel, split at links and closed doors, into waypoints with an action.

Runtime state: per-area cost multipliers with a time-to-live (threat exposure), blocked spots
(learned obstacles: the tiles around are re-cut) and door states.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import navgrid as NG
from .navgrid import CS

TILE = 64                     # cells per tile side (512 units)
H_WEIGHT = 1.3                # > 1: weighted A* (faster, slightly longer paths)
PORTAL_SHRINK = 10.0          # keep the path this far from a portal's ends (walls, door frames)

# only what a player can see: disabled traps are ordinary floor
CLASS_BITS = (NG.F_CROUCH | NG.F_WADE | NG.F_SWIM | NG.F_PAIN | NG.F_DOOR | NG.F_TELE | NG.F_LEDGE |
              NG.F_MOVER | NG.F_SLIME)

# cost multipliers per unit of distance
COST = {NG.F_CROUCH: 3.3, NG.F_WADE: 1.25, NG.F_SWIM: 1.8, NG.F_LEDGE: 1.6, NG.F_MOVER: 1.3, NG.F_SLIME: 1.2}
DOOR_COST = 160.0             # stop, aim, E, wait for it to swing (about 0.7 s of walking)


@dataclass
class Area:
    id: int
    tile: int
    i0: int
    j0: int
    i1: int                   # inclusive
    j1: int
    nodes: np.ndarray
    cls: int
    door: int
    z: float                  # mean feet height
    zmin: float
    zmax: float
    mult: float               # static cost multiplier
    x0: float
    y0: float
    exits: dict = field(default_factory=dict)   # neighbour area -> [Portal | Link]
    alive: bool = True

    def center(self) -> np.ndarray:
        return np.array([self.x0 + (self.i0 + self.i1 + 1) * CS / 2, self.y0 + (self.j0 + self.j1 + 1) * CS / 2, self.z])


@dataclass
class Portal:
    a: int
    b: int
    p0: np.ndarray            # segment end points (x, y) on the shared edge
    p1: np.ndarray
    z: float
    kind: int = NG.K_WALK


@dataclass
class Link:
    a: int
    b: int
    src: int                  # grid nodes
    dst: int
    kind: int
    cost: float
    info: int


class NavMesh:
    def __init__(self, G: NG.NavGrid):
        self.G = G
        self.P = G.xyz()
        self.areas: list[Area] = []
        self.area_of = np.full(G.N, -1, np.int64)
        self.blocked = np.zeros(G.N, bool)              # runtime blocked nodes
        self.blocks: list[tuple] = []                   # (pos, radius, expires, nodes)
        self.exposure: dict[int, tuple[float, float]] = {}   # area -> (multiplier, expires)
        self.door_state = {ei: d["state"] for ei, d in G.doors.items()}
        self.door_block = {ei: d["usable"] not in NG.PASSABLE_DOORS for ei, d in G.doors.items()}
        self.ntiles_y = (G.ny + TILE - 1) // TILE
        self.tile_areas: dict[int, list[int]] = {}
        self._adjc: dict = {}
        self._areg: dict[int, int] = {}
        self.node_region: np.ndarray | None = None
        self.reg_adj: dict | None = None
        i, j = G.ij()
        self.node_tile = (i // TILE) * self.ntiles_y + (j // TILE)
        order = np.argsort(self.node_tile, kind="stable")
        tt = self.node_tile[order]
        starts = np.r_[0, np.nonzero(np.diff(tt))[0] + 1].astype(np.int64)
        ends = np.r_[starts[1:], len(tt)].astype(np.int64)
        self.tile_nodes = {int(tt[s]): order[s:e] for s, e in zip(starts, ends)} if len(tt) else {}
        for tile in self.tile_nodes:
            self._cut_tile(tile)
        for p in self._portals_for(np.nonzero(self.area_of >= 0)[0]):
            self.areas[p.a].exits.setdefault(p.b, []).append(p)
        self._all_links()

    # -- building ------------------------------------------------------------------------------
    def _cut_tile(self, tile: int) -> list[int]:
        """Greedy rectangles over the tile's usable nodes, grown alternately by a column (+x) and
        a row (+y) so ragged regions give squarish areas instead of slivers."""
        G = self.G
        nodes = self.tile_nodes.get(tile, np.zeros(0, np.int64))
        nodes = nodes[~self.blocked[nodes] & ((G.flags[nodes] & (NG.BLOCKING | NG.F_WALL)) == 0)]
        for aid in self.tile_areas.get(tile, []):
            self.areas[aid].alive = False
        self.tile_areas[tile] = []
        if not len(nodes):
            return []
        bi, bj = (tile // self.ntiles_y) * TILE, (tile % self.ntiles_y) * TILE
        cls = G.flags & CLASS_BITS
        door = G.door
        inset = np.zeros(G.N, bool)
        inset[nodes] = True
        assigned: set[int] = set()
        i, j = G.ij(nodes)
        nb, gcol, ny_ = G.nbr, G.col, G.ny
        new = []
        for n in nodes[np.lexsort((G.z[nodes], i, j))].tolist():
            if n in assigned:
                continue
            c0, d0 = cls[n], door[n]

            def ok(m):
                return m >= 0 and inset[m] and m not in assigned and cls[m] == c0 and door[m] == d0

            rows = [[n]]
            used = {n}
            gx = gy = True
            while gx or gy:
                if gx:
                    newc = []
                    for r in range(len(rows)):
                        m2 = int(nb[rows[r][-1], 0])
                        if not ok(m2) or m2 in used or (gcol[m2] // ny_) - bi >= TILE or \
                                (r > 0 and int(nb[newc[-1], 1]) != m2):
                            newc = None
                            break
                        newc.append(m2)
                    if newc:
                        for r, m2 in enumerate(newc):
                            rows[r].append(m2)
                        used.update(newc)
                    else:
                        gx = False
                if gy:
                    newr = []
                    for c in range(len(rows[0])):
                        m2 = int(nb[rows[-1][c], 1])
                        if not ok(m2) or m2 in used or (gcol[m2] % ny_) - bj >= TILE or \
                                (c > 0 and int(nb[newr[-1], 0]) != m2):
                            newr = None
                            break
                        newr.append(m2)
                    if newr:
                        rows.append(newr)
                        used.update(newr)
                    else:
                        gy = False
            aid = len(self.areas)
            members = np.array([m for r in rows for m in r], np.int64)
            assigned.update(members.tolist())
            ii, jj = G.ij(members)
            zz = G.z[members]
            mult = max([1.0] + [v for bit, v in COST.items() if c0 & bit])
            if c0 & NG.F_PAIN:
                mult = max(mult, 1.0 + G.hurt_vols[int(G.hurt[members[0]])]["dps"] / 2.0)
            self.areas.append(Area(aid, tile, int(ii.min()), int(jj.min()), int(ii.max()), int(jj.max()), members,
                                   int(c0), int(d0), float(zz.mean()), float(zz.min()), float(zz.max()), mult,
                                   G.x0, G.y0))
            self.area_of[members] = aid
            new.append(aid)
        self.tile_areas[tile] = new
        return new

    def _portals_for(self, nodes: np.ndarray) -> list[Portal]:
        """Portals from the given nodes' areas across their 4-neighbour walk edges."""
        G = self.G
        out = []
        for d in range(4):
            m = G.nbr[nodes, d]
            v = m >= 0
            a = self.area_of[nodes[v]]
            b = self.area_of[m[v]]
            ok = (a >= 0) & (b >= 0) & (a != b)
            src = nodes[v][ok]
            a, b = a[ok], b[ok]
            if not len(src):
                continue
            i, j = G.ij(src)
            if d in (0, 2):      # +x / -x: the edge is at x and spans y
                ex = G.x0 + (i + (1 if d == 0 else 0)) * CS
                lo = G.y0 + j * CS
                along = j
            else:
                ex = G.y0 + (j + (1 if d == 1 else 0)) * CS
                lo = G.x0 + i * CS
                along = i
            order = np.lexsort((along, b, a))
            a, b, ex, lo, along, src = a[order], b[order], ex[order], lo[order], along[order], src[order]
            brk = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1]) | (along[1:] != along[:-1] + 1)]
            starts = np.nonzero(brk)[0]
            ends = np.r_[starts[1:], len(a)]
            for s, e in zip(starts.tolist(), ends.tolist()):
                lo_, hi_ = lo[s], lo[e - 1] + CS
                if d in (0, 2):
                    p0, p1 = np.array([ex[s], lo_]), np.array([ex[s], hi_])
                else:
                    p0, p1 = np.array([lo_, ex[s]]), np.array([hi_, ex[s]])
                A, Bb = self.areas[int(a[s])], self.areas[int(b[s])]
                kind = NG.K_DOOR if (Bb.door >= 0 and A.door != Bb.door) else NG.K_WALK
                out.append(Portal(A.id, Bb.id, p0, p1, float(G.z[src[s:e]].mean()), kind))
        return out

    def _snap(self, nodes, steps: int = 3) -> np.ndarray:
        """Area of each node, or of the nearest planner node within a few walk steps (link ends
        next to walls: ladder feet, ledges); -1 when none."""
        G = self.G
        nodes = np.asarray(nodes, np.int64)
        out = self.area_of[nodes].copy()
        out[self.blocked[nodes]] = -1
        frontier = nodes[:, None]
        for _ in range(steps):
            todo = out < 0
            if not todo.any():
                break
            nb = G.nbr[np.maximum(frontier, 0)].reshape(len(nodes), -1)
            nb = np.where(np.repeat(frontier >= 0, G.nbr.shape[1], axis=1), nb, -1)
            ok = nb >= 0
            ar = np.where(ok & ~self.blocked[np.maximum(nb, 0)], self.area_of[np.maximum(nb, 0)], -1)
            has = (ar >= 0).any(1) & todo
            first = np.argmax(ar >= 0, axis=1)
            out[has] = ar[has, first[has]]
            frontier = nb[:, :64]
        return out

    def _all_links(self) -> None:
        Lk = self.G.links
        a = self._snap(Lk["src"])
        b = self._snap(Lk["dst"])
        ok = (a >= 0) & (b >= 0) & (a != b)
        # one link per (a, b, kind, 64-unit spot): neighbouring duplicates along a ledge add nothing
        P = self.P
        best: dict[tuple, tuple[float, int]] = {}
        for k in np.nonzero(ok)[0].tolist():
            s = int(Lk["src"][k])
            kk = (int(a[k]), int(b[k]), int(Lk["kind"][k]), int(P[s, 0] // 64), int(P[s, 1] // 64))
            c = float(Lk["cost"][k])
            if kk not in best or c < best[kk][0]:
                best[kk] = (c, k)
        for (aa, bb, kind, _, _), (c, k) in best.items():
            self.areas[aa].exits.setdefault(bb, []).append(
                Link(aa, bb, int(Lk["src"][k]), int(Lk["dst"][k]), kind, c, int(Lk["info"][k])))

    def _relink_tiles(self, tiles, dead) -> None:
        """After re-cutting tiles: drop exits into dead areas, rebuild the portals of the new
        areas both ways and re-attach links that start or end in them."""
        new_ids = [aid for t in tiles for aid in self.tile_areas.get(t, [])]
        newset = set(new_ids)
        near: set[int] = set()
        for t in tiles:
            ti, tj = t // self.ntiles_y, t % self.ntiles_y
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    near.update(self.tile_areas.get((ti + di) * self.ntiles_y + (tj + dj), []))
        near -= newset
        for aid in near:
            ex = self.areas[aid].exits
            for k in [k for k in ex if k in dead]:
                del ex[k]
        nodes = np.concatenate([self.areas[aid].nodes for aid in new_ids]) if new_ids else np.zeros(0, np.int64)
        for p in self._portals_for(nodes):
            self.areas[p.a].exits.setdefault(p.b, []).append(p)
        nnodes = np.concatenate([self.areas[aid].nodes for aid in near]) if near else np.zeros(0, np.int64)
        for p in self._portals_for(nnodes):
            if p.b in newset:
                self.areas[p.a].exits.setdefault(p.b, []).append(p)
        Lk = self.G.links
        sel = np.isin(Lk["src"], nodes) | np.isin(Lk["dst"], nodes)
        sa_, sb_ = self._snap(Lk["src"][sel]), self._snap(Lk["dst"][sel])
        for k, a, b in zip(np.nonzero(sel)[0].tolist(), sa_.tolist(), sb_.tolist()):
            if a < 0 or b < 0 or a == b:
                continue
            lst = self.areas[a].exits.setdefault(b, [])
            if not any(isinstance(x, Link) and x.kind == Lk["kind"][k] for x in lst):
                lst.append(Link(a, b, int(Lk["src"][k]), int(Lk["dst"][k]), int(Lk["kind"][k]),
                                float(Lk["cost"][k]), int(Lk["info"][k])))

    # -- queries -------------------------------------------------------------------------------
    def locate(self, pos, max_r: float = 48.0) -> int:
        """Grid node under a feet position: in the nearest column that has one, the node at most
        a step above the feet that is closest. -1 when none within max_r."""
        G = self.G
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        best, bd = -1, math.inf
        ci = int(math.floor((x - G.x0) / CS))
        cj = int(math.floor((y - G.y0) / CS))
        colstart, Z, P = G.colstart, G.z, self.P
        for ring in range(int(math.ceil(max_r / CS)) + 1):
            for di in range(-ring, ring + 1):
                for dj in range(-ring, ring + 1):
                    if max(abs(di), abs(dj)) != ring:
                        continue
                    i, j = ci + di, cj + dj
                    if not (0 <= i < G.nx and 0 <= j < G.ny):
                        continue
                    c = i * G.ny + j
                    for n in range(colstart[c], colstart[c + 1]):
                        dz = z - Z[n]
                        if -NG.STEP - 2 <= dz <= 80:
                            score = math.hypot(P[n, 0] - x, P[n, 1] - y) + abs(dz) * 0.25
                            if score < bd:
                                best, bd = n, score
            if best >= 0 and ring >= 1:
                break
        return best

    def nearest_walkable(self, point, radius: float = 160.0, z_below: float = 200.0, z_above: float = 48.0) -> int:
        """Closest planner node to an arbitrary world point (e.g. where a pixel ray hit)."""
        p = np.asarray(point, float)
        cand = self.G.nodes_in_box(p - (radius, radius, z_below), p + (radius, radius, z_above))
        cand = cand[(self.area_of[cand] >= 0) & ~self.blocked[cand]]
        if not len(cand):
            return -1
        return int(cand[np.linalg.norm((self.P[cand] - p) * (1, 1, 0.5), axis=1).argmin()])

    def area_mult(self, aid: int, now: float) -> float:
        m = self.areas[aid].mult
        ex = self.exposure.get(aid)
        if ex and ex[1] > now:
            m *= ex[0]
        return m

    def start_node(self, start) -> int:
        sn = self.locate(start)
        if sn >= 0 and self.area_of[sn] < 0:     # against a wall: start from the nearest planner node
            sn = self.nearest_walkable(self.P[sn], radius=40.0, z_below=24.0, z_above=24.0)
        return sn

    def path(self, start, goal, max_expand: int = 20000, use_exposure: bool = True) -> dict:
        """start, goal: feet positions. dict(ok, waypoints=[{p, action, ...}], cost, expanded)."""
        now = time.monotonic() if use_exposure else -math.inf
        sn = self.start_node(start)
        gn = self.locate(goal, 64.0)
        if gn < 0 or self.area_of[gn] < 0:
            gn = self.nearest_walkable(goal)
        if sn < 0 or gn < 0 or self.area_of[sn] < 0 or self.area_of[gn] < 0:
            return {"ok": False, "reason": "off-mesh", "waypoints": []}
        sa, ga = int(self.area_of[sn]), int(self.area_of[gn])
        sp = self.P[sn].copy()
        if self._inside(sa, start):
            sp[:2] = np.asarray(start, float)[:2]
        gp = self.P[gn].copy()
        if self._inside(ga, goal):
            gp[:2] = np.asarray(goal, float)[:2]
        allowed = self._corridor_regions(sa, ga, now)
        if allowed == "unreachable":
            return {"ok": False, "reason": "no path", "waypoints": [], "expanded": 0}
        res = self._astar(sa, sp, ga, gp, now, max_expand, allowed) if allowed is not None else None
        if res is None or ga not in res[0]:
            res = self._astar(sa, sp, ga, gp, now, max_expand, None)
        came, g, pos, expanded = res
        if ga not in came:
            return {"ok": False, "reason": "no path", "waypoints": [], "expanded": expanded}
        seq = []
        a = ga
        while came[a] is not None:
            pa, conn = came[a]
            seq.append(conn)
            a = pa
        seq.reverse()
        total = g[ga] + math.hypot(gp[0] - pos[ga][0], gp[1] - pos[ga][1]) * self.area_mult(ga, now)
        return {"ok": True, "waypoints": self._string_pull(sp, gp, sa, seq), "cost": total, "expanded": expanded}

    def _step_cost(self, entry, conn_tuple, ma):
        """Cost and entry point of one exit from an area entered at `entry`."""
        (b, link, x0, y0, x1, y1, z1, cadd, ex, ey, ez, door, conn) = conn_tuple
        px, py, pz = entry
        if link:
            return math.hypot(x0 - px, y0 - py) * ma + cadd, (ex, ey, ez)
        # closest point of the (shrunk) portal segment to the entry point
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        t_ = ((px - x0) * dx + (py - y0) * dy) / l2 if l2 > 0 else 0.0
        t_ = 0.0 if t_ < 0 else 1.0 if t_ > 1 else t_
        qx, qy = x0 + dx * t_, y0 + dy * t_
        cost = math.hypot(qx - px, qy - py) * ma + abs(z1 - pz) * 0.5
        if cadd and self.door_state.get(door) != "open":
            cost += cadd
        return cost, (qx, qy, z1)

    def _astar(self, sa, sp, ga, gp, now, max_expand, allowed):
        gx, gy, gz = gp
        openh = [(0.0, 0, sa)]
        g = {sa: 0.0}
        pos = {sa: (sp[0], sp[1], sp[2])}
        came = {sa: None}
        closed: set[int] = set()
        cnt = expanded = 0
        while openh:
            _, _, a = heapq.heappop(openh)
            if a in closed:
                continue
            if a == ga:
                break
            closed.add(a)
            expanded += 1
            if expanded > max_expand:
                break
            ga_ = g[a]
            ma = self.area_mult(a, now)
            for ct in self._adj(a, a != sa):
                b, door = ct[0], ct[11]
                if b in closed:
                    continue
                if allowed is not None and self._area_region(b) not in allowed:
                    continue
                if door >= 0 and not self._door_ok(door):
                    continue
                cost, nq = self._step_cost(pos[a], ct, ma)
                ng_ = ga_ + cost
                if ng_ < g.get(b, math.inf):
                    g[b] = ng_
                    pos[b] = nq
                    came[b] = (a, ct[12])
                    cnt += 1
                    h = H_WEIGHT * math.sqrt((nq[0] - gx) ** 2 + (nq[1] - gy) ** 2 + (nq[2] - gz) ** 2)
                    heapq.heappush(openh, (ng_ + h, cnt, b))
        return came, g, pos, expanded

    def distances(self, sn: int, max_cost: float = math.inf, use_exposure: bool = True) -> dict:
        """Dijkstra over areas from node sn: {area: (cost, entry point)}."""
        sa = int(self.area_of[sn])
        now = time.monotonic() if use_exposure else -math.inf
        dist = {sa: (0.0, tuple(self.P[sn]))}
        heap = [(0.0, sa)]
        done: set[int] = set()
        while heap:
            c, a = heapq.heappop(heap)
            if a in done:
                continue
            done.add(a)
            ma = self.area_mult(a, now)
            for ct in self._adj(a, a != sa):
                b, door = ct[0], ct[11]
                if b in done or (door >= 0 and not self._door_ok(door)):
                    continue
                cost, q = self._step_cost(dist[a][1], ct, ma)
                nc = c + cost
                if nc <= max_cost and nc < dist.get(b, (math.inf,))[0]:
                    dist[b] = (nc, q)
                    heapq.heappush(heap, (nc, b))
        return dist

    # -- hierarchy: regions (rooms, corridors, open spaces up to ~768 u) over areas -----------
    def set_regions(self, node_region: np.ndarray, centers) -> None:
        """Search long paths in two steps: regions first, then only the areas in the regions
        on that route and next to it."""
        self.node_region = np.asarray(node_region)
        self.region_center = np.asarray(centers, float)
        self._areg = {}
        edges: dict[tuple[int, int], float] = {}
        for A in self.areas:
            if not A.alive:
                continue
            ra = self._area_region(A.id)
            for b, conns in A.exits.items():
                rb = self._area_region(b)
                if ra == rb:
                    continue
                extra = 0.0 if any(isinstance(c, Portal) for c in conns) else \
                    min((c.cost for c in conns if isinstance(c, Link)), default=0.0)
                c = float(np.linalg.norm(self.region_center[ra] - self.region_center[rb])) + extra
                if c < edges.get((ra, rb), math.inf):
                    edges[(ra, rb)] = c
        self.reg_adj = {}
        for (ra, rb), c in edges.items():
            self.reg_adj.setdefault(ra, []).append((rb, c))

    def _area_region(self, aid: int) -> int:
        r = self._areg.get(aid)
        if r is None:
            if self.node_region is None:
                return -1
            r = int(np.bincount(self.node_region[self.areas[aid].nodes]).argmax())
            self._areg[aid] = r
        return r

    def _corridor_regions(self, sa, ga, now):
        """Regions on the cheapest region route and their neighbours; None for a full search
        (no hierarchy, same region, or threat costs active); "unreachable" when no region
        route exists (regions over-connect, so none means no path at all)."""
        if self.reg_adj is None or any(v[1] > now for v in self.exposure.values()):
            return None
        rs, rg = self._area_region(sa), self._area_region(ga)
        if rs == rg:
            return None
        Cn = self.region_center
        heap = [(0.0, rs)]
        gco = {rs: 0.0}
        came = {rs: None}
        done: set[int] = set()
        while heap:
            _, r = heapq.heappop(heap)
            if r in done:
                continue
            if r == rg:
                break
            done.add(r)
            for q, c in self.reg_adj.get(r, ()):
                ng = gco[r] + c
                if ng < gco.get(q, math.inf):
                    gco[q] = ng
                    came[q] = r
                    heapq.heappush(heap, (ng + float(np.linalg.norm(Cn[q] - Cn[rg])), q))
        if rg not in came:
            return "unreachable"
        allowed = set()
        r = rg
        while r is not None:
            allowed.add(r)
            allowed.update(q for q, _ in self.reg_adj.get(r, ()))
            r = came[r]
        return allowed

    def _adj(self, a: int, tele_only_if_tele: bool = True) -> list[tuple]:
        """Cached flat exit list of an area, as tuples for the A* inner loop. An area touching a
        teleport only leads on through the teleport (stepping in teleports you)."""
        key = (a, tele_only_if_tele)
        lst = self._adjc.get(key)
        if lst is not None:
            return lst
        A = self.areas[a]
        lst = []
        only_tele = bool(A.cls & NG.F_TELE) and tele_only_if_tele
        for b, conns in A.exits.items():
            Bb = self.areas[b]
            if not Bb.alive:
                continue
            for c in conns:
                if isinstance(c, Portal):
                    if only_tele:
                        continue
                    d = c.p1 - c.p0
                    ln = math.hypot(d[0], d[1])
                    sh = min(PORTAL_SHRINK, ln / 2)
                    u = d / ln if ln > 0 else d
                    q0, q1 = c.p0 + u * sh, c.p1 - u * sh
                    lst.append((b, False, float(q0[0]), float(q0[1]), float(q1[0]), float(q1[1]), float(c.z),
                                DOOR_COST if c.kind == NG.K_DOOR else 0.0, 0.0, 0.0, 0.0, Bb.door, c))
                else:
                    if only_tele and c.kind != NG.K_TELE:
                        continue
                    s_, d_ = self.P[c.src], self.P[c.dst]
                    lst.append((b, True, float(s_[0]), float(s_[1]), 0.0, 0.0, 0.0, float(c.cost),
                                float(d_[0]), float(d_[1]), float(d_[2]), Bb.door, c))
        self._adjc[key] = lst
        return lst

    def _inside(self, aid: int, p) -> bool:
        a = self.areas[aid]
        x0 = self.G.x0 + a.i0 * CS
        y0 = self.G.y0 + a.j0 * CS
        return x0 <= p[0] <= x0 + (a.i1 - a.i0 + 1) * CS and y0 <= p[1] <= y0 + (a.j1 - a.j0 + 1) * CS

    def _door_ok(self, ei: int) -> bool:
        return self.door_state.get(ei, "closed") == "open" or not self.door_block.get(ei, False)

    def _area_action(self, aid: int) -> str:
        c = self.areas[aid].cls
        return "swim" if c & NG.F_SWIM else "crouch" if c & NG.F_CROUCH else "walk"

    def _string_pull(self, sp, gp, sa, seq) -> list[dict]:
        """Waypoints: the funnel through each run of portals, a waypoint where the movement
        mode changes (crouch, swim), and one at every link and closed door."""
        out = [{"p": [float(sp[0]), float(sp[1]), float(sp[2])], "action": "start", "area": sa}]
        st = {"start": sp, "ports": [], "areas": [sa]}

        def flush(end_p):
            ports, areas = st["ports"], st["areas"]
            lr = [oriented(c.p0, c.p1, self.areas[c.a].center(), self.areas[c.b].center()) for c in ports]
            corners = funnel(st["start"], end_p, lr)
            n = len(ports)
            ev = [(idx - 1, q, areas[idx]) if idx <= n else (n, q, areas[-1]) for q, idx in corners[1:]]
            seg_pts = [(-1, corners[0][0])] + [(e[0], e[1]) for e in ev]
            for t in range(n):           # mode changes between corners
                if self._area_action(areas[t]) == self._area_action(areas[t + 1]) or any(e[0] == t for e in ev):
                    continue
                for (k0, q0), (k1, q1) in zip(seg_pts[:-1], seg_pts[1:]):
                    if k0 < t < k1:
                        ev.append((t, _seg_intersect(q0, q1, ports[t].p0, ports[t].p1), areas[t + 1]))
                        break
            ev.sort(key=lambda e: e[0])
            for k, q, aid in ev:
                cand = areas[max(k, 0):k + 2] if k < n else [areas[-1]]
                out.append({"p": [float(q[0]), float(q[1]), self._z_at(q, cand)], "action": self._area_action(aid),
                            "area": aid})

        for conn in seq:
            if isinstance(conn, Portal):
                Bb = self.areas[conn.b]
                if conn.kind == NG.K_DOOR and self.door_state.get(Bb.door) != "open":
                    q = (conn.p0 + conn.p1) / 2
                    end = np.array([q[0], q[1], conn.z])
                    flush(end)
                    d = self.G.doors.get(Bb.door, {})
                    out.append({"p": end.tolist(), "action": "door", "door": Bb.door,
                                "door_center": list(d.get("center", end.tolist())), "usable": d.get("usable"),
                                "area": conn.b})
                    st.update(start=end, ports=[], areas=[conn.b])
                else:
                    st["ports"].append(conn)
                    st["areas"].append(conn.b)
                continue
            s_, dd = self.P[conn.src], self.P[conn.dst]
            flush(s_)
            wp = {"p": dd.tolist(), "action": NG.KIND_NAMES[conn.kind], "from": s_.tolist(), "area": conn.b}
            if conn.kind == NG.K_DROP:
                wp.update(damage=conn.info, height=float(s_[2] - dd[2]))
            elif conn.kind == NG.K_JUMP:
                wp.update(height=float(dd[2] - s_[2]), crouch_jump=bool(dd[2] - s_[2] > NG.JUMP_APEX))
            elif conn.kind == NG.K_GAP:
                wp.update(action="jump", height=float(dd[2] - s_[2]), crouch_jump=bool(conn.info),
                          gap=float(math.hypot(dd[0] - s_[0], dd[1] - s_[1])))
            elif conn.kind == NG.K_LADDER:
                wp.update(entity=conn.info, up=bool(dd[2] > s_[2]), height=float(dd[2] - s_[2]))
            elif conn.kind == NG.K_TELE:
                wp["entity"] = conn.info
            elif conn.kind == NG.K_SWIM:              # out of deep water onto a ledge: hold jump
                wp["height"] = float(dd[2] - s_[2])
            out.append(wp)
            st.update(start=dd, ports=[], areas=[conn.b])
        flush(gp)
        clean = [out[0]]
        for w in out[1:]:
            q = clean[-1]["p"]
            if w["action"] in ("walk", "crouch", "swim") and math.hypot(w["p"][0] - q[0], w["p"][1] - q[1]) < 1.0 \
                    and abs(w["p"][2] - q[2]) < 20:
                continue
            clean.append(w)
        return clean

    def _z_at(self, q, cand) -> float:
        """Floor height at q: the node of a candidate area in q's column (exact on slopes and
        stairs, which areas may span), or of the next columns towards the area."""
        G = self.G
        c = int(G.column_of(q[0], q[1]))
        if c >= 0:
            for cc in (c, c - G.ny, c - 1, c - G.ny - 1, c + G.ny, c + 1):
                if 0 <= cc < G.nx * G.ny:
                    for n in range(G.colstart[cc], G.colstart[cc + 1]):
                        if self.area_of[n] in cand:
                            return float(G.z[n])
        for aid in cand[::-1]:
            if self._inside(aid, q):
                return self.areas[aid].z
        return self.areas[cand[-1]].z if cand else float("nan")

    # -- runtime state -------------------------------------------------------------------------
    def block(self, pos, radius: float = 24.0, ttl: float = 20.0) -> int:
        """A learned obstacle: nodes within radius become unusable until the TTL ends; the tiles
        around are re-cut. Returns the number of nodes blocked."""
        p = np.asarray(pos, float)
        cand = self.G.nodes_in_box(p - (radius, radius, 40), p + (radius, radius, 40))
        cand = cand[np.hypot(self.P[cand, 0] - p[0], self.P[cand, 1] - p[1]) <= radius]
        if not len(cand):
            return 0
        self.blocked[cand] = True
        self.blocks.append((p, radius, time.monotonic() + ttl, cand))
        self._recut(set(self.node_tile[cand].tolist()))
        return len(cand)

    def expire(self) -> None:
        now = time.monotonic()
        keep, tiles = [], set()
        for b in self.blocks:
            if b[2] <= now:
                self.blocked[b[3]] = False
                tiles.update(self.node_tile[b[3]].tolist())
            else:
                keep.append(b)
        self.blocks = keep
        for b in keep:
            self.blocked[b[3]] = True
        if tiles:
            self._recut(tiles)
        if any(v[1] <= now for v in self.exposure.values()):
            self.exposure = {k: v for k, v in self.exposure.items() if v[1] > now}

    def _recut(self, tiles) -> None:
        self._adjc = {}
        dead = set()
        for t in tiles:
            for aid in self.tile_areas.get(t, []):
                self.area_of[self.areas[aid].nodes] = -1
                dead.add(aid)
            self._cut_tile(t)
        self._relink_tiles(tiles, dead)

    def set_door(self, ei: int, state: str) -> None:
        """'open', 'closed' or 'locked' (as seen in game)."""
        self.door_state[ei] = state
        if state == "locked":
            self.door_block[ei] = True
        elif state == "open":
            self.door_block[ei] = False


def _seg_intersect(a, b, c, d):
    """Intersection of segment a-b with the line through c-d (xy); b if parallel."""
    a, b, c, d = (np.asarray(v[:2], float) for v in (a, b, c, d))
    r, s_ = b - a, d - c
    den = _cross(r, s_)
    if abs(den) < 1e-9:
        return b
    return a + r * min(max(_cross(c - a, s_) / den, 0.0), 1.0)


def funnel(start, end, portals) -> list[tuple[np.ndarray, int]]:
    """Simple stupid funnel (Mononen) in xy. portals: (left, right) in corridor order as seen
    walking from start to end. Returns (corner, portal index + 1) from start to end."""
    st = np.asarray(start[:2], float)
    en = np.asarray(end[:2], float)
    L = [st] + [np.asarray(l_, float) for l_, _ in portals] + [en]
    R = [st] + [np.asarray(r_, float) for _, r_ in portals] + [en]
    pts, idxs = [st], [0]
    apex, left, right = st, L[0], R[0]
    li = ri = 0
    i, n, guard = 1, len(L), 0
    while i < n and guard < 10 * n + 100:
        guard += 1
        l_, r_ = L[i], R[i]
        if _cross(right - apex, r_ - apex) >= 0:          # the right edge tightens
            if _same(apex, right) or _cross(left - apex, r_ - apex) < 0:
                right, ri = r_, i
            else:                                          # crosses the left edge: new corner
                pts.append(left)
                idxs.append(li)
                apex = left
                ri = li
                left = right = apex
                i = li + 1
                continue
        if _cross(left - apex, l_ - apex) <= 0:
            if _same(apex, left) or _cross(right - apex, l_ - apex) > 0:
                left, li = l_, i
            else:
                pts.append(right)
                idxs.append(ri)
                apex = right
                li = ri
                left = right = apex
                i = ri + 1
                continue
        i += 1
    if not _same(pts[-1], en) or len(pts) == 1:
        pts.append(en)
        idxs.append(n)
    return list(zip(pts, idxs))


def _same(a, b) -> bool:
    return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6


def oriented(p0, p1, from_c, to_c, shrink: float = PORTAL_SHRINK):
    """(left, right) of a portal crossed from area centre from_c to to_c, shrunk at both ends."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    ln = math.hypot(d[0], d[1])
    if ln > 1e-6:
        s = min(shrink, ln / 2 - 0.01)
        p0, p1 = p0 + d / ln * s, p1 - d / ln * s
    mid = (p0 + p1) / 2
    t = np.asarray(to_c[:2], float) - np.asarray(from_c[:2], float)
    return (p0, p1) if _cross(t, p0 - mid) > 0 else (p1, p0)


def _cross(a, b) -> float:
    return a[0] * b[1] - a[1] * b[0]
