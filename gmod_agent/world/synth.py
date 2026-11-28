"""Tiny synthetic maps written as real VBSP files, for tests that run without the game.

    m = SynthMap(interior=((0, 0, 0), (1024, 1024, 256)))
    m.box((0, 0, -16), (1024, 1024, 0))                       # a world brush (solid)
    m.brush_entity("func_door", [((500, 0, 0), (516, 128, 112))], movedir="0 90 0", spawnflags=256)
    m.brush_entity("trigger_hurt", [((600, 600, 0), (700, 700, 32))], damage=1000, spawnflags=1)
    m.point("info_player_start", (100, 100, 0))
    data = m.build()                                          # bytes of a .bsp

World brushes are axis-aligned boxes (or any convex brush given as planes). The BSP tree is the
interior box: everything outside it is one solid leaf, inside is one open leaf of area 1, and
both list every world brush, which is enough for the loader, point contents and the map
identification. Faces, textures and visibility are left empty.
"""

from __future__ import annotations

import struct

import numpy as np

from . import bsp as B


def box_planes(mins, maxs) -> list[tuple[tuple[float, float, float], float]]:
    """The 6 planes (normal, dist) of an axis-aligned box, outward."""
    (x0, y0, z0), (x1, y1, z1) = mins, maxs
    return [((1, 0, 0), x1), ((-1, 0, 0), -x0), ((0, 1, 0), y1), ((0, -1, 0), -y0), ((0, 0, 1), z1), ((0, 0, -1), -z0)]


class SynthMap:
    def __init__(self, interior):
        self.interior = (tuple(map(float, interior[0])), tuple(map(float, interior[1])))
        self.world: list[tuple[list, int]] = []                 # (planes, contents)
        self.entities: list[tuple[dict, list]] = []             # (keys, brushes)

    def box(self, mins, maxs, contents: int = B.C.SOLID) -> None:
        self.world.append((box_planes(mins, maxs), contents))

    def brush(self, planes, contents: int = B.C.SOLID) -> None:
        """A convex world brush from (normal, dist) planes."""
        self.world.append((list(planes), contents))

    def brush_entity(self, classname: str, boxes, contents: int = B.C.SOLID, **keys) -> int:
        """A brush entity (its own model) from boxes in world coordinates; returns its index in
        the entity lump (the worldspawn is 0)."""
        self.entities.append(({"classname": classname, **{k: str(v) for k, v in keys.items()}},
                              [(box_planes(*b), contents) for b in boxes]))
        return len(self.entities)

    def point(self, classname: str, origin, **keys) -> int:
        self.entities.append(({"classname": classname, "origin": " ".join(f"{v:g}" for v in origin),
                               **{k: str(v) for k, v in keys.items()}}, []))
        return len(self.entities)

    def build(self) -> bytes:
        planes: list[tuple] = []
        sides: list[tuple] = []
        brushes: list[tuple] = []

        def add_brush(pl, contents):
            first = len(sides)
            for n, d in pl:
                sides.append((len(planes), -1, -1, 0))
                planes.append((n, d))
            brushes.append((first, len(pl), contents))
            return len(brushes) - 1

        world = [add_brush(pl, c) for pl, c in self.world]
        ent_brushes = [[add_brush(pl, c) for pl, c in bl] for _, bl in self.entities]

        # world tree: six nodes cutting away the outside of the interior box
        (x0, y0, z0), (x1, y1, z1) = self.interior
        cuts = box_planes((x0, y0, z0), (x1, y1, z1))
        nodes, leafs, leafbrushes = [], [], []

        def add_leaf(contents, area, lb, mins, maxs):
            leafs.append((contents, -1 if contents & B.C.SOLID else 0, area, mins, maxs, len(leafbrushes), len(lb)))
            leafbrushes.extend(lb)
            return len(leafs) - 1

        big = (-16384, -16384, -16384), (16384, 16384, 16384)
        add_leaf(B.C.SOLID, 0, world, *big)                                   # leaf 0: the void
        inner = add_leaf(0, 1, world, tuple(int(v) for v in self.interior[0]),
                         tuple(int(v) for v in self.interior[1]))
        for k, (n, d) in enumerate(cuts):
            pi = len(planes)
            planes.append((n, d))
            back = len(nodes) + 1 if k < len(cuts) - 1 else -1 - inner
            nodes.append((pi, (-1 - 0, back)))       # in front of a cut: outside, solid
        models = [(self.interior[0], self.interior[1], 0)]
        # each brush entity: one node whose children both lead to a leaf listing its brushes
        for bl in ent_brushes:
            if not bl:
                continue
            lf = add_leaf(0, 0, bl, *big)
            pi = len(planes)
            planes.append(((0, 0, 1), 0.0))
            models.append(((0, 0, 0), (0, 0, 0), len(nodes)))
            nodes.append((pi, (-1 - lf, -1 - lf)))

        ents = [{"classname": "worldspawn"}]
        for k, (keys, bl) in enumerate(self.entities):
            e = dict(keys)
            if bl:
                e["model"] = f"*{1 + sum(1 for _, b in self.entities[:k] if b)}"
            ents.append(e)
        text = "".join("{\n" + "".join(f'"{k}" "{v}"\n' for k, v in e.items()) + "}\n" for e in ents) + "\0"

        lumps: dict[int, bytes] = {
            B.L_ENTITIES: text.encode(),
            B.L_PLANES: b"".join(struct.pack("<3ffi", *map(float, n), float(d), 0) for n, d in planes),
            B.L_NODES: b"".join(struct.pack("<i2i3h3hHHhh", p, c[0], c[1], -16384, -16384, -16384,
                                            16384, 16384, 16384, 0, 0, 0, 0) for p, c in nodes),
            B.L_LEAFS: b"".join(struct.pack("<ihh3h3hHHHHhh", c, cl, a, *mn, *mx, 0, 0, fb, nb, -1, 0)
                                for c, cl, a, mn, mx, fb, nb in leafs),
            B.L_LEAFBRUSHES: np.asarray(leafbrushes, "<u2").tobytes(),
            B.L_MODELS: b"".join(struct.pack("<3f3f3fiii", *mn, *mx, 0, 0, 0, h, 0, 0) for mn, mx, h in models),
            B.L_BRUSHES: b"".join(struct.pack("<iii", *b) for b in brushes),
            B.L_BRUSHSIDES: b"".join(struct.pack("<Hhhh", *s) for s in sides),
            B.L_AREAS: struct.pack("<ii", 0, 0) * 2,
        }
        header = 8 + 16 * 64 + 4
        out = bytearray(header)
        struct.pack_into("<4si", out, 0, b"VBSP", 20)
        for i in range(64):
            data = lumps.get(i, b"")
            off = len(out) if data else 0
            struct.pack_into("<iiii", out, 8 + 16 * i, off, len(data), 1 if i == B.L_LEAFS else 0, 0)
            out += data
            out += b"\0" * (-len(out) % 4)
        return bytes(out)
