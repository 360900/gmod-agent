"""`gmod-agent map`: build or load a map's nav data and inspect it from the shell."""

from __future__ import annotations

import argparse
import logging
import math
import time

import numpy as np


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gmod-agent map", description="Inspect a map's nav data (built from its BSP).")
    p.add_argument("name", help="map name (e.g. ttt_magma_v2b), or a .bsp / .gma path")
    p.add_argument("--render", metavar="PNG", help="write a top-down picture with the paths")
    p.add_argument("--path", nargs=6, type=float, metavar=("X1", "Y1", "Z1", "X2", "Y2", "Z2"),
                   help="plan between two feet positions and print the waypoints")
    p.add_argument("--identify", nargs="+", type=float, metavar="XYZ",
                   help="eye positions x y z x y z ...: which map on disk do they fit?")
    p.add_argument("--rebuild", action="store_true", help="ignore the cached nav data")
    p.add_argument("--game-dir", help="garrysmod/ folder (auto-detected from Steam)")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    from pathlib import Path

    from . import mapid
    from .gamefs import GameFS
    from .mapnav import MapNav
    from .render import PATH_COLORS, TopDown, far_pairs

    game_dir = Path(args.game_dir) if args.game_dir else None
    if args.identify:
        if len(args.identify) % 3:
            p.error("--identify takes x y z triples")
        name, conf, why = mapid.identify(np.reshape(args.identify, (-1, 3)), game_dir)
        print(f"{name or '?'} (confidence {conf:.2f}): {why}")
        return

    nav = MapNav.load(args.name, progress=lambda s: print(f"  {s}"), fs=GameFS(game_dir), use_cache=not args.rebuild)
    G = nav.G
    st = G.stats
    print(f"{nav.name}: {G.N} nodes, {sum(a.alive for a in nav.M.areas)} areas, {len(nav.regions())} regions, "
          f"{st['links']} links ({st.get('gap_jumps', 0)} gap jumps), {len(G.doors)} doors, "
          f"{len(G.ladders)} ladders, {len(nav.hazards())} active hurt volumes, {len(G.spawns)} spawns")
    print(f"  {nav.load_info['how']} in {nav.load_info['total_s']:.2f} s; cache {nav.load_info['cache_file']}")

    paths = []
    if args.path:
        a, b = args.path[:3], args.path[3:]
        t = time.perf_counter()
        r = nav.path(a, b)
        ms = (time.perf_counter() - t) * 1e3
        if not r["ok"]:
            print(f"no path ({r['reason']}, {ms:.1f} ms)")
        else:
            print(f"path: cost {r['cost']:.0f}, {len(r['waypoints'])} waypoints, {ms:.1f} ms")
            for w in r["waypoints"]:
                extra = {k: v for k, v in w.items() if k not in ("p", "action", "area")}
                print(f"  {w['action']:9s} {w['p'][0]:8.1f} {w['p'][1]:8.1f} {w['p'][2]:7.1f}  {nav.region_label(w['p']):5s}"
                      + (f"  {_fmt(extra)}" if extra else ""))
            paths.append(r["waypoints"])
    elif args.render and len(G.spawns) >= 2:
        P = nav.spawns()
        for a, b in far_pairs(P, 6):
            r = nav.path(P[a], P[b])
            if r["ok"]:
                paths.append(r["waypoints"])
    if args.render:
        td = TopDown(nav)
        td.labels()
        for k, w in enumerate(paths):
            td.path(w, PATH_COLORS[k % len(PATH_COLORS)])
        td.legend(nav.name)
        td.save(args.render)
        print(f"wrote {args.render}")


def _fmt(d: dict) -> str:
    out = []
    for k, v in d.items():
        if isinstance(v, float):
            v = f"{v:.0f}" if math.isfinite(v) else str(v)
        elif isinstance(v, list):
            v = "(" + " ".join(f"{x:.0f}" for x in v) + ")"
        out.append(f"{k}={v}")
    return " ".join(out)
