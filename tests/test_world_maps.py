"""Map knowledge on real maps (slow: ~30 s; skipped when the game or the maps aren't installed).

Builds three maps into a temporary cache, plans between their spawns and checks that the paths
stay out of active hurt volumes and keep a standing box free of brushes, then identifies the
maps from eye positions. Set GMOD_AGENT_FAST=1 to skip.
"""

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from gmod_agent.world import mapid
from gmod_agent.world import navgrid as NG
from gmod_agent.world.gamefs import GameFS, MapCatalog, default_game_dir

MAPS = ("ttt_magma_v2b", "ttt_lifetheroof_b2_fix2017", "ttt_canyon_a4")
OTHERS = ("ttt_67thway_v14", "ttt_minecraft_b5", "ttt_desperados_2", "ttt_bb_schooldayv3_r3", "gm_forest",
          "ttt_castle_black_v5", "ttt_valley", "ttt_aircraft_ccf_r2_fix2")


def _available():
    if os.environ.get("GMOD_AGENT_FAST"):
        return None, "GMOD_AGENT_FAST is set"
    try:
        gd = default_game_dir()
    except ImportError as exc:
        return None, f"game.py unavailable: {exc}"
    if gd is None:
        return None, "Garry's Mod not installed"
    cat = MapCatalog(gd, Path(tempfile.gettempdir()) / f"gmod-agent-test-catalog-{os.getpid()}.json")
    missing = [m for m in MAPS if cat.get(m) is None]
    if missing:
        return None, f"maps not on disk: {missing}"
    return cat, ""


CATALOG, WHY = _available()


def column_node(G, q, tol=128.0):
    """The node in q's column (or a column touching q) nearest q's height, -1 when none within
    tol: straight legs interpolate z linearly over ramps, stairs and rolling terrain."""
    best, bd = -1, tol
    for dx in (-0.01, 0.01):
        for dy in (-0.01, 0.01):
            c = int(G.column_of(q[0] + dx, q[1] + dy))
            for n in range(G.colstart[c], G.colstart[c + 1]) if c >= 0 else ():
                d = abs(float(G.z[n]) - q[2])
                if d <= bd:
                    best, bd = n, d
    return best


@unittest.skipIf(CATALOG is None, WHY)
class RealMapTest(unittest.TestCase):
    """Slow: builds three real maps."""

    @classmethod
    def setUpClass(cls):
        from gmod_agent.world.mapnav import MapNav

        cls.tmp = tempfile.TemporaryDirectory()
        fs = GameFS(CATALOG.gmod)
        cls.navs = {}
        cls.times = {}
        for m in MAPS:
            t = time.perf_counter()
            cls.navs[m] = MapNav.load(m, fs=fs, catalog=CATALOG, cache=Path(cls.tmp.name))
            cls.times[m] = time.perf_counter() - t

    @classmethod
    def tearDownClass(cls):
        for nav in cls.navs.values():
            nav.close()
        cls.tmp.cleanup()
        Path(CATALOG.cache_file).unlink(missing_ok=True)

    def test_spawn_paths_avoid_hazards(self):
        rng = np.random.default_rng(0)
        for name, nav in self.navs.items():
            P = nav.spawns()
            self.assertGreater(len(P), 10, name)
            ok = 0
            pairs = rng.choice(len(P), (12, 2))
            for a, b in pairs:
                r = nav.path(P[a], P[b])
                if not r["ok"]:
                    continue
                ok += 1
                for x, y in zip(r["waypoints"][:-1], r["waypoints"][1:]):
                    if y["action"] not in ("walk", "crouch", "swim", "door"):
                        continue
                    p0, p1 = np.array(x["p"]), np.array(y["p"])
                    for t in np.linspace(0, 1, max(int(np.linalg.norm(p1[:2] - p0[:2]) / 8), 1) + 1):
                        q = p0 + (p1 - p0) * t
                        n = column_node(nav.G, q)
                        self.assertGreaterEqual(n, 0, (name, q))
                        self.assertFalse(nav.G.flags[n] & NG.BLOCKING, (name, q))
                        z = np.array([q[0], q[1], nav.G.z[n]])
                        for hv in nav.G.hurt_vols:
                            if hv["active"] and hv["dps"] >= NG.LETHAL_DPS:
                                self.assertFalse(NG._volume_hits(hv["planes"], z[None], 0.0)[0], (name, q))
                # walk legs keep a crouched box free of brushes at their waypoints, to within half a
                # cell (funnel corners between grid columns can clip slanted walls by a few units)
                W = np.array([w["p"] for w in r["waypoints"] if w["action"] in ("walk", "start")])
                hull = (np.array([-12.0, -12.0, 0.25]), np.array([12.0, 12.0, 35.75]))
                self.assertFalse(nav.g.hull_blocked(W, hull).any(), name)
            self.assertGreaterEqual(ok, 9, name)

    def test_queries(self):
        for name, nav in self.navs.items():
            sp = nav.spawns()
            self.assertTrue(all(nav.fits(p + (0, 0, 64)) for p in sp[:10]), name)
            self.assertFalse(nav.fits(sp[0] + (0, 0, -40000)), name)       # the void below the map
            self.assertIsNotNone(nav.locate(sp[0]))
            self.assertEqual(nav.environment_at(sp[0]), "")
            self.assertIn(nav.probe(sp[0], 0.0)["reason"], (None, "wall", "drop", "void", "hazard"))
            t = time.perf_counter()
            fut = nav.exposure(sp[0] + (0, 0, 64))
            self.assertLess(time.perf_counter() - t, 0.01)                  # never blocks the caller
            self.assertGreater(fut.result(timeout=10), 0)
            self.assertIsNotNone(nav.cover(sp[0] + (0, 0, 64), sp[len(sp) // 2]))
            self.assertTrue(nav.region_label(sp[0]))
            nav.clear_exposure()

    def test_identify(self):
        with tempfile.TemporaryDirectory() as tmp:
            ident = mapid.MapIdentifier(CATALOG.gmod, Path(tmp))
            ident._catalog = CATALOG
            cands = [m for m in MAPS + OTHERS if CATALOG.get(m)]
            rng = np.random.default_rng(1)
            for name, nav in self.navs.items():
                nodes = rng.choice(nav.G.N, 30, replace=False)
                crouch = (nav.G.flags[nodes] & NG.F_CROUCH) != 0
                eyes = np.concatenate([nav.spawns()[:6] + (0, 0, 64),
                                       nav.M.P[nodes] + np.where(crouch, 28.0, 64.0)[:, None] * (0, 0, 1)])
                ranked = ident.rank(eyes, candidates=cands)
                self.assertEqual(ranked[0][1], name, ranked[:3])
                self.assertGreater(ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0), 0.1, ranked[:3])
                # positions from another map don't fit this one
                other = [m for m in MAPS if m != name][0]
                self.assertNotEqual(ident.rank(eyes, candidates=[other]), [(None,)])
                scores = {r[1]: r[2] for r in ident.rank(eyes, candidates=[name, other])}
                self.assertLess(scores.get(other, 0.0), 0.75 * scores[name])


if __name__ == "__main__":
    unittest.main()
