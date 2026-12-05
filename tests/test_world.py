"""Map knowledge on a synthetic map built in code (always runs, no game files needed).

The map: room A (spawn, a step, a 40 u ledge, a lava trigger_hurt, a switched-off trap, a water
pool, a platform with a ladder) joined by a +use door to room B, which is cut by a trench with
lava at the bottom (crossed by a gap jump) and has a closet behind a traitor-button door.
"""

import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from gmod_agent.world import bsp as B
from gmod_agent.world import mapid
from gmod_agent.world import navgrid as NG
from gmod_agent.world.mapnav import MapNav, eye_to_feet, pixel_ray
from gmod_agent.world.synth import SynthMap

LAVA = ((500, 300, 0), (700, 700, 48))
TRAP = ((300, 300, 0), (420, 420, 48))
POOL = ((40, 800, 0), (200, 1000, 80))
TRENCH_X = (1500, 1564)


def build_map(shift: float = 0.0) -> SynthMap:
    s = shift
    m = SynthMap(((0, 0, -256), (2048, 1024, 512)))
    for mn, mx in (((-16, -16, -272), (2064, 1040, -256)), ((-16, -16, 512), (2064, 1040, 528)),
                   ((-16, -16, -272), (0, 1040, 528)), ((2048, -16, -272), (2064, 1040, 528)),
                   ((-16, -16, -272), (2064, 0, 528)), ((-16, 1024, -272), (2064, 1040, 528))):
        m.box(mn, mx)
    m.box((0, 0, -256), (TRENCH_X[0], 1024, 0))                  # floor, trench, floor
    m.box((TRENCH_X[1], 0, -256), (2048, 1024, 0))
    m.brush_entity("trigger_hurt", [((TRENCH_X[0], 0, -256), (TRENCH_X[1], 1024, -200))], damage=1000, spawnflags=1)
    # divider with a doorway and a +use sliding door
    m.box((1024, 0, 0), (1040, 448, 512))
    m.box((1024, 576, 0), (1040, 1024, 512))
    m.box((1024, 448, 112), (1040, 576, 512))
    m.brush_entity("func_door", [((1024, 448, 0), (1040, 576, 112))], movedir="0 90 0", spawnflags=256, speed=100)
    # room A
    m.box((200 + s, 100, 0), (328 + s, 228, 16))                 # a step
    m.box((200 + s, 600, 0), (328 + s, 728, 40))                 # a ledge (crouch-jump)
    m.brush_entity("trigger_hurt", [LAVA], damage=1000, spawnflags=1)
    m.brush_entity("trigger_hurt", [TRAP], damage=500, spawnflags=1, StartDisabled=1, targetname="trap1")
    m.point("ttt_traitor_button", (360, 200, 64), OnPressed="trap1,Enable,,0,-1")
    m.box(*POOL, contents=B.C.WATER)
    m.box((800, 800, 0), (1000, 1024, 192))                       # platform with a ladder
    m.box((880, 792, 0), (920, 800, 192), contents=B.C.LADDER | B.C.GRATE | B.C.TRANSLUCENT)
    # room B: a closet behind a traitor door
    m.box((1784, 884, 0), (1800, 1024, 512))
    m.box((1800, 884, 0), (1900, 900, 512))
    m.box((1964, 884, 0), (2048, 900, 512))
    m.box((1900, 884, 112), (1964, 900, 512))
    m.brush_entity("func_door", [((1900, 884, 0), (1964, 900, 112))], movedir="0 0 0", targetname="tdoor")
    m.point("ttt_traitor_button", (1700, 950, 64), OnPressed="tdoor,Open,,0,-1")
    for p in ((100, 100, 0), (1200, 200, 0), (1900, 200, 0)):
        m.point("info_player_start", p)
    return m


def samples_along(wps, step=4.0):
    """Points every `step` units along the walk-like legs of a path."""
    out = []
    for a, b in zip(wps[:-1], wps[1:]):
        if b["action"] not in ("walk", "crouch", "swim", "door"):
            continue
        p0, p1 = np.array(a["p"]), np.array(b["p"])
        n = max(int(np.linalg.norm(p1[:2] - p0[:2]) / step), 1)
        out += [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n + 1)]
    return np.array(out).reshape(-1, 3)


def in_box_with_hull(P, box, z_top=None):
    (x0, y0, z0), (x1, y1, z1) = box
    return ((P[:, 0] > x0 - 16) & (P[:, 0] < x1 + 16) & (P[:, 1] > y0 - 16) & (P[:, 1] < y1 + 16)
            & (P[:, 2] < (z1 if z_top is None else z_top)) & (P[:, 2] + 72 > z0))


class SyntheticWorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.bsp = cls.dir / "maps" / "test_world.bsp"
        cls.bsp.parent.mkdir()
        cls.bsp.write_bytes(build_map().build())
        cls.messages = []
        cls.nav = MapNav.load(str(cls.bsp), progress=cls.messages.append, cache=cls.dir / "nav")
        cls.ents = cls.nav.g.bsp.entities

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ent(self, cls_, **match):
        return next(i for i, e in enumerate(self.ents)
                    if e.get("classname") == cls_ and all(e.get(k) == v for k, v in match.items()))

    def path(self, a, b):
        r = self.nav.path(a, b)
        self.assertTrue(r["ok"], r)
        return r["waypoints"]

    # -- geometry and the grid -----------------------------------------------------------------
    def test_loads_and_reports_progress(self):
        self.assertTrue(self.messages and all(isinstance(m, str) for m in self.messages))
        self.assertEqual(self.nav.load_info["how"], "built")
        self.assertGreater(self.nav.G.N, 10000)

    def test_walkable_floor_step_and_ledge(self):
        self.assertAlmostEqual(self.nav.locate((100, 100, 0)).feet[2], 0.0, delta=0.01)
        self.assertAlmostEqual(self.nav.locate((264, 164, 16)).feet[2], 16.0, delta=0.01)
        self.assertAlmostEqual(self.nav.locate((264, 664, 40)).feet[2], 40.0, delta=0.01)
        self.assertAlmostEqual(self.nav.locate((900, 950, 192)).feet[2], 192.0, delta=0.01)
        loc = self.nav.locate((600, 500, 0))                  # inside the lava: not walkable
        self.assertTrue(loc is None or loc.feet[2] != 0.0 or loc.flags & NG.BLOCKING)

    def test_cache_roundtrip(self):
        nav2 = MapNav.load(str(self.bsp), cache=self.dir / "nav")
        self.assertEqual(nav2.load_info["how"], "cache")
        for k in NG.GRID_ARRAYS:
            np.testing.assert_array_equal(getattr(nav2.G, k), getattr(self.nav.G, k))
        self.assertEqual(nav2.G.doors.keys(), self.nav.G.doors.keys())
        self.nav.clear_blocks()
        self.assertEqual(len(nav2.regions()), len(self.nav.regions()))
        a, b = self.nav.path((100, 100, 0), (1200, 900, 0)), nav2.path((100, 100, 0), (1200, 900, 0))
        self.assertEqual([w["action"] for w in a["waypoints"]], [w["action"] for w in b["waypoints"]])

    def test_load_async(self):
        fut = MapNav.load_async(str(self.bsp), cache=self.dir / "nav")
        nav2 = fut.result(timeout=60)
        self.assertEqual(nav2.G.N, self.nav.G.N)

    # -- paths ---------------------------------------------------------------------------------
    def test_path_through_door(self):
        wps = self.path((100, 100, 0), (1200, 900, 0))
        doors = [w for w in wps if w["action"] == "door"]
        self.assertEqual(len(doors), 1)
        self.assertEqual(doors[0]["door"], self.ent("func_door", spawnflags="256"))
        self.assertEqual(doors[0]["usable"], "use")
        self.assertAlmostEqual(doors[0]["door_center"][0], 1032, delta=8)

    def test_lava_avoided(self):
        wps = self.path((400, 500, 0), (800, 500, 0))
        P = samples_along(wps)
        self.assertFalse(in_box_with_hull(P, LAVA).any())
        self.assertTrue((P[:, 1] < LAVA[0][1] - 16).any() or (P[:, 1] > LAVA[1][1] + 16).any())

    def test_trap_is_ordinary_floor(self):
        wps = self.path((250, 360, 0), (440, 360, 0))
        P = samples_along(wps)
        self.assertTrue(in_box_with_hull(P, TRAP).any())          # straight through: a player can't know
        self.assertEqual(self.nav.environment_at((360, 360, 0)), "")
        self.assertEqual(self.nav.environment_at((360, 360, 0), hurting=True), "hazard")
        self.assertEqual(self.nav.probe((250, 360, 0), 0.0, 128)["reason"], None)

    def test_crouch_jump_onto_ledge(self):
        wps = self.path((264, 500, 0), (264, 664, 40))
        jumps = [w for w in wps if w["action"] == "jump"]
        self.assertTrue(jumps)
        self.assertTrue(jumps[0]["crouch_jump"])
        self.assertAlmostEqual(jumps[0]["height"], 40, delta=1)

    def test_ladder_up_and_down(self):
        up = self.path((900, 700, 0), (900, 950, 192))
        lad = [w for w in up if w["action"] == "ladder"]
        self.assertEqual(len(lad), 1)
        self.assertTrue(lad[0]["up"])
        down = self.path((900, 950, 192), (900, 600, 0))
        self.assertTrue(any(w["action"] in ("ladder", "drop") for w in down))
        self.assertEqual(len(self.nav.ladders()), 1)

    def test_a_drop_leads_down_and_not_back_up(self):
        from gmod_agent.world import navgrid as NG

        G, links = self.nav.G, self.nav.G.links
        G.links = {k: v[links["kind"] != NG.KIND_NAMES.index("jump")] for k, v in links.items()}   # no jump back up
        try:
            self.nav._build_regions()
            reg, regions = self.nav._node_region, self.nav.regions()
            led = set(zip(reg[G.links["src"]].tolist(), reg[G.links["dst"]].tolist()))
            one_way = {(a, b) for a, b in led if a != b and (b, a) not in led}
            self.assertTrue(one_way)
            for a, b in one_way:
                self.assertIn(b, regions[a]["neighbours"])
                self.assertNotIn(a, regions[b]["neighbours"])
        finally:
            G.links = links
            self.nav._build_regions()

    def test_ways_offer_the_ladder_and_say_so(self):
        import types
        from PIL import Image
        from gmod_agent.ways import Ways

        feet = (900.0, 700.0, 0.0)
        pose = types.SimpleNamespace(feet=feet, eye=(900.0, 700.0, 64.0), yaw=90.0, pitch=0.0)
        game = types.SimpleNamespace(maps=types.SimpleNamespace(nav=self.nav),
                                     pose=types.SimpleNamespace(at=lambda *a: pose), fov=100.0)
        ways = Ways(game).look(Image.new("RGB", (2560, 1440)), 0.0)
        ladders = [w for w in ways if "ladder" in w.text]
        self.assertTrue(ladders, [w.text for w in ways])
        self.assertIn("ladder", [w["action"] for w in self.path(feet, ladders[0].point)])

    def test_gap_jump_over_lava_trench(self):
        wps = self.path((1200, 500, 0), (1800, 500, 0))
        gaps = [w for w in wps if w["action"] == "jump" and w.get("gap")]
        self.assertEqual(len(gaps), 1, wps)
        self.assertLessEqual(gaps[0]["gap"], NG.GAP_PLAIN)
        self.assertFalse(gaps[0]["crouch_jump"])
        self.assertLessEqual(gaps[0]["from"][0], TRENCH_X[0] + 8)     # the box still on the floor
        self.assertGreaterEqual(gaps[0]["p"][0], TRENCH_X[1] - 8)
        self.assertTrue(all(w["p"][2] > -100 for w in wps))

    def test_floor_the_body_stands_on_is_learned_and_kept(self):
        from gmod_agent.world import mapnav

        closet = (1950, 980, 0)                      # behind the traitor door: not on the mesh
        self.assertIsNone(self.nav.locate(closet))
        kept = self.dir / "stood.json"
        old, mapnav.stood_file = mapnav.stood_file, lambda g: kept
        try:
            self.assertIsNone(self.nav.learn((100, 100, 4000)))      # nothing to stand on up there
            self.assertFalse(kept.exists())
            grown = self.nav.learn(closet)           # the body got in (someone opened it): now it is
            self.assertIsNotNone(grown.locate(closet))
            self.assertGreater(grown.G.N, self.nav.G.N)
            again = MapNav.load(str(self.bsp), cache=self.dir / "nav")      # and it stays known
            self.assertIsNotNone(again.locate(closet))
        finally:
            mapnav.stood_file = old

    def test_off_the_mesh_the_solid_shapes_tell_a_drop_from_ground(self):
        flat = self.nav.drop_ahead((1300, 500, 0), 0.0, 48.0)             # floor ahead
        self.assertEqual((flat["reason"], flat["lethal"]), (None, False))
        trench = self.nav.drop_ahead((1480, 500, 0), 0.0, 48.0)           # the trench: 256 down
        self.assertEqual((trench["reason"], round(trench["drop"])), ("drop", 256))
        wall = self.nav.drop_ahead((1000, 100, 0), 0.0, 48.0)             # the divider
        self.assertEqual(wall["reason"], "wall")

    def test_traitor_door_and_closet_hidden(self):
        tdoor = self.ent("func_door", targetname="tdoor")
        self.assertEqual(self.nav.doors()[tdoor]["usable"], "locked")
        self.assertTrue(all("openers" not in d for d in self.nav.doors().values()))
        self.assertIsNone(self.nav.locate((1950, 980, 0)))
        for r in self.nav.regions():
            c = r["center"]
            self.assertFalse(c[0] > 1800 and c[1] > 900, r)
        r = self.nav.path((1800, 500, 0), (1950, 980, 0))
        self.assertFalse(r["ok"] and r["waypoints"][-1]["p"][1] > 900)

    def test_block_and_replan(self):
        a, b = (400, 150, 0), (900, 150, 0)
        before = samples_along(self.path(a, b))
        self.assertLess(np.hypot(before[:, 0] - 650, before[:, 1] - 150).min(), 8)
        self.assertGreater(self.nav.block((650, 150, 0), 40, ttl=30), 0)
        after = samples_along(self.path(a, b))
        self.assertGreater(np.hypot(after[:, 0] - 650, after[:, 1] - 150).min(), 40)
        self.nav.clear_blocks()
        again = samples_along(self.path(a, b))
        self.assertLess(np.hypot(again[:, 0] - 650, again[:, 1] - 150).min(), 8)

    # -- safety and environment ----------------------------------------------------------------
    def test_probe(self):
        edge = self.nav.probe((1480, 500, 0), 0.0, 64)
        self.assertIn(edge["reason"], ("void", "drop", "hazard"))
        self.assertTrue(edge["lethal"])
        self.assertLess(edge["safe_dist"], 40)
        self.assertEqual(self.nav.probe((100, 100, 0), 180.0, 128)["reason"], "wall")
        self.assertIsNone(self.nav.probe((100, 400, 0), 45.0, 64)["reason"])
        self.assertEqual(self.nav.probe((450, 500, 0), 0.0, 128)["reason"], "hazard")   # lava ahead
        v = self.nav.probe((1480, 500, 0), (220.0, 0.0, 0.0))
        self.assertTrue(v["lethal"])

    def test_environment(self):
        self.assertEqual(self.nav.environment_at((600, 500, 0)), "hazard")
        self.assertEqual(self.nav.environment_at((120, 900, 0)), "water")
        self.assertEqual(self.nav.environment_at((100, 100, 0)), "")
        self.assertIsNotNone(self.nav.water_at((120, 900, 0)))

    def test_fits(self):
        self.assertTrue(self.nav.fits((100, 100, 64)))
        self.assertFalse(self.nav.fits((100, 100, -100)))      # inside the floor
        self.assertFalse(self.nav.fits((5000, 0, 64)))         # the void
        self.assertFalse(self.nav.fits((1032, 100, 64)))       # in the divider
        t = time.perf_counter()
        for _ in range(1000):
            self.nav.fits((100, 100, 64))
        self.assertLess((time.perf_counter() - t) / 1000, 50e-6)

    # -- sight ---------------------------------------------------------------------------------
    def test_raycast_and_pixel_ray(self):
        hit = self.nav.raycast((100, 500, 64), (0, 0, -1), what="solid")
        self.assertAlmostEqual(hit["p"][2], 0.0, delta=0.01)
        self.assertAlmostEqual(hit["dist"], 64.0, delta=0.01)
        hit = self.nav.raycast((100, 150, 64), (1, 0, 0), what="solid")
        self.assertAlmostEqual(hit["p"][0], 1024.0, delta=0.01)
        o, d = pixel_ray(1279.5, 719.5, 2560, 1440, (0, 0, 64), 90.0, 0.0)
        np.testing.assert_allclose(d, (0, 1, 0), atol=1e-9)
        _, d = pixel_ray(1279.5, 1439.5, 2560, 1440, (0, 0, 64), 0.0, 0.0, 100.0)
        self.assertAlmostEqual(math.degrees(math.atan2(-d[2], d[0])), 41.79, delta=0.05)   # bottom edge
        _, d = pixel_ray(2559.5, 719.5, 2560, 1440, (0, 0, 64), 0.0, 0.0, 100.0)
        self.assertAlmostEqual(math.degrees(math.atan2(-d[1], d[0])), 57.82, delta=0.05)   # right edge
        # a click on the floor in front of us becomes a walkable goal there
        goal = self.nav.goal_from_pixel(1279.5, 1100, (100, 150, 64), 0.0, 20.0, 2560, 1440, 100.0)
        self.assertIsNotNone(goal)
        self.assertAlmostEqual(goal[2], 0.0, delta=0.01)
        self.assertGreater(goal[0], 100)
        np.testing.assert_allclose(eye_to_feet((1, 2, 64)), (1, 2, 0))
        np.testing.assert_allclose(eye_to_feet((1, 2, 28), crouched=True), (1, 2, 0))

    def test_line_of_sight(self):
        threat = (300, 150, 64)
        self.assertTrue(self.nav.los(threat, (900, 150, 64)))
        self.assertFalse(self.nav.los(threat, (1300, 150, 64)))           # behind the divider
        self.assertFalse(self.nav.los(threat, (1300, 150, 64), exact=True))

    def test_regions_and_labels(self):
        regs = self.nav.regions()
        self.assertGreater(len(regs), 3)
        labels = [r["label"] for r in regs]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertTrue(all(lab[0].isalpha() and lab[1].isdigit() for lab in labels))
        lab = self.nav.region_label((100, 100, 0))
        self.assertIn(lab, labels)
        self.assertEqual(lab, self.nav.region_label((104, 100, 0)))
        self.assertTrue(self.nav.region_label((5000, -5000, 0))[0].isalpha())   # off the mesh: the cell


class IdentifyTest(unittest.TestCase):
    def test_identify_between_synthetic_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            gmod = Path(tmp) / "garrysmod"
            (gmod / "maps").mkdir(parents=True)
            (gmod / "maps" / "ttt_synth_a.bsp").write_bytes(build_map().build())
            other = SynthMap(((0, 0, 0), (1024, 1024, 256)))
            other.box((0, 0, -16), (1024, 1024, 0))
            for x in range(64, 1024, 128):
                other.box((x, 0, 0), (x + 64, 1024, 256))      # pillars every 128 u
            other.point("info_player_start", (32, 32, 0))
            (gmod / "maps" / "ttt_synth_b.bsp").write_bytes(other.build())
            ident = mapid.MapIdentifier(gmod, Path(tmp) / "cache")
            eyes = np.array([(100, 100, 64), (1200, 300, 64), (264, 164, 80), (900, 950, 256), (300, 500, 64),
                             (1800, 600, 64), (264, 664, 104), (700, 900, 64), (1300, 900, 64), (150, 400, 64)])
            name, conf, why = ident.identify(eyes)
            self.assertEqual(name, "ttt_synth_a", why)
            self.assertGreater(conf, 0.5)
            self.assertEqual(ident.identify(eyes[:1])[0], None)                     # too few samples
            self.assertIsNone(ident.identify(eyes + (0, 0, -200))[0])               # in the floor: no map
            self.assertIsNone(ident.identify(eyes, exclude=("ttt_synth_a",))[0])
            # the second call reuses the cached probes
            t = time.perf_counter()
            ident.identify(eyes, prefer="ttt_synth_a")
            self.assertLess(time.perf_counter() - t, 1.0)


if __name__ == "__main__":
    unittest.main()
