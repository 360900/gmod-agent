"""The brain drives on real maps (slow; skipped without the game's maps or with GMOD_AGENT_FAST=1).

The whole chain the bot uses in game, except the screen: a `move` intent, the brain's tick, the
route driver, the real map's planner and probe. The simulated player walks at TTT's 220 u/s in
the direction its held keys point relative to its view, slides along the map's real brushes
(the engine's player-box test), steps up to 18 u and falls down ledges. A run fails if the
player ever stands in an active hurt volume (lava) or doesn't arrive.
"""

import math
import os
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from test_brain import Clock, SimPose
from test_core import make_game

from gmod_agent import brain as brain_mod
from gmod_agent import interact, reflex, worldmodel
from gmod_agent.brain import P, T

MAPS = ("ttt_magma_v2b", "ttt_lifetheroof_b2_fix2017")
KEY_ANGLE = {"w": 0.0, "d": 90.0, "s": 180.0, "a": -90.0}


def _catalog():
    if os.environ.get("GMOD_AGENT_FAST"):
        return None, "GMOD_AGENT_FAST is set"
    from gmod_agent.world.gamefs import MapCatalog, default_game_dir

    gd = default_game_dir()
    if gd is None:
        return None, "Garry's Mod not installed"
    cat = MapCatalog(gd, Path(tempfile.gettempdir()) / f"gmod-agent-drive-catalog-{os.getpid()}.json")
    missing = [m for m in MAPS if cat.get(m) is None]
    return (None, f"maps not on disk: {missing}") if missing else (cat, "")


CATALOG, WHY = _catalog()


@unittest.skipIf(CATALOG is None, WHY)
class DriveOnRealMapsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gmod_agent.world.gamefs import GameFS
        from gmod_agent.world.mapnav import MapNav

        cls.tmp = tempfile.TemporaryDirectory()
        fs = GameFS(CATALOG.gmod)
        cls.navs = {m: MapNav.load(m, fs=fs, catalog=CATALOG, cache=Path(cls.tmp.name)) for m in MAPS}

    @classmethod
    def tearDownClass(cls):
        for nav in cls.navs.values():
            nav.close()
        cls.tmp.cleanup()
        Path(CATALOG.cache_file).unlink(missing_ok=True)

    def setUp(self):
        self.clock = Clock()
        fake = types.SimpleNamespace(monotonic=self.clock.monotonic, sleep=self.clock.sleep)
        self.mods = (brain_mod, worldmodel, reflex, interact)
        self._saved = [m.time for m in self.mods]
        for m in self.mods:
            m.time = fake

    def tearDown(self):
        for m, t in zip(self.mods, self._saved):
            m.time = t

    def drive(self, nav, start, goal, seconds):
        """Drive from start to goal; returns (intent, burned, feet)."""
        g = make_game()
        g.yaw_total = 0.0
        sim = SimPose(g, self.clock, tuple(start))
        g.pose = sim
        g.maps = types.SimpleNamespace(nav=nav, text=lambda: "",
                                       environment_at=lambda feet, hurting=False: nav.environment_at(feet, hurting))
        it = g.brain.add("move", T.LEGS, P.MODEL, "model", {"point": tuple(goal)}, {"near": 32.0}, ttl=seconds)
        burned = False
        deadline = self.clock.t + seconds
        while it.live and self.clock.t < deadline:
            g.brain.tick(self.clock.t)
            burned |= self.physics(g, sim, nav)
        return it, burned, sim.feet

    def physics(self, g, sim, nav, dt=1 / 30) -> bool:
        """One tick of the simulated player; returns whether it stands in a hazard."""
        codes = {g.input.code(k): k for k in KEY_ANGLE}
        geom = nav.g
        keys = [codes[c] for c in g.input.held if c in codes]
        crouch = g.input.code("ctrl") in g.input.held
        hull = (np.array([-16.0, -16.0, 0.0]), np.array([16.0, 16.0, 36.0 if crouch else 72.0]))
        x, y, z = sim.feet
        vz = getattr(sim, "vz", 0.0)
        vx = vy = 0.0
        if keys:
            ax = sum(math.cos(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
            ay = sum(math.sin(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
            n = math.hypot(ax, ay) or 1
            speed = 220 * (0.35 if crouch else 1.0)
            vx, vy = speed * ax / n, speed * ay / n
        nx, ny = x + vx * dt, y + vy * dt
        for cand in ((nx, ny), (nx, y), (x, ny)):           # slide along walls
            floor = nav.locate((cand[0], cand[1], z + 18))
            if floor is None:
                continue
            fz = floor.feet[2]
            if fz > z + 18.5:
                continue                                    # a step too high
            if geom.hull_blocked(np.array([[cand[0], cand[1], max(fz, z) + 1]]), hull)[0]:
                continue
            x, y = cand
            if fz < z - 1:                                  # off a ledge: fall
                vz -= 600 * dt
                z = max(fz, z + vz * dt)
            else:
                z, vz = fz, 0.0
            break
        sim.vz = vz
        sim.vel = ((x - sim.feet[0]) / dt, (y - sim.feet[1]) / dt, 0.0)
        sim.feet = [x, y, z]
        self.clock.t += dt
        return nav.environment_at(sim.feet) == "hazard"

    def test_roams_from_place_to_place_without_pacing(self):
        """Roaming with the map: goes to one area after another, looks around at each, never
        straight back to the area it just left, never into a hazard."""
        from gmod_agent import roam

        saved = roam.time
        roam.time = types.SimpleNamespace(monotonic=self.clock.monotonic, sleep=self.clock.sleep)
        try:
            import random

            for name, nav in self.navs.items():
                random.seed(3)
                g = make_game()
                g.yaw_total = 0.0
                start = nav.spawns()[0]
                sim = SimPose(g, self.clock, tuple(start))
                g.pose = sim
                g.maps = types.SimpleNamespace(nav=nav, text=lambda: "",
                                               environment_at=lambda feet, hurting=False, n=nav: n.environment_at(feet, hurting))
                g.interact = types.SimpleNamespace(visited={})
                g.model_playing = lambda: True
                g.model_playing = lambda: True
                r = roam.Roamer(g, enabled=True)
                burned, areas = False, []
                end = self.clock.t + 90
                while self.clock.t < end:
                    g.last_call = self.clock.t
                    r.tick(self.clock.t)
                    g.brain.tick(self.clock.t)
                    burned |= self.physics(g, sim, nav)
                    here = nav.region_label(sim.feet)
                    g.interact.visited[here] = self.clock.t
                    if not areas or areas[-1] != here:
                        areas.append(here)
                targets = [lab for _, lab in r.recent]
                self.assertFalse(burned, name)
                self.assertGreaterEqual(len(set(targets)), 3, (name, targets))
                self.assertEqual(len(targets), len(set(targets)), (name, targets))   # never the same place twice
                self.assertGreaterEqual(len(set(areas)), 4, (name, areas, [(i.id, i.status, round(i.started)) for i in g.brain.intents.values() if i.kind == 'move']))
        finally:
            roam.time = saved

    def walk_pairs(self, nav, n, rng):
        """Spawn pairs whose route needs only walking (the simulation has no doors, jumps or
        ladders), not too short."""
        P_ = nav.spawns()
        out = []
        for _ in range(200):
            a, b = rng.choice(len(P_), 2, replace=False)
            r = nav.path(P_[a], P_[b])
            if not r["ok"] or any(w["action"] not in ("start", "walk", "crouch") for w in r["waypoints"]):
                continue
            length = sum(math.dist(u["p"][:2], v["p"][:2]) for u, v in zip(r["waypoints"], r["waypoints"][1:]))
            if length > 300:
                out.append((P_[a], P_[b], length))
            if len(out) == n:
                break
        return out

    def test_drives_between_spawns_and_never_into_hazards(self):
        rng = np.random.default_rng(1)
        for name, nav in self.navs.items():
            pairs = self.walk_pairs(nav, 6, rng)
            self.assertGreaterEqual(len(pairs), 3, name)
            for start, goal, length in pairs:
                it, burned, feet = self.drive(nav, start, goal, seconds=length / 220 * 2.5 + 6)
                self.assertFalse(burned, (name, start, goal))
                self.assertTrue(it.status.startswith("done: arrived"), (name, it.status, start, goal, feet))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(CATALOG is None, WHY)
class CoverOnRealMapsTest(unittest.TestCase):
    def test_cover_from_a_shot_is_hidden_from_both_readings_and_not_here(self):
        import time as _t

        from gmod_agent.audio import mirror_behind
        from gmod_agent.world.gamefs import GameFS
        from gmod_agent.world.mapnav import MapNav

        with tempfile.TemporaryDirectory() as tmp:
            nav = MapNav.load(MAPS[0], fs=GameFS(CATALOG.gmod), catalog=CATALOG, cache=Path(tmp))
            try:
                g = make_game()
                checked = 0
                for spawn in nav.spawns()[:12]:
                    sim = SimPose(g, Clock(), tuple(spawn))
                    g.pose = sim
                    g.maps = types.SimpleNamespace(nav=nav)
                    g.body._last_gunshot = (_t.monotonic(), 50.0)          # shots from 50° right
                    yaw = sim.world_yaw()
                    pose = sim.current()
                    threats = [interact.Interactions.along(nav, pose.eye, (yaw - b + 180) % 360 - 180)
                               for b in (50.0, mirror_behind(50.0))]
                    if not any(nav.los(t, pose.eye) for t in threats):
                        continue                                           # nobody could have hit us here
                    try:
                        msg, it = g.interact.cover(owner="reflex")
                    except ValueError:
                        continue                                           # no cover in reach: fine
                    spot = it.target["point"]
                    crouch = "crouched" in msg
                    eye = (spot[0], spot[1], spot[2] + (28.0 if crouch else 64.0))   # hidden as promised
                    self.assertFalse(any(nav.los(t, eye) for t in threats), (spawn, spot, msg))
                    self.assertGreater(math.dist(spot[:2], pose.feet[:2]), 40, (spawn, msg))
                    checked += 1
                self.assertGreater(checked, 2)
            finally:
                nav.close()
