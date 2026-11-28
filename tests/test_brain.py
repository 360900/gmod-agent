"""The executive (who moves the body), the map navigator, the survival guard and the hit rules.

The navigator tests drive the real MapNavigator through a small simulated world: a player that
walks at TTT's 220 u/s in the direction its held keys point relative to its view, on a map with
a lava pool, walls and an invisible obstacle, under a fake clock.
"""

import math
import time
import types
import unittest

from test_core import make_game

from gmod_agent import executive, navigator
from gmod_agent.executive import Ch, Prio


class Clock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def perf_counter(self):
        return self.t


class ExecutiveTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self._saved = executive.time
        executive.time = types.SimpleNamespace(monotonic=self.clock.monotonic)

    def tearDown(self):
        executive.time = self._saved

    def test_priority_preempts_and_a_revoked_lease_cannot_act(self):
        g = make_game()
        lost = []
        nav = g.exe.acquire("goto", Prio.NAV, Ch.VIEW | Ch.LEGS, ttl=5, on_lost=lambda l, why: lost.append(why))
        self.assertIsNotNone(nav)
        self.assertIsNone(g.exe.acquire("roam", Prio.IDLE, Ch.LEGS))          # weaker: refused
        fight = g.exe.acquire("defend", Prio.COMBAT, Ch.VIEW | Ch.LEGS, ttl=1)
        self.assertIsNotNone(fight)
        self.assertFalse(nav.valid)                                           # lost everything
        n = len(g.input.turns)
        self.assertFalse(nav.turn(10))                                        # can't move the view any more
        self.assertEqual(len(g.input.turns), n)
        self.assertTrue(fight.turn(10))

    def test_partial_preemption_keeps_the_rest_and_takes_it_back(self):
        g = make_game()
        nav = g.exe.acquire("goto", Prio.NAV, Ch.VIEW | Ch.LEGS, ttl=5)
        fight = g.exe.acquire("attack", Prio.COMBAT, Ch.VIEW, ttl=1)
        self.assertTrue(nav.valid)
        self.assertTrue(nav.holds(Ch.LEGS))     # legs to cover while the view fights
        self.assertFalse(nav.holds(Ch.VIEW))
        fight.release()
        self.assertTrue(nav.holds(Ch.VIEW))     # free again: back to the navigator

    def test_commitment_and_expiry(self):
        g = make_game()
        a = g.exe.acquire("a", Prio.NAV, Ch.LEGS, ttl=2)
        self.assertIsNone(g.exe.acquire("b", Prio.NAV, Ch.LEGS))   # same class, still committed
        self.clock.t += 0.5
        self.assertIsNotNone(g.exe.acquire("b", Prio.NAV, Ch.LEGS))
        self.assertFalse(a.valid)
        c = g.exe.acquire("c", Prio.SURVIVAL, Ch.LEGS, ttl=0.3)
        self.clock.t += 0.4
        self.assertFalse(c.valid)                                  # nobody renewed it: gone
        self.assertEqual(g.exe.owner(Ch.LEGS), "")

    def test_resume_callback_after_the_preemptor_lets_go(self):
        g = make_game()
        freed = []
        g.exe.acquire("goto", Prio.NAV, Ch.LEGS, ttl=5, on_free=lambda: freed.append(1))
        s = g.exe.acquire("survival", Prio.SURVIVAL, Ch.LEGS, ttl=1)
        s.release()
        time.sleep(0.05)   # callbacks run in their own thread
        self.assertEqual(freed, [1])

    def test_revoke_all_on_focus_loss(self):
        g = make_game()
        a = g.exe.acquire("goto", Prio.NAV, Ch.LEGS | Ch.VIEW, ttl=5)
        g.exe.revoke_all("focus lost")
        self.assertFalse(a.valid)
        self.assertEqual(g.exe.text(), "")


# --- a small world for the navigator ---------------------------------------------------------------
LAVA = (300.0, 500.0, -100.0, 100.0)       # x0, x1, y0, y1
WALL_Y = 400.0


def in_lava(x, y, margin=0.0):
    return LAVA[0] - margin <= x <= LAVA[1] + margin and LAVA[2] - margin <= y <= LAVA[3] + margin


class FakeNav:
    """Plans straight lines or around the lava (and around blocked spots); probes the truth."""

    def __init__(self, honest=True):
        self.honest = honest     # False: plans straight through the lava (a wrong plan)
        self.blocks = []
        self.doors = {}

    def _clear(self, a, b):
        for k in range(1, 41):
            x, y = a[0] + (b[0] - a[0]) * k / 40, a[1] + (b[1] - a[1]) * k / 40
            if self.honest and in_lava(x, y, 32):
                return False
            if any(math.hypot(x - bx, y - by) < r + 16 for bx, by, r in self.blocks):
                return False
        return True

    def _free(self, x, y):
        if self.honest and in_lava(x, y, 32):
            return False
        if abs(y) > WALL_Y - 16:
            return False
        return not any(math.hypot(x - bx, y - by) < r + 16 for bx, by, r in self.blocks)

    def path(self, start, goal):
        """A* over 16-unit cells, then the straight shortcuts a funnel would take."""
        import heapq

        if self._clear(start, goal):
            pts = [list(start), list(goal)]
        else:
            C = 16.0
            cell = lambda p: (round(p[0] / C), round(p[1] / C))  # noqa: E731
            s, gl = cell(start), cell(goal)
            openq, came, cost = [(0.0, s)], {s: None}, {s: 0.0}
            while openq:
                _, c = heapq.heappop(openq)
                if c == gl:
                    break
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    n = (c[0] + dx, c[1] + dy)
                    if not (-20 <= n[0] <= 70 and -25 <= n[1] <= 25) or not self._free(n[0] * C, n[1] * C):
                        continue
                    nc = cost[c] + math.hypot(dx, dy)
                    if nc < cost.get(n, 1e18):
                        cost[n], came[n] = nc, c
                        heapq.heappush(openq, (nc + math.hypot(gl[0] - n[0], gl[1] - n[1]), n))
            if gl not in came:
                return {"ok": False, "waypoints": []}
            cells = []
            c = gl
            while c is not None:
                cells.append([c[0] * C, c[1] * C, 0.0])
                c = came[c]
            cells = [list(start)] + cells[::-1][1:-1] + [list(goal)]
            pts = [cells[0]]
            k = 0
            while k < len(cells) - 1:
                j = len(cells) - 1
                while j > k + 1 and not self._clear(cells[k], cells[j]):
                    j -= 1
                pts.append(cells[j])
                k = j
        wps = [{"p": pts[0], "action": "start"}] + [{"p": p, "action": "walk"} for p in pts[1:]]
        return {"ok": True, "waypoints": wps}

    def nearest_walkable(self, p, r):
        return p

    def probe(self, feet, yaw, dist, step=4.0):
        dx, dy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for k in range(1, int(dist / step) + 1):
            x, y = feet[0] + dx * step * k, feet[1] + dy * step * k
            if in_lava(x, y, 8):
                return {"safe_dist": step * (k - 1), "reason": "hazard", "drop": None}
            if abs(y) > WALL_Y:
                return {"safe_dist": step * (k - 1), "reason": "wall", "drop": None}
        return {"safe_dist": dist, "reason": None, "drop": None}

    def block(self, pos, radius=24, ttl=20):
        self.blocks.append((pos[0], pos[1], radius))

    def set_door(self, d, st):
        self.doors[d] = st

    def environment_at(self, feet, hurting=False):
        return "hazard" if in_lava(feet[0], feet[1]) else ""

    def region_label(self, feet):
        return "A1"


class SimPose:
    """Stands in for PoseTracker: the simulated player's exact position and view."""

    def __init__(self, game, clock, start):
        self.g, self.clock = game, clock
        self.feet = list(start)
        self.vel = (0.0, 0.0, 0.0)
        self.listeners = []
        self.history = []

    def current(self, max_age=0.5):
        return navigator_pose(self)

    def world_yaw(self):
        return (-self.g.yaw_total + 180) % 360 - 180

    def world_pitch(self):
        return -self.g.input.pitch

    def text(self):
        return ""


def navigator_pose(sim):
    from gmod_agent.pose import Pose

    x, y, z = sim.feet
    return Pose(sim.clock.t, (x, y, z + 64), sim.world_yaw(), sim.world_pitch(), 220.0, sim.vel, False)


KEY_ANGLE = {"w": 0.0, "d": 90.0, "s": 180.0, "a": -90.0}


class NavigatorSimTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self._saved = (executive.time, navigator.time)
        fake = types.SimpleNamespace(monotonic=self.clock.monotonic, sleep=self.clock.sleep)
        executive.time = navigator.time = fake

    def tearDown(self):
        executive.time, navigator.time = self._saved

    def drive(self, nav, goal, seconds=12.0, start=(0.0, 0.0, 0.0), obstacle=None):
        g = make_game()
        g.yaw_total = 0.0
        sim = SimPose(g, self.clock, start)
        g.pose = sim
        g.maps = types.SimpleNamespace(nav=nav, text=lambda: "")
        mn = navigator.MapNavigator(g)
        g.mapnav = mn
        mn.go(goal, seconds * 1000)
        burned = False
        codes = {g.input.code(k): k for k in KEY_ANGLE}
        dt = 1 / 30
        for _ in range(int(seconds / dt)):
            if mn.goal is None:
                break
            mn.tick(self.clock.t)
            keys = [codes[c] for c in g.input.held if c in codes]
            vx = vy = 0.0
            if keys:
                ax = sum(math.cos(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
                ay = sum(math.sin(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
                n = math.hypot(ax, ay) or 1
                vx, vy = 220 * ax / n, 220 * ay / n
            nx, ny = sim.feet[0] + vx * dt, sim.feet[1] + vy * dt
            if obstacle and obstacle(nx, ny):
                nx, ny = sim.feet[0], sim.feet[1]      # pressed against it: no progress
            if abs(ny) > WALL_Y:
                ny = sim.feet[1]
            sim.vel = ((nx - sim.feet[0]) / dt, (ny - sim.feet[1]) / dt, 0.0)
            sim.feet = [nx, ny, 0.0]
            burned |= in_lava(nx, ny)
            self.clock.t += dt
        return g, mn, sim, burned

    def test_drives_around_the_lava_and_arrives(self):
        g, mn, sim, burned = self.drive(FakeNav(), (800.0, 0.0, 0.0))
        self.assertFalse(burned)
        self.assertIsNone(mn.goal)
        self.assertTrue(mn.last_result.startswith("arrived"), mn.last_result)
        self.assertLess(math.hypot(sim.feet[0] - 800, sim.feet[1]), 40)

    def test_never_walks_into_lava_even_with_a_wrong_plan(self):
        nav = FakeNav(honest=False)   # the plan leads straight across the lava
        g, mn, sim, burned = self.drive(nav, (800.0, 0.0, 0.0))
        self.assertFalse(burned)
        self.assertTrue(nav.blocks, "the guard marks the spot so the plan changes")
        self.assertTrue(any("stopped before a hurt zone" in e.text for e in g.events.since(0)))

    def test_learns_an_obstacle_it_cannot_see_and_goes_around(self):
        nav = FakeNav()

        def crate(x, y):              # not on the map: a prop or a player in the way
            return 140 <= x <= 180 and -40 <= y <= 40

        g, mn, sim, burned = self.drive(nav, (260.0, 0.0, 0.0), obstacle=crate)
        texts = [e.text for e in g.events.since(0)]
        self.assertTrue(any("stuck, jumped" in t for t in texts))
        self.assertTrue(nav.blocks)
        self.assertTrue(mn.last_result.startswith("arrived"), (mn.last_result, texts[-5:]))

    def test_keeps_walking_with_the_legs_while_a_fight_holds_the_view(self):
        nav = FakeNav()
        g = make_game()
        fight = None
        g2, mn, sim, burned = None, None, None, None
        # take the view for the fight right after starting; the legs must still arrive
        orig_tick = navigator.MapNavigator.tick
        state = {"n": 0}

        def tick(self_, now):
            state["n"] += 1
            if state["n"] == 3:
                state["lease"] = self_.game.exe.acquire("attack", Prio.COMBAT, Ch.VIEW, ttl=60)
            return orig_tick(self_, now)

        navigator.MapNavigator.tick = tick
        try:
            g2, mn, sim, burned = self.drive(nav, (600.0, 300.0, 0.0))
        finally:
            navigator.MapNavigator.tick = orig_tick
        self.assertFalse(burned)
        self.assertTrue(mn.last_result.startswith("arrived"), mn.last_result)


class SurvivalTest(unittest.TestCase):
    def test_stops_a_manual_walk_into_lava(self):
        from gmod_agent.survival import SurvivalGuard

        g = make_game()
        clock = Clock()
        sim = SimPose(g, clock, (280.0, 0.0, 0.0))   # just before the lava, facing +x
        g.yaw_total = 0.0
        g.pose = sim
        g.maps = types.SimpleNamespace(nav=FakeNav())
        g.run_commands("walk w 1500")
        guard = SurvivalGuard(g)
        guard.on_pose(sim.current())
        held = {g.input.code(k) for k in "ws"} & g.input.held
        self.assertEqual(held, {g.input.code("s")})   # stopped and stepping back
        self.assertTrue(any("walking into a hurt zone" in e.text for e in g.events.since(0)))


class HitRulesTest(unittest.TestCase):
    def test_damage_in_a_hurt_volume_is_the_environment(self):
        g = make_game()
        clock = Clock()
        sim = SimPose(g, clock, (400.0, 0.0, 0.0))   # in the lava
        g.pose = sim
        g.maps = types.SimpleNamespace(nav=FakeNav(), environment_at=lambda feet, hurting=False: FakeNav().environment_at(feet))
        kind, _ = g.body._classify_hit(time.monotonic())
        self.assertEqual(kind, "hazard")

    def test_a_blade_heard_means_attacked_and_unknown_is_not_environment(self):
        g = make_game()
        g.body._last_quiet_attack = (time.monotonic(), -150.0)
        self.assertEqual(g.body._classify_hit(time.monotonic()), ("attacked", -150.0))
        g.body._last_quiet_attack = None
        self.assertEqual(g.body._classify_hit(time.monotonic())[0], "unknown")

    def test_our_own_gunshots_are_not_someone_shooting_at_us(self):
        from gmod_agent.audio import SoundEvent

        g = make_game()
        g.body.shoot(1000, 0)
        ev = SoundEvent.__new__(SoundEvent)
        ev.label, ev.bearing, ev.level_db = "gunshot: M16", 0.0, -20.0
        g.body.on_sound(ev)
        self.assertIsNone(g.body._last_gunshot)


class RoundTest(unittest.TestCase):
    def test_kos_orders_do_not_carry_into_the_next_round(self):
        g = make_game()
        g.set_orders("kill Bob", shoot="Bob, red shirt: KOS")
        self.assertIsNone(g.may_shoot())
        g.on_round_boundary = types.MethodType(type(g).on_round_boundary, g)
        import gmod_agent.compact as compact
        saved = compact.run
        compact.run = lambda game: None
        try:
            g.on_round_boundary()
        finally:
            compact.run = saved
        self.assertIsNotNone(g.may_shoot())      # nobody may be shot until new orders say so


if __name__ == "__main__":
    unittest.main()
