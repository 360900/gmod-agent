"""The brain: intents on tracks composing into one body, guarded every tick by the world model.

The first tests are the questions a player-like brain must answer without special cases:
crouch + search a body + shoot + stand up; follow + talk + shoot + stop each in order; notice the
wrong player under the crosshair and stop firing at once. Then the map navigation, driven through
`move` intents in a small simulated world (a player walking at TTT's 220 u/s in the direction
its keys point relative to its view, a lava pool, walls, an obstacle the map doesn't know), the
reflexes and the hit rules.
"""

import math
import time
import types
import unittest

from test_core import make_game

from gmod_agent import brain as brain_mod
from gmod_agent import interact, reflex, worldmodel
from gmod_agent.brain import P, T, fire_guard

W, H = 2560, 1440


class Clock:
    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


# --- a small world ---------------------------------------------------------------------------------
LAVA = (300.0, 500.0, -100.0, 100.0)       # x0, x1, y0, y1
WALL_Y = 400.0


def in_lava(x, y, margin=0.0):
    return LAVA[0] - margin <= x <= LAVA[1] + margin and LAVA[2] - margin <= y <= LAVA[3] + margin


class FakeNav:
    """A map: A* over 16-unit cells around the lava and learned blocks; probes tell the truth."""

    def __init__(self, honest=True):
        self.honest = honest     # False: plans straight through the lava (a wrong plan)
        self.blocks = []
        self.doors = {}

    def _free(self, x, y):
        if self.honest and in_lava(x, y, 32):
            return False
        if abs(y) > WALL_Y - 16:
            return False
        return not any(math.hypot(x - bx, y - by) < r for bx, by, r in self.blocks)

    def _clear(self, a, b):
        return all(self._free(a[0] + (b[0] - a[0]) * k / 40, a[1] + (b[1] - a[1]) * k / 40) for k in range(1, 41))

    def path(self, start, goal):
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
            cells, c = [], gl
            while c is not None:
                cells.append([c[0] * C, c[1] * C, 0.0])
                c = came[c]
            cells = [list(start)] + cells[::-1][1:-1] + [list(goal)]
            pts, k = [cells[0]], 0
            while k < len(cells) - 1:
                j = len(cells) - 1
                while j > k + 1 and not self._clear(cells[k], cells[j]):
                    j -= 1
                pts.append(cells[j])
                k = j
        return {"ok": True, "waypoints": [{"p": pts[0], "action": "start"}] + [{"p": p, "action": "walk"} for p in pts[1:]]}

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

    def escape(self, feet, max_dist=256):
        return (LAVA[0] - 40, feet[1], 0.0)

    def region_label(self, feet):
        return "A1"

    def goal_from_pixel(self, *a, **kw):
        return None


class SimPose:
    """Stands in for PoseTracker: the simulated player's exact position and view."""

    def __init__(self, game, clock, start):
        self.g, self.clock = game, clock
        self.feet = list(start)
        self.vel = (0.0, 0.0, 0.0)
        self.listeners = []
        self.history = []

    def current(self, max_age=0.5):
        from gmod_agent.pose import Pose

        x, y, z = self.feet
        crouched = self.g.input.code("ctrl") in self.g.input.held
        eye = z + (28 if crouched else 64)
        return Pose(self.clock.t, (x, y, eye), self.world_yaw(), self.world_pitch(), 220.0, self.vel, crouched)

    at = lambda self, t, within=0.12: self.current()  # noqa: E731

    def world_yaw(self):
        return (-self.g.yaw_total + 180) % 360 - 180

    def world_pitch(self):
        return -self.g.input.pitch

    def text(self):
        return ""


KEY_ANGLE = {"w": 0.0, "d": 90.0, "s": 180.0, "a": -90.0}


class World(unittest.TestCase):
    """A game with a fake clock, the simulated player and a map."""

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

    def game(self, nav=None, start=(0.0, 0.0, 0.0)):
        g = make_game()
        g.yaw_total = 0.0
        g.pose = SimPose(g, self.clock, start)
        g.maps = types.SimpleNamespace(nav=nav or FakeNav(), text=lambda: "",
                                       environment_at=lambda feet, hurting=False: (nav or FakeNav()).environment_at(feet))
        return g

    def step(self, g, seconds, obstacle=None):
        """Brain ticks and physics for a while; True if the player ever stood in the lava."""
        burned = False
        sim = g.pose
        codes = {g.input.code(k): k for k in KEY_ANGLE}
        dt = 1 / 30
        for _ in range(int(seconds / dt)):
            g.brain.tick(self.clock.t)
            keys = [codes[c] for c in g.input.held if c in codes]
            vx = vy = 0.0
            if keys:
                ax = sum(math.cos(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
                ay = sum(math.sin(math.radians(sim.world_yaw() - KEY_ANGLE[k])) for k in keys)
                n = math.hypot(ax, ay) or 1
                speed = 220 * (0.35 if g.input.code("ctrl") in g.input.held else 1.0)
                vx, vy = speed * ax / n, speed * ay / n
            nx, ny = sim.feet[0] + vx * dt, sim.feet[1] + vy * dt
            if obstacle and obstacle(nx, ny):
                nx, ny = sim.feet[0], sim.feet[1]
            if abs(ny) > WALL_Y:
                ny = sim.feet[1]
            sim.vel = ((nx - sim.feet[0]) / dt, (ny - sim.feet[1]) / dt, 0.0)
            sim.feet = [nx, ny, 0.0]
            burned |= in_lava(nx, ny)
            self.clock.t += dt
        return burned

    def see(self, g, people: dict, under: str | None = None, name: str = ""):
        """Perception: players (id -> world feet position) seen this frame; `under` is the one
        whose box holds the crosshair."""
        w = g.world
        for pid, pos in people.items():
            e = w.get(pid) or w.add("player", pos)
            if e.id != pid:   # make the test's ids the entity ids
                w.entities.pop(e.id)
                e.id = pid
                w.entities[pid] = e
            e.pos, e.seen = pos, self.clock.t
            cx = W / 2 if pid == under else W / 2 + 400
            e.box, e.box_t = (cx - 40, H / 2 - 150, cx + 40, H / 2 + 150), self.clock.t
            e.yaw_total_at_box, e.pitch_at_box = g.yaw_total, g.input.pitch
        w.crosshair, w.crosshair_t, w.crosshair_name = under, self.clock.t, name

    def held(self, g, key):
        return g.input.code(key) in g.input.held


class PlayerLikeTest(World):
    def test_crouch_search_a_body_shoot_stop_and_stand_all_compose(self):
        g = self.game(start=(0.0, 0.0, 0.0))
        body = g.world.add("body", (120.0, 0.0, 0.0))
        out, _ = g.run_commands(f"crouch; id {body.id}")
        self.assertIn("crouching", out[0])
        self.step(g, 0.2)
        self.assertTrue(self.held(g, "ctrl"))                    # crouched while walking to it
        self.step(g, 3.0)
        self.assertTrue(self.held(g, "ctrl"))                    # still crouched: nothing undid it
        self.assertIn(g.input.code("e"), g.input.taps)           # searched
        self.assertTrue(any("search window" in e.text for e in g.events.since(0)))
        self.see(g, {"p3": (300.0, 0.0, 0.0)}, under="p3")
        g.body.last_shot_hit = self.clock.t                      # p3 shot at us: we may fire back
        g.body.under_fire = lambda within=4.0: True
        out, _ = g.run_commands("fire p3")
        self.step(g, 0.1)
        self.assertTrue(g.brain.firing)                          # firing, crouched
        self.assertTrue(self.held(g, "ctrl"))
        g.run_commands("stopshoot")
        self.step(g, 0.05)
        self.assertFalse(g.brain.firing or self.held(g, "mouse1"))
        self.assertTrue(self.held(g, "ctrl"))                    # still crouched
        g.run_commands("stand")
        self.step(g, 0.05)
        self.assertFalse(self.held(g, "ctrl"))

    def test_follow_talk_shoot_and_stop_each_in_order(self):
        g = self.game(start=(0.0, 0.0, 0.0))
        said = {}

        class Speech:
            can_speak = True

            def say_line(self, text, team=False):
                said[1] = [text, "speaking"]
                return 1

            def state(self, t):
                return said[t][1]

            def cancel(self, t):
                said[t][1] = "cut off"

        g.speech = Speech()
        self.see(g, {"p3": (600.0, 300.0, 0.0), "p5": (200.0, -200.0, 0.0)}, under="p5")
        g.body.under_fire = lambda within=4.0: True              # p5 is shooting at us
        out, _ = g.run_commands('follow p3; say "on it, following you"; attack p5')
        ids = [int(line.split("#")[1].split()[0]) for line in out]
        follow, talk, fire = (g.brain.get(i) for i in ids)
        self.step(g, 0.2)
        self.assertEqual(follow.status, "active")
        self.assertEqual(talk.status, "active")
        self.assertTrue(g.brain.firing)                          # all three at once
        self.assertTrue(any(self.held(g, k) for k in "wasd"))
        g.run_commands(f"cancel #{talk.id}")
        self.assertEqual(said[1][1], "cut off")                  # stops talking mid-line
        g.run_commands(f"cancel #{fire.id}")
        self.step(g, 0.05)
        self.assertFalse(g.brain.firing or self.held(g, "mouse1"))
        self.assertEqual(follow.status, "active")                # still following
        g.run_commands(f"cancel #{follow.id}")
        self.step(g, 0.05)
        self.assertFalse(any(self.held(g, k) for k in "wasd"))
        order = [h for h in g.brain.history if h.startswith(tuple(f"#{i} " for i in ids))]
        self.assertEqual([h.split()[0] for h in order], [f"#{talk.id}", f"#{fire.id}", f"#{follow.id}"])

    def test_stops_firing_the_moment_the_wrong_player_is_under_the_crosshair(self):
        g = self.game()
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3", name="Hofman")
        g.world.get("p3").name = "Hofman"
        g.body.under_fire = lambda within=4.0: True
        g.run_commands("fire p3 for 5000")
        self.step(g, 0.1)
        self.assertTrue(g.brain.firing)        
        # someone else steps in front: the boxes say p5, or the printed name differs
        self.see(g, {"p3": (500.0, 0.0, 0.0), "p5": (300.0, 0.0, 0.0)}, under="p5")
        self.step(g, 1 / 30)
        self.assertFalse(g.brain.firing or self.held(g, "mouse1"))                 # within one tick
        fire = next(i for i in g.brain.intents.values() if i.kind == "fire")
        self.assertIn("p5", fire.status)
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3", name="Huffman")
        self.step(g, 1 / 30)
        self.assertFalse(g.brain.firing or self.held(g, "mouse1"))                 # the printed name isn't Hofman's
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3", name="Hofman")
        self.step(g, 1 / 30)
        self.assertTrue(g.brain.firing)                          # back on target: fires again

    def test_chains_run_in_order_and_a_failed_step_ends_the_chain(self):
        g = self.game()
        out, _ = g.run_commands("move area_missing > crouch")
        self.assertIn("error", out[0])
        out, _ = g.run_commands("wait 300 > crouch")
        self.step(g, 0.1)
        self.assertFalse(self.held(g, "ctrl"))                   # waits for the first step
        self.step(g, 0.4)
        self.assertTrue(self.held(g, "ctrl"))


class BrainTest(World):
    def test_priority_wins_and_the_loser_resumes(self):
        g = self.game()
        walk = g.brain.add("keys", T.LEGS, P.MODEL, "model", args={"keys": ["w"]})
        self.step(g, 0.05)
        self.assertTrue(self.held(g, "w"))
        back = g.brain.add("keys", T.LEGS, P.SURVIVAL, "survival", args={"keys": ["s"], "timed": True}, ttl=0.2)
        self.step(g, 0.05)
        self.assertTrue(self.held(g, "s") and not self.held(g, "w"))
        self.assertTrue(walk.status.startswith("waiting"))
        self.step(g, 0.3)
        self.assertTrue(back.ok)
        self.assertTrue(self.held(g, "w"))                       # resumes by itself

    def test_an_intent_needs_all_its_tracks(self):
        g = self.game()
        g.brain.add("look", T.GAZE, P.COMBAT, "reflex", {"rel": (90.0, 0.0)})
        use = g.brain.add("use", T.GAZE | T.HANDS, P.INTERACT, "model", {"point": (40.0, 0.0, 0.0)})
        self.step(g, 0.05)
        self.assertIn("gaze busy", use.status)

    def test_focus_loss_ends_everything(self):
        g = self.game()
        g.run_commands("walk w; crouch")
        self.step(g, 0.05)
        g.focus.focused = False
        try:
            self.step(g, 0.05)
            self.assertFalse(g.input.held)
            self.assertFalse(any(i.live for i in g.brain.intents.values()))
        finally:
            g.focus.focused = True


class NavigationTest(World):
    def go(self, g, goal, seconds=12.0, obstacle=None):
        it = g.brain.add("move", T.LEGS, P.MODEL, "model", {"point": goal}, {"near": 28.0}, ttl=seconds)
        burned = False
        end = self.clock.t + seconds
        while it.live and self.clock.t < end:
            burned |= self.step(g, 0.1, obstacle)
        return it, burned

    def test_drives_around_the_lava_and_arrives(self):
        g = self.game()
        it, burned = self.go(g, (800.0, 0.0, 0.0))
        self.assertFalse(burned)
        self.assertTrue(it.status.startswith("done: arrived"), it.status)

    def test_never_walks_into_lava_even_with_a_wrong_plan(self):
        nav = FakeNav(honest=False)
        g = self.game(nav)
        it, burned = self.go(g, (800.0, 0.0, 0.0))
        self.assertFalse(burned)
        self.assertTrue(nav.blocks)
        self.assertTrue(any("stopped before a hurt zone" in e.text for e in g.events.since(0)))

    def test_learns_an_obstacle_it_cannot_see_and_goes_around(self):
        nav = FakeNav()
        g = self.game(nav)

        def crate(x, y):              # not on the map: a prop or a player in the way
            return 140 <= x <= 180 and -40 <= y <= 40

        it, _ = self.go(g, (260.0, 0.0, 0.0), obstacle=crate)
        texts = [e.text for e in g.events.since(0)]
        self.assertTrue(any("stuck, jumping" in t for t in texts))
        self.assertTrue(nav.blocks)
        self.assertTrue(it.status.startswith("done: arrived"), (it.status, texts[-4:]))

    def test_legs_keep_going_while_a_fight_holds_the_view(self):
        g = self.game()
        g.brain.add("look", T.GAZE, P.COMBAT, "reflex", {"rel": (120.0, 0.0)}, ttl=30)
        it, burned = self.go(g, (600.0, 300.0, 0.0))
        self.assertFalse(burned)
        self.assertTrue(it.status.startswith("done: arrived"), it.status)


class ReflexTest(World):
    def test_stops_a_manual_walk_into_lava(self):
        g = self.game(start=(280.0, 0.0, 0.0))
        g.run_commands("walk w 1500")
        self.step(g, 1 / 30)
        g.reflexes.on_pose(g.pose.current())
        self.step(g, 1 / 30)
        self.assertTrue(self.held(g, "s") and not self.held(g, "w"))
        self.assertTrue(any("walking into a hurt zone" in e.text for e in g.events.since(0)))

    def test_walks_out_of_lava(self):
        g = self.game(start=(320.0, 0.0, 0.0))
        g.reflexes.on_pose(g.pose.current())
        self.step(g, 1.0)
        self.assertFalse(in_lava(*g.pose.feet[:2]))

    def test_fire_guard_rules(self):
        g = self.game()
        ctx = brain_mod.Ctx(self.clock.t, g, g.pose.current(), 0.0, g.world)
        it = g.brain.add("fire", T.TRIGGER, P.COMBAT, "model", {"entity": "p3"})
        g.set_orders("stay with the group")                      # duo: nobody may be shot
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
        self.assertIn("not allowed", fire_guard(ctx, it))
        g.set_orders("KOS p3", shoot="p3: killed Alice")
        self.assertIsNone(fire_guard(ctx, it))
        g.world.crowded = True
        self.assertIn("next to the target", fire_guard(ctx, it))


class HitRulesTest(World):
    def test_damage_in_a_hurt_volume_is_the_environment(self):
        g = self.game(start=(400.0, 0.0, 0.0))
        self.assertEqual(g.body._classify_hit(self.clock.t)[0], "hazard")

    def test_a_blade_heard_means_attacked_and_unknown_is_not_environment(self):
        g = make_game()
        g.body._last_quiet_attack = (time.monotonic(), -150.0)
        self.assertEqual(g.body._classify_hit(time.monotonic()), ("attacked", -150.0))
        g.body._last_quiet_attack = None
        self.assertEqual(g.body._classify_hit(time.monotonic())[0], "unknown")

    def test_our_own_gunshots_are_not_someone_shooting_at_us(self):
        from gmod_agent.audio import SoundEvent

        g = make_game()
        g.brain.firing = True
        ev = SoundEvent.__new__(SoundEvent)
        ev.label, ev.bearing, ev.level_db = "gunshot: M16", 0.0, -20.0
        g.body.on_sound(ev)
        self.assertIsNone(g.body._last_gunshot)


class RoundTest(unittest.TestCase):
    def test_kos_orders_do_not_carry_into_the_next_round(self):
        import gmod_agent.compact as compact

        g = make_game()
        g.set_orders("kill Bob", shoot="Bob, red shirt: KOS")
        self.assertIsNone(g.may_shoot())
        saved = compact.run
        compact.run = lambda game: None
        try:
            g.on_round_boundary()
        finally:
            compact.run = saved
        self.assertIsNotNone(g.may_shoot())      # nobody may be shot until new orders say so


if __name__ == "__main__":
    unittest.main()


class TextReaderTest(unittest.TestCase):
    def test_name_distance_forgives_look_alikes_not_other_names(self):
        from gmod_agent.ocr import name_distance, same_player

        self.assertTrue(same_player("3v1I", "3v1l"))          # l read as I
        self.assertTrue(same_player("xX_Sn1per_Xx", "xX Sn1per Xx"))
        self.assertFalse(same_player("Huffman", "Hofman"))
        self.assertLess(name_distance("Hofman", "Hoffman"), name_distance("Hofman", "Huffman"))

    def test_dictionary_parser(self):
        import tempfile
        from pathlib import Path

        from gmod_agent.ocr import read_dict

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "inference.yml"
            p.write_text("PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - a\n  - ''''\n  - '-'\n"
                         "  - \":\"\n  - Z\nPreProcess:\n  - x\n", encoding="utf-8")
            self.assertEqual(read_dict(p), ["a", "'", "-", ":", "Z"])

    def test_reads_a_rendered_name_and_voice_panel(self):
        from PIL import Image, ImageDraw, ImageFont

        from gmod_agent import ocr

        if not (_models() / "inference.onnx").exists():
            self.skipTest("text reader model not downloaded")
        r = ocr.TextReader()
        img = Image.new("RGB", (2560, 1440), (60, 70, 80))
        d = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        except OSError:
            self.skipTest("no DejaVu font")
        y = ocr.VOICE_Y0
        d.rectangle((ocr.VOICE_X0, y, ocr.VOICE_X1, y + ocr.VOICE_H - 1), fill=(200, 200, 200), outline=(235, 235, 235),
                    width=3)
        d.text((ocr.NAME_X0 + 4, y + 7), "Hofman", fill=(20, 20, 20), font=font)
        self.assertEqual(ocr.voice_names(img, r), ["Hofman"])


def _models():
    from gmod_agent.winutil import data_dir

    return data_dir() / "models" / "pp-ocrv6-small-rec"


class ShowposTextTest(unittest.TestCase):
    def test_reads_position_and_angles_without_templates(self):
        from PIL import Image, ImageDraw, ImageFont

        from gmod_agent.showpos import OcrShowpos

        if not (_models() / "inference.onnx").exists():
            self.skipTest("text reader model not downloaded")
        try:
            font = ImageFont.truetype("DejaVuSansMono.ttf", 11)
        except OSError:
            self.skipTest("no DejaVu font")
        img = Image.new("RGB", (2560, 1440), (70, 60, 50))
        d = ImageDraw.Draw(img)
        x, y = 2113, 6
        for k, line in enumerate(("pos:  -1880.19 220.75 129.82", "ang:  -1.30 -105.29 0.00", "vel:  220.00")):
            d.text((x, y + 13 * k), line, fill=(255, 255, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0))
        r = OcrShowpos()
        s = r.read(img, want_ang=True)
        self.assertEqual(s.pos, (-1880.19, 220.75, 129.82))
        self.assertEqual(s.ang, (-1.30, -105.29, 0.00))
        self.assertIsNone(r.read(Image.new("RGB", (2560, 1440), (70, 60, 50))).pos)


class UnstickTest(World):
    def test_crouch_jumps_over_a_brick_it_walked_into(self):
        g = self.game(start=(0.0, 0.0, 0.0))
        g.maps = types.SimpleNamespace(nav=None, text=lambda: "")

        def brick(x, y):            # crossable only in the air (a crouch jump clears it)
            return 30 <= x <= 50 and g.brain.crouch_jump_until <= self.clock.t

        g.brain.add("unstick", T.LEGS | T.HANDS, P.SURVIVAL - 1, "unstick", ttl=5)
        self.step(g, 0.2, obstacle=brick)
        self.assertIn(g.input.code("space"), g.input.taps)          # jumped, holding W
        self.step(g, 2.0, obstacle=brick)
        self.assertGreater(g.pose.feet[0], 40)                       # up over its front edge
        it = next(i for i in g.brain.intents.values() if i.kind == "unstick")
        self.assertEqual(it.status, "done: free")

    def test_tries_other_ways_when_straight_on_fails(self):
        g = self.game(start=(0.0, 0.0, 0.0))
        g.maps = types.SimpleNamespace(nav=None, text=lambda: "")
        wall = lambda x, y: x >= 30     # noqa: E731  too high straight on: only sideways works
        it = g.brain.add("unstick", T.LEGS | T.HANDS, P.SURVIVAL - 1, "unstick", ttl=6)
        self.step(g, 4.0, obstacle=wall)
        self.assertEqual(it.status, "done: free")
        self.assertGreater(abs(g.pose.feet[1]), 40)                  # got away to a side


class MouseFreeTest(unittest.TestCase):
    def guard(self):
        from gmod_agent.focus import FocusGuard

        f = FocusGuard(r"steam_app_4000")
        f.backend, f.active_class = "kwin", "steam_app_4000"
        f.window_rect = (0.0, 0.0, 2560.0, 1440.0)
        return f

    def test_cursor_free_only_when_it_stays_off_the_middle(self):
        f = self.guard()
        self.assertFalse(f.cursor_free())                       # never reported: the game holds it
        f._on_cursor(1280.0, 720.0)
        self.assertFalse(f.cursor_free())                       # parked in the middle: held
        f._on_cursor(1500.0, 600.0)
        self.assertFalse(f.cursor_free())                       # a turn the game recenters: held
        f._on_cursor(1280.0, 720.0)
        f._on_cursor(900.0, 500.0)
        f.off_since -= 0.3
        self.assertTrue(f.cursor_free())                        # stayed off: a menu freed it
        f.cursor_t -= 5
        self.assertFalse(f.cursor_free())                       # quiet for long: held again

    def test_turning_slows_down_when_the_cursor_gets_far_from_the_middle(self):
        from test_core import make_game

        g = make_game()
        f = self.guard()
        g.focus = f
        f.on_drift = g._on_drift
        g.input.turn = lambda y, p, d: (y, p)
        rate = g.turn_rate
        g.turn(3.0, 0.0)                                         # a turn the game recenters...
        f._on_cursor(2300.0, 720.0)                              # ...but the cursor got 80% to the edge
        self.assertGreaterEqual(g.turn_rate, rate)               # could be a menu: no cut yet
        f._on_cursor(1290.0, 722.0)                              # the game pulled it back: it outran
        self.assertLess(g.turn_rate, rate)
        cut = g.turn_rate
        for x in (2400.0, 1285.0, 2500.0, 1280.0):               # the same overshoot, reported again
            f._on_cursor(x, 720.0)
        self.assertEqual(g.turn_rate, cut)                       # one cut, not one per report
        g._overshoot_t -= 5
        g.turn(1.0, 0.0)
        f._on_cursor(300.0, 200.0)                               # a menu: out and staying out
        self.assertGreaterEqual(g.turn_rate, cut)               # no cut (only the slow recovery)
        y, _ = g.turn(45.0, 0.0, 26)                             # capped: the rest comes next ticks
        self.assertLess(y, 45.0)
        self.assertGreater(y, 0.0)
        self.assertAlmostEqual(g.turn_fully(45.0, 0.0, 26)[0], 45.0)   # set amounts still arrive whole

    def test_overview_takes_the_input(self):
        f = self.guard()
        self.assertTrue(f.focused)
        f.effects = {"blur", "overview"}
        self.assertFalse(f.focused)
        f.effects = {"blur"}
        self.assertTrue(f.focused)

    def test_no_turning_while_the_mouse_is_free(self):
        from test_core import make_game

        g = make_game()
        f = self.guard()
        g.focus = f
        moved = []
        g.input.turn = lambda y, p, d: moved.append((y, p)) or (y, p)
        f._on_cursor(1000.0, 500.0)
        f.off_since -= 0.3
        self.assertEqual(g.turn(3.0, 0.0), (0.0, 0.0))
        self.assertEqual(moved, [])
        f.cursor_t -= 5
        self.assertEqual(g.turn(3.0, 0.0), (3.0, 0.0))
        self.assertEqual(moved, [(3.0, 0.0)])


class CloseGunfireTest(unittest.TestCase):
    def test_close_gunfire_from_the_side_turns_us_but_never_fires(self):
        from gmod_agent.audio import SoundEvent
        from test_core import make_game

        g = make_game()
        calls = []
        g.reflexes.defend = lambda bearing, kind="shot": calls.append((round(bearing), kind))
        ev = lambda b, db: SoundEvent(1, 0.0, b, db, 20.0, True, 0.3, "gunshot")   # noqa: E731
        g.body.on_sound(ev(10.0, -15.0))             # in front: we can see it, no turning
        g.body.on_sound(ev(80.0, -40.0))             # far away: the models hear it in the digest
        self.assertEqual(calls, [])
        g.body.on_sound(ev(80.0, -15.0))             # close, to the right: someone may be shooting at us
        self.assertEqual(calls, [(80, "gunfire")])
        g.body.on_sound(ev(-80.0, -15.0))            # not again within 3 s
        self.assertEqual(len(calls), 1)


class TriggerTest(unittest.TestCase):
    def test_the_trigger_is_pulled_again_and_again_for_semi_automatic_guns(self):
        from test_core import make_game, run_brain

        g = make_game()
        g.may_shoot = lambda: None
        m1 = g.input.code("mouse1")
        presses = []
        orig = g.input.press
        g.input.press = lambda c, protected=False: (presses.append(c), orig(c, protected))[1]
        g.brain.add("fire", T.TRIGGER, P.MODEL, "model", args={"every": 0.0, "timed": True}, ttl=1.0)
        run_brain(g, 1.0)
        self.assertGreaterEqual(presses.count(m1), 6)       # ~10 pulls a second, not one long hold


class ReloadTest(unittest.TestCase):
    def test_reloads_when_dry_in_a_fight_and_tops_up_when_quiet(self):
        import time as _t
        import types as _ty

        from test_core import make_game

        g = make_game()
        r = g.input.code("r")
        hud = lambda ammo: _ty.SimpleNamespace(ammo=ammo)   # noqa: E731
        b = g.body
        g.brain.firing = True
        b._reload_tick(hud(0.0), _t.monotonic())                  # dry mid-fight
        self.assertIn(r, g.input.taps)
        g.input.taps.clear()
        g.brain.firing = False
        now = _t.monotonic() + 10
        b.last_fire = now - 1.0
        b._reload_tick(hud(0.3), now)                              # just stopped: not yet
        self.assertNotIn(r, g.input.taps)
        b._reload_tick(hud(0.3), now + 5)                          # quiet for a while: top up
        self.assertIn(r, g.input.taps)
        b._reload_tick(hud(0.0), now + 9)                          # still empty after it: no reserve
        self.assertTrue(any("out of ammo" in e.text for e in g.events.since(0)))


class ScoutTest(unittest.TestCase):
    def look(self, t="none", side="-", ahead="open", n=0):
        return {"n": n, "near_side": "-", "near_dist": "-", "near_gun": "-", "t": t, "side": side, "ahead": ahead,
                "item": "none", "item_side": "-"}

    def test_a_threat_two_looks_agree_on_starts_the_reflex_at_once(self):
        from gmod_agent.scout import Scout
        from test_core import make_game

        g = make_game()
        sc = Scout(g, "off")
        sent, reflex = [], []
        g.events.add = lambda kind, text, **d: sent.append(text)
        g.reflexes.defend = lambda bearing, kind="shot": reflex.append((bearing, kind))
        sc.consider(self.look("shot", "R"), 0.0)          # one look: could be a slip
        self.assertEqual(reflex, [])
        sc.consider(self.look(), 0.15)
        sc.consider(self.look("shot", "R"), 0.3)          # two of the last three: real
        self.assertEqual(reflex, [(40.0, "gunfire")])     # turn right, take cover, never fire
        self.assertTrue(any(t.startswith("URGENT SHOOTING AT YOU from the right") for t in sent))

    def test_changes_go_out_within_a_fraction_of_a_second_repeats_dont(self):
        from gmod_agent.scout import Scout
        from test_core import make_game

        g = make_game()
        sc = Scout(g, "off")
        sent = []
        g.events.add = lambda kind, text, **d: sent.append((kind, text))
        for k in range(4):
            sc.consider(self.look(ahead="open"), k * 0.15)
        n0 = len(sent)
        sc.consider(self.look(ahead="wall"), 0.6)
        sc.consider(self.look(ahead="wall"), 0.75)        # confirmed: a wall ahead
        self.assertEqual(len(sent), n0 + 1)
        self.assertIn("ahead wall", sent[-1][1])
        for k in range(5):
            sc.consider(self.look(ahead="wall"), 0.9 + k * 0.15)
        self.assertEqual(len(sent), n0 + 1)               # the same picture isn't repeated at once


class LocalPilotTest(unittest.TestCase):
    def pilot(self):
        import time as _t

        from gmod_agent.localpilot import LocalPilot
        from gmod_agent.scout import Scout
        from test_core import make_game

        g = make_game()
        ran = []
        g.run_commands = lambda cmd, owner="model": (ran.append(cmd), ([f"#{len(ran) + 50} {cmd}"], []))[1]
        lp = LocalPilot(g, Scout(g, "off"))
        g.driver_seen = _t.monotonic() - 100
        g.behave.since = _t.monotonic() - 10
        return g, lp, ran

    @staticmethod
    def d(mode="keep", target="-", hands="none"):
        return {"t": "none", "side": "-", "ahead": "open", "mode": mode, "target": target, "hands": hands}

    def test_switches_when_two_looks_agree(self):
        g, lp, ran = self.pilot()
        lp.decide(self.d("search", "b2"))
        self.assertEqual(g.behave.mode, "group")                    # one look: could be a slip
        lp.decide(self.d("search", "b2"))
        self.assertEqual((g.behave.mode, g.behave.target), ("search", "b2"))

    def test_a_calm_switch_waits_its_turn_cover_goes_at_once(self):
        g, lp, ran = self.pilot()
        lp.decide(self.d("explore"))
        lp.decide(self.d("explore"))
        self.assertEqual(g.behave.mode, "explore")
        lp.decide(self.d("hold"))
        lp.decide(self.d("hold"))
        self.assertEqual(g.behave.mode, "explore")                  # explore only just started
        lp.decide(self.d("cover"))
        lp.decide(self.d("cover"))
        self.assertEqual(g.behave.mode, "cover")                    # cover never waits

    def test_hunt_needs_a_target(self):
        g, lp, ran = self.pilot()
        for _ in range(3):
            lp.decide(self.d("hunt"))
        self.assertEqual(g.behave.mode, "group")

    def test_stands_down_while_a_model_pilot_drives(self):
        import time as _t

        g, lp, ran = self.pilot()
        g.model_playing = lambda: True
        self.assertTrue(lp.active())
        g.driver_seen = _t.monotonic()
        self.assertFalse(lp.active())


class BehaviourTest(unittest.TestCase):
    def game(self):
        import time as _t

        from test_core import make_game

        g = make_game()
        ran = []

        def run(cmd, owner="model"):
            ran.append(cmd)
            it = g.brain.add("wait", T.LEGS if not cmd.startswith(("id", "look")) else T.HANDS, P.MODEL, owner, ttl=30)
            return [f"#{it.id} {cmd}"], []
        g.run_commands = run
        g.pose = types.SimpleNamespace(current=lambda age=1.0: types.SimpleNamespace(feet=(0.0, 0.0, 0.0)))
        now = _t.monotonic()
        return g, ran, now

    def test_group_follows_the_nearest_player_and_explores_alone(self):
        g, ran, now = self.game()
        b = g.behave
        b.tick(now)
        self.assertEqual(ran, ["explore"])                          # nobody around
        far = g.world.add("player", (2000.0, 0.0, 0.0))
        near = g.world.add("player", (300.0, 0.0, 0.0))
        b._end_all("test")
        b.tick(now)
        self.assertEqual(ran[-1], f"follow {near.id} near 160")
        self.assertNotEqual(near.id, far.id)

    def test_search_goes_to_the_nearest_unsearched_body_then_back_to_the_group(self):
        g, ran, now = self.game()
        b = g.behave
        b1 = g.world.add("body", (500.0, 0.0, 0.0))
        b2 = g.world.add("body", (100.0, 0.0, 0.0))
        g.world.note(b2.id, "searched")
        b.set("search")
        b.tick(now)
        self.assertIn(f"id {b1.id}", ran)
        g.world.note(b1.id, "searched")
        b._end_all("test")
        b.tick(now)
        self.assertEqual(b.mode, "group")

    def test_group_searches_a_body_close_by_first(self):
        g, ran, now = self.game()
        g.body.under_fire = lambda within=4.0: False
        body = g.world.add("body", (150.0, 0.0, 0.0))
        g.world.add("player", (300.0, 0.0, 0.0))
        g.behave.tick(now)
        self.assertEqual(ran, [f"id {body.id}"])                     # the body first, then the group
