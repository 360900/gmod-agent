"""Tests that run without a game, display or audio server: python -m unittest discover tests"""

import math
import threading
import time
import unittest

import numpy as np
from PIL import Image

from gmod_agent import audio, calibrate, view
from gmod_agent.game import Config, Game, InputBlocked
from gmod_agent.speech import number_words


class ProjectionTest(unittest.TestCase):
    def test_widescreen_fov(self):
        p = view.Projection(100, 1024, 576)
        self.assertAlmostEqual(p.hfov, 115.6, delta=0.1)
        self.assertAlmostEqual(view.Projection(90, 1024, 768).hfov, 90.0, places=6)

    def test_pixel_turn_roundtrip(self):
        p = view.Projection(100, 1024, 576)
        for yaw in (-50, -12.5, 0, 3, 40):
            dy, dp = p.pixel_to_turn(p.yaw_to_x(yaw), 288)
            self.assertAlmostEqual(dy, yaw, places=6)
            self.assertAlmostEqual(dp, 0, places=6)
        for pitch in (-35, 10, 30):
            _, dp = p.pixel_to_turn(512, p.pitch_to_y(pitch))
            self.assertAlmostEqual(dp, pitch, places=6)

    def test_pitched_camera(self):
        # looking 30 degrees up, the crosshair pixel needs no turn and a pixel straight
        # above needs only a pitch turn
        p = view.Projection(100, 1024, 576)
        for v in p.pixel_to_turn(512, 288, pitch=30):
            self.assertAlmostEqual(v, 0.0, places=9)
        dy, dp = p.pixel_to_turn(512, 100, pitch=30)
        self.assertAlmostEqual(dy, 0, places=6)
        self.assertGreater(dp, 0)


class PhaseShiftTest(unittest.TestCase):
    def test_recovers_translation(self):
        rng = np.random.default_rng(3)
        base = rng.random((300, 500)).astype(np.float32)
        base = np.asarray(Image.fromarray((base * 255).astype(np.uint8)).resize((500, 300), Image.BILINEAR), np.float32)
        a = base[20:220, 30:430]
        b = base[23:223, 23:423]  # content moved right by 7 px and up by 3 px
        dx, dy, conf = calibrate.phase_shift(a, b)
        self.assertAlmostEqual(dx, 7, delta=0.3)
        self.assertAlmostEqual(dy, -3, delta=0.3)
        self.assertGreater(conf, 8)


def _pan(sig, az):
    d = math.sin(math.radians(az))
    return np.stack([sig * (1 - d), sig * (1 + d)], 1) * 0.5


class AnalyzerTest(unittest.TestCase):
    def test_separates_simultaneous_sources(self):
        events = []
        an = audio.Analyzer(lambda ev, kind: kind == "end" and events.append(ev))
        rng = np.random.default_rng(0)
        n = audio.RATE * 4
        t = np.arange(n) / audio.RATE
        x = _pan(rng.normal(0, 0.003, n), 0)
        burst = np.zeros(n)
        burst[audio.RATE:audio.RATE + 4800] = rng.normal(0, 0.5, 4800) * np.exp(-np.arange(4800) / 800)
        x += _pan(burst, 60)
        steps = np.zeros(n)
        for k in range(1, 5):
            j = int(audio.RATE * (1.0 + 0.4 * k))
            steps[j:j + 1200] += rng.normal(0, 0.08, 1200) * np.exp(-np.arange(1200) / 300)
        x += _pan(steps, -35)
        tone = np.where((t > 2) & (t < 3.2), 0.1 * np.sin(2 * np.pi * 700 * t), 0)
        x += _pan(tone, -80)
        for k in range(0, n, 480):
            an.feed(x[k:k + 480].astype(np.float32), arrival=100 + (k + 480) / audio.RATE)
        bearings = sorted(round(e.bearing) for e in events if e.level_db > -45)
        self.assertTrue(any(abs(b - 60) < 8 for b in bearings), bearings)
        self.assertGreaterEqual(sum(abs(b + 35) < 6 for b in bearings), 3, bearings)
        self.assertTrue(any(abs(b + 80) < 6 for b in bearings), bearings)
        tone_ev = [e for e in events if abs(e.bearing + 80) < 6]
        self.assertAlmostEqual(tone_ev[0].duration, 1.2, delta=0.25)

    def test_mirror(self):
        self.assertEqual(audio.mirror_behind(40), 140)
        self.assertEqual(audio.mirror_behind(-30), -150)


class FakeInput:
    def __init__(self):
        self.pitch = 0.0
        self.yaw = 0.0
        self.turns = []
        self.taps = []
        self.held = set()
        self.protected = set()

    def turn(self, yaw, pitch=0.0, duration=0.0):
        target = max(-89.0, min(89.0, self.pitch + pitch))
        applied = target - self.pitch
        self.pitch = target
        self.yaw = (self.yaw + yaw) % 360
        self.turns.append((yaw, applied))
        return yaw, applied

    def tap(self, code, hold=0.03):
        self.taps.append(code)

    def press(self, code, protected=False):
        (self.protected if protected else self.held).add(code)

    def release(self, code, protected=False):
        (self.protected if protected else self.held).discard(code)

    def release_all(self, protected=False):
        self.held.clear()
        if protected:
            self.protected.clear()

    def scroll(self, n):
        pass

    def code(self, name):
        from gmod_agent.winutil import IS_WINDOWS
        if IS_WINDOWS:
            from gmod_agent.inputdev_win import key_code
        else:
            from gmod_agent.inputdev import key_code
        return key_code(name)

    def point(self, nx, ny):
        self.pointed = (nx, ny)

    def click_at(self, nx, ny, button=None, hold=0.05):
        self.clicked = (nx, ny, button)

    def level(self):
        self.pitch = 0.0


class FakeFocus:
    focused = True
    active_class = "steam_app_4000"
    backend = "fake"
    window_rect = (68.0, 0.0, 2560.0, 1440.0)   # like the real setup: shifted right by a panel
    desktop_rect = (0.0, 0.0, 2560.0, 1440.0)
    from gmod_agent.game import FocusGuard
    to_desktop = FocusGuard.to_desktop


class FakeCapture:
    width, height = 2560, 1440

    def frame(self, after=None, timeout=1.0):
        return Image.new("RGB", (2560, 1440), (90, 90, 90))


def make_game():
    from gmod_agent.body import Body

    g = Game(Config())
    g.calls, g.last_call = 1, time.monotonic()  # a model is playing
    g.fov = 100
    g.input = FakeInput()
    g.focus = FakeFocus()
    g.capture = FakeCapture()
    g.body = Body(g)
    return g


class CommandTest(unittest.TestCase):
    def test_aimat_accounts_for_turns_since_the_image(self):
        g = make_game()
        g.snapshot()
        proj = g.model_proj
        x = proj.yaw_to_x(20)
        g.run_commands(f"aim 5; aimat {x} {proj.height / 2}")
        self.assertAlmostEqual(g.input.turns[-1][0], 15, places=4)
        self.assertAlmostEqual(sum(t[0] for t in g.input.turns), 20, places=4)

    def test_pitch_clamp_and_keys(self):
        g = make_game()
        lines, _ = g.run_commands("aim 0 120; down w+shift; tap e; fire 2 0")
        self.assertIn("pitch clamped", lines[0])
        self.assertEqual(g.input.pitch, 89)
        self.assertEqual(len(g.input.held), 2)
        self.assertEqual(len(g.input.taps), 3)
        g.run_commands("up all")
        self.assertFalse(g.input.held)

    def test_click_maps_image_to_desktop(self):
        g = make_game()
        g.snapshot()
        w, h = g.model_proj.width, g.model_proj.height
        g.run_commands(f"click {w / 2} {h / 2}")
        nx, ny, _ = g.input.clicked
        self.assertAlmostEqual(nx * 2560, 68 + 1280, places=6)
        self.assertAlmostEqual(ny * 1440, 720, places=6)
        g.run_commands("move 0 0")
        self.assertAlmostEqual(g.input.pointed[0] * 2560, 68, places=6)
        lines, _ = g.run_commands("click 5000 10")
        self.assertIn("outside", lines[0])

    def test_sweep_looks_around_and_comes_back(self):
        g = make_game()
        g.snapshot()
        lines, snaps = g.run_commands("sweep")
        self.assertEqual(len(snaps), 3)
        self.assertAlmostEqual(sum(t[0] for t in g.input.turns), 360, places=6)
        self.assertIn("back where it was", lines[0])

    def test_crouch_jump_crouches_after_jumping(self):
        g = make_game()
        order = []
        g.input.tap = lambda code, hold=0.03: order.append(("tap", code))
        press = g.input.press
        g.input.press = lambda code: (order.append(("press", code)), press(code))
        g.run_commands("walk w; cjump")
        space, ctrl = g.input.code("space"), g.input.code("ctrl")
        self.assertLess(order.index(("tap", space)), order.index(("press", ctrl)))   # jump first
        self.assertIn(ctrl, g.input.held)
        g.body._releases[ctrl] = 0                    # time passes ...
        g.body._motor_tick()
        self.assertNotIn(ctrl, g.input.held)          # ... crouch let go by itself
        self.assertIn(g.input.code("w"), g.input.held)  # still walking

    def test_errors_stop_the_batch(self):
        g = make_game()
        lines, _ = g.run_commands("tap nosuchkey; aim 10")
        self.assertIn("error", lines[0])
        self.assertEqual(g.input.turns, [])

    def test_number_keys_show_the_weapon_list(self):
        from PIL import ImageDraw

        def scene(listed: bool):
            img = Image.new("RGB", (2560, 1440), (200, 190, 170))
            if listed:  # two bars as cl_wepswitch.lua draws them, the bottom one highlighted
                d = ImageDraw.Draw(img)
                for k, y in enumerate((1440 - 60, 1440 - 30)):
                    d.rectangle((2560 - 300, y - 18, 2560 - 15, y + 10), fill=(20, 20, 20))
                    d.rectangle((2560 - 316, y - 18, 2560 - 301, y + 10), fill=(55, 170, 50))
                    d.text((2560 - 316, y - 11), str(k + 2), fill=(255, 255, 255), font_size=22)
                    d.text((2560 - 270, y - 11), "Pistol", fill=(255, 255, 255), font_size=22)
            return img

        self.assertTrue(view.weapon_list_visible(scene(True)))
        self.assertFalse(view.weapon_list_visible(scene(False)))
        self.assertFalse(view.weapon_list_visible(Image.new("RGB", (2560, 1440), (15, 15, 15))))
        mouse1 = FakeInput().code("mouse1")
        for fast, listed, clicks in ((False, True, 1), (True, True, 0), (False, False, 0), (None, True, 0)):
            g = make_game()
            g.fast_switch = fast
            g.capture.frame = lambda after=None, timeout=1.0, img=scene(listed): img
            lines, snaps = g.run_commands("tap 3")
            self.assertEqual(g.input.taps.count(mouse1), clicks, (fast, listed))
            self.assertEqual(len(snaps), 1)
            self.assertIn("weapon list" if listed else "no weapon list", lines[0])
        lines, snaps = make_game().run_commands("tap e")
        self.assertEqual((lines, snaps), (["tap e"], []))

    def test_esc_is_refused(self):
        g = make_game()
        lines, _ = g.run_commands("tap esc; hold escape 200; aim 5")
        self.assertIn("refused", lines[0])
        self.assertIn("refused", lines[1])
        self.assertNotIn(g.input.code("esc"), g.input.taps)
        self.assertEqual(len(g.input.turns), 1)           # the rest of the batch still runs

    def test_unfocused_blocks(self):
        g = make_game()
        g.focus = type("F", (), {"focused": False, "active_class": "konsole", "backend": "fake"})()
        with self.assertRaises(InputBlocked):
            g.run_commands("aim 10")
        g.focus = FakeFocus()
        g.paused = True
        with self.assertRaises(InputBlocked):
            g.run_commands("aim 10")

    def test_digest_groups_sounds(self):
        g = make_game()
        for _ in range(3):
            g.events.add("sound", "x", label="footsteps", bearing=-32.0, level_db=-30.0)
        g.events.add("sound", "y", label="gunshot", bearing=50.0, level_db=-12.0)
        g.events.add("sound", "z", label="tick", bearing=0.0, level_db=-44.0)  # too quiet for the model
        text = g.digest()
        self.assertIn("footsteps x3 32° left", text)
        self.assertIn("gunshot 50° right (or +130° if behind)", text)
        self.assertNotIn("tick", text)
        self.assertEqual(g.digest(), "")

    def test_wait_for_event(self):
        g = make_game()
        threading.Timer(0.1, lambda: g.events.add("heard", "traitor in the vents")).start()
        t = time.monotonic()
        hits = g.wait_for_event({"heard"}, None, 2.0)
        self.assertEqual(hits[0].text, "traitor in the vents")
        self.assertLess(time.monotonic() - t, 1.0)


def vanilla_hud(role_rgb, hp, clip):
    """Draw the parts of the vanilla TTT HUD that body.read_hud samples (cl_hud.lua layout)."""
    from PIL import ImageDraw
    img = Image.new("RGB", (2560, 1440), (70, 80, 90))
    d = ImageDraw.Draw(img)
    H = 1440
    d.rectangle((10, H - 133, 180, H - 101), fill=role_rgb)
    d.rectangle((20, H - 90, 250, H - 65), fill=(100, 25, 25))
    d.rectangle((20, H - 90, 20 + round(230 * hp / 100) - 1, H - 65), fill=(200, 50, 50))
    if clip is not None:
        d.rectangle((20, H - 55, 250, H - 30), fill=(20, 20, 5))
        if clip > 0:
            d.rectangle((20, H - 55, 20 + round(230 * clip) - 1, H - 30), fill=(205, 155, 0))
    return img


class BodyTest(unittest.TestCase):
    def test_read_hud(self):
        from gmod_agent.body import read_hud
        h = read_hud(vanilla_hud((200, 25, 25), 43, 0.5))
        self.assertEqual((h.role, h.hp), ("traitor", 43))
        self.assertAlmostEqual(h.ammo, 0.5, delta=0.01)
        h = read_hud(vanilla_hud((25, 200, 25), 100, 0))
        self.assertEqual((h.role, h.hp, h.ammo), ("innocent", 100, 0.0))
        h = read_hud(vanilla_hud((25, 25, 200), 7, None))
        self.assertEqual((h.role, h.hp, h.ammo), ("detective", 7, None))
        grey = vanilla_hud((25, 200, 25), 100, 0.4)
        grey.paste(Image.new("RGB", (1800, 1000), (90, 90, 90)), (380, 100))
        g2 = grey.copy()
        g2.paste(Image.new("RGB", (2560, 1200), (120, 120, 120)), (0, 0))
        self.assertEqual(read_hud(g2).role, "ghost")  # grey world + green box: ghost deathmatch
        # a grey stone wall up close still has a little colour: not a ghost
        rng = np.random.default_rng(1)
        stone = np.full((1200, 2560, 3), 95, np.int16) + rng.integers(-12, 12, (1200, 2560, 1))
        tint = rng.integers(0, 14, (30, 64)).repeat(40, 0).repeat(40, 1)
        stone[..., 2] += tint                                    # bluish-grey patches here and there
        g3 = grey.copy()
        g3.paste(Image.fromarray(np.clip(stone, 0, 255).astype(np.uint8)), (0, 0))
        self.assertEqual(read_hud(g3).role, "innocent")
        h = read_hud(Image.new("RGB", (2560, 1440), (70, 80, 90)))  # no HUD: spectating, custom HUD
        self.assertEqual((h.role, h.hp, h.ammo), (None, None, None))

    def test_status_line_leaves_role_to_the_model(self):
        from gmod_agent.body import Hud
        text = Hud(role="traitor", hp=43, ammo=0.5).text()
        self.assertEqual(text, "HP 43 | clip 50%")

    def test_walk_and_shoot_continue_in_background(self):
        g = make_game()
        g.run_commands("walk w+a 50; shoot 200 30")  # taps are spaced at least 50 ms
        self.assertEqual(len(g.input.held), 2)
        self.assertTrue(g.body.shooting)
        t = time.monotonic()
        while time.monotonic() - t < 0.3:
            g.body._motor_tick()
            time.sleep(0.005)
        self.assertFalse(g.input.held)          # the walk timed out
        self.assertFalse(g.body.shooting)       # the burst ended
        self.assertGreaterEqual(len(g.input.taps), 3)
        g.run_commands("walk w; shoot 3000; stop")
        self.assertFalse(g.input.held)
        self.assertFalse(g.body.shooting)

    def test_sounds_never_turn_the_view(self):
        g = make_game()
        for label, b in [("gunshot: Deagle", 60), ("scream", -120), ("footsteps", 150)]:
            g.body.last_instinct_turn -= 1
            g.body.on_sound(audio.SoundEvent(id=1, t_start=0, bearing=b, level_db=-15, onset_db=20,
                                             impulsive=True, label=label))
        self.assertEqual(g.input.turns, [])
        self.assertIsNotNone(g.body._last_gunshot)  # still remembered for the hit reaction

    def test_hit_turns_around_when_the_shots_were_behind(self):
        g = make_game()
        ev = lambda b: audio.SoundEvent(id=1, t_start=0, bearing=b, level_db=-20, onset_db=20, impulsive=True,
                                        label="gunshot: Deagle")
        g.body.on_sound(ev(40))           # shots 40 right (or behind)
        g.body._on_hit()                  # hit: face them
        self.assertAlmostEqual(g.input.turns[-1][0], 40)
        g.body.last_instinct_turn -= 1    # pretend time passed
        g.body.on_sound(ev(80))           # still way off to the right: it was behind (at 140)
        self.assertAlmostEqual(g.input.turns[-1][0], 100)  # 140 - 40 already turned

    def test_hit_from_the_front_needs_no_second_turn(self):
        g = make_game()
        ev = lambda b: audio.SoundEvent(id=1, t_start=0, bearing=b, level_db=-20, onset_db=20, impulsive=True,
                                        label="gunshot: Deagle")
        g.body.on_sound(ev(-60))
        g.body._on_hit()
        g.body.last_instinct_turn -= 1
        g.body.on_sound(ev(-3))
        self.assertEqual(len(g.input.turns), 1)

    def test_instincts_never_act_without_a_model(self):
        g = make_game()
        g.calls = 0  # nobody connected: the user is playing
        g.body._last_gunshot = (time.monotonic(), 60)
        g.body._on_hit()
        self.assertEqual(g.input.turns, [])
        g.calls, g.last_call = 5, time.monotonic() - 120  # the model stopped two minutes ago
        g.body._on_hit()
        self.assertEqual(g.input.turns, [])

    def test_instincts_stay_out_of_the_models_way(self):
        g = make_game()
        g.run_commands("aim 5")
        g.body._last_gunshot = (time.monotonic(), 60)
        g.body._on_hit()                       # the model just aimed: don't yank the view
        self.assertEqual(len(g.input.turns), 1)
        g.body.last_model_aim -= 2
        g.body.shoot(1000, 0)
        g.body._on_hit()                       # shooting at something: don't turn
        self.assertEqual(len(g.input.turns), 1)
        g.body.stop_shoot()
        g.body._on_hit()
        self.assertEqual(len(g.input.turns), 2)

    def test_big_turns_are_smooth(self):
        from gmod_agent.game import natural_turn_ms
        self.assertEqual(natural_turn_ms(10), 0)       # small corrections stay instant
        self.assertAlmostEqual(natural_turn_ms(-90), 225)
        self.assertEqual(natural_turn_ms(360), 450)


class NavigatorTest(unittest.TestCase):
    def test_heads_for_the_open_direction_closest_to_the_goal(self):
        import numpy as np

        from gmod_agent.nav import choose

        yaws = np.linspace(-50, 50, 11)
        open_ = np.full(11, 0.5)
        h, clear = choose(open_, yaws, 20.0, 1.6, 2.4)
        self.assertAlmostEqual(h, 20.0)                     # nothing in the way: straight at it
        self.assertTrue(clear)
        wall = open_.copy()
        wall[6:10] = 3.0                                     # a car between us and the goal
        h, _ = choose(wall, yaws, 20.0, 1.6, 2.4)
        self.assertTrue(h <= 0 or h >= 50, h)                # around it, never into it
        self.assertEqual(choose(np.full(11, 3.0), yaws, 0.0, 1.6, 2.4), (None, False))

    def test_finds_the_goal_again_after_the_view_moves(self):
        import numpy as np

        from gmod_agent.nav import ncc_search

        rng = np.random.default_rng(1)
        img = rng.random((180, 320)).astype(np.float32) * 255
        tpl = img[80:104, 150:174].copy()                    # centre (162, 92)
        moved = np.roll(img, (5, -17), axis=(0, 1))          # the view turned and bobbed
        x, y, score = ncc_search(moved, tpl, 160, 92, 48, 30)
        self.assertAlmostEqual(x, 145, delta=1)
        self.assertAlmostEqual(y, 97, delta=1)
        self.assertGreater(score, 0.95)

    def test_drives_toward_the_goal_and_stops_when_hit(self):
        from gmod_agent.nav import Navigator

        g = make_game()
        g.depth = None
        nav = Navigator(g)
        g.navigator = nav
        g.snapshot()
        x = g.model_proj.yaw_to_x(30.0)
        lines, _ = g.run_commands(f"goto {x} {g.model_proj.height / 2}")
        self.assertIn("navigating", lines[0])
        w = g.input.code("w")
        for _ in range(8):
            nav.tick(g.capture.frame(), time.monotonic())
        self.assertAlmostEqual(g.yaw_total, 30.0, delta=4)  # turned toward it, smoothly
        self.assertIn(w, g.input.held)                     # and walks
        g.body.last_hit = time.monotonic()
        nav.tick(g.capture.frame(), time.monotonic())
        self.assertFalse(nav.active)
        self.assertNotIn(w, g.input.held)
        nav.goal = None
        g.run_commands(f"goto {x} {g.model_proj.height / 2}; tap space")   # jumping keeps the drive
        self.assertTrue(nav.active)
        nav._unstick(nav.goal)                                             # stuck: first a jump
        self.assertIn(g.input.code("space"), g.input.taps)
        self.assertTrue(any("jumped forward" in e.text for e in g.events.since(0)))
        nav.goal = None
        g.run_commands(f"goto {x} {g.model_proj.height / 2}; aim 10")   # aiming by hand takes over
        self.assertFalse(nav.active)


class DepthUpdateTest(unittest.TestCase):
    def test_a_depth_map_becomes_navigator_columns(self):
        import numpy as np

        from gmod_agent.depth import H, OUT_DS, W, DepthSense

        g = make_game()
        ds = DepthSense(g)
        h, w = -(-H // OUT_DS), -(-W // OUT_DS)
        rows = np.linspace(0.2, 3.0, h)[:, None] * np.ones((1, w))   # a floor receding upward
        ds._update(rows.astype(np.float32), 0.0, 0.0, time.monotonic())
        cols = ds.columns()
        self.assertIsNotNone(cols)
        closeness, yaws, _ = cols
        self.assertEqual(len(closeness), len(yaws))
        self.assertLess(yaws[0], 0)
        self.assertGreater(yaws[-1], 0)
        self.assertIn("space:", ds.text())


class RoundTest(unittest.TestCase):
    def test_boundary_once_per_round(self):
        g = make_game()
        hits = []
        g.on_round_boundary = lambda: hits.append(1)
        b = g.body
        for role, t in [("none", 0), ("innocent", 10), (None, 20), ("none", 100), ("none", 101),
                        ("traitor", 130), ("none", 140), ("none", 200), ("ghost", 300), ("none", 400)]:
            b._round_tick(role, t)
        # boundaries at 100 and 200 (140 is within 60 s of 100) and 400; never before playing
        self.assertEqual(len(hits), 3)

    def test_notes_come_back_after_compaction(self):
        g = make_game()
        g.remember("  Bob   RDMs a lot ")
        g.digest()
        g.notes_pending = True
        g.events.add("heard", "hello")
        text = g.digest()
        self.assertIn("- Bob RDMs a lot", text)
        self.assertIn("hello", text)
        self.assertNotIn("Bob", g.digest())

    def test_claude_command(self):
        from gmod_agent.runner import _claude_cmd
        cmd = _claude_cmd(8765, "haiku", "play")
        self.assertIn("--strict-mcp-config", cmd)
        self.assertIn("mcp__gmod__*", cmd)
        self.assertEqual(cmd[cmd.index("--model") + 1], "haiku")
        self.assertIn("127.0.0.1:8765/mcp", cmd[cmd.index("--mcp-config") + 1])


class SoundLibraryTest(unittest.TestCase):
    def test_categorize(self):
        from gmod_agent.soundlib import categorize
        self.assertEqual(categorize("weapons/deagle/deagle-1.wav"), ("gunshot", "Deagle"))
        self.assertEqual(categorize("weapons/usp/usp1.wav"), ("gunshot", "Silenced Pistol"))
        self.assertEqual(categorize("weapons/deagle/de_clipin.wav")[0], "reloading")
        self.assertEqual(categorize("weapons/c4/c4_beep1.wav"), ("C4 beeping", "C4"))
        self.assertEqual(categorize("player/footsteps/concrete1.wav")[0], "footsteps")
        self.assertEqual(categorize("vo/npc/male01/pain07.wav")[0], "scream")
        self.assertEqual(categorize("player/pl_pain5.wav")[0], "scream")
        self.assertIsNone(categorize("weapons/deagle/de_deploy.wav"))
        self.assertIsNone(categorize("npc/dog/bark.wav"))

    def test_matches_degraded_sounds(self):
        from gmod_agent.soundlib import SoundLibrary, fingerprint
        rng = np.random.default_rng(0)
        t = np.arange(16000) / 16000
        bang = (rng.normal(0, 1, 16000) * np.exp(-t * 25)).astype(np.float32)
        beep = (np.sin(2 * np.pi * 2900 * t) * (t < 0.12)).astype(np.float32)
        steps = np.zeros(16000, np.float32)
        steps[:1500] = rng.normal(0, 0.4, 1500) * np.exp(-np.arange(1500) / 200)
        lib = SoundLibrary(np.stack([fingerprint(x) for x in (bang, beep, steps)]),
                           [("gunshot", "Deagle"), ("C4 beeping", "C4"), ("footsteps", "concrete")], ["a", "b", "c"])
        quiet_late_bang = np.concatenate([np.zeros(3000, np.float32), bang * 0.01]) + rng.normal(0, 1e-4, 19000).astype(np.float32)
        self.assertEqual(lib.classify(quiet_late_bang)[0][0], "gunshot: Deagle")
        self.assertEqual(lib.classify(beep * 0.05)[0][0], "C4 beeping")


class SoundModelLabelsTest(unittest.TestCase):
    def test_general_and_specific_gunshot_merge(self):
        from gmod_agent.soundmodel import SoundModel
        m = SoundModel.__new__(SoundModel)
        m.labels = ["footsteps", "gunshot", "gunshot: Deagle", "gunshot: M16", "scream"]
        m.meta = {"multilabel": True, "threshold": 0.35}

        def logit(p):
            return float(np.log(p / (1 - p)))
        sound = np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32)
        m.logits = lambda mel: np.array([logit(0.1), logit(0.9), logit(0.6), logit(0.2), logit(0.5)])
        self.assertEqual([n for n, _ in m.classify(sound)], ["gunshot: Deagle", "scream"])
        m.logits = lambda mel: np.array([logit(0.1), logit(0.9), logit(0.3), logit(0.2), logit(0.1)])
        self.assertEqual([n for n, _ in m.classify(sound)], ["gunshot"])  # weapon unsure
        self.assertEqual(m.classify(np.zeros(16000, np.float32)), [])       # silence

    def test_numpy_network_layers(self):
        from gmod_agent.soundmodel import _conv3x3, _maxpool2
        x = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)
        w = np.zeros((1, 2, 3, 3), np.float32)
        w[0, 1, 1, 1] = 2.0  # picks channel 1, centre tap
        self.assertTrue(np.allclose(_conv3x3(x, w, np.array([1.0], np.float32))[0], x[1] * 2 + 1))
        self.assertEqual(_maxpool2(x).shape, (2, 2, 2))
        self.assertEqual(float(_maxpool2(x)[0, 0, 0]), 6.0)


class TokenGateTest(unittest.TestCase):
    def call(self, gate, client, query=b"", headers=()):
        import asyncio
        sent = []

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def send(msg):
            sent.append(msg)

        g = gate(app)
        scope = {"type": "http", "client": (client, 1), "query_string": query, "headers": list(headers)}
        asyncio.run(g(scope, None, send))
        return sent[0]["status"], dict(sent[0].get("headers", []))

    def test_gate(self):
        from gmod_agent.server import TokenGate
        gate = lambda app: TokenGate(app, "s3cret")  # noqa: E731
        self.assertEqual(self.call(gate, "127.0.0.1")[0], 200)                       # this machine
        self.assertEqual(self.call(gate, "192.168.1.50")[0], 401)                    # phone, no token
        self.assertEqual(self.call(gate, "192.168.1.50", b"token=wrong")[0], 401)
        status, headers = self.call(gate, "192.168.1.50", b"token=s3cret")
        self.assertEqual(status, 200)
        self.assertIn(b"gmodagent_token=s3cret", headers[b"set-cookie"])           # remembered
        self.assertEqual(self.call(gate, "192.168.1.50", headers=[(b"cookie", b"gmodagent_token=s3cret")])[0], 200)
        self.assertEqual(self.call(gate, "100.64.0.2", headers=[(b"authorization", b"Bearer s3cret")])[0], 200)


class DuoTest(unittest.TestCase):
    def test_orders_reach_only_the_pilot(self):
        g = make_game()
        self.assertIn("none yet", g.orders_text())
        g.set_orders("Follow the guy in red.   Don't shoot.", "I'm innocent; Tim KOS (killed Sarah)",
                     "Stay with someone so we have an alibi")
        self.assertIn("GOAL: Stay with someone so we have an alibi", g.orders_text())
        self.assertIn("Follow the guy in red. Don't shoot.", g.orders_text())
        self.assertIn("SITUATION: I'm innocent; Tim KOS (killed Sarah)", g.orders_text())
        g.orders["t"] -= 60
        self.assertIn("stale", g.orders_text())
        g.events.add("heard", "where is everyone")
        pilot, strat = g.digest(who="pilot"), g.digest(who="strategist")
        self.assertNotIn("orders:", pilot)          # shown at the top instead
        self.assertIn("where is everyone", pilot)
        self.assertIn("where is everyone", strat)   # each role has its own cursor
        self.assertEqual(g.digest(who="pilot"), "")

    def test_role_tools(self):
        from gmod_agent.server import ROLE_TOOLS
        self.assertNotIn("act", ROLE_TOOLS["strategist"])     # the strategist can't move or shoot
        self.assertNotIn("say", ROLE_TOOLS["pilot"])          # the pilot doesn't talk
        self.assertIn("set_orders", ROLE_TOOLS["strategist"])
        self.assertNotIn("say", ROLE_TOOLS["strategist"])     # the voice agent talks
        self.assertIn("say", ROLE_TOOLS["voice"])
        self.assertNotIn("act", ROLE_TOOLS["voice"])

    def test_callouts_reach_the_voice_only(self):
        import anyio
        from mcp import Client

        from gmod_agent.server import build

        g = make_game()

        async def run():
            async with Client(build(g, "strategist")) as c:
                await c.call_tool("set_orders", {"orders": "Stay put.", "situation": "Innocent; Tim KOS",
                                                 "callout": "KOS Tim, green jacket, he killed Sarah"})

        anyio.run(run)
        voice = g.digest(who="voice")
        self.assertIn("CALLOUT from the strategist, say it now: KOS Tim", voice)
        self.assertNotIn("CALLOUT", g.digest(who="pilot"))
        self.assertIn("SITUATION: Innocent; Tim KOS", g.voice_brief())

    def test_duo_commands(self):
        from gmod_agent.runner import ROLES, _claude_cmd
        cmd = _claude_cmd(8765, "opus", "go", ROLES["pilot"][0], "low")
        self.assertIn("127.0.0.1:8765/pilot/mcp", cmd[cmd.index("--mcp-config") + 1])
        self.assertEqual(cmd[cmd.index("--effort") + 1], "low")


class WindowsAudioTest(unittest.TestCase):
    """The WASAPI backend against a fake soundcard module."""

    def setUp(self):
        import sys
        import types

        played, self.played = [], None
        test = self

        class Player:
            def __init__(self):
                self.left = 0

            def __enter__(self):
                return self

            def __exit__(self, *a):
                test.assertEqual(self.left, 0, "stream stopped before the buffer drained")

            def play(self, data):
                played.append(np.asarray(data))
                time.sleep(len(data) / 48000)   # a real device takes the samples at playback speed
                self.left = 3

            @property
            def currentpadding(self):
                self.left = max(0, self.left - 1)
                return self.left

        class Device:
            def __init__(self, name):
                self.name = self.id = name

            def player(self, samplerate, channels=None, blocksize=None):
                return Player()

        class Recorder:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def record(self, numframes):
                return np.full((numframes, 2), 0.1, np.float32)

        class Mic(Device):
            def recorder(self, samplerate, channels=None, blocksize=None):
                return Recorder()

        fake = types.ModuleType("soundcard")
        fake.all_speakers = lambda: [Device("Speakers"), Device("CABLE Input (VB-Audio Virtual Cable)")]
        fake.default_speaker = lambda: Device("Speakers")
        fake.default_microphone = lambda: Device("CABLE Output")
        fake.get_speaker = lambda name: Device(name)
        fake.get_microphone = lambda id, include_loopback=False: Mic(id)
        self._old = sys.modules.get("soundcard")
        sys.modules["soundcard"] = fake
        self.played = played

    def tearDown(self):
        import sys

        if self._old is None:
            sys.modules.pop("soundcard", None)
        else:
            sys.modules["soundcard"] = self._old

    def test_voice_goes_to_the_cable_and_plays_out(self):
        from gmod_agent import audio_win

        sp = audio_win.Speaker(audio_win.LinkKeeper(), monitor=False)
        sp.start()
        self.assertIn("CABLE", sp.cable.name)
        order = []
        dur = sp.play(np.zeros(4800, np.float32), 48000, lambda: order.append("ptt down"),
                      lambda: order.append("ptt up"))
        self.assertEqual(order, ["ptt down", "ptt up"])
        self.assertAlmostEqual(dur, 0.2, delta=0.01)
        self.assertEqual(sum(len(p) for p in self.played), int(48000 * 0.2))   # every sample, in chunks

    def test_voice_stops_when_someone_talks(self):
        from gmod_agent import audio_win

        sp = audio_win.Speaker(audio_win.LinkKeeper(), monitor=False)
        sp.start()
        talking = [False]
        sp.play(np.zeros(48000 // 2, np.float32), 48000, interrupt=lambda: talking[0])
        self.assertFalse(sp.interrupted)
        self.played.clear()
        talking[0] = True
        t0 = time.monotonic()
        sp.play(np.zeros(48000 * 3, np.float32), 48000, interrupt=lambda: talking[0])
        self.assertTrue(sp.interrupted)
        self.assertLess(sum(len(p) for p in self.played), 48000 * 3)

    def test_heard_voice_is_cancelled_not_muted(self):
        """--hear-voice: the speakers' copy starts the listener's echo canceller (instead of
        muting the capture) and stops with the cable's when the line is cut off."""
        from gmod_agent import audio_win

        an = type("A", (), {"feed": lambda self, block: None})()
        ls = audio_win.Listener(an, audio_win.LinkKeeper())
        started = []
        ls.echo.start = lambda ref: started.append(len(ref))
        cut = []
        ls.echo.truncate = cut.append
        sp = audio_win.Speaker(audio_win.LinkKeeper(), monitor=True, listener=ls)
        sp.start()
        self.assertEqual(sp.play(np.zeros(0, np.float32), 24000), 0.0)    # nothing to say: no division by zero
        sp.play(np.full(4800, 0.1, np.float32), 48000)
        self.assertEqual(started, [4800 + 2 * 2400])                     # the line with its padding
        self.assertEqual(cut, [])
        self.assertEqual(sum(len(p) for p in self.played), 2 * 9600)      # cable and speakers
        self.played.clear()
        talking = [False]
        threading.Timer(0.25, lambda: talking.__setitem__(0, True)).start()
        sp.play(np.full(48000 * 2, 0.1, np.float32), 48000, interrupt=lambda: talking[0])
        self.assertTrue(sp.interrupted)
        self.assertEqual(len(cut), 1)
        self.assertLess(cut[0], 48000)                                   # the speakers stopped too
        self.assertLess(sum(len(p) for p in self.played), 2 * 48000)

    def test_listener_feeds_the_analyzer(self):
        from gmod_agent import audio_win

        got = []
        an = type("A", (), {"feed": lambda self, block: got.append(block.shape)})()
        ls = audio_win.Listener(an, audio_win.LinkKeeper())
        ls.start()
        deadline = time.monotonic() + 2
        while len(got) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        ls.stop()
        self.assertGreaterEqual(len(got), 3)
        self.assertEqual(got[0], (audio_win.HOP, 2))


class TrackerTest(unittest.TestCase):
    """The attack loop against a simulated player: a fake detector reports where the player is
    for the current view, and the game draws their name under the crosshair when aimed at."""

    W, H = 2560, 1440

    def world(self, g, target_yaw, names):
        from PIL import ImageDraw, ImageFont

        proj = view.Projection(100, self.W, self.H)
        test = self

        def rel():
            return target_yaw[0] - sum(t[0] for t in g.input.turns)

        class Cap:
            width, height, frame_age = test.W, test.H, 0.0

            def frame(self, after=None, timeout=1.0):
                img = Image.new("RGB", (test.W, test.H), (200, 200, 190))
                x = proj.yaw_to_x(rel())
                if abs(x - test.W / 2) < 60:   # the crosshair is on them: TTT shows the name
                    d = ImageDraw.Draw(img)
                    font = ImageFont.load_default(size=24)
                    tw = d.textlength(names[0], font=font)
                    d.text((test.W / 2 - tw / 2 + 1, test.H / 2 + 31), names[0], fill=(0, 0, 0), font=font)
                    d.text((test.W / 2 - tw / 2, test.H / 2 + 30), names[0], fill=(255, 255, 255), font=font)
                return img

        class Det:
            available = True

            def detect(self, frame, region):
                x = proj.yaw_to_x(rel())
                b = (x - 60, 620.0, x + 60, 920.0, 0.9)
                cx = (b[0] + b[2]) / 2
                return [b] if region[0] <= cx <= region[2] else []

        g.capture = Cap()
        g.fov = 100
        return Det()

    def run_ticks(self, tr, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and tr.target is not None:
            tr.tick(tr.game.capture.frame(), time.monotonic())
            time.sleep(1 / 30)

    def test_attack_aims_like_a_person_and_checks_the_name(self):
        import random

        from gmod_agent.track import Tracker

        random.seed(3)

        g = make_game()
        target_yaw, names = [12.0], ["Bob"]
        tr = Tracker(g, detector=self.world(g, target_yaw, names))
        g.tracker = tr
        g.snapshot()
        x = g.model_proj.yaw_to_x(12.0)
        lines, _ = g.run_commands(f"attack {x} {g.model_proj.height / 2} 5000")
        self.assertIn("attacking", lines[0])
        mouse1 = g.input.code("mouse1")
        t0 = time.monotonic()
        first_turn = None
        while time.monotonic() - t0 < 1.5:
            tr.tick(g.capture.frame(), time.monotonic())
            if first_turn is None and g.input.turns:
                first_turn = time.monotonic() - t0
            if mouse1 in g.input.held:
                break
            time.sleep(1 / 30)
        self.assertGreater(first_turn, 0.15)              # a reaction delay, no instant snap
        self.assertIn(mouse1, g.input.held)               # fires once on them with their name showing
        self.assertTrue(any("name noted" in e.text for e in g.events.since(0)))
        self.assertLess(abs(12.0 - sum(t[0] for t in g.input.turns)), 2.5)
        names[0] = "Eve"                                   # someone else steps under the crosshair
        tr.tick(g.capture.frame(), time.monotonic())
        self.assertNotIn(mouse1, g.input.held)
        self.assertTrue(any("different name" in e.text for e in g.events.since(0)))
        g.run_commands("aim 5")                            # aiming by hand ends the attack
        self.assertFalse(tr.active)

    def test_shot_at_faces_the_shooter_and_fires_back(self):
        from gmod_agent.track import Tracker

        for shooter_yaw, heard in ((40.0, 40.0), (150.0, 30.0)):   # in front; behind (stereo mirror)
            g = make_game()
            tr = Tracker(g, detector=self.world(g, [shooter_yaw], ["Bob"]))
            g.tracker = tr
            g.body.last_shot_hit = time.monotonic()        # really under fire: the shooting gate allows it
            tr._defend(heard)
            self.assertAlmostEqual(sum(t[0] for t in g.input.turns), shooter_yaw, delta=3)
            self.assertIsNotNone(tr.target)
            self.assertTrue(tr.target.fire)
            self.assertTrue(any("fired back" in e.text for e in g.events.since(0)))

    def test_shot_at_holds_fire_when_it_cant_tell_who(self):
        from gmod_agent.track import Tracker

        g = make_game()
        proj = view.Projection(100, self.W, self.H)

        class TwoPeople:
            available = True

            def detect(self, frame, region):
                rel = 40.0 - sum(t[0] for t in g.input.turns)
                x = proj.yaw_to_x(rel)
                return [(x - 60, 620.0, x + 60, 920.0, 0.9), (x + 90, 620.0, x + 210, 920.0, 0.9)]

        g.capture = type("C", (), {"width": self.W, "height": self.H, "frame_age": 0.0,
                                   "frame": lambda self, after=None, timeout=1.0: Image.new("RGB", (2560, 1440))})()
        g.fov = 100
        tr = Tracker(g, detector=TwoPeople())
        g.tracker = tr
        tr._defend(40.0)
        self.assertIsNone(tr.target)                       # nobody gets shot
        self.assertTrue(any("holding fire" in e.text for e in g.events.since(0)))
        # We face them now (the left one dead ahead, the other ~12 degrees right). A second shot
        # from straight ahead points at the left one only.
        tr._resolve(0.5)
        self.assertIsNotNone(tr.target)
        self.assertTrue(tr.target.fire)
        self.assertLess(abs((tr.target.box[0] + tr.target.box[2]) / 2 - self.W / 2), 80)
        self.assertTrue(any("line of fire, fired back" in e.text for e in g.events.since(0)))

    def test_second_shot_between_two_players_still_holds_fire(self):
        from gmod_agent.track import Tracker

        g = make_game()
        proj = view.Projection(100, self.W, self.H)

        class Pair:
            available = True

            def detect(self, frame, region):
                xs = [proj.yaw_to_x(-4.0), proj.yaw_to_x(4.0)]
                return [(x - 50, 620.0, x + 50, 920.0, 0.9) for x in xs]

        g.capture = type("C", (), {"width": self.W, "height": self.H, "frame_age": 0.0,
                                   "frame": lambda self, after=None, timeout=1.0: Image.new("RGB", (2560, 1440))})()
        g.fov = 100
        tr = Tracker(g, detector=Pair())
        tr._resolve(0.0)                                   # right between them: can't tell
        self.assertIsNone(tr.target)
        self.assertTrue(any("still can't tell" in e.text for e in g.events.since(0)))

    def test_flick_is_not_perfect(self):
        from gmod_agent.track import Tracker

        import random
        import statistics

        random.seed(7)
        misses = []
        for _ in range(12):
            g = make_game()
            tr = Tracker(g, detector=self.world(g, [20.0], ["Bob"]))
            g.tracker = tr
            g.snapshot()
            g.run_commands(f"track {g.model_proj.yaw_to_x(20.0)} {g.model_proj.height / 2}")
            tr.target.react_at = 0
            tr.tick(g.capture.frame(), time.monotonic())
            misses.append(abs(20.0 - sum(t[0] for t in g.input.turns)))
        self.assertGreater(statistics.median(misses), 0.5, misses)      # usually off by a bit
        self.assertLess(sum(m < 0.1 for m in misses), 3, misses)         # spot on only by luck
        self.assertTrue(all(m < 6 for m in misses), misses)              # but in the right area

    def test_never_switches_to_someone_else(self):
        from gmod_agent.track import Tracker

        pb = (1000.0, 600.0, 1100.0, 900.0)
        far = [(1500.0, 600.0, 1600.0, 900.0, 0.9)]
        self.assertEqual(Tracker.associate(far, pb, locked=True), (None, False))
        close = [(1010.0, 600.0, 1110.0, 900.0, 0.9), (1040.0, 610.0, 1140.0, 910.0, 0.9)]
        best, ambiguous = Tracker.associate(close, pb, locked=True)
        self.assertEqual(best, close[0])
        self.assertTrue(ambiguous)

    def test_name_masks(self):
        from PIL import ImageDraw, ImageFont

        from gmod_agent.track import name_mask, same_name

        def shot(name, bg=(230, 230, 230)):
            img = Image.new("RGB", (self.W, self.H), bg)
            if name:
                d = ImageDraw.Draw(img)
                font = ImageFont.load_default(size=24)
                tw = d.textlength(name, font=font)
                d.text((self.W / 2 - tw / 2 + 1, self.H / 2 + 31), name, fill=(0, 0, 0), font=font)
                d.text((self.W / 2 - tw / 2, self.H / 2 + 30), name, fill=(255, 255, 255), font=font)
            return img

        self.assertIsNone(name_mask(shot("")))
        self.assertIsNone(name_mask(shot("", bg=(255, 255, 255))))   # a white wall is no name
        bob = name_mask(shot("Bob"))
        self.assertTrue(same_name(bob, name_mask(shot("Bob", bg=(90, 60, 40)))))
        for other in ("Eve", "Rob", "Bobby", "tar"):
            self.assertFalse(same_name(bob, name_mask(shot(other))), other)


class DepthTest(unittest.TestCase):
    def test_sectors_and_labels(self):
        from gmod_agent.depth import WALL, label, sectors
        d = np.full((98, 175), 0.5, np.float32)
        d[:, 70:105] = 3.2   # a wall straight ahead
        s = sectors(d)
        self.assertEqual([label(c) for c in s], ["open", "open", "WALL", "open", "open"])
        self.assertGreaterEqual(s[2], WALL)

    def test_band_follows_the_horizon(self):
        from gmod_agent.depth import horizon, label, sectors
        self.assertAlmostEqual(horizon(0, 100), 0.5)
        self.assertGreater(horizon(30, 100), 0.7)               # looking up: horizon low in the image
        d = np.full((98, 175), 0.0, np.float32)                # sky up top ...
        d[70:, 70:105] = 3.2                                   # ... wall ahead in the lower part
        self.assertEqual(label(sectors(d)[2]), "open")          # level band misses it
        self.assertEqual(label(sectors(d, horizon_at=horizon(30, 100))[2]), "WALL")

    @staticmethod
    def scene(wall_m=None, a=5.0, b=0.3, pitch=0.0, fov=100.0):
        """Raw depth of a flat floor (as the network would see it, scale a/b), open sky above,
        and optionally a wall wall_m metres ahead in the middle fifth."""
        from gmod_agent.depth import EYE_M, floor_inverse_depth
        h, w = 98, 175
        inv = floor_inverse_depth(h, pitch, fov, EYE_M)
        d = np.repeat((a * np.maximum(inv, 0) + b)[:, None], w, axis=1).astype(np.float32)
        d[inv <= 0] = b * 0.5                                   # far away above the horizon
        if wall_m:
            cols = slice(70, 105)
            wall = a / wall_m + b
            d[:, cols] = np.maximum(d[:, cols], wall)            # the wall hides the floor behind it
        return d

    def test_floor_calibration_gives_metres(self):
        from gmod_agent.depth import EYE_M, calibrate, column_distances, metric
        a, b = calibrate(self.scene(), 0.0, 100.0, EYE_M)
        self.assertAlmostEqual(a, 5.0, delta=0.2)
        self.assertAlmostEqual(b, 0.3, delta=0.05)
        d = self.scene(wall_m=1.5)
        dists, bearings = column_distances(metric(d, a, b), 0.0, 100.0, EYE_M)
        mid = len(dists) // 2
        self.assertAlmostEqual(dists[mid], 1.5, delta=0.15)     # the wall, in metres
        self.assertGreater(dists[0], 10)                        # the floor alone is no obstacle
        self.assertAlmostEqual(bearings[mid], 0.0, delta=3.0)   # uneven split of 175 columns
        self.assertLess(bearings[0], -40)

    def test_no_fit_against_a_wall(self):
        from gmod_agent.depth import EYE_M, calibrate
        d = np.full((98, 175), 3.0, np.float32)                 # nothing but wall in view
        self.assertIsNone(calibrate(d, 0.0, 100.0, EYE_M))

    def test_memory_remembers_what_is_behind(self):
        from gmod_agent.depth import COLUMNS, MAX_M, Surroundings
        m = Surroundings()
        bearings = np.linspace(-50, 50, COLUMNS)
        wall_ahead = np.where(np.abs(bearings) < 10, 2.0, MAX_M * 10)
        m.add(100.0, 0.0, wall_ahead, bearings)                 # looking at a wall 2 m ahead
        around = dict((n, d) for n, d, _ in m.around(100.0, 0.0))
        self.assertAlmostEqual(around["ahead"], 2.0, places=3)
        self.assertEqual(around["ahead-right"], MAX_M)          # open
        self.assertIsNone(around["behind"])                     # never seen
        around = dict((n, d) for n, d, _ in m.around(101.0, 180.0))  # turned around
        self.assertAlmostEqual(around["behind"], 2.0, places=3)
        self.assertIsNone(around["ahead"])
        m.move(101.0, 180.0, set(), False, False)
        m.move(101.5, 180.0, {"w"}, False, False)               # walk away from it for 0.5 s
        around = dict((n, d) for n, d, _ in m.around(101.5, 180.0))
        self.assertAlmostEqual(around["behind"], 2.0 + 0.5 * 220 * 0.0254, delta=0.05)
        self.assertEqual(m.around(110.0, 180.0)[4][1], None)    # forgotten after a few seconds

    def test_depth_sense_stops(self):
        from gmod_agent.depth import DepthSense
        killed = []
        d = DepthSense(make_game())
        d.proc = type("P", (), {"kill": lambda self: killed.append(True)})()
        d.stop()                                   # the daemon calls this on shutdown
        self.assertFalse(d.available)
        self.assertEqual(killed, [True])

    def test_describe(self):
        from gmod_agent.depth import MAX_M, describe
        self.assertEqual(describe("ahead", 1.1, 0.2), "ahead 1.1m WALL")
        self.assertEqual(describe("left", 1.8, 0.0), "left 1.8m near")
        self.assertEqual(describe("right", MAX_M, 0.0), "right open")
        self.assertEqual(describe("behind", 0.9, 3.0), "behind 0.9m WALL (3s ago)")
        self.assertEqual(describe("behind", None, 0.0), "behind ?")

    def test_walk_assist_steers_toward_open_side(self):
        g = make_game()
        g.depth = type("D", (), {"fresh": lambda self: [3.0, 3.0, 3.0, 0.4, 0.5]})()
        g.body.walk(["w"], None)
        g.body._walk_assist(time.monotonic() + 5)
        self.assertEqual(g.input.turns[-1][0], 15.0)          # right is open
        g.depth = type("D", (), {"fresh": lambda self: [3.0, 3.0, 3.0, 3.0, 3.0]})()
        g.body.last_instinct_turn = 0
        g.body._walk_assist(time.monotonic() + 10)
        self.assertNotIn(g.input.code("w"), g.input.held)     # dead end: stopped


class RoamTest(unittest.TestCase):
    @staticmethod
    def around(**dists):
        from gmod_agent.depth import AROUND_NAMES
        return [(n, dists.get(n.replace("-", "_"), 8.0), 0.0) for n in AROUND_NAMES]

    def test_keys_keep_the_course_while_looking_aside(self):
        from gmod_agent.roam import keys_for
        self.assertEqual(keys_for(0), ("w",))
        self.assertEqual(keys_for(-40), ("w", "a"))     # looking 40 deg right of the course
        self.assertEqual(keys_for(45), ("w", "d"))
        self.assertEqual(keys_for(95), ("d",))
        self.assertEqual(keys_for(-170), ("s",))

    def test_choose_course(self):
        from gmod_agent.roam import choose_course
        # wall ahead, right wide open: go right-ish, not back
        h, d, why = choose_course(0.0, 0.0, self.around(ahead=1.0, ahead_left=1.2, ahead_right=1.0, left=1.5))
        self.assertIn(round(h) % 360, (45, 90))
        self.assertGreaterEqual(d, 8.0)
        # only behind is open: turn around
        walls = {k: 1.0 for k in ("ahead", "ahead_right", "right", "behind_right", "behind_left", "left", "ahead_left")}
        h, _, _ = choose_course(0.0, 0.0, self.around(**walls))
        self.assertEqual(round(h) % 360, 180)
        # boxed in on all sides: a dead end
        h, d, why = choose_course(0.0, 0.0, self.around(**walls, behind=1.0))
        self.assertIn("dead end", why)

    def test_no_flip_flopping(self):
        from gmod_agent.roam import choose_course
        # left and right equally open after turning right: keep turning right
        a = self.around(ahead=1.0, ahead_left=1.0, ahead_right=1.0, left=8.0, right=8.0)
        h, _, _ = choose_course(0.0, 0.0, a, side=1.0)
        self.assertEqual(round(h) % 360, 90)
        h, _, _ = choose_course(0.0, 0.0, a, side=-1.0)
        self.assertEqual(round(h) % 360, 270)

    def make(self, around):
        from gmod_agent.roam import Roamer
        g = make_game()
        g.depth = type("D", (), {"around": lambda self: around, "fresh": lambda self: [0.5] * 5})()
        r = Roamer(g, enabled=True)
        g.roam = r
        return g, r

    def test_walks_and_looks_around_the_course(self):
        g, r = self.make(self.around())
        t = time.monotonic()
        r.tick(t)
        self.assertIn(g.input.code("w"), g.input.held)          # always moving
        for k in range(1, 40):                                   # 2 s: the camera looks aside
            r.tick(t + k * 0.05)
        self.assertGreater(max(abs(y) for y, _ in g.input.turns), 0)
        self.assertAlmostEqual(r.course, 0.0)                    # but the course stays
        rel = (r.course - g.input.yaw + 180) % 360 - 180
        held = {k for k in "wasd" if g.input.code(k) in g.input.held}
        from gmod_agent.roam import keys_for
        self.assertEqual(held, set(keys_for(rel)))

    def test_wall_ahead_changes_course(self):
        g, r = self.make(self.around(ahead=1.0, ahead_left=1.0, ahead_right=1.5, left=1.2))
        r.tick(time.monotonic())
        self.assertIn(round(r.course) % 360, (90,))
        self.assertTrue(any(e.kind == "instinct" and "roam" in e.text for e in g.events.since(0)))

    def test_model_commands_come_first(self):
        g, r = self.make(self.around())
        g.snapshot()
        r.tick(time.monotonic())
        self.assertTrue(r.driving)
        g.run_commands("stop")
        r.tick(time.monotonic())
        self.assertFalse(r.driving)                              # held for a moment
        self.assertNotIn(g.input.code("w"), g.input.held)
        g.run_commands("roam off")
        self.assertFalse(r.enabled)
        g.run_commands("roam")
        self.assertTrue(r.enabled)
        g.body.dead = True
        r.paused_until = 0
        r.tick(time.monotonic())
        self.assertFalse(r.driving)                              # never while dead


class ScoreboardTest(unittest.TestCase):
    def test_scores_holds_tab_for_one_look(self):
        g = make_game()
        g.capture = FakeCapture()
        out, snaps = g.run_commands("scores")
        self.assertEqual(len(snaps), 1)
        self.assertIn("Missing In Action", out[0])
        self.assertNotIn(g.input.code("tab"), g.input.held)            # let go again


def steam_overlay_frame(w=1920, h=1080, button=True):
    """A game frame with Steam's overlay drawn the way it looks: dimmed game, and a "Back to
    Game" close button (white X on a dark square) in the top-right corner."""
    from PIL import ImageDraw, ImageFont
    rng = np.random.default_rng(3)
    im = Image.fromarray(rng.integers(20, 70, (h, w, 3), dtype=np.uint8))
    d = ImageDraw.Draw(im)
    s, m = round(h * 0.047), round(h * 0.018)
    bx1, by0 = w - m, m
    bx0, by1 = bx1 - s, by0 + s
    try:
        font = ImageFont.truetype("arialbd.ttf", round(h * 0.022))
    except OSError:
        font = ImageFont.load_default()
    d.text((bx0 - round(h * 0.17), by0 + round(s * 0.05)), "Back to Game", font=font, fill=(255, 255, 255))
    if button:
        d.rectangle((bx0, by0, bx1, by1), fill=(48, 50, 54))
        k = s * 0.3
        for a, b in (((bx0 + k, by0 + k), (bx1 - k, by1 - k)), ((bx0 + k, by1 - k), (bx1 - k, by0 + k))):
            d.line([a, b], fill=(235, 235, 235), width=max(2, s // 12))
    else:   # kill-feed style text in the same corner: a lowercase x among other letters
        d.rectangle((w - 500, 10, w - 10, 40), fill=(30, 30, 30))
        d.text((w - 490, 12), "Rex found the body of Max", font=font, fill=(255, 255, 255))
    return im


class SteamOverlayTest(unittest.TestCase):
    def test_finds_the_close_button(self):
        from gmod_agent.steam_overlay import is_open
        for w, h in ((1920, 1080), (1280, 720), (2560, 1440)):
            self.assertTrue(is_open(steam_overlay_frame(w, h)), (w, h))
        self.assertFalse(is_open(steam_overlay_frame(button=False)))   # kill feed text is no button
        self.assertFalse(is_open(Image.new("RGB", (1920, 1080), (90, 90, 90))))

    def test_everything_pauses_while_open(self):
        g = make_game()
        g.snapshot()
        g.input.press(g.input.code("w"))
        g.set_overlay(True)
        self.assertFalse(g.input.held)                     # keys let go at once
        self.assertFalse(g.input_allowed())
        self.assertIn("STEAM OVERLAY", g.status_line())
        with self.assertRaises(InputBlocked):
            g.run_commands("walk w")
        with self.assertRaises(InputBlocked):
            g.snapshot()                                   # no frames of the user's Steam
        g.set_overlay(False)
        g.run_commands("walk w")
        self.assertIn(g.input.code("w"), g.input.held)

    def test_resumes_after_two_clear_frames(self):
        g = make_game()
        g.body._overlay_tick(steam_overlay_frame())
        self.assertTrue(g.overlay_open)
        clear = Image.new("RGB", (1920, 1080), (90, 90, 90))
        g.body._overlay_tick(clear)
        self.assertTrue(g.overlay_open)                    # one clear frame could be a flicker
        g.body._overlay_tick(clear)
        self.assertFalse(g.overlay_open)


class KnowledgeTest(unittest.TestCase):
    def test_topics(self):
        from gmod_agent.server import knowledge
        everything = knowledge()
        self.assertIn("## Shop", everything)
        self.assertIn("Basically Vanilla", everything)
        shop = knowledge("shop")
        self.assertIn("Knife", shop)
        self.assertNotIn("## Karma", shop)
        self.assertIn("RDM", knowledge("rules"))
        self.assertIn("Sections:", knowledge("nonexistent"))


class KeymapTest(unittest.TestCase):
    @unittest.skipIf(__import__("sys").platform == "win32", "XKB layouts are Linux-only")
    def test_layouts(self):
        from evdev import ecodes as e

        from gmod_agent import keymap
        de = keymap.build("de")
        self.assertEqual(de["z"], (e.KEY_Y, ()))
        self.assertEqual(de["@"], (e.KEY_Q, ("altgr",)))
        fr = keymap.build("fr")
        self.assertEqual(fr["a"], (e.KEY_Q, ()))
        self.assertEqual(keymap.build("us")["?"], (e.KEY_SLASH, ("shift",)))


class PronunciationTest(unittest.TestCase):
    def test_derives_words_the_lexicon_lacks(self):
        from gmod_agent.speech import derive

        lex = {"someone": "s ˈ ʌ m w ˌ ʌ n", "explosion": "ɪ k s p l ˈ O ʒ ᵊ n", "box": "b ˈ ɑ k s",
               "stop": "s t ˈ ɑ p", "dan": "d ˈ æ n", "storm": "s t ˈ ɔ ɹ m", "they": "ð ˈ A",
               "bake": "b ˈ A k", "run": "ɹ ˈ ʌ n", "need": "n ˈ i d", "spy": "s p ˈ I"}
        self.assertEqual(derive("Someone's", lex), "s ˈ ʌ m w ˌ ʌ n z")
        self.assertEqual(derive("explosions", lex), "ɪ k s p l ˈ O ʒ ᵊ n z")
        self.assertEqual(derive("boxes", lex), "b ˈ ɑ k s ᵻ z")
        self.assertEqual(derive("stopped", lex), "s t ˈ ɑ p t")
        self.assertEqual(derive("baked", lex), "b ˈ A k t")
        self.assertEqual(derive("needed", lex), "n ˈ i d ᵻ d")
        self.assertEqual(derive("running", lex), "ɹ ˈ ʌ n ɪ ŋ")
        self.assertEqual(derive("spies", lex), "s p ˈ I z")
        self.assertEqual(derive("they'll", lex), "ð ˈ A l")
        self.assertEqual(derive("danstorm", lex), "d ˈ æ n s t ˌ ɔ ɹ m")
        self.assertIsNone(derive("xqzzv", lex))   # gibberish still gets spelled

    def test_decimals(self):
        from gmod_agent.speech import Voice

        v = Voice.__new__(Voice)
        v.lex, v.words, v.learned, v.engine = {}, {"claude", "sonnet", "point", "hi"}, None, "kokoro"
        self.assertEqual(v.normalize("hi Claude Sonnet 5.5"), "hi Claude Sonnet five point five")


class BargeInTest(unittest.TestCase):
    def test_linux_voice_stops_when_someone_talks(self):
        import io

        sp = audio.Speaker.__new__(audio.Speaker)
        sp.rate, sp.NODE = 48000, "gmod-agent-voice"
        sp._lock = threading.Lock()
        sp.links = type("L", (), {"link_now": lambda self, *a, **k: True})()
        sp.proc = type("P", (), {"stdin": io.BytesIO(), "poll": lambda self: None})()
        talking = [False]
        threading.Timer(0.6, lambda: talking.__setitem__(0, True)).start()
        t0 = time.monotonic()
        dur = sp.play(np.zeros(48000 * 4, np.float32), 48000, interrupt=lambda: talking[0])
        self.assertTrue(sp.interrupted)
        self.assertLess(time.monotonic() - t0, 2.0)      # stopped well before the 4 s line ended
        self.assertLess(dur, 2.0)


class SpeechQueueTest(unittest.TestCase):
    def test_lines_wait_their_turn_and_stale_ones_drop(self):
        import queue as q

        from gmod_agent.speech import SpeechSystem

        sp = SpeechSystem.__new__(SpeechSystem)
        sp._q, sp.speaking = q.Queue(), False
        self.assertEqual(sp.say("one"), 0)
        self.assertEqual(sp.say("two"), 1)
        sp.say("three")                                  # three waiting: the oldest goes
        self.assertEqual([sp._q.get()[0] for _ in range(sp._q.qsize())], ["two", "three"])


class VoiceChatDigestTest(unittest.TestCase):
    def test_conversation_is_its_own_section(self):
        g = make_game()
        g.events.add("heard", "anyone else think this map is huge")
        for i in range(20):   # lots of noise must not push the conversation out
            g.events.add("instinct", f"something {i}")
        g.events.add("said", "yeah, I got lost twice already")
        g.events.add("said", "chat: gg")
        d = g.digest(who="strategist")
        self.assertTrue(d.startswith("VOICE CHAT"))
        self.assertIn("player: anyone else think this map is huge", d)
        self.assertIn("YOU: yeah, I got lost twice already", d)
        self.assertNotIn("YOU: chat: gg", d)
        g.cfg.player_name = "Claude Sonnet 5.5"
        g.events.add("heard", "Sonnet, what did you say?")
        self.assertIn("player, TO YOU: Sonnet, what did you say?", g.digest(who="strategist"))
        g.events.add("heard", "where is everyone")
        self.assertNotIn("VOICE CHAT", g.digest(who="pilot"))


class WalkingTest(unittest.TestCase):
    def test_walks_are_short_and_stop_when_hit(self):
        g = make_game()
        w = g.input.code("w")
        g.run_commands("walk w")
        self.assertLessEqual(g.body._releases[w] - time.monotonic(), 2.0)   # never an endless walk
        g.body._on_hit()                         # no gunshot: a cactus or the like
        self.assertNotIn(w, g.input.held)
        self.assertIn(g.input.code("s"), g.input.held)   # backs off what it walked into
        self.assertTrue(any("environment" in e.text for e in g.events.since(0)))
        self.assertFalse(g.body.under_fire())
        g.run_commands("walk w")
        g.body._last_gunshot = (time.monotonic(), 40.0)
        g.body._on_hit()                         # right after a gunshot: someone shooting at us
        self.assertNotIn(w, g.input.held)
        self.assertTrue(any("hit: stopped walking" in e.text for e in g.events.since(0)))
        self.assertTrue(g.body.under_fire())

    def test_pilot_shoots_only_with_permission_or_in_self_defense(self):
        g = make_game()
        g.snapshot()
        g.set_orders("Stay with the group.")            # a strategist is in charge
        self.assertIn("YOU MAY SHOOT: nobody", g.orders_text())
        lines, _ = g.run_commands("attack 300 200; shoot 500; fire 2")
        self.assertTrue(all("refused" in l for l in lines), lines)
        self.assertFalse(g.body.shooting)
        g.body.last_hit = g.body.last_shot_hit = time.monotonic()   # gunshots + hits: self-defense
        lines, _ = g.run_commands("shoot 300")
        self.assertNotIn("refused", lines[0])
        g.body.stop_shoot()
        g.body.last_shot_hit = 0
        g.set_orders("KOS Bob.", shoot="Bob, red shirt: killed Alice")
        self.assertIn("YOU MAY SHOOT: Bob", g.orders_text())
        lines, _ = g.run_commands("shoot 300")
        self.assertNotIn("refused", lines[0])


class JumpTest(unittest.TestCase):
    def test_every_jump_crouches_except_in_a_fight(self):
        g = make_game()
        space, ctrl, w = (g.input.code(k) for k in ("space", "ctrl", "w"))
        lines, _ = g.run_commands("tap space")
        self.assertIn("crouch jump", lines[0])
        self.assertIn(space, g.input.taps)
        self.assertIn(ctrl, g.input.held)       # crouch held right after the jump
        g.input.held.clear()
        lines, _ = g.run_commands("walk w+space 1200")   # swimming up / out of water
        self.assertIn("holding jump", lines[0])
        self.assertIn(space, g.input.held)
        self.assertIn(w, g.input.held)
        self.assertLess(g.body._releases[ctrl] - time.monotonic(), 0.4)   # only a short crouch
        g.input.held.clear()
        g.body.shoot(1000, 0)
        lines, _ = g.run_commands("tap space")
        self.assertIn("no crouch in a fight", lines[0])
        self.assertNotIn(ctrl, g.input.held)


class DeadTest(unittest.TestCase):
    def test_dead_only_on_real_evidence(self):
        from gmod_agent.body import Hud

        g = make_game()
        b = g.body
        b.in_round = True

        def read(hp, t, role="innocent"):
            hud = Hud(role=role if hp is not None else None, hp=hp, t=t)
            old = b.hp_ok
            new = b._confirm_hp(hud.hp)
            if new is not None and old is not None and new < old - 1:
                b._last_drop = t
            b._dead_tick(hud, old, t)

        read(80, 1.0)
        read(80, 1.1)
        read(0, 1.2)                      # one misread frame (the Steam overlay): not dead
        read(80, 1.3)
        self.assertFalse(b.dead)
        self.assertEqual(b.hp_ok, 80)
        for k in range(100):              # a menu hides the bar for 10 s, no damage before: alive
            read(None, 2.0 + k * 0.1)
        self.assertFalse(b.dead)
        read(80, 13.0)
        read(30, 13.1)
        read(30, 13.2)                    # took damage...
        for k in range(70):               # ...then the bar is gone for 7 s: killed, spectating
            read(None, 13.3 + k * 0.1)
        self.assertTrue(b.dead)
        self.assertIn("DEAD", g.status_line())
        read(100, 30.0)
        read(100, 30.1)                   # a real health bar again: alive
        self.assertFalse(b.dead)
        read(40, 31.0)
        read(0, 31.1)
        read(0, 31.2)                     # health confirmed at 0
        self.assertTrue(b.dead)
        read(100, 40.0)
        read(100, 40.1)
        for k in range(15):               # a grey wall filling the view for 1.5 s: not ghost deathmatch
            read(100, 41.0 + k * 0.1, role="ghost")
        read(100, 42.6)
        self.assertFalse(b.dead)
        for k in range(35):               # a grey world that lasts: ghost deathmatch, dead
            read(100, 43.0 + k * 0.1, role="ghost")
        self.assertTrue(b.dead)

    def test_no_talking_while_dead(self):
        import anyio
        from mcp import Client

        from gmod_agent.server import build

        g = make_game()
        g.body.dead = True

        async def run():
            async with Client(build(g, "voice")) as c:
                return (await c.call_tool("chat", {"text": "who killed Bob?"})).content[0].text

        self.assertIn("you're dead", anyio.run(run))


class LetterToSoundTest(unittest.TestCase):
    def test_reads_unseen_names(self):
        from gmod_agent import g2p

        try:
            model = g2p.G2P()
        except Exception as exc:   # no network on first run
            self.skipTest(f"letter-to-sound weights unavailable: {exc}")
        self.assertEqual(model.arpabet("saffy"), ["S", "AE1", "F", "IY0"])
        self.assertEqual(model.kokoro("loidis"), "l ˈ Y d ɪ s")
        from gmod_agent.speech import Voice

        v = Voice.__new__(Voice)
        v.lex, v.words, v.engine, v._g2p = {}, {"hey"}, "kokoro", model
        v.learned = "unused"
        added = {}
        v._learn = added.update
        self.assertEqual(v.normalize("hey Loidis, ChatGPT"), "hey loidis, chat G P T")
        self.assertIn("loidis", added)
        v.normalize("PUMBELEL's body")
        self.assertTrue(added["pumbelel's"].endswith(" z"))


class TurnTakingTest(unittest.TestCase):
    def test_waits_for_others_to_finish(self):
        from gmod_agent.speech import SpeechSystem

        sp = SpeechSystem.__new__(SpeechSystem)
        sp.transcriber = type("T", (), {"active": True, "last_active": time.monotonic()})()

        def stop_talking():
            time.sleep(0.3)
            sp.transcriber.active = False
            sp.transcriber.last_active = time.monotonic()

        threading.Thread(target=stop_talking).start()
        t0 = time.monotonic()
        self.assertTrue(sp._wait_for_quiet(gap=0.2, max_wait=3))
        self.assertGreater(time.monotonic() - t0, 0.45)   # 0.3 s of talking + 0.2 s of quiet
        sp.transcriber.active = True                      # someone who never stops
        t0 = time.monotonic()
        self.assertFalse(sp._wait_for_quiet(gap=0.2, max_wait=0.4))   # gave up: talk anyway
        self.assertLess(time.monotonic() - t0, 0.6)


class SpeechTextTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(number_words(42), "forty two")
        self.assertEqual(number_words(1300), "one thousand three hundred")
        self.assertEqual(number_words(0), "zero")

    @staticmethod
    def voice(engine="kokoro", words=()):
        from gmod_agent.speech import KOKORO_EXTRA, Voice

        v = Voice.__new__(Voice)
        base = {"the", "players", "bodies", "are", "here", "he", "said", "traitor", "twice", "hey", "it's", "bob",
                "i'm", "don't", "know", "jose", "killed", "zoe", "fifty", "percent", "check", "second",
                "floor", "twenty", "first", "two", "left", "t's", "c's", "d's", "nice", "shot", "is", "anyone",
                "one", "thousand", "'em", "get", "on", *words}
        v.lex = {w: "x" for w in base} | (KOKORO_EXTRA if engine == "kokoro" else {})
        v.words, v.learned, v.engine = set(v.lex), None, engine
        return v

    def test_quoted_words_reach_the_lexicon(self):
        v = self.voice()
        # sherpa-onnx looks words up as written: "players'" or "'traitor'" would be dropped
        self.assertEqual(v.normalize("the players' bodies are here"), "the players bodies are here")
        self.assertEqual(v.normalize("he said 'traitor' twice"), "he said traitor twice")
        self.assertEqual(v.normalize("Hey, it's 'Bob'"), "Hey, it's Bob")
        self.assertEqual(v.normalize("get 'em"), "get 'em")   # the dictionary has it with the quote

    def test_lol_typography_numbers_and_accents(self):
        v = self.voice()
        self.assertEqual(v.normalize("lol nice shot"), "L O L nice shot")
        self.assertEqual(v.normalize("I’m here — don’t know"), "I'm here don't know")
        self.assertEqual(v.normalize("1,000 HP"), "one thousand H P")
        self.assertEqual(v.normalize("50% HP"), "fifty percent H P")
        self.assertEqual(v.normalize("José killed Zoë"), "Jose killed Zoe")

    def test_ordinals_and_acronym_plurals(self):
        from gmod_agent.speech import ordinal_words

        self.assertEqual([ordinal_words(n) for n in (1, 2, 3, 12, 20, 21, 100)],
                         ["first", "second", "third", "twelfth", "twentieth", "twenty first", "one hundredth"])
        v = self.voice()
        self.assertEqual(v.normalize("check the 2nd floor"), "check the second floor")
        self.assertEqual(v.normalize("the 21st"), "the twenty first")
        self.assertEqual(v.normalize("two Ts left"), "two T's left")
        self.assertEqual(v.normalize("check NPCs"), "check N P C's")
        self.assertEqual(v.normalize("GPT's floor"), "G P T's floor")
        self.assertEqual(v.normalize("IDs"), "I D's")
        self.assertEqual(v.normalize("Is anyone here"), "Is anyone here")   # a word, not a letter's plural

    def test_nothing_learned_from_mangled_text(self):
        v = self.voice()
        v.learned = "unused"
        learned = {}
        v._learn = learned.update
        v._predict = lambda w: "p r ɛ d"   # the letter-to-sound guess for anything
        v.normalize("I’m on the 2nd floor, 50% HP, 1,000 credits, José, two Ts, NPCs")
        self.assertNotIn("m", learned)
        self.assertFalse({"nd", "st", "jos", "ts", "npcs"} & set(learned), learned)

    def test_pocket_spells_game_words_and_ends_lines(self):
        v = self.voice("pocket", ())
        v.lex, v.words = {}, set()
        self.assertEqual(v.normalize("kos on Hofman, rdm!"), "K O S on Hofman, R D M!")
        self.assertEqual(v.normalize("wait, did anyone ID him"), "Wait, did anyone I D him.")
        self.assertEqual(v.normalize("👍"), "")

    def test_a_line_with_nothing_to_say_makes_no_audio(self):
        v = self.voice()
        v.tts = None   # never reached
        samples, rate = v.synth("👍 😂")
        self.assertEqual((len(samples), rate), (0, 0))
        self.assertEqual(audio.Speaker.play(audio.Speaker.__new__(audio.Speaker), samples, rate), 0.0)


class WavTest(unittest.TestCase):
    def test_every_pcm_width(self):
        import os
        import tempfile
        import wave

        from gmod_agent.speech import _read_wav, _resample

        t = np.arange(24000) / 24000
        tone = 0.5 * np.sin(2 * np.pi * 220 * t)
        with tempfile.TemporaryDirectory() as d:
            for width in (1, 2, 3, 4):
                path = os.path.join(d, f"w{width}.wav")
                if width == 1:
                    raw = np.round(tone * 127 + 128).astype(np.uint8).tobytes()
                else:
                    ints = np.round(tone * (2 ** (8 * width - 1) - 1)).astype(np.int64)
                    raw = b"".join(int(v).to_bytes(width, "little", signed=True) for v in ints)
                with wave.open(path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(width)
                    w.setframerate(24000)
                    w.writeframes(raw)
                x, rate = _read_wav(path)
                self.assertEqual((len(x), rate), (24000, 24000), width)
                self.assertGreater(np.corrcoef(x, tone)[0, 1], 0.999, width)
                self.assertAlmostEqual(float(np.max(x)), 0.5, delta=0.01)
        y, rate = _resample(tone.astype(np.float32), 24000, 32000)
        self.assertEqual((len(y), rate), (32000, 32000))
        self.assertAlmostEqual(float(np.max(np.abs(y[1000:-1000]))), 0.5, delta=0.01)


class ModelDownloadTest(unittest.TestCase):
    def setUp(self):
        import tempfile

        from gmod_agent import speech

        self.dir = tempfile.TemporaryDirectory()
        self.speech = speech
        self._old = speech.models_dir, dict(speech.MODELS)
        from pathlib import Path

        speech.models_dir = lambda: Path(self.dir.name)

    def tearDown(self):
        self.speech.models_dir = self._old[0]
        self.speech.MODELS.clear()
        self.speech.MODELS.update(self._old[1])
        self.dir.cleanup()

    def serve(self, payload):
        import io
        from unittest import mock

        class Resp(io.BytesIO):
            headers = {"Content-Length": str(len(payload))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        urls = []

        def urlopen(url, timeout=None):
            urls.append(url)
            return Resp(payload)

        return mock.patch("urllib.request.urlopen", urlopen), urls

    def test_checked_download_unpacks_once(self):
        import hashlib
        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
            data = b"onnx"
            info = tarfile.TarInfo("pocket-english-int8/model.onnx")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        payload = buf.getvalue()
        url = "https://example.org/rev/pocket-english-int8.tar.bz2"
        self.speech.MODELS["m"] = (url, "pocket-pinned", hashlib.sha256(payload).hexdigest())
        patch, urls = self.serve(payload)
        with patch:
            path = self.speech.ensure("m")
            self.assertEqual(urls, [url])                  # a full URL is used as it is
            self.assertEqual((path / "model.onnx").read_bytes(), b"onnx")
            self.speech.ensure("m")
            self.assertEqual(len(urls), 1)                 # there already: no network
        from pathlib import Path

        self.assertEqual(sorted(p.name for p in Path(self.dir.name).iterdir()), ["pocket-pinned"])

    def test_a_download_with_the_wrong_checksum_is_refused(self):
        from pathlib import Path

        self.speech.MODELS["v"] = ("https://example.org/voice.wav", "voices/v.wav", "0" * 64)
        patch, _ = self.serve(b"not the voice")
        with patch, self.assertRaises(RuntimeError):
            self.speech.ensure("v")
        self.assertEqual([p.name for p in Path(self.dir.name).rglob("*") if p.is_file()], [])

    def test_pocket_voices_and_fallback(self):
        from unittest import mock

        speech = self.speech
        self.assertEqual(speech.DEFAULT_VOICE, "pocket")
        for key, (_name, file, sha) in speech.POCKET_VOICES.items():
            url, _local, sha2 = speech.MODELS[f"pocket-voice-{key}"]
            self.assertTrue(url.endswith("/resolve/323332d33f997de8394f24a193e1a76df720e01a/" + file))   # pinned
            self.assertEqual((len(sha2), sha2), (64, sha))
        self.assertIn("/resolve/d92afeb9a95280981a81ab4af17f5fd665312419/", speech.MODELS["pocket"][0])
        with self.assertRaises(ValueError) as cm:
            speech.pocket_reference("Nobody")
        self.assertIn("MrHat", str(cm.exception))
        with mock.patch.object(speech, "ensure", lambda name: name):
            self.assertEqual(speech.pocket_reference(""), "pocket-voice-mrhat")
            self.assertEqual(speech.pocket_reference("greggy"), "pocket-voice-greggy")

        made = []

        class FakeVoice:
            def __init__(self, spec):
                made.append(spec)
                if spec.startswith("pocket"):
                    raise OSError("no network")
                self.spec = spec

            def synth(self, text):
                return np.zeros(10, np.float32), 24000

        with mock.patch.object(speech, "Voice", FakeVoice):
            voice, warning = speech.load_voice(None)
        self.assertEqual(made, ["pocket", "kokoro:am_michael"])
        self.assertEqual(voice.spec, "kokoro:am_michael")
        self.assertIn("no network", warning)


class FakeSpeaker:
    """Plays in 50 ms steps, checking `interrupt` like the real backends."""

    def __init__(self, fail=None):
        self.fail = fail
        self.during = None
        self.interrupted = False

    def play(self, samples, rate, before=None, after=None, interrupt=None):
        self.interrupted = False
        played = 0.0
        try:
            before()
            for i in range(int(len(samples) / rate / 0.05)):
                if self.during:
                    self.during(i)
                if self.fail is not None and i == 2:
                    raise self.fail
                if interrupt is not None and interrupt():
                    self.interrupted = True
                    break
                time.sleep(0.05)
                played += 0.05
        finally:
            after()
        return played


class PushToTalkTest(unittest.TestCase):
    def setUp(self):
        from gmod_agent.speech import SpeechSystem

        self.g = g = make_game()
        g.speaker = FakeSpeaker()
        sp = self.sp = SpeechSystem(g)
        sp.voice = type("V", (), {"synth": lambda self, text: (np.zeros(8000 if text else 0, np.float32),
                                                               16000 if text else 0)})()
        sp.BARGE_IN_AFTER = 0.1
        self.ptt = g.input.code("x")

    def said(self):
        return [(e.kind, e.text) for e in self.g.events.since(0) if e.kind in ("said", "system")]

    def test_chat_and_up_all_leave_push_to_talk_alone(self):
        g, seen = self.g, []

        def during(i):
            if i == 1:
                g.input.release_all()   # chat() and `up all` do this
            seen.append(self.ptt in g.input.protected)

        g.speaker.during = during
        self.sp._speak("KOS on Bob, he killed Alice", False)
        self.assertTrue(all(seen))
        self.assertNotIn(self.ptt, g.input.protected)   # released at the end
        self.assertEqual(self.said(), [("said", "KOS on Bob, he killed Alice")])

    def test_waits_for_chat_to_finish_typing(self):
        g = self.g
        g.typing = threading.Event()
        g.typing.set()
        pressed = []
        g.speaker.during = lambda i: pressed.append(time.monotonic())
        threading.Timer(0.3, g.typing.clear).start()
        t0 = time.monotonic()
        self.sp._speak("hello", False)
        self.assertGreater(pressed[0] - t0, 0.29)   # push-to-talk only after the chat box closed

    def test_a_cut_or_failed_line_says_so(self):
        g = self.g
        g.speaker.during = lambda i: setattr(g.focus, "focused", False) if i == 2 else None
        g.focus = type("F", (FakeFocus,), {})()
        self.sp._speak("this goes on for a while", False)
        kind, text = self.said()[-1]
        self.assertEqual(kind, "said")
        self.assertRegex(text, r"\(cut off after 0\.1 of 0\.5 s: the game lost focus")
        g.focus.focused = True
        g.speaker = FakeSpeaker(fail=OSError("voice output died"))
        self.sp._speak("second line", False)
        self.assertEqual(self.said()[-1], ("system", "Could not say 'second line': voice output died"))
        self.assertFalse(g.input.protected)
        self.sp._speak("", False)
        self.assertIn("Nothing to say", self.said()[-1][1])

    def test_constant_chatter_doesnt_cut_every_line(self):
        self.sp.transcriber = type("T", (), {"active": True, "last_active": time.monotonic()})()
        self.sp._wait_for_quiet = lambda: False    # waited the longest: someone never stops
        self.sp._speak("listen to me", False)
        self.assertEqual(self.said(), [("said", "listen to me")])
        self.sp._wait_for_quiet = lambda: True     # it got quiet, then someone started: stop
        self.sp._speak("listen to me", False)
        self.assertIn("someone started talking", self.said()[-1][1])

    def test_focus_loss_lets_go_of_push_to_talk_at_once(self):
        g = self.g
        g.input.press(self.ptt, protected=True)
        self.sp._on_focus(False)
        self.assertFalse(g.input.protected)


@unittest.skipIf(__import__("sys").platform == "win32", "uinput is Linux-only")
class LinuxInputTest(unittest.TestCase):
    def make(self):
        from evdev import ecodes as e

        from gmod_agent import inputdev, keymap

        sent = []

        class Dev:
            def write(self, kind, code, value):
                if kind == e.EV_KEY:
                    sent.append((code, value))

            def syn(self):
                pass

        vi = inputdev.VirtualInput.__new__(inputdev.VirtualInput)
        vi.mouse = vi.keyboard = vi.pointer = Dev()
        vi.held, vi.protected = set(), set()
        vi.typing, vi.typing_guard = threading.Event(), threading.Lock()
        vi._lock = threading.RLock()
        vi.layout, vi.keymap = "us", keymap.build("us")
        return vi, sent, e

    def test_protected_keys_survive_release_all(self):
        vi, sent, e = self.make()
        vi.press(e.KEY_X, protected=True)          # push-to-talk
        vi.press(e.KEY_W)
        vi.press(e.KEY_LEFTSHIFT, protected=True)  # Traitor voice...
        vi.press(e.KEY_LEFTSHIFT)                  # ...while walking with Shift
        vi.release_all()
        self.assertEqual(vi.held, set())
        self.assertEqual(vi.protected, {e.KEY_X, e.KEY_LEFTSHIFT})
        self.assertNotIn((e.KEY_X, 0), sent)
        self.assertNotIn((e.KEY_LEFTSHIFT, 0), sent)   # still held for the voice
        vi.release_all(protected=True)                 # the focus/pause safety release
        self.assertEqual(vi.protected, set())
        self.assertIn((e.KEY_X, 0), sent)

    def test_chat_checks_the_text_before_opening_the_box(self):
        vi, sent, e = self.make()
        self.assertEqual(vi.typeable("I’m here — “ok”… 👍"), 'I\'m here - "ok"... ')
        self.assertEqual(vi.typeable("José Привет"), "Jose Privet")
        with self.assertRaises(ValueError):
            vi.chat(e.KEY_Y, "你好")
        self.assertEqual(sent, [])                     # nothing typed, the box never opened
        typing = []
        orig = vi.tap
        vi.tap = lambda code, hold=0.03: (typing.append(vi.typing.is_set()), orig(code, 0))[1]
        self.assertEqual(vi.chat(e.KEY_Y, "gg wp ’"), "gg wp '")
        self.assertTrue(all(typing))
        self.assertFalse(vi.typing.is_set())
        self.assertEqual(sent[0], (e.KEY_Y, 1))
        self.assertEqual(sent[-2:], [(e.KEY_ENTER, 1), (e.KEY_ENTER, 0)])

    def test_a_failure_while_typing_closes_the_box(self):
        vi, sent, e = self.make()

        def broken(text, delay=0.008):
            raise OSError("device gone")

        vi.type_text = broken
        with self.assertRaises(OSError):
            vi.chat(e.KEY_Y, "hello")
        self.assertEqual(sent[-2:], [(e.KEY_ESC, 1), (e.KEY_ESC, 0)])
        self.assertFalse(vi.typing.is_set())


class WindowsInputTest(unittest.TestCase):
    """The SendInput backend with user32 faked, so it runs anywhere."""

    def test_emoji_go_as_surrogate_pairs(self):
        import ctypes
        import importlib
        import sys
        from unittest import mock

        sent = []

        class Fn:
            def __init__(self, name):
                self.name = name

            def __call__(self, *args):
                if self.name == "SendInput":
                    n, arr = args[0], args[1]
                    sent.extend((arr[i].ki.wScan, arr[i].ki.dwFlags) for i in range(n))
                    return n
                if self.name == "VkKeyScanW":
                    if len(args[0].encode("utf-16-le")) > 2:   # what ctypes' WCHAR does
                        raise ctypes.ArgumentError("one character expected")
                    return -1
                return 0x1E

        class DLL:
            def __init__(self, *a, **k):
                pass

            def __getattr__(self, name):
                fn = Fn(name)
                setattr(self, name, fn)
                return fn

        sys.modules.pop("gmod_agent.inputdev_win", None)
        with mock.patch.object(ctypes, "WinDLL", DLL, create=True):
            win = importlib.import_module("gmod_agent.inputdev_win")
        try:
            vi = win.VirtualInput.__new__(win.VirtualInput)
            vi.held, vi.protected, vi._lock = set(), set(), threading.RLock()
            vi.type_text("a😀’", delay=0)
            unicode = [(scan, flags) for scan, flags in sent if flags & win.KEYEVENTF_UNICODE]
            self.assertEqual([s for s, f in unicode if not f & win.KEYEVENTF_KEYUP], [ord("a"), 0xD83D, 0xDE00, ord("'")])
        finally:
            sys.modules.pop("gmod_agent.inputdev_win", None)


class LinuxAudioTest(unittest.TestCase):
    def test_link_keeper_survives_pw_link_failures(self):
        import subprocess
        from unittest import mock

        lk = audio.LinkKeeper(r"^Garry's Mod$", interval=0.02)
        lk.add("gmod-agent-listen", "Stream/Output/Audio", "out")
        graph = [
            {"id": 10, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": "gmod-agent-listen"}}},
            {"id": 20, "type": "PipeWire:Interface:Node",
             "info": {"props": {"media.class": "Stream/Output/Audio", "application.name": "Garry's Mod"}}},
            {"id": 11, "type": "PipeWire:Interface:Port",
             "info": {"props": {"node.id": 10, "port.direction": "in", "audio.channel": "FL"}}},
            {"id": 21, "type": "PipeWire:Interface:Port",
             "info": {"props": {"node.id": 20, "port.direction": "out", "audio.channel": "FL"}}},
        ]
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            raise subprocess.TimeoutExpired(cmd, 3)

        with mock.patch.object(audio, "pw_dump", lambda: graph), mock.patch.object(audio.subprocess, "run", run):
            lk.start()
            time.sleep(0.2)
            self.assertTrue(lk.is_alive())
            lk.stop()
        self.assertGreater(len(calls), 2)          # it kept trying
        self.assertEqual(lk.status["gmod-agent-listen"], 1)

    def test_listener_restarts_pw_record_and_keeps_frames_whole(self):
        import io

        fed = []
        an = type("A", (), {"feed": lambda self, block: fed.append(block.copy())})()
        lk = audio.LinkKeeper(".")
        ls = audio.Listener(an, lk)
        ls.RETRY = 0.05
        frames = np.arange(40, dtype=np.float32).reshape(-1, 2).tobytes()   # 20 stereo frames

        class Chunky(io.BytesIO):
            def read(self, n=-1):
                return super().read(min(n, 12))     # pipe reads that split frames

        class Proc:
            def __init__(self):
                self.stdout = Chunky(frames)

            def poll(self):
                return 1

            def wait(self, timeout=None):
                return 1

            def terminate(self):
                pass

        ls._spawn = Proc
        ls.start()
        deadline = time.monotonic() + 2
        while ls.restarts < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        ls.stop()
        self.assertGreaterEqual(ls.restarts, 2)
        first = np.concatenate([b for b in fed])[:20]
        self.assertTrue(np.array_equal(first, np.arange(40, dtype=np.float32).reshape(-1, 2)))

    def test_a_stalled_voice_output_gives_up_and_releases_push_to_talk(self):
        import os

        r, w = os.pipe()          # nobody reads: like a pw-cat PipeWire never schedules
        sp = audio.Speaker.__new__(audio.Speaker)
        sp.rate, sp.STALL, sp.restarts = 48000, 0.3, 0
        sp._lock = threading.Lock()
        sp.links = type("L", (), {"link_now": lambda self, *a, **k: True, "status": {}})()
        os.set_blocking(w, False)
        sp.proc = type("P", (), {"stdin": os.fdopen(w, "wb", buffering=0), "poll": lambda self: None,
                                 "kill": lambda self: None})()
        fresh = type("P", (), {"stdin": None, "poll": lambda self: None})()
        sp._spawn = lambda: fresh
        events = []
        t0 = time.monotonic()
        try:
            with self.assertRaises(RuntimeError):
                sp.play(np.zeros(48000 * 5, np.float32), 48000, lambda: events.append("ptt down"),
                        lambda: events.append("ptt up"))
        finally:
            os.close(r)
        self.assertLess(time.monotonic() - t0, 2.5)
        self.assertEqual(events, ["ptt down", "ptt up"])
        self.assertIs(sp.proc, fresh)              # a fresh pw-cat for the next line
        self.assertEqual(sp.restarts, 1)

    def test_no_link_no_line(self):
        import io

        sp = audio.Speaker.__new__(audio.Speaker)
        sp.rate, sp.NODE, sp.restarts = 48000, "gmod-agent-voice", 0
        sp._lock = threading.Lock()
        sp.links = type("L", (), {"link_now": lambda self, *a, **k: False, "status": {"gmod-agent-voice": 0}})()
        sp.proc = type("P", (), {"stdin": io.BytesIO(), "poll": lambda self: None})()
        events = []
        with self.assertRaisesRegex(RuntimeError, "isn't connected"):
            sp.play(np.ones(4800, np.float32) * 0.1, 48000, lambda: events.append("down"), lambda: events.append("up"))
        self.assertEqual(events, ["down", "up"])
        self.assertEqual(sp.proc.stdin.getvalue(), b"")


class EchoCancellerTest(unittest.TestCase):
    """Windows loopback: our own voice comes back in the capture; other players must not vanish."""

    @staticmethod
    def speechlike(seconds, seed):
        rng = np.random.default_rng(seed)
        n = int(48000 * seconds)
        x = np.convolve(rng.normal(0, 1, n), np.hanning(24) / 6, mode="same")   # coloured noise
        env = np.repeat(rng.random(n // 4800 + 1) > 0.3, 4800)[:n]             # words and gaps
        return (0.2 * x * np.convolve(env, np.hanning(960) / 480, mode="same")).astype(np.float64)

    def run_line(self, ec, ours, other, delay):
        from gmod_agent.audio import HOP

        n = len(ours) + 48000   # with the echo tail
        echo = np.zeros((n, 2))
        echo[delay:delay + len(ours)] = np.outer(ours, [0.8, 0.6])
        oth = np.zeros((n, 2))
        if other is not None:
            oth[: len(other)] = np.outer(other[: n], [0.5, 0.5])
        d = echo + oth
        ec.start(ours)
        out = np.zeros_like(d)
        for k in range(0, n - HOP + 1, HOP):
            out[k:k + HOP] = ec.process(d[k:k + HOP].astype(np.float32))
        return out, echo, oth

    def test_cancels_our_voice_and_keeps_other_players(self):
        from gmod_agent.audio_win import EchoCanceller

        ec = EchoCanceller()
        ours = self.speechlike(2.5, 1)
        out, echo, _ = self.run_line(ec, ours, None, 3000)        # the first line teaches it the path
        self.assertTrue(ec.trained)
        self.assertEqual(ec.delay, 3000)
        out, echo, oth = self.run_line(ec, self.speechlike(2.5, 2), self.speechlike(3, 3)[48000:], 3400)
        self.assertEqual(ec.delay, 3400)                          # each line's delay is measured
        late = slice(48000, 48000 * 2)                            # after the delay check
        left = np.sum((out[late] - oth[late]) ** 2) / np.sum(echo[late] ** 2)
        self.assertLess(10 * np.log10(left), -25)                 # our voice is gone...
        kept = np.sum(out[late] * oth[late]) / np.sum(oth[late] ** 2)
        self.assertGreater(kept, 0.9)                             # ...the other player is not
        self.assertFalse(ec.active)                               # done after the echo tail

    def test_silent_line_passes_everything(self):
        from gmod_agent.audio_win import EchoCanceller

        ec = EchoCanceller()
        other = self.speechlike(1, 4)
        out, _, oth = self.run_line(ec, np.zeros(48000), other, 3000)
        self.assertTrue(np.allclose(out[:48000], oth[:48000], atol=1e-6))


class CapturePortalTest(unittest.TestCase):
    def test_portal_request_times_out(self):
        try:
            from gi.repository import GLib

            from gmod_agent.capture import PortalError, _Portal
        except (ImportError, ValueError) as exc:
            self.skipTest(f"PyGObject unavailable: {exc}")

        class Bus:
            def get_unique_name(self):
                return ":1.42"

            def signal_subscribe(self, *a):
                return 1

            def signal_unsubscribe(self, sub):
                pass

            def call_sync(self, *a):
                pass   # the request is made; the portal never answers

        portal = _Portal(Bus(), GLib.MainContext.new())
        t0 = time.monotonic()
        with self.assertRaisesRegex(PortalError, "timed out"):
            portal.request("SelectSources", lambda t: None, timeout=0.3)
        self.assertLess(time.monotonic() - t0, 2)


class WebHelpersTest(unittest.TestCase):
    def test_sound_colours_and_event_merging(self):
        import json
        import re
        import shutil
        import subprocess
        from pathlib import Path

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        src = (Path(__file__).resolve().parent.parent / "gmod_agent/web/app.js").read_text()
        helpers = re.search(r"// pure helpers.*?\n(.*?)// end of pure helpers", src, re.S)[1]
        script = helpers + """
const ev = (a, b) => Array.from({length: b - a + 1}, (_, i) => ({id: a + i}));
let r = mergeEvents([], ev(1, 5), 0);
r = mergeEvents(r.events, ev(1, 7), r.lastId);            // reconnect: the server sends 1..7 again
const afterReconnect = r.events.map(e => e.id);
r = mergeEvents(r.events, ev(1, 2), r.lastId);            // ids went backwards: the server restarted
console.log(JSON.stringify({
  colours: ["gunshot: Deagle + footsteps", "footsteps + gunshot", "footsteps", "speech", "door", null]
    .map(l => soundColor(l, "x")),
  afterReconnect, afterRestart: r.events.map(e => e.id), lastId: r.lastId,
}));"""
        res = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(res["colours"], ["var(--danger)", "var(--danger)", "var(--warning)", "var(--success)", "x", "x"])
        self.assertEqual(res["afterReconnect"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(res["afterRestart"], [1, 2])
        self.assertEqual(res["lastId"], 2)
        self.assertIn('"callout"', src.split("// pure helpers")[0])   # callouts have a kind of their own


class CalibrateTest(unittest.TestCase):
    def test_fov_check_on_a_second_run(self):
        """The game's true degrees per count are 0.9x the config's. The first run saved
        yaw_scale 0.95; the second must measure the rest and still report an exact FOV."""
        from unittest import mock

        true_scale = 0.9         # the right yaw_scale: the game turns nominal / 0.9 per count
        nominal = 0.022
        view = [0.0, 0.0]        # yaw, pitch
        saved = {}

        class Inp:
            yaw_per_count = nominal / 0.95       # the first run's calibration applied
            pitch_per_count = nominal

            def level(self):
                pass

            def turn(self, yaw, pitch, duration=0.0):
                view[0] += yaw / self.yaw_per_count * nominal / true_scale   # what the game does
                view[1] += pitch

        g = type("G", (), {})()
        g.input, g.fov, g.act_lock = Inp(), 90.0, threading.Lock()
        g.check_input = lambda: None
        g.apply_calibration = lambda cal: None
        g.capture = type("C", (), {"width": 1600, "height": 900, "frame": lambda self, **k: tuple(view)})()
        from gmod_agent.view import Projection

        focal = Projection(90.0, calibrate.WORK_W, round(900 * calibrate.WORK_W / 1600)).focal

        def phase(a, b):   # image shift of a pure turn, as phase correlation would find it
            dx = -focal * math.tan(math.radians((b[0] - a[0] + 180) % 360 - 180))
            dy = focal * math.tan(math.radians(b[1] - a[1]))
            return dx, dy, 50.0

        with mock.patch.object(calibrate, "_gray", lambda f: f), \
                mock.patch.object(calibrate, "phase_shift", phase), \
                mock.patch.object(calibrate, "load", lambda: {"yaw_scale": 0.95}), \
                mock.patch.object(calibrate, "save", saved.update), \
                mock.patch.object(calibrate.time, "sleep", lambda s: None):
            res = calibrate.run(g, lambda line: None)
        self.assertAlmostEqual(saved["yaw_scale"], true_scale, places=3)
        self.assertAlmostEqual(res["fov_check"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
