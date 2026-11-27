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
        self.turns = []
        self.taps = []
        self.held = set()

    def turn(self, yaw, pitch=0.0, duration=0.0):
        target = max(-89.0, min(89.0, self.pitch + pitch))
        applied = target - self.pitch
        self.pitch = target
        self.turns.append((yaw, applied))
        return yaw, applied

    def tap(self, code, hold=0.03):
        self.taps.append(code)

    def press(self, code):
        self.held.add(code)

    def release(self, code):
        self.held.discard(code)

    def release_all(self):
        self.held.clear()

    def scroll(self, n):
        pass

    def code(self, name):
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
    from gmod_agent.focus import FocusGuard
    to_desktop = FocusGuard.to_desktop


class FakeCapture:
    width, height = 2560, 1440

    def frame(self, after=None, timeout=1.0):
        return Image.new("RGB", (2560, 1440), (90, 90, 90))


def make_game():
    g = Game(Config())
    g.fov = 100
    g.input = FakeInput()
    g.focus = FakeFocus()
    g.capture = FakeCapture()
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
        g.run_commands("click 512 288")
        nx, ny, _ = g.input.clicked
        self.assertAlmostEqual(nx * 2560, 68 + 1280, places=6)
        self.assertAlmostEqual(ny * 1440, 720, places=6)
        g.run_commands("move 0 0")
        self.assertAlmostEqual(g.input.pointed[0] * 2560, 68, places=6)
        lines, _ = g.run_commands("click 5000 10")
        self.assertIn("outside", lines[0])

    def test_errors_stop_the_batch(self):
        g = make_game()
        lines, _ = g.run_commands("tap nosuchkey; aim 10")
        self.assertIn("error", lines[0])
        self.assertEqual(g.input.turns, [])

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


class KeymapTest(unittest.TestCase):
    def test_layouts(self):
        from evdev import ecodes as e

        from gmod_agent import keymap
        de = keymap.build("de")
        self.assertEqual(de["z"], (e.KEY_Y, ()))
        self.assertEqual(de["@"], (e.KEY_Q, ("altgr",)))
        fr = keymap.build("fr")
        self.assertEqual(fr["a"], (e.KEY_Q, ()))
        self.assertEqual(keymap.build("us")["?"], (e.KEY_SLASH, ("shift",)))


class SpeechTextTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(number_words(42), "forty two")
        self.assertEqual(number_words(1300), "one thousand three hundred")
        self.assertEqual(number_words(0), "zero")


if __name__ == "__main__":
    unittest.main()
