"""The console log (-condebug): lines it understands, the getpos bind, and how it feeds the game."""

import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

from gmod_agent import conlog


def fake_game(name="Sonnet", game_dir=None):
    events = []
    g = types.SimpleNamespace(cfg=types.SimpleNamespace(player_name=name, game_dir=game_dir), turn_log=[],
                              events=types.SimpleNamespace(add=lambda kind, text, **d: events.append((kind, text))))
    return g, events


class ConsoleLinesTest(unittest.TestCase):
    def test_lines_become_map_role_round_position_and_events(self):
        g, events = fake_game()
        c = conlog.ConsoleLog(g)
        for line in ["[LibK] Loading SHARED file: sh_util.lua",      # a map loads: no position yet, so no chat
                     "Map: ttt_lidl", "You are: TRAITOR", "Round state: 3",
                     "setpos 936.091003 -630.585999 65.000000;setang 0.000000 90.000000 0.000000",
                     "Host_WriteConfiguration: Wrote cfg/config.cfg", "(TEAM) Bob: kos mike",
                     "*DEAD* Ann: lol", "(LAST WORDS) Mike: its bob--",
                     "TTT:   Cid found the body of Mike. They were Innocent.", "Sonnet: hi all"]:
            c._line(line)
        self.assertEqual((c.map_name, c.role, c.round_state), ("ttt_lidl", "traitor", 3))
        self.assertEqual((c.pos, c.ang), ((936.091003, -630.585999, 65.0), (0.0, 90.0)))
        chats = [t for k, t in events if k == "chat"]
        self.assertIn("(TEAM) Bob: kos mike", chats)
        self.assertIn("*DEAD* Ann: lol", chats)
        self.assertIn("(LAST WORDS) Mike: its bob--", chats)
        self.assertFalse(any("Host_" in t or "hi all" in t or "LibK" in t for t in chats))   # noise, our own line
        self.assertIn(("game", "Cid found the body of Mike. They were Innocent."), events)

    def test_name_changes_and_departures_are_announced(self):
        g, _ = fake_game()
        c = conlog.ConsoleLog(g)
        told = []
        c.listeners.append(lambda kind, data: told.append((kind, data)))
        c._line("Player Bob changed name to Rob the 2nd")
        c._line("Player Ann left the game (Disconnect by user.)")
        self.assertEqual(told, [("renamed", ("Bob", "Rob the 2nd")), ("left", "Ann")])

    def test_console_feeds_the_map_and_the_exact_position(self):
        from test_core import make_game

        g = make_game()
        loaded = []
        g.maps = types.SimpleNamespace(set_name=loaded.append, nav=None, text=lambda: "")
        fed = []
        g.pose = types.SimpleNamespace(feed=lambda *a: fed.append(a))
        g._on_console("map", "ttt_lidl")
        g._on_console("setpos", (936.0, -630.5, 65.0, 0.0, 90.0))
        self.assertEqual(loaded, ["ttt_lidl"])
        self.assertEqual(fed[0][0], (936.0, -630.5, 65.0))
        self.assertEqual(fed[0][1:3], (0.0, 90.0))


class BindTest(unittest.TestCase):
    def test_getpos_goes_on_scroll_lock_and_replaces_the_old_binds(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "cfg"
            cfg.mkdir()
            (cfg / "gmod-agent.cfg").write_text('bind "F9" "getpos"\n')
            (cfg / "autoexec.cfg").write_text("bind x +voicerecord\n")
            g, _ = fake_game(game_dir=Path(d))
            conlog.ConsoleLog(g).ensure_bind()
            own = (cfg / "gmod-agent.cfg").read_text()
            self.assertIn('bind "SCROLLLOCK" "getpos"', own)
            self.assertIn('unbind "F9"\nunbind "KP_INS"', own)
            self.assertTrue((cfg / "autoexec.cfg").read_text().endswith("exec gmod-agent\n"))
            conlog.ConsoleLog(g).ensure_bind()        # again: nothing doubled
            self.assertEqual((cfg / "autoexec.cfg").read_text().count("exec gmod-agent"), 1)


@unittest.skipUnless(sys.platform.startswith("linux"), "the evdev input backend is Linux-only")
class BareTapTest(unittest.TestCase):
    def test_getpos_key_is_never_tapped_with_a_modifier_down(self):
        from evdev import ecodes as e

        from gmod_agent.inputdev import VirtualInput

        vi = VirtualInput.__new__(VirtualInput)
        vi._lock = threading.RLock()
        vi.held, vi.protected = set(), set()
        pressed, user = [], [False]
        vi.press = lambda c, protected=False: pressed.append(c)
        vi.release = lambda c, protected=False: None
        vi._user_modifier = lambda: user[0]
        vi.held.add(e.KEY_LEFTCTRL)                     # crouching
        self.assertFalse(vi.tap_alone(e.KEY_KP0, 0))
        vi.held.clear()
        user[0] = True                                  # the person playing holds Shift: it would paste
        self.assertFalse(vi.tap_alone(e.KEY_KP0, 0))
        self.assertEqual(pressed, [])
        user[0] = False
        self.assertTrue(vi.tap_alone(e.KEY_KP0, 0))
        self.assertEqual(pressed, [e.KEY_KP0])
        vi.held.add(e.KEY_LEFTCTRL)                     # our own crouch doesn't stop a key nothing combines with
        self.assertTrue(vi.tap_alone(e.KEY_SCROLLLOCK, 0, ours=False))
        user[0] = True
        self.assertFalse(vi.tap_alone(e.KEY_SCROLLLOCK, 0, ours=False))

    def test_a_modifier_on_a_real_keyboard_is_seen(self):
        from evdev import ecodes as e

        from gmod_agent import inputdev

        vi = inputdev.VirtualInput.__new__(inputdev.VirtualInput)
        vi.name, vi._keyboards, vi._keyboards_t = "gmod-agent", [], -1e9
        down = []

        class Dev:
            def __init__(self, path):
                self.name = {"kbd": "Real keyboard", "ours": "gmod-agent keyboard", "mouse": "Mouse"}[path]

            def capabilities(self):
                return {e.EV_KEY: [e.BTN_LEFT] if self.name == "Mouse" else [e.KEY_LEFTSHIFT, e.KEY_A]}

            def active_keys(self):
                return down if self.name == "Real keyboard" else [e.KEY_LEFTSHIFT]

            def close(self):
                pass

        saved = inputdev.evdev.list_devices, inputdev.evdev.InputDevice
        inputdev.evdev.list_devices, inputdev.evdev.InputDevice = lambda: ["kbd", "ours", "mouse"], Dev
        try:
            self.assertFalse(vi._user_modifier())       # our own device and the mouse don't count
            down.append(e.KEY_LEFTSHIFT)
            self.assertTrue(vi._user_modifier())
        finally:
            inputdev.evdev.list_devices, inputdev.evdev.InputDevice = saved


class LastMapLineTest(unittest.TestCase):
    def test_finds_the_map_line_far_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "console.log"
            p.write_bytes(b"Map: ttt_old\nstuff\nMap: ttt_traitor_town\n" + b"setpos 1 2 3;setang 0 0 0\n" * 120000)
            c = conlog.ConsoleLog.__new__(conlog.ConsoleLog)
            c.path = p
            self.assertEqual(c._last_map_line(), "ttt_traitor_town")
            p.write_bytes(b"nothing here\n" * 10)
            self.assertIsNone(c._last_map_line())
