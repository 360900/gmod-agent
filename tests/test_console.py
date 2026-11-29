"""The console log (-condebug) and the round's evidence, and how they feed the brain."""

import types


from gmod_agent import conlog
from gmod_agent.evidence import Evidence


def fake_game(name="Sonnet"):
    events = []
    g = types.SimpleNamespace(cfg=types.SimpleNamespace(player_name=name, game_dir=None), turn_log=[],
                              events=types.SimpleNamespace(add=lambda kind, text, **d: events.append((kind, text))))
    g.evidence = Evidence(g)
    return g, events


def _test_last_words_kos_starts_a_hunt_until_proven_innocent():
    g, events = fake_game()
    ev = g.evidence
    ev.set_role("innocent")
    for n in ("Bobby_123", "Mike"):
        ev.see_player(n)
    ev.last_words("Mike", "kos bobby--")
    assert [k.target for k in ev.hunts()] == ["Bobby_123"]
    assert any("LAST WORDS KOS" in t for _, t in events)
    ev.mark("innocent", "bobby", "passed the tester")
    assert ev.hunts() == []


def _test_last_words_never_hunt_as_traitor_and_dead_targets_drop():
    g, _ = fake_game()
    ev = g.evidence
    ev.set_role("traitor")
    ev.see_player("Bob")
    ev.last_words("Ann", "kos bob")
    assert ev.hunts() == []
    ev.set_role("innocent")
    assert [k.target for k in ev.hunts()] == ["Bob"]
    ev.body_found("Cid", "Bob", "traitor")
    assert ev.hunts() == []


def _test_kos_name_extraction():
    g, _ = fake_game()
    ev = g.evidence
    for n in ("Bobby_123", "Dana", "Mike"):
        ev.see_player(n)
    assert ev._targets("KOS on Mike he killed me") == ["Mike"]
    assert ev._targets("bobby killed me") == ["Bobby_123"]
    assert ev._targets("one traitor left") == []
    assert ev._targets("kos stranger") == ["stranger"]


def _test_console_lines():
    g, events = fake_game()
    c = conlog.ConsoleLog.__new__(conlog.ConsoleLog)
    c.__init__(g)
    for line in ["Map: ttt_lidl", "You are: TRAITOR", "Round state: 3",
                 "setpos 936.091003 -630.585999 65.000000;setang 0.000000 90.000000 0.000000",
                 "Host_WriteConfiguration: Wrote cfg/config.cfg", "(TEAM) Bob: kos mike",
                 "*DEAD* Ann: lol", "(LAST WORDS) Mike: its bob--",
                 "TTT:   Cid found the body of Mike. They were Innocent."]:
        c._line(line)
    assert c.map_name == "ttt_lidl" and c.role == "traitor" and c.round_state == 3
    assert c.pos == (936.091003, -630.585999, 65.0) and c.ang == (0.0, 90.0)
    chats = [t for k, t in events if k == "chat"]
    assert "(TEAM) Bob: kos mike" in chats and "*DEAD* Ann: lol" in chats
    assert not any("Host_" in t for t in chats)
    assert g.evidence.round.dead.get("Mike") == "innocent"




def _test_hunt_only_fires_at_the_named_player():
    """A last-words KOS lets the pilot shoot only that player: the trigger guard reads the name."""
    import time

    from test_core import make_game

    from gmod_agent.brain import Ctx, P, T, fire_guard

    g = make_game()
    g.set_orders("stay with the group")             # duo: nobody named in the orders
    g.evidence.set_role("innocent")
    g.evidence.see_player("Bobby_123")
    g.evidence.last_words("Mike", "kos bobby")
    assert g.may_shoot() is None and g.shoot_only() == ["Bobby_123"]
    w = g.world
    e = w.add("player", (100.0, 0.0, 0.0))
    now = time.monotonic()
    w.crosshair, w.crosshair_t = e.id, now
    it = g.brain.add("fire", T.TRIGGER, P.COMBAT, "model", {"entity": e.id})
    ctx = Ctx(now, g, None, None, w)
    w.crosshair_name = "Dana"
    assert "isn't who the last words named" in fire_guard(ctx, it)
    w.crosshair_name = "Bobby_123"
    assert fire_guard(ctx, it) is None
    shoot = g.brain.add("fire", T.TRIGGER, P.MODEL, "model")
    assert "may be shot" in fire_guard(ctx, shoot)   # no spraying at whoever is in front


def _test_console_feeds_the_map_and_the_exact_position():
    from test_core import make_game

    g = make_game()
    loaded = []
    g.maps = types.SimpleNamespace(set_name=loaded.append, nav=None, text=lambda: "")
    fed = []
    g.pose = types.SimpleNamespace(feed=lambda *a: fed.append(a))
    g._on_console("map", "ttt_lidl")
    g._on_console("setpos", (936.0, -630.5, 65.0, 0.0, 90.0))
    assert loaded == ["ttt_lidl"]
    assert fed and fed[0][0] == (936.0, -630.5, 65.0) and fed[0][1:3] == (0.0, 90.0)



def _test_map_commands_without_a_map_say_why():
    from test_core import make_game

    g = make_game()
    g.maps = types.SimpleNamespace(nav=None, text=lambda: "identifying the map")
    for cmd in ("where", "mark armory", "ladder"):
        out, _ = g.run_commands(cmd)
        assert "needs the exact position and a known map" in out[0], out


def _test_where_and_mark_on_a_map():
    from test_core import make_game

    from gmod_agent.pose import Pose

    g = make_game()
    marks = []
    nav = types.SimpleNamespace(region_label=lambda p: "C4", ladders=lambda: [])
    g.maps = types.SimpleNamespace(nav=nav, name="ttt_test", text=lambda: "map ttt_test",
                                   remember_place=lambda n, p: marks.append(n))
    pose = Pose(0.0, (10.0, 20.0, 64.0), 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), False)
    g.pose = types.SimpleNamespace(current=lambda max_age=0.5: pose)
    out, _ = g.run_commands("mark armory; where")
    assert "marked" in out[0] and marks == ["armory"], out
    assert "ttt_test" in out[1] and "armory" in out[1], out


import unittest  # noqa: E402


class ConsoleTest(unittest.TestCase):
    """The functions above, run by unittest (the project's runner)."""


for _name, _fn in list(globals().items()):
    if _name.startswith("_test_") and callable(_fn):
        setattr(ConsoleTest, _name[1:], lambda self, f=_fn: f())



class WaitForAnyTest(unittest.TestCase):
    def test_any_wakes_on_whatever_may_need_a_new_decision(self):
        from gmod_agent.server import wait_kinds

        kinds, label = wait_kinds("any")
        self.assertIsNone(label)                       # not a sound regex matching "any"
        self.assertTrue({"intent", "note", "hit", "heard", "instinct", "sound"} <= kinds)
        self.assertIn("scout", kinds)                    # the scout prompts whoever drives the body...
        self.assertNotIn("scout", wait_kinds("any", "strategist")[0])   # ...not the planner
        self.assertEqual(wait_kinds("voice"), ({"heard", "callout"}, None))
        self.assertEqual(wait_kinds("gun|explosion"), ({"sound"}, "gun|explosion"))


class BareTapTest(unittest.TestCase):
    def test_f9_is_never_tapped_with_a_modifier_down(self):
        from evdev import ecodes as e

        from gmod_agent.inputdev import VirtualInput

        vi = VirtualInput.__new__(VirtualInput)
        import threading

        vi._lock = threading.RLock()
        vi.held, vi.protected = set(), set()
        pressed = []
        vi.press = lambda c, protected=False: pressed.append(c)
        vi.release = lambda c, protected=False: None
        vi.held.add(e.KEY_LEFTCTRL)                     # crouching
        self.assertFalse(vi.tap_alone(e.KEY_F9, 0))     # Ctrl+F9 would open KDE's window overview
        self.assertEqual(pressed, [])
        vi.held.clear()
        self.assertTrue(vi.tap_alone(e.KEY_F9, 0))
        self.assertEqual(pressed, [e.KEY_F9])


class LastMapLineTest(unittest.TestCase):
    def test_finds_the_map_line_far_back(self):
        import tempfile
        from pathlib import Path

        from gmod_agent import conlog

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "console.log"
            p.write_bytes(b"Map: ttt_old\nstuff\nMap: ttt_traitor_town\n" + b"setpos 1 2 3;setang 0 0 0\n" * 120000)
            c = conlog.ConsoleLog.__new__(conlog.ConsoleLog)
            c.path = p
            self.assertEqual(c._last_map_line(), "ttt_traitor_town")
            p.write_bytes(b"nothing here\n" * 10)
            self.assertIsNone(c._last_map_line())
