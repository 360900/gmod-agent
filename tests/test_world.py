"""Console log parsing, round evidence, and the walk graph."""

import types

import numpy as np

from gmod_agent import conlog, navmap
from gmod_agent.evidence import Evidence


def fake_game(name="Sonnet"):
    events = []
    g = types.SimpleNamespace(cfg=types.SimpleNamespace(player_name=name, game_dir=None), turn_log=[],
                              events=types.SimpleNamespace(add=lambda kind, text, **d: events.append((kind, text))))
    g.evidence = Evidence(g)
    return g, events


def test_last_words_kos_starts_a_hunt_until_proven_innocent():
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


def test_last_words_never_hunt_as_traitor_and_dead_targets_drop():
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


def test_kos_name_extraction():
    g, _ = fake_game()
    ev = g.evidence
    for n in ("Bobby_123", "Dana", "Mike"):
        ev.see_player(n)
    assert ev._targets("KOS on Mike he killed me") == ["Mike"]
    assert ev._targets("bobby killed me") == ["Bobby_123"]
    assert ev._targets("one traitor left") == []
    assert ev._targets("kos stranger") == ["stranger"]


def test_console_lines():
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


def test_raster_handles_polygons_starting_collinear():
    # the first three corners lie on one line (Source faces often do)
    poly = np.array([[0, 0, 0], [32, 0, 0], [64, 0, 0], [64, 64, 0], [0, 64, 0]], float)
    cells = navmap._raster_polys([poly], np.array([0.0, 0.0]))
    assert len(cells) == 16


def test_route_on_a_small_graph():
    # a 6x1 corridor with a ledge (jump) in the middle
    pos = np.array([[8 + 16 * i, 8, 0 if i < 3 else 40] for i in range(6)], np.float32)
    edges = []
    for i in range(5):
        kind = navmap.JUMP if i == 2 else navmap.WALK
        edges += [(i, i + 1, kind), (i + 1, i, navmap.DROPDOWN if i == 2 else navmap.WALK)]
    nav = navmap.NavMap("t", pos, np.zeros(6, bool), np.array(edges, np.int32), [], [], np.array([0.0, 0.0]), (6, 1))
    path = nav.route(0, 5)
    assert path == [0, 1, 2, 3, 4, 5]
    kinds = [w.kind for w in nav.waypoints(path)]
    assert navmap.JUMP in kinds
    assert nav.nearest(90, 8, 40) == 5
