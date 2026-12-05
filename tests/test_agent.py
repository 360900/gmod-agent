"""The actor (small model), the executor (its answers as the body's action) and the planner."""

import io
import json
import time
import types
import unittest

from PIL import Image
from test_brain import H, W, World
from test_core import make_game, run_brain

from gmod_agent import actor as actor_mod
from gmod_agent import executor as executor_mod
from gmod_agent import game as game_mod
from gmod_agent import planner as planner_mod
from gmod_agent import view
from gmod_agent.brain import P, T
from gmod_agent.worldmodel import Entity


def answer(**kw):
    a = {"see": "x", "go": "stay", "look": "keep", "point": "-", "shoot": "-", "key": "-"}
    a.update(kw)
    return a


class ActorTest(unittest.TestCase):
    def people(self, g, boxes: dict, now):
        for pid, box in boxes.items():
            e = g.world.entities.setdefault(pid, Entity(pid, None, now))
            e.box, e.box_t, e.seen = box, now, now

    def test_marks_number_the_people_of_this_frame(self):
        g = make_game()
        now = time.monotonic()
        self.people(g, {"p7": (1400, 300, 1500, 700), "p2": (200, 300, 300, 700), "p9": (900, 1100, 1300, 1250),
                        "p4": (600, 300, 700, 700)}, now)
        self.people(g, {"p1": (10, 10, 50, 90)}, now - 5)             # not on this frame
        marks = g.actor._marks(Image.new("RGB", (2560, 1440)), now)
        self.assertEqual([(lab, e.id) for lab, e, _ in marks],          # left to right
                         [("1", "p2"), ("2", "p4"), ("3", "p9"), ("4", "p7")])

    def test_a_person_keeps_their_number(self):
        g = make_game()
        now = time.monotonic()
        frame = Image.new("RGB", (2560, 1440))
        self.people(g, {"p2": (200, 300, 300, 700), "p4": (600, 300, 700, 700)}, now)
        g.actor._marks(frame, now)
        # they cross, and someone new walks in on the far left
        self.people(g, {"p2": (900, 300, 1000, 700), "p4": (500, 300, 600, 700), "p8": (50, 300, 150, 700)}, now + 1)
        marks = g.actor._marks(frame, now + 1)
        self.assertEqual({lab: e.id for lab, e, _ in marks}, {"1": "p2", "2": "p4", "3": "p8"})
        del g.world.entities["p2"]                                      # forgotten: the number is free again
        self.people(g, {"p9": (50, 300, 150, 700)}, now + 2)
        self.assertEqual([(lab, e.id) for lab, e, _ in g.actor._marks(frame, now + 2)], [("1", "p9")])
        for k in range(10, 22):                                         # a crowd: nine numbers, the oldest absent ones go
            self.people(g, {f"p{k}": (k * 100, 300, k * 100 + 80, 700)}, now + 3)
        labels = [lab for lab, _, _ in g.actor._marks(frame, now + 3)]
        self.assertEqual((len(labels), len(set(labels))), (9, 9))

    def test_marks_carry_the_names_the_eyes_have_read(self):
        g = make_game()
        now = time.monotonic()
        self.people(g, {"p2": (200, 300, 300, 700), "p4": (600, 300, 700, 700), "p9": (900, 1100, 1300, 1250)}, now)
        g.world.entities["p2"].name = "Bob"
        g.world.note("p2", "shot at me")
        marks = g.actor._marks(Image.new("RGB", (2560, 1440)), now)
        self.assertIn("MARKED: 1 = Bob (shot at me); 2 = name not read; 3 = name not read", g.actor._context(marks))

    def test_server_starts_with_draft_heads_and_without_them_if_the_model_has_none(self):
        import tempfile

        a = make_game().actor
        started = []

        class Proc:
            def __init__(self, cmd, **kw):
                started.append(cmd)

            def poll(self):
                return 1 if "draft-mtp" in started[-1] and len(started) == 1 else None    # the first one exits

        m = actor_mod
        saved = m.subprocess.Popen, m.shutil.which, m._port_open, m.data_dir
        with tempfile.TemporaryDirectory() as tmp:
            m.subprocess.Popen, m._port_open, m.data_dir = Proc, lambda url: False, lambda: actor_mod.Path(tmp)
            m.shutil.which = lambda name: "/usr/bin/llama" if name == "llama" else None
            a._ready = lambda: True
            try:
                self.assertTrue(a._ensure_server())
            finally:
                m.subprocess.Popen, m.shutil.which, m._port_open, m.data_dir = saved
        self.assertEqual(started[0][:2], ["/usr/bin/llama", "serve"])
        self.assertEqual(started[0][-2:], ["--spec-type", "draft-mtp"])
        self.assertEqual(started[1], started[0][:-2])
        self.assertEqual(started[1][started[1].index("-np") + 1], "1")

    def test_every_look_is_recorded_with_its_frame_and_old_runs_go(self):
        import tempfile

        a = make_game().actor
        saved = actor_mod.FRAMES_KEPT
        actor_mod.FRAMES_KEPT = 2
        with tempfile.TemporaryDirectory() as tmp:
            d = actor_mod.Path(tmp)
            for run in ("20260101-000000", "20260102-000000", "20260103-000000", "20260104-000000"):
                (d / run).mkdir()
            try:
                a._open(d)
                for a.looks in (1, 2, 3):
                    a._record(b"jpeg", "GOAL: x", answer(shoot="1" if a.looks == 3 else "-"), {"1": "p3"}, ["1"])
            finally:
                actor_mod.FRAMES_KEPT = saved
                a._log.close()
            self.assertEqual(sorted(x.name for x in a._frames.iterdir()), ["000002.jpg", "000003.jpg"])   # a ring
            self.assertEqual(len(list((d / "shots").iterdir())), 1)
            runs = sorted(x.name for x in d.iterdir() if x.is_dir() and x.name != "shots")
            self.assertEqual(runs[:2], ["20260103-000000", "20260104-000000"])                              # two older runs kept
            rows = [json.loads(line) for line in open(d / (a._frames.name + ".jsonl"))]
            self.assertEqual([(r["frame"], r["answer"]["shoot"], r["context"]) for r in rows][-1], ("000003.jpg", "1", "GOAL: x"))

    def test_schema_offers_only_marks_on_the_screen(self):
        s = actor_mod.schema(["1", "3"], ["4"])["properties"]
        self.assertEqual(s["shoot"]["enum"], ["-", "1", "3"])       # nobody is shot from memory
        self.assertIn("4", s["go"]["enum"])                         # but walked back to
        self.assertIn("4", s["look"]["enum"])
        self.assertIn("1", s["go"]["enum"])
        self.assertIn("behind", s["look"]["enum"])
        self.assertNotIn("2", s["look"]["enum"])
        for raw in ("forward", "back", "left", "right"):
            self.assertNotIn(raw, s["go"]["enum"])               # only observed targets, never bare walking

    def test_a_marked_thing_with_no_player_name_is_called_scenery(self):
        g = make_game()
        e = Entity("p71", (0.0, 0.0, 0.0), time.monotonic(), box=(0.0, 0.0, 9.0, 9.0), box_t=time.monotonic())
        g.world.entities[e.id] = e
        g.world.crosshair, g.world.crosshair_t, g.world.name_shown = e.id, time.monotonic(), False
        g.actor.numbers[e.id] = 1
        ctx = g.actor._context([("1", e, e.box)])
        self.assertIn("THE CROSSHAIR IS ON 1, AND THE GAME SHOWS NO PLAYER NAME: 1 is scenery, not a player", ctx)
        g.world.name_shown = True
        self.assertNotIn("is scenery", g.actor._context([("1", e, e.box)]))

    def test_a_sustained_nameless_target_leaves_the_player_model_and_cancels_its_lock(self):
        from gmod_agent.brain import P, T

        g = make_game()
        box = (1200.0, 600.0, 1400.0, 1300.0, 0.9)
        g.world.observe_people([box], time.monotonic(), (W, H))
        e = g.world.under_crosshair()
        e.no_name_since = time.monotonic() - 1.0
        it = g.brain.add("look", T.GAZE, P.MODEL, "actor", {"entity": e.id})
        g.world.observe_people([box], time.monotonic(), (W, H))
        self.assertTrue(e.scenery)
        self.assertFalse(it.live)
        self.assertNotIn(e, g.world.players())
        g.actor.numbers[e.id] = 1
        self.assertEqual(g.actor._marks(Image.new("RGB", (W, H)), e.box_t), [])

    def test_context_carries_goal_state_hurt_sounds_and_blocked_legs(self):
        g = make_game()
        g.actor.set_goal("Stay with Bob in the red shirt.")
        g.body.hud.hp, g.body.hud.ammo = 54, 0.5
        g.body.last_hit, g.body.last_damage, g.body.last_hurt_kind = time.monotonic(), 46, "shot"
        g.events.add("sound", "gunshot: Deagle", label="gunshot: Deagle + ambience", bearing=70.0, level_db=-12.0)
        g.events.add("sound", "hum", label="ambience", bearing=0.0, level_db=-12.0)      # loud, and says nothing
        g.note_blocked("walking but not moving: something is in the way")
        ctx = g.actor._context([("1", Entity("p1", None, 0.0), (0, 0, 9, 9))])
        self.assertIn("GOAL: Stay with Bob in the red shirt.", ctx)
        self.assertIn("alive, health 54, gun in hand, clip 50%", ctx)
        self.assertTrue(ctx.endswith("YOU ARE BEING HURT by a gunshot: lost 46 health just now. "
                                     "SHOOT BACK NOW at the person who is aiming at you: shoot = 1."))   # the last word
        self.assertIn("HEARD: gunshot: Deagle 70° right (or behind)\n", ctx)
        self.assertIn("BLOCKED: walking but not moving", ctx)
        self.assertIn("MARKED: 1", ctx)
        self.assertIn("SHOOTING: nobody.", ctx)

    def test_context_carries_what_was_just_said_and_announced(self):
        g = make_game()
        g.events.add("chat", "Dan: old news")
        g.events.items[-1].t -= 30
        g.events.add("game", "Ann found the body of Carl. They were Innocent.")
        g.events.add("heard", "he pulled a knife on me", speakers=["Bob"])
        g.events.add("sound", "footsteps", label="footsteps")
        ctx = g.actor._context([])
        self.assertIn("NEWS, oldest first:\n0 seconds ago, the game: Ann found the body of Carl. They were Innocent.\n"
                      "0 seconds ago, Bob said: he pulled a knife on me", ctx)
        self.assertNotIn("old news", ctx)

    def test_a_goal_the_planner_stopped_renewing_is_dropped(self):
        g = make_game()
        g.actor.set_goal("Shoot Bob.")
        self.assertIn("GOAL: Shoot Bob.", g.actor._context([]))
        g.actor.goal_t -= actor_mod.GOAL_S + 1
        self.assertIn("GOAL: " + actor_mod.NO_GOAL, g.actor._context([]))

    def test_dead_and_scoped_are_told_apart(self):
        g = make_game()
        g.body.hud.hp = None
        self.assertIn("scope", g.state_text())                   # the HUD is hidden, not gone
        g.body.dead = True
        self.assertIn("cannot act", g.state_text())


class ExecutorTest(World):
    def setUp(self):
        super().setUp()
        self._times = executor_mod.time, game_mod.time
        executor_mod.time = game_mod.time = types.SimpleNamespace(monotonic=self.clock.monotonic,
                                                                  sleep=self.clock.sleep, time=time.time)

    def tearDown(self):
        executor_mod.time, game_mod.time = self._times
        super().tearDown()

    def frame(self):
        return Image.new("RGB", (W, H))

    def apply(self, g, a, ids=None):
        g.executor.apply(a, ids or {}, self.frame(), self.clock.t)

    def legs(self, g):
        return g.brain.winners.get(T.LEGS)

    def test_walk_keys_last_a_moment_and_renew_with_each_answer(self):
        g = self.game()
        self.apply(g, answer(go="forward"))
        self.step(g, 0.1)
        self.assertTrue(self.held(g, "w"))
        first = self.legs(g)
        self.apply(g, answer(go="forward"))          # the same answer: the same walk, longer
        self.step(g, 1.0)
        self.assertIs(self.legs(g), first)
        self.assertTrue(self.held(g, "w"))
        self.step(g, 1.5)                            # the actor went quiet: the legs stop
        self.assertFalse(self.held(g, "w"))
        self.apply(g, answer(go="left"))
        self.step(g, 0.1)
        self.assertTrue(self.held(g, "a"))
        self.apply(g, answer(go="stay"))
        self.step(g, 0.1)
        self.assertFalse(self.held(g, "a"))

    def test_go_to_a_person_follows_them_on_a_route(self):
        g = self.game()
        self.see(g, {"p3": (0.0, 150.0, 0.0)})
        self.apply(g, answer(go="1"), {"1": "p3"})
        it = g.executor.legs[1]
        self.assertEqual((it.kind, it.target["entity"], it.args["follow"]), ("move", "p3", True))
        self.apply(g, answer(go="1"), {"1": "p3"})   # a new answer doesn't restart the route
        self.assertIs(g.executor.legs[1], it)

    def test_shot_at_one_look_that_names_the_shooter_fires(self):
        g = self.game()
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
        g.body.last_hit, g.body.last_hurt_kind, g.body.last_damage = self.clock.t, "shot", 30
        ctx = g.actor._context([("1", g.world.get("p3"), None)])
        self.assertTrue(ctx.endswith("YOU ARE BEING HURT by a gunshot: lost 30 health just now. "
                                     "SHOOT BACK NOW at the person who is aiming at you: shoot = 1."))
        two = [("1", g.world.get("p3"), None), ("4", g.world.get("p3"), None)]
        self.assertTrue(g.actor._context(two).endswith("shoot = their number (1 or 4)."))
        self.assertIn("Nobody is on the screen: the shooter is out of sight. Turn to find them", g.actor._context([]))
        self.apply(g, answer(shoot="1"), {"1": "p3"})
        self.assertIsNotNone(g.executor.fire)                        # no second look asked for
        g.body.last_hurt_kind = "fall"                               # a fall has no shooter: nothing to shoot back at
        self.assertTrue(g.actor._context(two).endswith("YOU ARE BEING HURT by a fall: lost 30 health just now."))

    def test_shooting_locks_the_eyes_and_fires_only_at_that_player(self):
        g = self.game()
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3", name="Bob")
        g.world.get("p3").name = "Bob"
        for _ in range(3):                                            # nobody is hurting it, nobody is KOS: however
            self.apply(g, answer(shoot="1"), {"1": "p3"})             # often it asks, it may not shoot him
        self.assertEqual(g.executor.gaze[1].target["entity"], "p3")   # (the eyes do go there)
        self.assertIsNone(g.executor.fire)
        g.planner._kos(["Zed"])                                       # someone else is KOS: still not him
        self.apply(g, answer(shoot="1"), {"1": "p3"})
        self.assertIsNone(g.executor.fire)
        g.planner._kos(["Zed", "bob"])                                # the planner cleared him by name
        self.assertIn("KOS (shoot on sight): Zed, not on the screen; bob = 1, on the screen",
                      g.actor._context([("1", g.world.get("p3"), None)]))
        self.apply(g, answer(shoot="1"), {"1": "p3"})
        fire = g.executor.fire[1]
        self.assertIn("SHOOTING: the player is shooting at 1 now.", g.actor._context([("1", g.world.get("p3"), None)]))
        self.assertIn("SHOOTING: the player is shooting at a person who is not on the screen now.", g.actor._context([]))
        for _ in range(8):                            # no name under the crosshair: on the planner's word alone it holds
            self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
            self.step(g, 1 / 30)
        self.assertFalse(g.brain.firing)
        self.assertIn("not the KOS name", fire.status)
        for _ in range(8):                            # the game shows his name there: the reaction delay, then the trigger
            self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3", name="Bob")
            self.step(g, 1 / 30)
        self.assertTrue(g.brain.firing)
        self.see(g, {"p3": (500.0, 0.0, 0.0), "p5": (480.0, 0.0, 0.0)}, under="p5")   # someone steps in
        self.step(g, 1 / 30)
        self.assertIn("is under the crosshair, not", fire.status)
        self.assertFalse(self.held(g, "mouse1"))
        self.apply(g, answer(), {"1": "p3"})          # one answer without "shoot" doesn't stop it...
        self.assertTrue(fire.live)
        self.step(g, 1.2)                             # ...but it runs out without a new one
        self.assertFalse(fire.live)
        told = [e.text for e in g.events.since(0) if e.kind == "action"]   # the planner answers for it in voice chat
        self.assertEqual(told[0], "started shooting at Bob")
        self.assertRegex(told[1], r"stopped shooting at Bob: the trigger was pulled for 0\.\d s and held back")

    def test_turns_and_keys(self):
        g = self.game()
        self.apply(g, answer(look="behind"))
        self.step(g, 1.0)
        self.assertAlmostEqual(sum(t[0] for t in g.input.turns), 180, delta=2)
        self.apply(g, answer(key="reload"))
        self.apply(g, answer(key="reload"))           # the same key again so soon: once
        self.step(g, 0.1)
        self.assertEqual(g.input.taps.count(g.input.code("r")), 1)
        self.apply(g, answer(key="crouch"))
        self.step(g, 0.1)
        self.assertTrue(self.held(g, "ctrl"))
        self.step(g, 1.0)
        self.assertFalse(self.held(g, "ctrl"))         # crouching lasts while answers ask for it

    def test_the_actor_cannot_take_over_a_running_defence(self):
        g = self.game()
        self.see(g, {"p3": (500.0, 0.0, 0.0), "p5": (500.0, 300.0, 0.0)}, under="p3")
        g.reflexes._fire_at(g.world.get("p3"), "shot from ahead")
        for _ in range(2):
            self.apply(g, answer(shoot="1"), {"1": "p5"})  # the model picks someone else meanwhile
        self.step(g, 1 / 30)
        self.assertIs(g.brain.winners[T.GAZE], g.reflexes.fight_look)
        self.assertIs(g.brain.winners[T.TRIGGER], g.reflexes.fight)

    def test_someone_out_of_sight_is_remembered_and_can_be_walked_back_to(self):
        g = self.game()
        now = self.clock.t
        frame = Image.new("RGB", (W, H))
        self.see(g, {"p3": (0.0, 300.0, 0.0)})                       # 300 units to our left (+y), then out of view
        g.world.entities["p3"].name = "Bob"
        g.actor._marks(frame, now)
        self.clock.t += 5
        away = g.actor._remembered(g.actor._marks(frame, self.clock.t))
        self.assertEqual([(lab, e.id) for lab, e in away], [("1", "p3")])
        real, actor_mod.time = actor_mod.time, types.SimpleNamespace(monotonic=self.clock.monotonic)
        try:
            ctx = g.actor._context([], away)
        finally:
            actor_mod.time = real
        self.assertIn("MARKED: nobody\nREMEMBERED (not on the screen now): 1 = Bob, 5 seconds ago, 8 m away to the left", ctx)
        self.apply(g, answer(go="1"), {"1": "p3"})
        it = g.executor.legs[1]
        self.assertEqual((it.kind, it.target["entity"]), ("move", "p3"))
        self.step(g, 1.5)                                            # walks there; Bob is gone
        self.assertFalse(it.live)
        self.assertIn("BLOCKED: went to where they were last seen; they're gone from there", g.blocked_text())

    def test_answers_decided_on_the_same_view_turn_once(self):
        g = self.game()
        seen = self.clock.t
        self.apply(g, answer(look="left"))
        self.clock.t += 0.001
        self.step(g, 0.35)
        g.executor.apply(answer(look="left"), {}, self.frame(), seen)   # a late answer that saw the old view
        self.step(g, 1.0)
        self.assertAlmostEqual(sum(t[0] for t in g.input.turns), -90, delta=2)
        self.apply(g, answer(look="left"))                               # one that saw the new view turns on
        self.step(g, 1.0)
        self.assertAlmostEqual(sum(t[0] for t in g.input.turns), -180, delta=2)

    def test_use_waits_until_the_eyes_are_on_what_it_is_for(self):
        g = self.game()
        e = g.input.code("e")
        self.apply(g, answer(look="right", key="use"))
        self.step(g, 0.1)
        self.assertNotIn(e, g.input.taps)                  # still turning: E would hit something else
        self.step(g, 0.8)
        self.assertEqual(g.input.taps.count(e), 1)
        self.clock.t += 2
        self.apply(g, answer(key="use"))                   # nothing new to look at: at once
        self.step(g, 0.05)
        self.assertEqual(g.input.taps.count(e), 2)

    def test_a_walk_that_does_not_move_is_said_so_and_left_to_the_actor(self):
        g = self.game()
        g.pose_tuple = lambda: ((0.0, 0.0, 64.0), (0.0, 0.0))        # the body stands where it is
        self.see(g, {"p3": (30.0, 0.0, 0.0)})                        # last seen a step away
        bob = g.world.entities["p3"]
        g.actor.numbers["p3"] = 1
        self.apply(g, answer(go="1"), {"1": "p3"})
        it = g.executor.legs[1]
        self.clock.t += 2
        self.apply(g, answer(go="1"), {"1": "p3"})                   # in sight a moment ago: standing with them
        self.assertEqual(g.executor.still_text(), "")
        self.clock.t += 2
        self.apply(g, answer(go="1"), {"1": "p3"})                   # out of sight now: the clock starts
        self.clock.t += 1
        self.apply(g, answer(go="1"), {"1": "p3"})
        ctx = g.actor._context([], [("1", bob)])
        self.assertIn("THE PLAYER STANDS WHERE 1 WAS LAST SEEN (1 seconds now) AND 1 IS NOT THERE.", ctx)
        self.assertTrue(it.live)                                     # nothing is ended for it: it decides
        self.assertEqual([lab for lab, _ in g.actor._remembered([])], ["1"])
        self.apply(g, answer(go="stay"))
        self.assertEqual(g.executor.still_text(), "")

    def test_while_a_window_is_open_the_actor_keeps_its_hands_off(self):
        g = self.game()
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
        self.apply(g, answer(go="forward", look="1"), {"1": "p3"})
        self.step(g, 0.1)
        self.assertTrue(self.held(g, "w"))
        g.focus.cursor_free = lambda: True                      # the shop opens: the planner's now
        g.executor.rest()
        self.step(g, 0.1)
        self.assertFalse(self.held(g, "w"))
        self.assertEqual([i for i in g.brain.intents.values() if i.live and i.owner == "actor"], [])
        fire = g.brain.add("fire", T.TRIGGER, P.REFLEX, "reflex", {"entity": "p3"}, {"every": 0.0, "timed": True}, ttl=1)
        self.step(g, 0.3)
        self.assertEqual(fire.state.get("acted", 0), 0)         # a click there would be no shot: not even the reflex

    def test_no_shoot_never_pulls_the_trigger(self):
        g = self.game()
        g.cfg.shoot = False
        self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
        for _ in range(3):
            self.apply(g, answer(shoot="1"), {"1": "p3"})
        self.assertIsNone(g.executor.fire)                      # the actor's shooting is off...
        self.assertEqual(g.executor.gaze[1].target["entity"], "p3")   # ...its eyes are not
        g.brain.add("fire", T.TRIGGER, P.REFLEX, "reflex", args={"every": 0.0, "timed": True}, ttl=1)
        for _ in range(6):
            self.see(g, {"p3": (500.0, 0.0, 0.0)}, under="p3")
            self.step(g, 1 / 30)
            self.assertFalse(self.held(g, "mouse1"))            # and nobody else's gets through either

    def test_nothing_reaches_the_game_while_only_watching(self):
        g = self.game()
        g.cfg.watch = True
        self.apply(g, answer(go="forward", look="left", key="jump"))
        self.step(g, 0.5)
        self.assertFalse(g.input.held)
        self.assertEqual(g.input.turns, [])
        self.assertFalse(any(i.live for i in g.brain.intents.values()))


class PlannerTest(unittest.TestCase):
    def test_input_lists_voice_with_speakers_and_what_the_actor_saw(self):
        g = make_game()
        g.cfg.player_name = "Sonnet Bot"
        g.actor.reports.extend(["Bob shoots Ann (go stay, look 1, shoot -)"] * 2)
        g.events.add("heard", "sonnet where are you", speakers=["Bob"])
        g.events.add("chat", "Ann: kos bob")
        for _ in range(3):
            g.events.add("sound", "gunshot", label="gunshot: Deagle", bearing=-40.0, level_db=-10.0)
        now = time.monotonic()
        bob = g.world.entities.setdefault("p1", Entity("p1", None, now, "Bob", box=(0, 0, 9, 9), box_t=now))
        bob.notes.append("shot at me")
        g.world.entities["p2"] = Entity("p2", None, now - 20)
        text = g.planner._input(g.events.since(0))
        self.assertIn("VOICE Bob, TO YOU: sonnet where are you", text)
        self.assertIn("chat: Ann: kos bob", text)
        self.assertEqual(text.count("Bob shoots Ann"), 1)      # repeated reports once
        self.assertIn("LOUD SOUNDS SINCE YOUR LAST TURN: gunshot: Deagle x3 (last 0s ago, 40° left (or behind))", text)
        self.assertIn("PEOPLE THE BODY HAS SEEN (newest first):\nBob: on screen now; shot at me\n"
                      "name not read: last seen 20 s ago", text)
        self.assertNotIn("THE BODY HAS NOT LEFT", text)
        g.actor.place = ((0.0, 0.0, 0.0), time.monotonic() - 14)    # it has stood there for a while
        self.assertIn("THE BODY HAS NOT LEFT ITS PLACE FOR 14 s", g.planner._input([]))

    def call(self, lines, key=None):
        """planner._call against a fake `claude`: the planner, what it started, and the answer."""
        import os

        seen = {}

        class Out(list):
            def read(self):
                return ""

        def popen(cmd, env, **kw):
            seen.update(cmd=cmd, env=env)
            stdin = types.SimpleNamespace(write=lambda s: seen.update(msg=json.loads(s)), close=lambda: None)
            return types.SimpleNamespace(stdin=stdin, stdout=Out(lines), wait=lambda: None, kill=lambda: None)

        saved, planner_mod.subprocess.Popen = planner_mod.subprocess.Popen, popen
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
        p = make_game().planner
        try:
            return p, seen, p._call(b"jpeg", "STATE: alive")
        finally:
            planner_mod.subprocess.Popen = saved
            os.environ.pop("ANTHROPIC_API_KEY", None)

    def test_call_uses_the_claude_code_login_and_reads_the_answer_off_the_stream(self):
        out = {"goal": "Find people.", "say": "", "notes": "innocent"}
        p, seen, d = self.call(['{"type": "system"}\n', "a warning in words\n",
                                json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.004,
                                            "structured_output": out}) + "\n"], key="sk-test")
        self.assertEqual(d, out)
        self.assertNotIn("ANTHROPIC_API_KEY", seen["env"])     # the subscription, not per-token billing
        self.assertIn("--json-schema", seen["cmd"])
        self.assertEqual(seen["cmd"][seen["cmd"].index("--tools") + 1], "")
        self.assertEqual(seen["msg"]["message"]["content"][0]["type"], "image")
        self.assertAlmostEqual(p.spent, 0.004)

    def test_call_through_opencode_has_no_tools_and_parses_the_json_answer(self):
        import tempfile
        from pathlib import Path

        out = {"goal": "Find people.", "say": "", "notes": "innocent", "click": "", "key": "", "kos": []}
        lines = [json.dumps({"type": "text", "part": {"id": "p1", "text": "```json\n" + json.dumps(out) + "\n```"}}),
                 json.dumps({"type": "step_finish", "part": {"reason": "stop"}})]
        seen = {}

        class Out(list):
            def read(self):
                return ""

        def popen(cmd, **kw):
            seen.update(cmd=cmd, cwd=kw["cwd"], env=kw["env"])
            stdin = types.SimpleNamespace(write=lambda s: seen.update(prompt=s), close=lambda: None)
            return types.SimpleNamespace(stdin=stdin, stdout=Out(lines), wait=lambda: None, kill=lambda: None)

        saved = planner_mod.subprocess.Popen, planner_mod.state_dir, planner_mod.shutil.which
        with tempfile.TemporaryDirectory() as tmp:
            planner_mod.subprocess.Popen = popen
            planner_mod.state_dir = lambda: Path(tmp)
            planner_mod.shutil.which = lambda name: "/usr/bin/" + name
            try:
                p = make_game().planner
                p.model = "opencode-go/deepseek-v4.1-flash#low"
                d = p._call(b"jpeg", "STATE: alive")
                agent = (p._opencode / ".opencode" / "agents" / "planner.md").read_text()
            finally:
                planner_mod.subprocess.Popen, planner_mod.state_dir, planner_mod.shutil.which = saved
        self.assertEqual(d, out)
        self.assertEqual(seen["cmd"][:2], ["/usr/bin/opencode", "run"])
        self.assertIn("opencode-go/deepseek-v4.1-flash#low", seen["cmd"])
        self.assertEqual(seen["cwd"], Path(tmp) / "opencode-planner")
        self.assertEqual(seen["env"]["PWD"], str(Path(tmp) / "opencode-planner"))
        self.assertIn('action: "*"', agent)
        self.assertIn("Voice & Talk-Back Guidelines", agent)
        self.assertIn("STATE: alive", seen["prompt"])
        with self.assertRaisesRegex(RuntimeError, "schema"):
            planner_mod.Planner._opencode_answer(json.dumps(out | {"goal": 4}))

    def test_a_refused_or_missing_answer_is_an_error_with_its_words(self):
        with self.assertRaisesRegex(RuntimeError, "usage limit"):
            self.call([json.dumps({"type": "result", "is_error": True, "result": "You've hit your usage limit"}) + "\n"])
        with self.assertRaisesRegex(RuntimeError, "not logged in"):
            self.call(["Error: not logged in\n"])

    def test_a_round_change_voids_the_goal_even_one_being_written(self):
        g = make_game()
        p = g.planner
        g.actor.image = Image.new("RGB", (64, 36))
        g.actor.set_goal("Shoot Bob.")
        bob = g.world.entities.setdefault("p1", Entity("p1", None, 0.0))
        bob.notes.append("shot at me")
        g._on_console("round", 3)
        self.assertEqual((g.actor.goal, bob.notes), ("", []))

        def call(jpeg, text):
            g._on_console("round", 4)                          # the round ends while Claude thinks
            return {"goal": "Shoot Bob.", "say": "", "notes": "n"}

        p._call = call
        p.turn([])
        self.assertEqual((g.actor.goal, p.notes), ("", "n"))
        p._call = lambda jpeg, text: {"goal": "Find a gun.", "say": "", "notes": "n"}
        p.turn([])
        self.assertEqual(g.actor.goal, "Find a gun.")

    def test_on_the_api_every_ten_dollars_are_reported_with_how_long_they_took(self):
        import os
        import tempfile

        g = make_game()
        p = g.planner
        g.actor.image = Image.new("RGB", (64, 36))

        def call(jpeg, text):
            p.spent += 6.0
            return {"goal": "same", "say": "", "notes": "same"}

        p._call = call
        p._ten_t -= 600
        with tempfile.TemporaryFile("w+") as logf:
            p.turn([], logf)
            p.turn([], logf)                       # $12 on the subscription: logged, no warning
            logf.seek(0)
            self.assertEqual([(json.loads(line)["cost"], json.loads(line)["total"]) for line in logf], [(6.0, 6.0), (6.0, 12.0)])
        self.assertFalse(any("spent on the API" in e.text for e in g.events.since(0)))
        p.api_key, os.environ["ANTHROPIC_API_KEY"] = True, "sk-test"
        try:
            p.turn([])
            p.turn([])                             # $24: past $20
        finally:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        self.assertEqual([e.text for e in g.events.since(0) if "API" in e.text],
                         ["Planner: $24 spent on the API; the last $10 took 10 min"])

    def test_a_turn_follows_what_happens_and_idles_slowly(self):
        g = make_game()
        due = g.planner.due
        g.cfg.player_name = "Sonnet Bot"
        self.assertFalse(due([], 5))                                        # nothing new: the slow beat
        self.assertTrue(due([], planner_mod.IDLE_GAP))
        talk = [g.events.add("chat", "Ann: kos bob"), g.events.add("game", "Ann found the body of Cid.")]
        self.assertFalse(due(talk, 1.5))                                    # talk around us: batched
        self.assertTrue(due(talk, planner_mod.TALK_GAP))
        self.assertTrue(due([g.events.add("heard", "sonnet, where are you")], 1.5))   # spoken to: at once
        self.assertTrue(due([g.events.add("hit", "took 30 damage")], 1.5))
        self.assertFalse(due([g.events.add("said", "hello"), g.events.add("sound", "shot", label="gunshot")], 5))

    def test_the_planner_works_the_games_windows_and_opens_the_shop(self):
        g = make_game()
        p = g.planner
        g.actor.image = Image.new("RGB", (64, 36))
        clicks, taps, sent = [], [], []
        g.click_at = lambda fx, fy: clicks.append((fx, fy))
        g.input.tap = lambda code, hold=0.03: taps.append(code)
        answer = {"goal": "same", "say": "", "notes": "same", "click": "610,657", "key": ""}
        p._call = lambda jpeg, text: (sent.append((Image.open(io.BytesIO(jpeg)).size, text)), dict(answer))[1]
        p.turn([])                                                   # no window: a click is nothing
        self.assertEqual((clicks, sent[-1][0]), ([], (64, 36)))
        answer.update(click="", key="shop")
        p.turn([])
        self.assertEqual(taps, [g.input.code("c")])
        g.focus.cursor_free = lambda: True                           # the shop has the mouse now
        self.assertTrue(p.due([], 2) and not p.due([], 1))           # worked click by click, not every 12 s
        answer.update(click="610,657", key="")
        p.turn([])
        self.assertEqual(clicks, [(0.61, 0.657)])
        self.assertEqual(sent[-1][0][0], 1568)                       # the whole screen, sharp
        self.assertIn("A WINDOW OF THE GAME IS OPEN AND HAS THE MOUSE", sent[-1][1])
        g.conlog = types.SimpleNamespace(pos_t=time.monotonic() - 5, role="", round_state=3)   # the game's own menu: the user's
        p.turn([])
        self.assertEqual(len(clicks), 1)

    def test_a_still_cursor_in_a_window_is_nudged_to_see_whether_the_game_holds_the_mouse(self):
        from gmod_agent.game import FocusGuard

        g = make_game()
        f = g.focus
        now = time.monotonic()
        f.off_since, f.cursor_t = now - 5, now - 2.5        # away from the middle and still for a while
        f.cursor_free = lambda: FocusGuard.cursor_free(f)
        moves = []
        g.input.move_counts = lambda dx, dy, duration=0.0: (moves.append(dx), setattr(f, "cursor_t", time.monotonic()))
        self.assertTrue(g.window_open())                    # nudged there and back: it moved, so it is free
        self.assertEqual(moves, [3, -3])
        self.assertTrue(g.window_open())                    # and not nudged again at once
        self.assertEqual(len(moves), 2)
        g.input.move_counts = lambda dx, dy, duration=0.0: moves.append(dx)      # a held mouse: no cursor moves
        f.cursor_t = time.monotonic() - 3.5
        g._probe_t = 0.0
        self.assertFalse(g.window_open())                   # nudged, silent, three seconds still: the game has it
        f.off_since = None
        g._probe_t = 0.0
        g.mouse_free()
        self.assertEqual(len(moves), 4)                     # in the middle of the screen: nothing to ask

    def test_who_may_be_shot_is_the_planners_list_and_a_kos_is_called_at_once(self):
        g = make_game()
        p = g.planner
        g.actor.image = Image.new("RGB", (64, 36))
        said = []
        g.speech = types.SimpleNamespace(can_speak=True, say=lambda text, team=False, urgent=False: said.append((text, urgent)))
        a = {"goal": "same", "notes": "same", "click": "", "key": "", "say": "KOS Bob", "kos": ["Bob"]}
        p._call = lambda jpeg, text: dict(a)
        p.turn([])
        self.assertEqual((p.kos, said), (["Bob"], [("KOS Bob", True)]))          # urgent: over whoever is talking
        self.assertEqual((p.cleared("B0b"), p.cleared("Rob"), p.cleared("")), ("Bob", "", ""))
        self.assertIn("KOS: Bob may be shot on sight", [e.text for e in g.events.since(0)])
        a.update(say="nice weather", kos=["Bob"])
        p.turn([])                                                               # it talks little: nothing so soon after
        self.assertEqual(len(said), 1)
        p.turn([g.events.add("heard", "sonnet, who did it?")])                   # unless it is spoken to
        g.cfg.player_name = "Sonnet"
        p.turn([g.events.add("heard", "sonnet, who did it?")])
        self.assertEqual(said[-1], ("nice weather", False))
        a.update(kos=[])
        p.turn([])
        self.assertEqual(p.kos, [])                                              # its whole list, every turn
        p._kos(["Bob"])
        p.reset()
        self.assertEqual(p.kos, [])                                              # a new round: nobody is KOS

    def test_same_keeps_the_goal_and_the_notes_and_renews_the_goal(self):
        g = make_game()
        p = g.planner
        g.actor.image = Image.new("RGB", (64, 36))
        p._call = lambda jpeg, text: {"goal": "Stay with Bob.", "say": "", "notes": "innocent"}
        p.turn([])
        g.actor.goal_t -= 30
        p._call = lambda jpeg, text: {"goal": "same", "say": "hi", "notes": "Same"}
        p.turn([])
        self.assertEqual((p.goal, p.notes, p.say, g.actor.goal), ("Stay with Bob.", "innocent", "hi", "Stay with Bob."))
        self.assertLess(time.monotonic() - g.actor.goal_t, 1)             # the planner is alive: the GOAL stays young
        self.assertEqual(sum(e.kind == "note" for e in g.events.since(0)), 1)

    def test_system_prompt_has_the_guide_and_the_rules(self):
        text = planner_mod.system_text()
        self.assertIn("treat it as an imbecile", text)
        self.assertIn("Server rules", text)


class WhoIsWhoTest(unittest.TestCase):
    def seen(self, g, boxes, t, name=""):
        g.world.observe_people(boxes, t, (2560, 1440), name)
        return {e.id: e for e in g.world.players()}

    def test_a_detection_is_the_player_who_was_there_a_moment_ago(self):
        g = make_game()
        t = time.monotonic()
        first = self.seen(g, [(1000, 400, 1100, 800, 0.9)], t)
        again = self.seen(g, [(1040, 410, 1140, 810, 0.9)], t + 0.2)          # about there on the screen
        self.assertEqual(list(again), list(first))
        later = self.seen(g, [(1040, 410, 1140, 810, 0.9)], t + 10)           # ten seconds on: it could be anybody
        self.assertEqual(len(later), 2)

    def test_a_name_read_again_keeps_the_identity_everything_refers_to(self):
        g = make_game()
        t = time.monotonic()
        at = (1230, 500, 1330, 900, 0.9)                                      # under the crosshair
        for k in range(2):
            self.seen(g, [at], t + 0.1 * k, "Bob")
        (bob,) = g.world.players()
        bob.notes.append("shot at me")
        for k in range(2):                                                    # gone for a while, back as a stranger...
            self.seen(g, [at], t + 20 + 0.1 * k, "Bob")                       # ...until the name is read again
        (same,) = g.world.players()
        self.assertEqual((same.id, same.name, same.notes, g.world.crosshair), (bob.id, "Bob", ["shot at me"], bob.id))
        self.assertAlmostEqual(same.box_t, t + 20.1)


    def test_a_player_with_a_new_name_stays_who_they_are(self):
        g = make_game()
        g.cfg.player_name = "Me"
        now = time.monotonic()
        bob = g.world.entities.setdefault("p1", Entity("p1", None, now, "Bob", box=(0, 0, 9, 9), box_t=now))
        bob.notes.append("shot at me")
        g.world.entities["p2"] = Entity("p2", None, now, "Ann")
        g._on_console("renamed", ("Bob", "Rob"))
        g._on_console("renamed", ("Me", "Myself"))
        g._on_console("left", "Ann")
        self.assertEqual([(e.id, e.name, e.notes) for e in g.world.players()], [("p1", "Rob", ["shot at me"])])
        self.assertEqual(g.cfg.player_name, "Myself")
        told = [e.text for e in g.events.since(0) if e.kind == "game"]
        self.assertEqual(told, ["Bob changed their name to Rob", "Me changed their name to Myself", "Ann left the game"])

    def test_a_name_lasts_only_while_it_keeps_being_read(self):
        from gmod_agent import worldmodel

        g = make_game()
        t = time.monotonic()
        at = (1230, 500, 1330, 900, 0.9)
        for k in range(2):
            self.seen(g, [at], t + 0.1 * k, "Bob")
        (bob,) = g.world.players()
        bob.name_t -= worldmodel.NAME_S - 5
        self.seen(g, [at], t + 0.3, "Bob")                  # looked at again: read again, good for another while
        self.assertLess(time.monotonic() - bob.name_t, 1)
        bob.name_t -= worldmodel.NAME_S + 1
        self.seen(g, [at], t + 0.4)                         # in view but not looked at for half a minute
        self.assertEqual((bob.name, len(g.world.players())), ("", 1))

    def test_another_name_over_a_named_player_is_someone_else(self):
        g = make_game()
        t = time.monotonic()
        at = (1230, 500, 1330, 900, 0.9)
        for k in range(2):
            self.seen(g, [at], t + 0.1 * k, "Bob")
        (bob,) = g.world.players()
        bob.notes.append("shot at me")
        for k in range(2, 6):                               # someone stepped in front of him
            self.seen(g, [at], t + 0.1 * k, "Zed")
        zed = next(e for e in g.world.players() if e.name == "Zed")
        self.assertEqual((bob.name, bob.notes, zed.notes, g.world.crosshair), ("Bob", ["shot at me"], [], zed.id))

    def test_the_games_label_for_an_unsearched_body_is_not_a_name(self):
        g = make_game()
        t = time.monotonic()
        at = (1230, 500, 1330, 900, 0.9)
        for k in range(3):
            self.seen(g, [at], t + 0.1 * k, "Unidentified body")
        (body,) = g.world.players()
        self.assertEqual((body.name, body.notes), ("", ["a dead body nobody has searched"]))
        ctx = g.actor._context([("1", body, at[:4])])
        self.assertIn("1 = name not read (a dead body nobody has searched)", ctx)
        self.assertTrue(ctx.split("\n")[-1].startswith("THE CROSSHAIR IS ON A DEAD BODY that nobody has searched."))
        for k in range(3, 6):
            self.seen(g, [at], t + 0.1 * k, "Bob")              # searched: now it shows whose it was
        self.assertEqual((body.name, body.notes), ("Bob", []))
        self.assertNotIn("THE CROSSHAIR IS ON A DEAD BODY", g.actor._context([("1", body, at[:4])]))

    def test_two_players_with_one_name_stay_two(self):
        g = make_game()
        t = time.monotonic()
        centre, aside = (1230, 500, 1330, 900, 0.9), (950, 500, 1050, 900, 0.9)
        for k in range(2):
            self.seen(g, [centre], t + 0.1 * k, "Bob")
        for k in range(2, 4):                               # he steps aside, still in view; another "Bob" under the crosshair
            self.seen(g, [aside, centre], t + 0.1 * k, "Bob")
        self.assertEqual(sorted(e.name for e in g.world.players()), ["Bob", "Bob"])


class FakeNav:
    """Rooms in a row along x, 400 units each; room 1 is a doorway 40 units deep with a door."""

    def __init__(self):
        mid = {0: 200.0, 1: 420.0, 2: 640.0, 3: -200.0, 4: 200.0}
        self.rooms = [{"id": i, "center": [x, 400.0 if i == 4 else 0.0, 0.0], "neighbours": n}
                      for (i, x), n in zip(mid.items(), ([1, 3, 4], [0, 2], [1], [0], [0]))]
        self.unreachable = set()
        self.open = set()       # rooms in sight from anywhere

    def regions(self):
        return self.rooms

    def region_of(self, feet):
        return 4 if feet[1] > 200 else 3 if feet[0] < 0 else 0 if feet[0] < 400 else 1 if feet[0] < 440 else 2

    def path(self, feet, goal):
        r = self.region_of(goal)
        if r in self.unreachable:
            return {"ok": False, "waypoints": []}
        door = r == 2 and feet[0] < 400
        return {"ok": True, "waypoints": [{"p": list(feet), "action": "start"}, {"p": list(goal), "action": "door" if door else "walk"}]}

    def los(self, a, b):
        ra, rb = self.region_of(a), self.region_of(b)
        return ra == rb or 1 in (ra, rb) or rb in self.open     # walls between the rooms, the doorway seen from both

    def locate(self, feet):
        return True

    def probe(self, feet, yaw, dist):
        return {"safe_dist": dist, "reason": None, "drop": None, "lethal": False}


class WaysTest(World):
    def at(self, g, x, y=0.0, yaw=0.0):
        pose = types.SimpleNamespace(eye=(x, y, 64.0), feet=(x, y, 0.0), yaw=yaw, pitch=0.0, hspeed=lambda: 0.0)
        g.pose = types.SimpleNamespace(at=lambda t, within=0.12: pose, current=lambda age=1.0: pose, world_yaw=lambda: yaw)
        return g.ways.look(Image.new("RGB", (W, H)), 0.0)

    def game(self):
        g = super().game()
        g.maps = types.SimpleNamespace(nav=FakeNav())
        return g

    def test_the_places_next_door_are_offered_with_a_letter_each(self):
        g = self.game()
        ways = self.at(g, 300.0)                     # in room 0, looking along +x
        self.assertEqual([w.text for w in ways], ["A = ahead, through a door, 9 m, leaves this room, new",
                                                  "B = left, 10 m, leaves this room, new",
                                                  "C = behind, 13 m, leaves this room, new"])   # not the doorway: what lies beyond it
        self.assertEqual([w.region for w in ways], [2, 4, 3])
        self.assertIsNotNone(ways[0].pixel)          # ahead and in sight: its letter goes on the frame
        self.assertIsNone(ways[2].pixel)
        im = g.actor._image(Image.new("RGB", (W, H)), [], ways)
        x, y = (round(v * 768 / W) for v in ways[0].pixel)
        self.assertEqual(im.getpixel((x - 14, y)), (0, 255, 255))
        ctx = g.actor._context([], [], ways)
        self.assertIn("WAYS: A = ahead, through a door, 9 m, leaves this room, new; B = left, 10 m, leaves this room, new; "
                      "C = behind, 13 m, leaves this room, new", ctx)
        self.assertEqual(actor_mod.schema([], [], [w.label for w in ways])["properties"]["go"]["enum"][-3:], ["A", "B", "C"])

    def test_a_way_keeps_its_letter_and_a_place_the_body_was_in_is_not_new(self):
        g = self.game()
        self.at(g, 300.0)
        ways = self.at(g, 540.0, yaw=180.0)          # through the door into room 2, looking back
        self.assertEqual([w.text for w in ways], ["A = ahead, 9 m, leaves this room, been there"])
        ways = self.at(g, 300.0)                     # back in room 0: 2 has been seen now
        self.assertEqual({w.region: w.text.rsplit(", ", 1)[1] for w in ways}, {4: "new", 3: "new", 2: "been there"})
        g.ways.reset()                               # a new round
        again = self.at(g, 300.0)
        self.assertEqual([w.text[-3:] for w in again], ["new", "new", "new"])
        self.assertEqual({w.region: w.label for w in again}, {w.region: w.label for w in ways})   # the same letters, look after look

    def test_a_place_in_sight_is_this_room_and_no_way_until_it_is_far(self):
        g = self.game()
        g.maps.nav.open = {4}
        self.assertIn("B = left, 10 m, inside this room, new", [w.text for w in self.at(g, 300.0)])    # in sight, 10 m off
        self.assertEqual([w.region for w in self.at(g, 300.0, 100.0)], [2, 3])      # nearer: the room the body is in
        g.maps.nav.open = set()
        self.assertIn("B = left, 10 m, leaves this room, been there", [w.text for w in self.at(g, 300.0)])

    def test_go_a_letter_walks_that_way_and_forward_takes_the_way_ahead(self):
        g = self.game()
        ways = self.at(g, 300.0)
        frame = Image.new("RGB", (W, H))
        g.executor.apply(answer(go="B"), {}, frame, self.clock.t, ways)
        it = g.executor.legs[1]
        self.assertEqual((it.kind, it.target["point"], it.target["way"]), ("move", (200.0, 400.0, 0.0), 4))
        g.executor.apply(answer(go="B"), {}, frame, self.clock.t, ways)
        self.assertIs(g.executor.legs[1], it)        # the same way again: the same walk
        g.executor.apply(answer(go="forward"), {}, frame, self.clock.t, ways)
        self.assertIs(g.executor.legs[1], it)        # another way, asked once: it keeps walking this one
        g.executor.apply(answer(go="B"), {}, frame, self.clock.t, ways)
        g.executor.apply(answer(go="forward"), {}, frame, self.clock.t, ways)
        self.assertIs(g.executor.legs[1], it)        # back and forth between two is not twice in a row
        g.executor.apply(answer(go="forward"), {}, frame, self.clock.t, ways)
        self.assertEqual(g.executor.legs[1].target["way"], 2)      # asked twice in a row: taken
        g.executor.apply(answer(go="forward"), {}, frame, self.clock.t, ways[1:])   # no way ahead: the bare key
        self.assertEqual(g.executor.legs[1].kind, "keys")

    def test_a_way_the_legs_could_not_walk_is_withheld_for_a_while(self):
        g = self.game()
        self.at(g, 300.0)
        g.executor._walked(types.SimpleNamespace(status="failed: stuck; look and pick another way", target={"way": 4}))
        self.assertEqual([w.region for w in self.at(g, 300.0)], [2, 3])
        self.assertIn("BLOCKED: stuck", g.blocked_text())
        g.ways.failed[4] -= 30
        self.assertEqual(len(self.at(g, 300.0)), 3)
        g.maps.nav.unreachable = {3}
        self.assertEqual(sorted(w.region for w in self.at(g, 300.0)), [2, 4])


class BlockedTest(unittest.TestCase):
    """What the actor is told when the body does not get where it was sent."""

    def test_legs_that_push_against_something_are_said_so_until_the_body_moves(self):
        g = make_game()
        at = [(0.0, 0.0, 64.0)]
        g.pose_tuple = lambda: (at[0], (0.0, 0.0))
        g.note_stuck()
        lines = g.actor._context([]).split("\n")
        self.assertTrue(lines[-2].startswith("THE LEGS ARE BLOCKED") or lines[-1].startswith("THE LEGS ARE BLOCKED"))
        at[0] = (40.0, 0.0, 64.0)                                   # it got away
        self.assertNotIn("THE LEGS ARE BLOCKED", g.actor._context([]))

    def test_legs_blocked_by_a_door_are_told_to_open_it(self):
        g = make_game()
        g.pose_tuple = lambda: ((0.0, 0.0, 64.0), (0.0, 90.0))
        g.pose = types.SimpleNamespace(current=lambda age: types.SimpleNamespace(feet=(0.0, 0.0, 0.0), yaw=90.0, hspeed=lambda: 0.0),
                                       world_yaw=lambda: 90.0)
        asked = []
        doors = {7: {"usable": "use"}, 8: {"usable": "locked"}}
        g.maps = types.SimpleNamespace(nav=types.SimpleNamespace(
            door_near=lambda at, radius: (asked.append([round(v) for v in at]), 7)[1], doors=lambda: doors,
            locate=lambda feet: True, probe=lambda feet, yaw, dist: {"safe_dist": dist, "reason": None}))
        g.note_stuck()
        self.assertIn("BLOCKED BY A CLOSED DOOR right ahead. key = use opens it.", g.actor._context([]))
        self.assertEqual(asked[-1], [0, 48, 40])                    # looked for just in front of the body
        g.maps.nav.door_near = lambda at, radius: 8                 # a door E does not open
        self.assertIn("Turn the eyes away from it", g.actor._context([]))


class FactsTest(unittest.TestCase):
    """What the actor is told so that it can check its own steps and choose whom to be with."""

    def game(self, probe):
        g = make_game()
        pose = types.SimpleNamespace(feet=(0.0, 0.0, 0.0), eye=(0.0, 0.0, 64.0), yaw=0.0, pitch=0.0, vel=(0.0, 0.0, 0.0),
                                     hspeed=lambda: 0.0)
        g.pose = types.SimpleNamespace(current=lambda age=1.0: pose, world_yaw=lambda: 0.0, at=lambda t, within=0.1: pose)
        g.maps = types.SimpleNamespace(nav=types.SimpleNamespace(
            locate=lambda feet: True, probe=lambda feet, yaw, dist: probe, region_of=lambda feet: -1))
        return g

    def test_where_the_floor_ends_ahead_is_said_with_what_the_fall_costs(self):
        g = self.game({"safe_dist": 80.0, "reason": "drop", "drop": 120.0, "lethal": False})
        self.assertIn("THE FLOOR ENDS 2 m AHEAD: a drop of 3 m, no harm in the fall. Do not step off yet: go = stay and look = down, "
                      "to see what is below.", g.actor._context([]))
        g.input.pitch = -30.0                                    # it has looked down: now it can judge
        self.assertIn("a drop of 3 m, no harm in the fall. Walk on to drop down if nothing bad is below", g.actor._context([]))
        g.maps.nav.probe = lambda feet, yaw, dist: {"safe_dist": 40.0, "reason": "drop", "drop": 400.0, "lethal": True}
        self.assertIn("a drop of 10 m that costs about 97 health. Turn away (look = left, right or behind) or go another way, unless", g.actor._context([]))
        g.input.pitch = 0.0
        g.maps.nav.probe = lambda feet, yaw, dist: {"safe_dist": 40.0, "reason": "void", "drop": None, "lethal": True}
        self.assertIn("THE FLOOR ENDS 1 m AHEAD: open air, a deadly fall. Turn away", g.actor._context([]))
        g.maps.nav.probe = lambda feet, yaw, dist: {"safe_dist": 40.0, "reason": "drop", "drop": 30.0, "lethal": False}
        self.assertNotIn("THE FLOOR ENDS", g.actor._context([]))        # a step down is no news
        g.maps.nav.probe = lambda feet, yaw, dist: {"safe_dist": 12.0, "reason": "wall", "drop": None, "lethal": False}
        self.assertNotIn("THE FLOOR ENDS", g.actor._context([]))

    def test_no_gun_in_the_hand_is_said_with_the_keys_that_take_one(self):
        g = make_game()
        g.body.hud.hp, g.body.hud.ammo = 100, None
        ctx = g.actor._context([])
        self.assertIn("STATE: alive, health 100, no gun in hand", ctx)
        self.assertIn("THE PLAYER HOLDS NO GUN (a crowbar or bare hands). key = slot3 takes the big gun, key = slot2 the pistol.", ctx)
        g.executor.tapped.update(slot2=time.monotonic(), slot3=time.monotonic())      # both tried, the HUD still shows no clip
        self.assertIn("THE PLAYER HAS NO GUN: slot3 and slot2 are empty, so key = -. A gun lying on the floor is picked up by walking over it.", g.actor._context([]))
        g.body.hud.ammo = 0.4
        ctx = g.actor._context([])
        self.assertIn("gun in hand, clip 40%", ctx)
        self.assertNotIn("NO GUN", ctx)

    def test_eyes_that_point_up_past_the_ground_are_said_so(self):
        g = make_game()
        self.assertNotIn("THE GROUND", g.actor._context([]))
        g.input.pitch = 32.0
        self.assertIn("THE GROUND IS NOT IN THE PICTURE: the eyes point 32 degrees up. Bring it back: look = down.", g.actor._context([]))
        g.input.pitch = -40.0                                    # looking down has the ground in it
        self.assertNotIn("THE GROUND", g.actor._context([]))

    def test_marked_people_come_with_their_distance_and_whether_they_walk(self):
        g = self.game({"safe_dist": 160.0, "reason": None})
        bob = Entity("p1", (200.0, 0.0, 0.0), 0.0, "Bob")
        ann = Entity("p2", (0.0, 400.0, 0.0), 0.0, speed=180.0)
        ctx = g.actor._context([("1", bob, (0, 0, 9, 9)), ("2", ann, (0, 0, 9, 9))])
        self.assertIn("MARKED: 1 = Bob, 5 m; 2 = name not read, 10 m, walking", ctx)

    def test_how_fast_a_seen_player_moves_is_taken_over_two_thirds_of_a_second(self):
        g = make_game()
        at = [(100.0, 0.0, 0.0)]
        g.world._place = lambda b, W, H, pose: at[0]
        t = time.monotonic()
        box = (1230, 500, 1330, 900, 0.9)
        g.world.observe_people([box], t, (2560, 1440))
        at[0] = (130.0, 0.0, 0.0)
        g.world.observe_people([box], t + 0.1, (2560, 1440))          # too soon to tell
        (e,) = g.world.players()
        self.assertEqual(e.speed, 0.0)
        at[0] = (300.0, 0.0, 0.0)
        g.world.observe_people([box], t + 1.0, (2560, 1440))
        self.assertAlmostEqual(e.speed, 200.0)


class RememberedTest(unittest.TestCase):
    def test_a_place_walked_to_and_found_empty_is_not_offered_again(self):
        g = make_game()
        e = Entity("p1", (300.0, 0.0, 0.0), time.monotonic() - 5, "Bob")
        g.world.entities[e.id] = e
        g.actor.numbers[e.id] = 1
        self.assertEqual([lab for lab, _ in g.actor._remembered([])], ["1"])
        it = types.SimpleNamespace(status="failed: went to where they were last seen; they're gone from there",
                                   target={"entity": e.id})
        g.executor._walked(it)
        self.assertEqual(g.actor._remembered([]), [])
        self.assertIn("gone from there", g.blocked_text())
        e.seen = time.monotonic()                           # seen again: a place to go back to again
        self.assertEqual([lab for lab, _ in g.actor._remembered([])], ["1"])


class FollowTest(unittest.TestCase):
    """Perception between the detector's looks: a player being looked at is followed frame to frame."""

    def setUp(self):
        from gmod_agent.perceive import Perception

        self.g = g = make_game()
        self.p = Perception(g)
        self.asked = []
        self.p.detector = types.SimpleNamespace(available=True, detect=lambda frame, region, size: (
            self.asked.append(size), [(1200.0, 500.0, 1300.0, 900.0, 0.9)])[1])
        self.frame = Image.new("RGB", (2560, 1440))
        self.t = time.monotonic()
        self.p.look(self.frame, self.t, full=True)                 # the detector finds one player
        (self.who,) = g.world.players()
        g.brain.add("look", T.GAZE, P.MODEL, "actor", {"entity": self.who.id})

    def test_a_player_looked_at_is_followed_between_the_detectors_looks(self):
        g, p = self.g, self.p
        p.look(self.frame, self.t + 0.01, full=True)               # looked at now: the follower is shown them
        self.assertEqual(list(p.followers), [self.who.id])
        seen = []
        p.followers[self.who.id].update = lambda arr, t, shift: (seen.append(shift), (1210.0, 500.0, 1310.0, 900.0, 0.8))[1]
        self.asked.clear()
        p.look(self.frame, self.t + 0.05)
        self.assertEqual((self.asked, seen), ([], [(0.0, 0.0)]))   # no detector, and we did not turn
        self.assertEqual((self.who.box[0], self.who.box_t), (1210.0, self.t + 0.05))
        p.followers[self.who.id].update = lambda arr, t, shift: None     # lost them: the detector looks there
        p.look(self.frame, self.t + 0.08)
        self.assertEqual(self.asked, [(512, 512)])
        g.brain.add("fire", T.TRIGGER, P.MODEL, "actor", {"entity": self.who.id})
        self.asked.clear()
        p.look(self.frame, self.t + 0.11)                          # a trigger is on someone: the detector, and the crosshair
        self.assertEqual(self.asked, [(512, 512), (384, 512)])

    def test_the_follower_is_told_how_far_our_own_turn_moved_them(self):
        g, p = self.g, self.p
        f = types.SimpleNamespace(t=self.t, box=(1230, 620, 100, 200))          # in the middle of the screen
        g.turn_log.append((self.t + 0.01, 10.0, 0.0))                           # we turned 10 degrees to the right
        dx, dy = p._shift(f, self.t + 0.02, 2560, 1440)
        self.assertAlmostEqual(dx, -view.Projection(g.fov, 2560, 1440).focal * 0.17633, delta=2)   # tan(10 deg)
        self.assertAlmostEqual(dy, 0, delta=2)
        self.assertEqual(p._shift(f, self.t + 0.005, 2560, 1440), (0.0, 0.0))   # a frame from before the turn

    def test_a_menu_over_the_view_holds_no_people(self):
        g, p = self.g, self.p
        g.focus.cursor_free = lambda: True
        self.asked.clear()
        p.look(self.frame, self.t + 0.5, full=True)
        self.assertEqual(self.asked, [])


class SoundsTest(unittest.TestCase):
    def test_a_voice_is_not_a_scream(self):
        from gmod_agent.audio import SoundEvent

        g = make_game()
        tr = types.SimpleNamespace(active=True, last_active=0.0)
        g.speech = types.SimpleNamespace(can_listen=True, transcriber=tr)
        ev = lambda label: SoundEvent(id=1, t_start=0, bearing=0, level_db=-15, onset_db=20, impulsive=False, label=label)  # noqa: E731
        self.assertTrue(g._ignorable(ev("scream + ambience")))      # someone is talking: that is what it hears
        self.assertFalse(g._ignorable(ev("scream + gunshot")))
        tr.active = False
        self.assertFalse(g._ignorable(ev("scream")))                # nobody talks: a scream is a scream


class StateTextTest(unittest.TestCase):
    def test_old_news_is_dropped(self):
        g = make_game()
        g.note_blocked("stopped: walking into a deadly drop")
        g.blocked = (time.monotonic() - 5, g.blocked[1])
        g.body.last_hit = time.monotonic() - 5
        self.assertEqual((g.blocked_text(), g.hurt_text()), ("", ""))
        g.body.hud.hp = 80                                      # the health bar can be read: say it either way
        self.assertEqual(g.hurt_text(), "Nobody is hurting the player.")
        run_brain(g, 0.01)


if __name__ == "__main__":
    unittest.main()

