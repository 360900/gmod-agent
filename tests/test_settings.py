"""The web UI's Settings panel: checking values, settings.json, live changes, who may write."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gmod_agent import settings as opts
from gmod_agent.game import Config, EventLog


class FakeGame:
    """Just what the settings touch: the config and the parts a live change reaches."""

    def __init__(self, speaker=True, analyzer=True):
        self.cfg = Config()
        self.events = EventLog()
        self.speaker = SimpleNamespace(monitor=True) if speaker else None
        self.analyzer = object() if analyzer else None
        self.speech = SimpleNamespace(voice=object(), rvc=None, hushed=0)
        self.speech.hush = lambda: setattr(self.speech, "hushed", self.speech.hushed + 1)
        self.planner = SimpleNamespace(model=self.cfg.planner_model)
        self.body = SimpleNamespace(instincts=True)
        self.cancelled, self.stopped, self.released = [], [], 0
        self.brain = SimpleNamespace(cancel=lambda which, why="": self.cancelled.append(which))
        self.input = SimpleNamespace(release_all=lambda protected=False: setattr(self, "released", self.released + 1))

    def stop_driving(self, why):
        self.stopped.append(why)


def call(app, method="GET", path="/api/settings", body=None, client="127.0.0.1",
         host="127.0.0.1:8765", headers=None):
    """One request straight into the ASGI app; (status, JSON)."""
    data = json.dumps(body).encode() if body is not None else b""
    hdrs = {"host": host}
    if body is not None:
        hdrs["content-type"] = "application/json"
    hdrs.update(headers or {})
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in hdrs.items()], "client": (client, 5000),
             "server": ("127.0.0.1", 8765), "scheme": "http", "http_version": "1.1", "root_path": ""}
    sent, chunks = [], [{"type": "http.request", "body": data, "more_body": False}]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(msg):
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    status = sent[0]["status"]
    raw = b"".join(m.get("body", b"") for m in sent[1:])
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:      # the token gate answers in plain text
        return status, raw.decode()


class CheckTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(opts.check("shoot", False), (False, ""))
        self.assertTrue(opts.check("shoot", "no")[1])
        self.assertTrue(opts.check("shoot", 0)[1])                     # 0 is no bool
        self.assertEqual(opts.check("rvc_pitch", -3), (-3, ""))
        self.assertEqual(opts.check("rvc_pitch", 4.0), (4, ""))         # JSON numbers
        self.assertTrue(opts.check("rvc_pitch", 2.5)[1])
        self.assertTrue(opts.check("rvc_pitch", 99)[1])
        self.assertTrue(opts.check("rvc_pitch", True)[1])
        self.assertTrue(opts.check("port", 80)[1])
        self.assertEqual(opts.check("fov", ""), (None, ""))             # empty: from the game config
        self.assertEqual(opts.check("fov", 90), (90, ""))
        self.assertTrue(opts.check("fov", float("nan"))[1])
        self.assertEqual(opts.check("voice", " kokoro:am_michael "), ("kokoro:am_michael", ""))
        self.assertEqual(opts.check("voice", "pocket:Greggy")[1], "")
        self.assertTrue(opts.check("voice", "espeak")[1])
        self.assertEqual(opts.check("planner_model", "opencode-go/deepseek-v4.1-flash#low"),
                         ("opencode-go/deepseek-v4.1-flash#low", ""))
        self.assertEqual(opts.check("planner_model", "opus")[1], "")
        self.assertTrue(opts.check("planner_model", "--dangerously-skip-permissions")[1])   # no CLI flags
        self.assertTrue(opts.check("actor", "file:///etc/passwd")[1])
        self.assertEqual(opts.check("actor", "http://127.0.0.1:9932/v1")[1], "")
        self.assertTrue(opts.check("actor_model", "not a repo")[1])
        self.assertEqual(opts.check("ptt_key", "V"), ("v", ""))
        self.assertTrue(opts.check("window_class", "(")[1])
        self.assertTrue(opts.check("name", "a\nb")[1])
        self.assertTrue(opts.check("name", "x" * 65)[1])
        self.assertEqual(opts.check("rvc_model", ""), ("none", ""))
        self.assertTrue(opts.check("game_dir", "C:/surely/not/here")[1])
        self.assertEqual(opts.check("token", "x")[1], "unknown setting")    # the access token isn't a setting

    def test_effective(self):
        st = opts.effective({"shoot": False, "rvc_pitch": "loud", "port": 9000}, {"port": 9100})
        self.assertFalse(st["shoot"])                      # from settings.json
        self.assertEqual(st["rvc_pitch"], 0)               # a broken saved value falls back to the default
        self.assertEqual(st["port"], 9100)                 # the command line wins
        self.assertEqual(st["voice"], Config.voice)
        self.assertEqual(set(st), set(opts.BY_KEY))

    def test_every_option_has_a_working_default(self):
        for o in opts.OPTIONS:
            if o.default is not None and o.key != "game_dir":
                self.assertEqual(opts.check(o.key, o.default), (o.default, ""), o.key)


class StoreTest(unittest.TestCase):
    def test_update_keeps_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            store = opts.Store(Path(d) / "settings.json")
            self.assertEqual(store.read(), {})
            store.write({"token": "s3cret", "voice": "pocket"})
            store.update({"voice": "kokoro:am_michael"})
            self.assertEqual(store.read(), {"token": "s3cret", "voice": "kokoro:am_michael"})
            (Path(d) / "settings.json").write_text("{broken")
            self.assertEqual(store.read(), {})


class LiveTest(unittest.TestCase):
    def test_apply(self):
        g = FakeGame()
        opts.apply(g, "shoot", False)
        self.assertFalse(g.cfg.shoot)
        self.assertEqual(g.cancelled, ["fire"])
        opts.apply(g, "watch", True)
        self.assertTrue(g.cfg.watch)
        self.assertEqual((g.stopped, g.released), (["watching only"], 1))   # nothing keeps being held
        opts.apply(g, "instincts", False)
        self.assertFalse(g.body.instincts)
        opts.apply(g, "planner_model", "opus")
        self.assertEqual(g.planner.model, "opus")
        opts.apply(g, "speak", False)
        self.assertEqual(g.speech.hushed, 1)
        opts.apply(g, "hear_voice", False)
        self.assertEqual(opts.current(g, "hear_voice"), False)
        self.assertIn("Setting planner model: opus", [e.text for e in g.events.items])

    def test_what_waits_for_a_restart(self):
        g = FakeGame(speaker=False, analyzer=False)
        self.assertIn("next start", opts.live_now(g, "actor_model"))
        self.assertIn("speaking was off", opts.live_now(g, "speak"))
        self.assertIn("listening was off", opts.live_now(g, "listen"))
        self.assertEqual(opts.live_now(g, "shoot"), "")

    def test_muted_lines_are_dropped(self):
        from gmod_agent.speech import SpeechSystem

        g = FakeGame()
        sp = SpeechSystem(g)
        t = sp.say_line("hello")
        self.assertEqual(sp.state(t), "queued")
        g.cfg.speak = False
        sp.hush()
        self.assertEqual(sp.state(t), "dropped")
        self.assertEqual(sp.state(sp.say_line("again")), "dropped")


class ApiTest(unittest.TestCase):
    def setUp(self):
        from gmod_agent.server import build_app

        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "settings.json"
        self.path.write_text(json.dumps({"token": "s3cret", "actor_model": "a/b:Q4"}))
        self.game = FakeGame()
        self.store = opts.Store(self.path)
        running = opts.effective(self.store.read(), {})
        self.app = build_app(self.game, self.store, running, remote_writes=False)
        self.build = build_app

    def saved(self):
        return json.loads(self.path.read_text())

    def test_read(self):
        status, data = call(self.app)
        self.assertEqual(status, 200)
        by = {o["key"]: o for o in data["options"]}
        self.assertEqual(set(by), set(opts.BY_KEY))
        self.assertTrue(by["shoot"]["live"] and by["shoot"]["live_now"])
        self.assertFalse(by["actor_model"]["live"])
        self.assertEqual(by["actor_model"]["note"], "applies on next start")
        self.assertNotIn("s3cret", json.dumps(data))              # the token never leaves the file

    def test_live_change(self):
        status, data = call(self.app, "POST", body={"shoot": False, "rvc_pitch": 3})
        self.assertEqual(status, 200, data)
        self.assertEqual(sorted(data["applied"]), ["rvc_pitch", "shoot"])
        self.assertFalse(self.game.cfg.shoot)
        self.assertEqual(self.game.cfg.rvc_pitch, 3)
        self.assertEqual(self.saved()["shoot"], False)            # and kept for the next start
        self.assertEqual(self.saved()["token"], "s3cret")
        by = {o["key"]: o for o in data["options"]}
        self.assertFalse(by["shoot"]["value"])
        self.assertFalse(by["shoot"]["pending"])

    def test_restart_change(self):
        status, data = call(self.app, "POST", body={"actor_model": "ggml-org/other-GGUF:Q8_0", "port": 9000})
        self.assertEqual(status, 200, data)
        self.assertEqual(sorted(data["next_start"]), ["actor_model", "port"])
        self.assertEqual(self.saved()["port"], 9000)
        by = {o["key"]: o for o in data["options"]}
        self.assertTrue(by["port"]["pending"])                    # running on 8765, 9000 next time
        self.assertEqual((by["port"]["value"], by["port"]["saved"]), (8765, 9000))

    def test_bad_values_change_nothing(self):
        before = self.path.read_text()
        status, data = call(self.app, "POST", body={"shoot": False, "rvc_pitch": "loud", "nope": 1})
        self.assertEqual(status, 400)
        self.assertEqual(set(data["errors"]), {"rvc_pitch", "nope"})
        self.assertTrue(self.game.cfg.shoot)
        self.assertEqual(self.path.read_text(), before)
        self.assertEqual(call(self.app, "POST", body=[1, 2])[0], 400)
        self.assertEqual(call(self.app, "POST", body={})[0], 400)

    def test_only_the_browser_on_this_machine_writes(self):
        body = {"shoot": False}
        # a page on another site: no JSON without asking first, and its own Origin
        self.assertEqual(call(self.app, "POST", body=body, headers={"content-type": "text/plain"})[0], 403)
        self.assertEqual(call(self.app, "POST", body=body, headers={"origin": "http://evil.example"})[0], 403)
        # DNS rebinding: this machine, but under another site's name
        self.assertEqual(call(self.app, "POST", body=body, host="evil.example:8765")[0], 403)
        # another machine without the access token gate (--no-auth)
        self.assertEqual(call(self.app, "POST", body=body, client="192.168.1.50", host="192.168.1.10:8765")[0], 403)
        self.assertTrue(self.game.cfg.shoot)
        self.assertEqual(call(self.app, "GET", client="192.168.1.50", host="192.168.1.10:8765")[0], 200)
        ok = call(self.app, "POST", body=body, headers={"origin": "http://127.0.0.1:8765"})
        self.assertEqual(ok[0], 200)

    def test_lan_writes_need_the_token(self):
        from gmod_agent.server import TokenGate

        app = TokenGate(self.build(self.game, self.store, {}, remote_writes=True), "s3cret")
        phone = dict(client="192.168.1.50", host="192.168.1.10:8765")
        status, _ = call(app, "POST", body={"shoot": False}, **phone)
        self.assertEqual(status, 401)
        self.assertTrue(self.game.cfg.shoot)
        status, _ = call(app, "POST", body={"shoot": False}, headers={"cookie": "gmodagent_token=s3cret"}, **phone)
        self.assertEqual(status, 200)
        self.assertFalse(self.game.cfg.shoot)


class PanelHelpersTest(unittest.TestCase):
    def test_values_and_notes(self):
        import re
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        src = (Path(__file__).resolve().parent.parent / "gmod_agent/web/app.js").read_text(encoding="utf-8")
        helpers = re.search(r"// pure helpers.*?\n(.*?)// end of pure helpers", src, re.S)[1]
        script = helpers + """
const num = {kind: "float", nullable: true}, int = {kind: "int", nullable: false}, str = {kind: "str"};
console.log(JSON.stringify({
  values: [settingValue(num, " 90 "), settingValue(num, ""), settingValue(int, ""), settingValue(int, "x"),
           settingValue(str, " v "), settingValue({kind: "bool"}, 1)],
  notes: [settingNote({live: true, live_now: true, pending: false}),
          settingNote({live: false, pending: true, value: 8765, saved: 9000}),
          settingNote({live: true, live_now: false, note: "applies on next start (speaking was off at start)", pending: false}),
          settingNote({live: false, pending: true, value: null, saved: 90})],
}));"""
        res = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(res["values"], [90, None, None, None, "v", True])   # JSON has no undefined: null
        self.assertEqual(res["notes"], ["", "applies on next start: 9000 (now 8765)",
                                        "applies on next start (speaking was off at start)",
                                        "applies on next start: 90 (now automatic)"])


if __name__ == "__main__":
    unittest.main()
