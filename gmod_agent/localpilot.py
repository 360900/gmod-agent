"""The local pilot: the small vision model drives the body itself, several times a second.

With no model pilot connected (`gmod-agent play --duo --pilot-model local`, or none at all
while a strategist or voice agent plays), every look of the scout is also a decision: the model
sees the frame and a few lines of state (role, health, the strategist's orders, what the body
is doing, the players and bodies in view with their ids, who may be shot) and picks one
action for the legs, the eyes and the hands from fixed choices, with targets only from the ids
it was shown. A decision is carried out when two of the last three looks agree on it, through
the same command language the model pilots use (commands.py), so the same rules hold: the
brain plans routes on the map, reflexes outrank it, and the trigger fires only at whom the
orders or self-defence allow (may_shoot, fire_guard).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.request
from collections import deque

log = logging.getLogger(__name__)

IDLE_S = 15.0           # no model pilot call for this long: the local pilot drives
REPEAT_S = 2.0          # the same one-shot action (use, reload, a slot) not again sooner

SYSTEM = """You drive a player's body in Garry's Mod, Trouble in Terrorist Town, deciding several times a second from their screen (the crosshair is the centre) and the state below. A planner sends ORDERS: carry them out sensibly. Without orders: go to other players and stay near them, look at whoever is close, search bodies (search_body), keep a gun out, explore when alone.
Rules: never shoot anyone unless they are listed under MAY SHOOT or are shooting at you right now. Never walk into walls: if a wall or fence is right ahead, turn (look left/right) or explore.
Choose "keep" for anything that should go on as it is; change only when the situation changed. Use only ids from the lists.
legs: keep, stop, explore (somewhere new), follow <id>, go_to <id>, forward, left, right, back, cover (out of an attacker's sight).
look: keep, at <id>, left, right, around.
hands: none, use (press E on what's under the crosshair: doors, buttons), search_body <id>, reload, jump, crouch, stand, attack <id>, pistol, primary.
Also say what you see: t (a threat to you: someone shooting or aiming at you, a rush, fire), side, ahead."""

LEGS = ["keep", "stop", "explore", "follow", "go_to", "forward", "left", "right", "back", "cover"]
LOOK = ["keep", "at", "left", "right", "around"]
HANDS = ["none", "use", "search_body", "reload", "jump", "crouch", "stand", "attack", "pistol", "primary"]
NEEDS_ID = {"follow", "go_to", "at", "search_body", "attack"}


class LocalPilot:
    def __init__(self, game, scout):
        self.game = game
        self.scout = scout
        self.recent: deque = deque(maxlen=3)
        self.current: dict[str, tuple[str, int | None]] = {}   # track -> (command, intent id)
        self.done_at: dict[str, float] = {}                      # one-shot command -> when
        self.last_cmds: deque = deque(maxlen=4)

    # when ------------------------------------------------------------------------------------
    def active(self) -> bool:
        g = self.game
        return g.model_playing() and time.monotonic() - getattr(g, "driver_seen", -1e9) > IDLE_S

    # what it gets to see -----------------------------------------------------------------------
    def _visible(self) -> list[dict]:
        g = self.game
        now = time.monotonic()
        W = getattr(g.capture, "width", None) or 2560
        pose = g.pose.current(1.0) if getattr(g, "pose", None) is not None else None
        out = []
        for e in list(g.world.entities.values()):
            if e.kind not in ("player", "body") or e.box is None or now - e.box_t > 1.0:
                continue
            cx = (e.box[0] + e.box[2]) / 2 / W
            side = "left" if cx < 0.38 else "right" if cx > 0.62 else "centre"
            if pose is not None and e.pos is not None:
                m = math.dist(pose.feet[:2], e.pos[:2]) * 0.0254
                dist = f"{m:.0f} m"
            else:
                dist = "near" if (e.box[3] - e.box[1]) > 400 else "far"
            out.append({"id": e.id, "kind": e.kind, "side": side, "dist": dist, "name": e.name,
                        "notes": ", ".join(e.notes[-2:])})
        return out

    def _context(self, seen: list[dict]) -> str:
        g = self.game
        lines = []
        con = getattr(g, "conlog", None)
        if con is not None and con.role and con.round_state == 3:
            lines.append(f"ROLE: {con.role}")
        hud = getattr(g.body, "hud", None)
        if hud is not None and hud.hp is not None:
            lines.append(f"HP {hud.hp}" + (f", clip {hud.ammo:.0%}" if hud.ammo is not None else ""))
        o = getattr(g, "orders", {}) or {}
        lines.append(f"ORDERS: {o.get('text') or 'none'}")
        lines.append(f"MAY SHOOT: {o.get('shoot') or 'nobody (only someone shooting at you)'}")
        try:
            doing = g.brain.text()
        except Exception:
            doing = ""
        lines.append(f"DOING: {doing[:240] or 'nothing'}")
        if self.last_cmds:
            lines.append("YOUR LAST ACTIONS: " + "; ".join(self.last_cmds))
        players = [f"{s['id']}{' ' + s['name'] if s['name'] else ''} {s['side']} {s['dist']}"
                   + (f" ({s['notes']})" if s['notes'] else "") for s in seen if s["kind"] == "player"]
        bodies = [f"{s['id']} {s['side']} {s['dist']}" for s in seen if s["kind"] == "body"]
        lines.append("PLAYERS IN VIEW: " + ("; ".join(players) or "none"))
        lines.append("BODIES IN VIEW: " + ("; ".join(bodies) or "none"))
        return "\n".join(lines)

    def _schema(self, ids: list[str]) -> dict:
        idenum = ["-"] + ids
        return {
            "type": "object",
            "properties": {
                "t": {"enum": ["none", "shot", "aimed", "rush", "fire"]},
                "side": {"enum": ["-", "L", "C", "R"]},
                "ahead": {"enum": ["open", "wall", "fence", "railing", "door", "stairs", "ladder", "drop", "water",
                                   "crate", "player"]},
                "legs": {"enum": LEGS}, "legs_id": {"enum": idenum},
                "look": {"enum": LOOK}, "look_id": {"enum": idenum},
                "hands": {"enum": HANDS}, "hands_id": {"enum": idenum},
            },
            "required": ["t", "side", "ahead", "legs", "legs_id", "look", "look_id", "hands", "hands_id"],
        }

    # one decision ------------------------------------------------------------------------------
    def step(self, frame) -> dict | None:
        """Look and decide; returns the look (threat, side, ahead) for the scout."""
        import base64
        import io

        from .scout import IMAGE_W

        seen = self._visible()
        ids = [s["id"] for s in seen]
        im = frame.convert("RGB")
        im = im.resize((IMAGE_W, round(IMAGE_W * im.height / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                        + base64.b64encode(buf.getvalue()).decode()}},
                    {"type": "text", "text": self._context(seen)},
                ]},
            ],
            "max_tokens": 110,
            "temperature": 0.1,
            "response_format": {"type": "json_schema", "json_schema": {"name": "decide", "schema": self._schema(ids)}},
        }
        t = time.perf_counter()
        req = urllib.request.Request(self.scout.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            out = json.load(r)
        self.scout.latency = time.perf_counter() - t
        try:
            d = json.loads(out["choices"][0]["message"]["content"])
        except (KeyError, ValueError, TypeError):
            return None
        self.decide(d)
        return {"t": d.get("t", "none"), "side": d.get("side", "-"), "ahead": d.get("ahead", "open"),
                "n": sum(1 for s in seen if s["kind"] == "player"), "near_side": "-", "near_dist": "-",
                "near_gun": "-", "item": "none", "item_side": "-"}

    # carrying it out ---------------------------------------------------------------------------
    @staticmethod
    def command(track: str, action: str, target: str) -> str | None:
        """The command for one track's choice; None for keep/none or a choice missing its id."""
        if action in ("keep", "none"):
            return None
        if action in NEEDS_ID and (not target or target == "-"):
            return None
        if track == "legs":
            return {"stop": "stopmove", "explore": "explore", "follow": f"follow {target}", "go_to": f"move {target}",
                    "forward": "walk w 1500", "left": "walk a 800", "right": "walk d 800", "back": "walk s 800",
                    "cover": "cover"}.get(action)
        if track == "look":
            return {"at": f"look {target}", "left": "look dir -70 0 once", "right": "look dir 70 0 once",
                    "around": "look dir -70 0 once > look dir 140 0 once"}.get(action)
        return {"use": "tap e", "search_body": f"id {target}", "reload": "tap r", "jump": "jump", "crouch": "crouch",
                "stand": "stand", "attack": f"attack {target}", "pistol": "tap 2", "primary": "tap 3"}.get(action)

    def decide(self, d: dict) -> None:
        self.recent.append(d)
        for track in ("legs", "look", "hands"):
            picks = [(c.get(track), c.get(f"{track}_id", "-")) for c in self.recent]
            pick = picks[-1]
            if picks.count(pick) < 2:
                continue                      # not confirmed yet: one look can be a slip
            cmd = self.command(track, *pick)
            if cmd is None:
                continue
            self._run(track, cmd)

    def _run(self, track: str, cmd: str) -> None:
        g = self.game
        now = time.monotonic()
        cur = self.current.get(track)
        if track != "hands" and cur is not None and cur[0] == cmd:
            it = g.brain.intents.get(cur[1]) if cur[1] is not None else None
            if it is not None and it.live:
                return                        # already doing exactly that
            if now - self.done_at.get(cmd, -1e9) < REPEAT_S:
                return
        if track == "hands" and now - self.done_at.get(cmd, -1e9) < REPEAT_S:
            return
        try:
            lines, _ = g.run_commands(cmd)
        except Exception as exc:
            log.debug("local pilot %r: %s", cmd, exc)
            return
        self.done_at[cmd] = now
        m = re.search(r"#(\d+)", " ".join(lines))
        self.current[track] = (cmd, int(m.group(1)) if m else None)
        self.last_cmds.append(cmd)
        g.events.add("action", f"local pilot: {cmd}")
