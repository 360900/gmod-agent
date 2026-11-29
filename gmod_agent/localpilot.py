"""The local pilot: a small vision model gives the orders several times a second, and the
body carries them out on its own (behave.py).

With no model pilot connected (`gmod-agent play --duo --pilot-model local`, or none at all
while a strategist or voice agent plays), every look of the scout is also an order: the model
sees the frame and a few lines of state (role, health, the strategist's orders, the current
behaviour, the players and bodies in view with their ids, who may be shot) and picks a
behaviour (group, search, explore, hunt, cover, hold, or keep) with a target from those ids,
plus a one-shot hand action. Small models are inconsistent from one look to the next, so a
switch needs two of the last three looks to agree and the current behaviour to have run a
moment (cover and hunt switch at once). The behaviours do the moment-to-moment work properly
through the brain: routes, doors, reflexes, and a trigger that fires only at whom the orders
or self-defence allow.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.request
from collections import deque

log = logging.getLogger(__name__)

IDLE_S = 15.0           # no model pilot call for this long: the local pilot drives
REPEAT_S = 2.0          # the same one-shot action (use, reload, a slot) not again sooner

SYSTEM = """You give the orders for a player's body in Garry's Mod, Trouble in Terrorist Town, several times a second, from their screen (the crosshair is the centre) and the state below. The body carries out a behaviour on its own; you only choose which one, and change it only when the situation calls for it. A planner sends ORDERS for the round: follow them.
mode (the behaviour):
- keep: carry on with the current behaviour (the usual answer).
- group: stay with other players (with target: that player).
- search: go to bodies and search them (with target: that body).
- explore: go to parts of the map not seen lately.
- hunt: follow a player and fight them; only for someone under MAY SHOOT or someone shooting at you.
- cover: get out of an attacker's sight, at once when someone shoots or aims at you.
- hold: stay here and watch.
target: an id from the lists, or "-".
hands: none, use (E on a door or button under the crosshair), reload, pistol, primary.
Also say what you see: t (a threat to you: someone shooting or aiming at you, a rush, fire), side, ahead."""

MODES = ["keep", "group", "search", "explore", "hunt", "cover", "hold"]
HANDS = ["none", "use", "reload", "pistol", "primary"]
SWITCH_AFTER = 1.5      # a behaviour runs at least this long before a calm switch
URGENT_MODES = {"cover", "hunt"}


class LocalPilot:
    def __init__(self, game, scout):
        self.game = game
        self.scout = scout
        self.recent: deque = deque(maxlen=3)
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
        beh = getattr(g, "behave", None)
        if beh is not None:
            lines.append(f"BEHAVIOUR NOW: {beh.text() or 'none'} (for {time.monotonic() - beh.since:.0f} s)")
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
                "mode": {"enum": MODES}, "target": {"enum": idenum},
                "hands": {"enum": HANDS},
            },
            "required": ["t", "side", "ahead", "mode", "target", "hands"],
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
            "max_tokens": 80,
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
    def decide(self, d: dict) -> None:
        """Switch behaviour when two of the last three looks agree on a new one, and the current
        one had its time (an attack or cover goes at once); one-shot hands actions likewise."""
        self.recent.append(d)
        g = self.game
        beh = g.behave
        now = time.monotonic()
        picks = [(c.get("mode"), c.get("target", "-")) for c in self.recent]
        mode, target = picks[-1]
        if mode and mode != "keep" and picks.count((mode, target)) >= 2:
            if mode in ("hunt",) and (not target or target == "-"):
                pass                                   # hunt whom? not without a target
            elif (mode, target if target != "-" else None) != (beh.mode, beh.target) and (
                    mode in URGENT_MODES or now - beh.since >= SWITCH_AFTER):
                beh.set(mode, target, why="local orders")
                self.last_cmds.append(f"{mode} {target}".strip(" -"))
        hands = [c.get("hands") for c in self.recent]
        h = hands[-1]
        if h == "use" and sum(1 for c in self.recent if c.get("ahead") == "door") < 2:
            h = None                                   # E only with a door in front, not at random
        if h and h != "none" and hands.count(h) >= 2 and now - self.done_at.get(h, -1e9) >= REPEAT_S:
            cmd = {"use": "tap e", "reload": "tap r", "pistol": "tap 2", "primary": "tap 3"}.get(h)
            if cmd:
                try:
                    g.run_commands(cmd, owner="behave")
                except Exception as exc:
                    log.debug("local pilot %r: %s", cmd, exc)
                self.done_at[h] = now
                self.last_cmds.append(h)
