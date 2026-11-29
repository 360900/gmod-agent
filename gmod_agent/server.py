"""MCP server (streamable HTTP) plus the web UI, sharing one port."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import secrets
import signal
import threading
import time
from pathlib import Path

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.utilities.types import Image
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse

from . import audio, view
from .game import Config, Game, InputBlocked

log = logging.getLogger("gmod_agent")
WEB_DIR = Path(__file__).parent / "web"
SHUTDOWN = threading.Event()
CHAT_GAP = 10.0  # seconds between chat messages (no spam); voice lines are paced by the speech queue

# Short on purpose: Claude Code shows only the first 4096 characters of a server's instructions.
# The whole brief, the commands and the guide reach the models as their system prompt
# (`gmod-agent play`, see runner.py) or through `guide()` (interactive use).
INSTRUCTIONS = {
    "solo": "You are playing Garry's Mod, Trouble in Terrorist Town, on a live server with real people. "
            "Call `guide` once at the start (and again after your context is compacted): it holds your brief, "
            "every command and this server's rules. Then loop without stopping: every turn is one tool call, "
            "no text. Images are {width} px wide with the crosshair at the centre.",
    "pilot": "You are the pilot: you drive the player's body through `act`. Your brief, the commands and the "
             "server rules are in your system prompt; `guide('commands')` repeats the commands. Images are "
             "{width} px wide with the crosshair at the centre.",
    "strategist": "You are the strategist: you set ORDERS with `set_orders`. Your brief and the server rules "
                  "are in your system prompt. Images are {width} px wide.",
    "voice": "You are the voice: you do all the talking with `say`. Your brief and the server rules are in "
             "your system prompt.",
}


ROLE_TOOLS = {
    "solo": {"look", "act", "zoom", "wait_for", "say", "chat", "remember", "guide", "focus_game", "wait_for_focus",
             "evidence"},
    "pilot": {"look", "act", "zoom", "wait_for", "guide", "focus_game", "wait_for_focus", "evidence"},
    "strategist": {"look", "zoom", "wait_for", "remember", "guide", "set_orders", "wait_for_focus", "evidence"},
    "voice": {"look", "zoom", "wait_for", "say", "chat", "guide", "wait_for_focus"},
}



WAKE_ANY = frozenset({"sound", "heard", "callout", "instinct", "hit", "status", "system", "intent", "note", "chat",
                      "scout"})


def wait_kinds(what: str, role: str = "solo") -> tuple[set[str], str | None]:
    """The events that end a wait_for: 'any' = everything that may call for a new decision (an
    intent of ours ending, orders, a hit, a voice, the scout's callouts: those only for whoever
    drives the body), 'sound', 'voice', or a sound-label regex."""
    if what in ("any", "", "*"):
        kinds = set(WAKE_ANY)
        if role not in ("solo", "pilot"):
            kinds.discard("scout")
        return kinds, None
    if what == "sound":
        return {"sound"}, None
    if what == "voice":
        return {"heard", "callout"}, None
    return {"sound"}, what

def build(game: Game, role: str = "solo") -> MCPServer:
    width = game.cfg.image_width
    instructions = INSTRUCTIONS[role].replace("{width}", str(width))
    if game.cfg.player_name:
        name = game.cfg.player_name
        short = [w for w in re.findall(r"[A-Za-z]{3,}", name) if w.lower() != name.lower()]
        forms = f" or a part of it ({', '.join(chr(34) + w + chr(34) for w in short)})" if short else ""
        instructions = (f"Your in-game name is \"{name}\": that is you in chat, kill messages, the scoreboard "
                        f"and when players address you by voice. Answer when someone uses that name{forms}; "
                        f"when another player's name shares that part, answer only if it's clearly you. "
                        f"Ignore anyone who calls you bot or AI.\n\n") + instructions
    mcp = MCPServer(f"gmod-agent-{role}" if role != "solo" else "gmod-agent", instructions=instructions)
    # Only the agent that aims may move the aim reference: the strategist's and the voice's looks
    # would otherwise remap the pilot's next aimat/goto pixels onto their newer view.
    record = role in ("pilot", "solo")
    own_frame: dict = {}            # the strategist's and the voice's last frame, for zoom

    def tool(fn):
        """Register a tool only for the roles that have it."""
        if fn.__name__ in ROLE_TOOLS[role]:
            return mcp.tool(structured_output=False)(fn)
        return fn

    def snapshot(after=None):
        try:
            data, proj = game.snapshot(after, record=record)
        except InputBlocked:
            return None, None   # the Steam overlay is open: no picture of it goes out
        if not record:
            own_frame["frame"] = game.capture.frame(timeout=0.1)
            own_frame["proj"] = proj
        return data, proj

    def result(lines: list[str], image: bytes | None, snaps: list[bytes] | None = None):
        game.last_call = time.monotonic()
        game.calls += 1
        if role in ("solo", "pilot"):
            game.driver_seen = game.last_call    # a model drives: the local pilot stands down
        parts: list = []
        text = "\n".join(lines)
        digest = game.digest(who=role)
        status = game.status_line()
        evidence = game.evidence.text() if role != "voice" else ""
        doing = game.brain.text() if role != "voice" else ""   # the voice narrated it otherwise
        scout = ""
        if role in ("solo", "pilot") and game.scout.last and time.monotonic() - game.scout.last_t < 3.0:
            scout = "SCOUT (now): " + game.scout.text()
        mind = "\n".join(x for x in (evidence, doing, game.world.summary(), scout) if x)
        orders = game.orders_text() if role == "pilot" else game.voice_brief() if role == "voice" else ""
        parts.append("\n".join(x for x in (orders, text, digest, mind, status) if x))
        if record and game.interact is not None:
            snaps = list(snaps or []) + game.interact.take_images()
        for s in snaps or []:
            parts.append(Image(data=s, format="jpeg"))
        if image is not None:
            parts.append(Image(data=image, format="jpeg"))
        return parts

    def blocked(exc: Exception):
        game.last_call = time.monotonic()
        if role in ("solo", "pilot"):
            game.driver_seen = game.last_call
        return [f"BLOCKED: {exc}\n{game.status_line()}"]

    def note_event(kind: str, text: str, **data):
        game.events.add(kind, text, **data)

    def identify(ctx: Context | None) -> None:
        """Remember which client plays, to pick how its context gets compacted."""
        if ctx is None:
            return
        name = ""
        try:
            params = ctx.session.client_params
            if params is not None:
                name = params.client_info.name
        except AttributeError:
            pass
        if not name:
            name = ((ctx.headers or {}).get("user-agent") or "").split("/")[0]
        if name:
            game.client_name = name

    @tool
    async def look(note: str = "", ctx: Context = None) -> list:
        """Get the current frame and everything that happened since your last call.
        `note`: optional one-line intent, shown to the human watching."""
        identify(ctx)
        if note:
            note_event("note", note)
        data, _ = await anyio.to_thread.run_sync(snapshot)
        return result([], data)

    @tool
    async def act(commands: str, note: str = "", look: bool = True, ctx: Context = None) -> list:
        """Tell the body what to do, then get a fresh frame. Commands separated by ';' run side
        by side as intents (move, look, follow, attack, crouch, id, use, ...; '>' chains them),
        raw input (tap, click, ...) runs at once. Example: "crouch; id b2 > attack p4".
        guide('commands') lists them all. `note`: one-line intent shown to the human watching.
        `look`: set false to skip the frame when you don't need to see the result."""
        identify(ctx)
        if note:
            note_event("note", note)
        note_event("action", commands)
        try:
            lines, snaps = await anyio.to_thread.run_sync(game.run_commands, commands)
        except InputBlocked as exc:
            return blocked(exc)
        image = None
        if look:
            t = time.monotonic() + game.cfg.look_delay_ms / 1000
            await anyio.sleep(game.cfg.look_delay_ms / 1000)
            image, _ = await anyio.to_thread.run_sync(snapshot, t)
        return result(lines, image, snaps)

    @tool
    async def zoom(x: float, y: float, factor: float = 3.0) -> list:
        """Magnify the last image around pixel (x, y) at full game resolution (factor 2-8).
        Coordinates in the zoomed image are NOT valid for aimat; aim using the normal image."""
        frame = game.model_frame if record else own_frame.get("frame")
        proj = game.model_proj if record else own_frame.get("proj")
        if frame is None:
            return ["No image yet; call look first."]
        factor = max(1.5, min(8.0, factor))
        data = await anyio.to_thread.run_sync(lambda: view.crop_zoom(frame, x, y, factor, 768, proj.width))
        return [f"zoom x{factor:g} around ({x:g},{y:g})", Image(data=data, format="jpeg")]

    @tool
    async def wait_for(what: str = "any", timeout: float = 5.0, look: bool = True) -> list:
        """Wait until something happens instead of polling: `what` is 'any' (sounds, voice,
        getting hit, instincts, role changes, orders, one of your intents ending), 'sound',
        'voice' (someone talks), or a regex matched against sound labels (e.g. 'gun|explosion').
        Returns early on the first match, else after `timeout` seconds (max 15)."""
        timeout = max(0.1, min(15.0, timeout))
        if game.paused or game.overlay_open or not game.focus.focused:
            # nothing can happen for us while paused: wait for that to end instead of polling
            await anyio.to_thread.run_sync(lambda: game.focus.wait_focused(timeout))
            if game.paused or game.overlay_open or not game.focus.focused:
                return [f"BLOCKED: {('paused from the web UI' if game.paused else 'the game is not in front')}; "
                        f"call wait_for_focus.\n{game.status_line()}"]
        kinds, label = wait_kinds(what, role)
        hits = await anyio.to_thread.run_sync(game.wait_for_event, kinds, label, timeout, role)
        image = None
        if look:
            image, _ = await anyio.to_thread.run_sync(snapshot)
        return result([] if hits else [f"Nothing matching '{what}' within {timeout:g}s."], image)

    spoke = {"say": 0.0, "chat": 0.0}

    def dead_silence() -> str | None:
        """Dead players only reach other dead players, and talking about the round is ghosting."""
        if game.body.dead:
            return "Not sent: you're dead. Wait quietly with wait_for until the next round starts."
        return None

    def too_soon(kind: str) -> str | None:
        """The server bans chat spam: one chat line per 10 s."""
        gap = CHAT_GAP
        left = gap - (time.monotonic() - spoke[kind])
        if left > 0:
            return (f"Not sent: you spoke {gap - left:.0f}s ago. The server bans spam; wait {left:.0f}s, "
                    "and only speak when it adds something.")
        spoke[kind] = time.monotonic()
        return None

    @tool
    async def say(text: str, team: bool = False) -> list:
        """Speak in voice chat (text-to-speech, push-to-talk handled). team=true as Traitor
        talks to Traitors only. Returns immediately; you can keep acting while it talks. Lines
        are spoken in turn, with a short pause between them and never over other people; if
        several wait, only the newest two are kept."""
        if game.speech is None or not game.speech.can_speak:
            return ["Voice is unavailable: " + (game.speech.why_not if game.speech else "not started")]
        try:
            game.check_input()
        except InputBlocked as exc:
            return blocked(exc)
        if refusal := dead_silence():
            return [refusal]
        waiting = game.speech.say(text, team)
        when = f" (after {waiting} line{'s' if waiting > 1 else ''} before it)" if waiting else ""
        return result([f"speaking{' to Traitors' if team else ''}{when}: {text}"], None)

    @tool
    async def chat(text: str, team: bool = False) -> list:
        """Type a message in text chat (team=true for team/traitor chat). At most one per 10 s."""
        text = text.replace("\n", " ")[:200]
        if refusal := dead_silence() or too_soon("chat"):
            return [refusal]

        def run():
            game.check_input()
            game.check_overlay_now()   # typing into an open Steam overlay would message a friend
            with game.act_lock:
                # nothing else may press keys while the chat box is open (they'd be typed into
                # it): the brain holds still while `typing` is set, and resumes afterwards
                game.typing.set()
                try:
                    time.sleep(0.05)              # the brain's current tick lets go of its keys
                    game.input.release_all()
                    return game.input.chat(game.input.code("u" if team else "y"), text)
                finally:
                    game.typing.clear()

        try:
            text = await anyio.to_thread.run_sync(run)
        except InputBlocked as exc:
            return blocked(exc)
        except ValueError as exc:
            return [f"Could not type that: {exc}"]
        note_event("said", f"{'team ' if team else ''}chat: {text}")
        return result([f"chat sent: {text}"], None)

    @tool
    async def remember(note: str) -> str:
        """Save a short note that survives context compaction at the end of each round: things
        worth knowing in later rounds (who plays fair, who RDMs, map knowledge, lessons). Keep
        each note to one line."""
        game.remember(note)
        return f"Saved ({len(game.notes)} notes)."

    @tool
    async def evidence(kind: str, who: str = "", why: str = "") -> str:
        """Record what this round has shown, so it isn't forgotten: kind is 'innocent' (proven:
        tested, cleared by a body search), 'detective', 'traitor' (proven), 'kos' (a KOS you
        call or hear), 'clear' (cancel a KOS on someone), 'dead', 'suspect' or 'note'. `who`: the
        player name; `why`: the reason in a few words. Returns the round's evidence so far."""
        msg = game.evidence.mark(kind, who, why)
        return msg + "\n" + (game.evidence.text() or "(nothing yet this round)")

    @tool
    async def guide(topic: str = "") -> str:
        """TTT knowledge: roles, keys, HUD, weapons, shop items, bodies and DNA, karma, talking,
        what to do when, menus, and this server's rules. Empty topic = everything (read it once
        at the start); otherwise a word to match against section titles, e.g. 'shop', 'traitor',
        'menus', 'rules'."""
        return knowledge(topic)

    @tool
    async def set_orders(orders: str, goal: str = "", situation: str = "", shoot: str = "",
                         callout: str = "") -> str:
        """Replace the pilot's orders. `orders`: short, concrete and visual: what to do now, where
        to go, whom to follow. `goal`: what you are trying to achieve and why. `situation`: one
        line on the round so far (role, KOS list with reasons, suspects, bodies). `shoot`: who the
        pilot may shoot right now, by name and look, with the reason ("Bob, red shirt: KOS, killed
        Alice"); empty = nobody. The pilot's attack, shoot and fire commands are refused unless
        this names someone, or it hears gunshots and gets hit (self-defense). `callout`: something the
        voice agent should say now (a KOS with its reason, a warning); empty = nothing."""
        game.set_orders(orders, situation, goal, shoot)
        if callout.strip():
            game.events.add("callout", " ".join(callout.split())[:300])
        return "Orders published."

    @tool
    async def focus_game() -> list:
        """Bring the game window to the front. Only at the start of a session or when the
        user asks; if focus was lost mid-game, the user did that on purpose."""
        ok = await anyio.to_thread.run_sync(game.focus.activate)
        return [("Game focused." if ok else "Could not focus the game window.") + "\n" + game.status_line()]

    @tool
    async def wait_for_focus(timeout: float = 60.0) -> list:
        """Block until the game is focused and not paused (max 300 s). Call this whenever a tool
        says BLOCKED, and keep calling it; never stop playing because of a pause."""
        deadline = time.monotonic() + max(1.0, min(300.0, timeout))

        def wait():
            while time.monotonic() < deadline:
                if (game.focus.wait_focused(min(1.0, deadline - time.monotonic())) and not game.paused
                        and not game.overlay_open):
                    return True
                time.sleep(0.2)
            return False

        ok = await anyio.to_thread.run_sync(wait)
        if ok:
            image, _ = await anyio.to_thread.run_sync(snapshot)
            return result(["Game focused, you can continue."], image)
        return [f"Still not available ({game.status_line()}). Wait again or stop."]

    if role != "solo":
        return mcp

    # web UI ----------------------------------------------------------------------------
    @mcp.custom_route("/", methods=["GET"])
    async def index(_: Request) -> Response:
        return FileResponse(WEB_DIR / "index.html")

    @mcp.custom_route("/gmod-agent-overlay", methods=["GET"])
    async def overlay_page(_: Request) -> Response:
        return FileResponse(WEB_DIR / "index.html")

    @mcp.custom_route("/assets/{name}", methods=["GET"])
    async def asset(request: Request) -> Response:
        path = (WEB_DIR / request.path_params["name"]).resolve()
        if path.parent != WEB_DIR.resolve() or not path.is_file():
            return Response(status_code=404)
        return FileResponse(path)

    @mcp.custom_route("/stream.mjpg", methods=["GET"])
    async def stream(request: Request) -> Response:
        fps = float(request.query_params.get("fps", 20))
        width = int(request.query_params.get("w", 1280))

        async def gen():
            last = 0.0
            while not SHUTDOWN.is_set():
                if await request.is_disconnected():
                    break
                start = time.monotonic()
                data = await anyio.to_thread.run_sync(lambda: _jpeg(game, width, last))
                last = start
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                await anyio.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @mcp.custom_route("/api/model.jpg", methods=["GET"])
    async def model_jpg(_: Request) -> Response:
        if not game.model_image:
            return Response(status_code=404)
        return Response(game.model_image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @mcp.custom_route("/api/state", methods=["GET"])
    async def state(_: Request) -> Response:
        an = game.analyzer
        now = time.monotonic()
        live = []
        if an:
            for tr in list(an.tracks.values()):
                live.append(tr.ev.as_dict())
        return JSONResponse({
            "focused": game.focus.focused, "focus_backend": game.focus.backend,
            "active_window": game.focus.active_caption or game.focus.active_class,
            "paused": game.paused, "pitch": round(game.input.pitch, 1), "held": game.held_names(),
            "acting": game.act_lock.locked(), "speaking": bool(game.speech and game.speech.speaking),
            "listening": bool(game.speech and game.speech.can_listen),
            "hfov": round(view.Projection(game.fov, game.capture.width or 16, game.capture.height or 9).hfov, 1),
            "model_image_id": game.model_image_id, "markers": game.model_markers,
            "model_size": [game.model_proj.width, game.model_proj.height] if game.model_proj else None,
            "level_db": round(an.level_db, 1) if an else None,
            "directions": [round(float(v), 1) for v in an.histogram_db] if an else [],
            "direction_centers": [float(c) for c in audio.DIR_CENTERS],
            "live_sounds": live,
            "hud": {"role": game.body.hud.role, "hp": game.body.hud.hp, "ammo": game.body.hud.ammo},
            "walking": game.body.walking(), "shooting": game.body.shooting, "instincts": game.body.instincts,
            "space": game.depth.text().removeprefix("space: ") if getattr(game, "depth", None) else "",
            "where": " ".join(x for x in ((game.pose.text() if game.pose else ""),
                                          (game.maps.text() if game.maps else "")) if x),
            "doing": game.brain.text().removeprefix("DOING: "),
            "known": game.world.summary().removeprefix("KNOWN: "),
            "last_call_ago": round(now - game.last_call, 1),
            "links": game.links.status if game.links else {},
            # no frame yet (Windows: the game isn't in front) is infinite age, which JSON can't carry
            "capture_fps_age": (round(game.capture.frame_age, 3)
                                if game.capture.frame_age != float("inf") else None),
        })

    @mcp.custom_route("/api/events", methods=["GET"])
    async def events(request: Request) -> Response:
        after = int(request.query_params.get("after", 0))

        async def gen():
            cursor = after
            while not SHUTDOWN.is_set() and not await request.is_disconnected():
                items = game.events.since(cursor)
                if items:
                    now = time.monotonic()
                    cursor = items[-1].id
                    yield "data: " + json.dumps([e.as_dict(now) for e in items[-200:]]) + "\n\n"
                else:
                    yield ": ping\n\n"
                await asyncio.sleep(0.15)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @mcp.custom_route("/api/calibrate", methods=["POST"])
    async def calibrate_route(_: Request) -> Response:
        from . import calibrate

        if game.act_lock.locked():
            return JSONResponse({"error": "busy: an action is running"}, status_code=409)
        if not await anyio.to_thread.run_sync(game.focus.wait_focused, 30.0):
            return JSONResponse({"error": "the game window was not focused within 30 s"}, status_code=409)
        lines: list[str] = []
        try:
            res = await anyio.to_thread.run_sync(lambda: calibrate.run(game, lines.append))
        except (InputBlocked, calibrate.NotResponding) as exc:
            return JSONResponse({"error": str(exc), "log": lines}, status_code=409)
        game.events.add("system", "Calibration: " + "; ".join(lines))
        return JSONResponse({"result": res, "log": lines})

    @mcp.custom_route("/api/briefing", methods=["GET"])
    async def briefing(_: Request) -> Response:
        """For the runner: notes for a fresh session; also its heartbeat."""
        game.runner_seen = time.monotonic()
        return JSONResponse({"notes": game.notes, "round": game.round_no, "client": game.client_name,
                             "name": game.cfg.player_name})

    @mcp.custom_route("/api/overlay", methods=["POST"])
    async def open_overlay(request: Request) -> Response:
        base = f"{request.url.scheme}://{request.url.netloc}/"
        try:
            await anyio.to_thread.run_sync(game.open_overlay, base)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"ok": True})

    @mcp.custom_route("/api/pause", methods=["POST"])
    async def pause(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        game.set_paused(bool(body.get("paused", not game.paused)))
        return JSONResponse({"paused": game.paused})

    return mcp


KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"


def knowledge(topic: str = "") -> str:
    """The brief for interactive play, the commands, the TTT guide and the server rules: whole,
    or the sections whose title matches `topic` (e.g. 'commands', 'shop', 'rules')."""
    texts = [(KNOWLEDGE_DIR / n).read_text() for n in ("commands.md", "ttt.md", "server_rules.md")]
    if not topic.strip():
        texts.insert(0, "# Your brief\n\n" + (KNOWLEDGE_DIR / "solo_system.md").read_text())
    if not topic.strip():
        return "\n\n".join(texts)
    sections: list[str] = []
    for text in texts:
        doc_title = text.splitlines()[0]
        parts = re.split(r"(?m)^(?=## )", text)
        for part in parts[1:]:
            title = part.splitlines()[0]
            if topic.lower() in title.lower() or topic.lower() in doc_title.lower():
                sections.append(part.strip())
    if not sections:
        titles = [p.splitlines()[0][3:] for t in texts for p in re.split(r"(?m)^(?=## )", t)[1:]]
        return f"No section matches '{topic}'. Sections: " + ", ".join(titles)
    return "\n\n".join(sections)


class TokenGate:
    """Requests from other machines must carry the access token (?token=..., then a cookie, or
    an Authorization: Bearer header). The web UI can pause the bot and the MCP endpoint drives
    the game, so nobody else on the network may use them. This machine is always allowed."""

    COOKIE = "gmodagent_token"

    def __init__(self, app, token: str):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        host = (scope.get("client") or ("", 0))[0]
        if host in ("127.0.0.1", "::1", "localhost"):
            return await self.app(scope, receive, send)
        from http.cookies import SimpleCookie
        from urllib.parse import parse_qs

        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
        query = parse_qs(scope.get("query_string", b"").decode()).get("token", [""])[0]
        cookie = SimpleCookie(headers.get("cookie", ""))
        cookie_tok = cookie[self.COOKIE].value if self.COOKIE in cookie else ""
        bearer = headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not any(secrets.compare_digest(t, self.token) for t in (query, cookie_tok, bearer) if t):
            body = b"gmod-agent: open the link that includes the access token."
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"text/plain"), (b"content-length", str(len(body)).encode())]})
            return await send({"type": "http.response.body", "body": body})
        if query:  # remember the token so links inside the UI work without it
            async def send_with_cookie(msg):
                if msg["type"] == "http.response.start":
                    msg = dict(msg, headers=list(msg.get("headers", [])) + [
                        (b"set-cookie", f"{self.COOKIE}={self.token}; Path=/; HttpOnly; SameSite=Strict".encode())])
                await send(msg)
            return await self.app(scope, receive, send_with_cookie)
        return await self.app(scope, receive, send)


def combined_app(game: Game, solo: MCPServer):
    """One web app with the solo MCP endpoint (/mcp), the two-agent endpoints
    (/pilot/mcp, /strategist/mcp) and the web UI."""
    from contextlib import AsyncExitStack, asynccontextmanager

    from starlette.applications import Starlette

    apps = [solo.streamable_http_app(host="127.0.0.1")]
    for role in ("pilot", "strategist", "voice"):
        apps.append(build(game, role).streamable_http_app(streamable_http_path=f"/{role}/mcp", host="127.0.0.1"))

    @asynccontextmanager
    async def lifespan(_app):
        async with AsyncExitStack() as stack:
            for a in apps:
                await stack.enter_async_context(a.router.lifespan_context(a))
            yield

    routes = [r for a in apps[1:] for r in a.routes] + list(apps[0].routes)
    return Starlette(routes=routes, lifespan=lifespan)


def lan_addresses() -> list[tuple[str, str]]:
    """(interface, IPv4) of real network interfaces (no Docker bridges or loopback)."""
    import subprocess
    import sys

    if sys.platform == "win32":
        import socket

        try:
            ips = {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
        except OSError:
            ips = set()
        return [("lan", ip) for ip in sorted(ips) if not ip.startswith("127.")]
    out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True).stdout
    res = []
    for line in out.splitlines():
        parts = line.split()
        iface, ip = parts[1], parts[3].split("/")[0]
        if not iface.startswith(("docker", "br-", "veth", "virbr", "lxc")):
            res.append((iface, ip))
    return res


def _jpeg(game: Game, width: int, after: float) -> bytes:
    import io

    from PIL import Image as PILImage

    frame = game.capture.frame(after=after, timeout=0.5)
    h = round(frame.height * width / frame.width)
    buf = io.BytesIO()
    frame.resize((width, h), PILImage.BILINEAR, reducing_gap=2.0).save(buf, "JPEG", quality=70)
    return buf.getvalue()


def calibrate_cli(argv: list[str]) -> None:
    import urllib.error
    import urllib.request

    p = argparse.ArgumentParser(prog="gmod-agent calibrate",
                                description="Measure aim accuracy in the running game (the daemon must be running).")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)
    print("Switch to Garry's Mod now and stand still facing a detailed wall or scene (no menus open).")
    print("Your view will spin twice and nudge a few degrees. Waiting up to 30 s for the game to be focused...")
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/api/calibrate", method="POST", data=b"")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        data = json.loads(exc.read() or b"{}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"Cannot reach the daemon on port {args.port}: {exc.reason}")
    for line in data.get("log", []):
        print(" ", line)
    if "error" in data:
        raise SystemExit("Calibration failed: " + data["error"])
    r = data["result"]
    if "yaw_scale" in r:
        print(f"Yaw: x{r['yaw_scale']:.4f} (1.0000 = your game config is exact)")
    if "pitch_scale" in r:
        print(f"Pitch: x{r['pitch_scale']:.4f}")
    if "fov_check" in r:
        print(f"FOV check: {r['fov_check']:.3f} (1.000 = pixel aiming is exact)")
    if r.get("acceleration_suspected"):
        print("Fast and slow turns differ: mouse acceleration is active. Turn it off (m_rawinput 1, "
              "m_customaccel 0 in the game, flat profile for the 'gmod-agent mouse' device).")
    print("Saved: " + ", ".join(r["saved"]) if r["saved"] else
          "Nothing saved: the measurements were inconsistent. Stand still facing a static scene and retry.")


def main() -> None:
    import sys

    if sys.argv[1:2] == ["calibrate"]:
        return calibrate_cli(sys.argv[2:])
    if sys.argv[1:2] == ["train-sounds"]:
        from .train_sounds import main as train

        return train(sys.argv[2:])
    if sys.argv[1:2] == ["play"]:
        from .runner import main as play

        return play(sys.argv[2:])
    if sys.argv[1:2] == ["map"]:
        from .world.cli import main as map_cli

        return map_cli(sys.argv[2:])
    p = argparse.ArgumentParser(prog="gmod-agent", description="Let an LLM play Garry's Mod through MCP.",
                                epilog="Run 'gmod-agent calibrate' while the daemon runs to measure aim accuracy.")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; the web UI can pause input)")
    p.add_argument("--auth", action=argparse.BooleanOptionalAction, default=None,
                   help="require the access token from other devices (default on; --no-auth for a trusted "
                        "network; remembered)")
    p.add_argument("--lan", action=argparse.BooleanOptionalAction, default=None,
                   help="serve on all interfaces (0.0.0.0) so phones and tablets can open the web UI, "
                        "behind an access token; remembered (--no-lan to stop)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--game-dir", type=Path, help="garrysmod/ folder (auto-detected from Steam)")
    p.add_argument("--window-class", default=Config.window_class, help="regex for the game window class")
    p.add_argument("--fov", type=float, help="fov_desired (default: from the game config)")
    p.add_argument("--sensitivity", type=float, help="mouse sensitivity (default: from the game config)")
    p.add_argument("--image-width", type=int, default=Config.image_width,
                   help="width of frames sent to the model (smaller is faster)")
    p.add_argument("--ptt-key", default=Config.ptt_key, help="push-to-talk key bound to +voicerecord")
    p.add_argument("--gpu-voice", action="store_true",
                   help="speak with the GPU (faster; off by default, see README)")
    p.add_argument("--voice", help="TTS voice: pocket (MrHat), pocket:<Greggy|STONE|developer-1|file.wav>, "
                                   "kokoro:am_michael, piper:0 (remembered)")
    p.add_argument("--name", help="your in-game name, so the model recognizes itself (remembered)")
    p.add_argument("--scout", help="fast vision callouts for the pilot from a small local vision model: auto "
                                   "(llama.cpp's `llama serve` with Qwen3.5-2B, if installed), off, or an "
                                   "OpenAI-compatible chat URL (remembered)")
    p.add_argument("--voice-device", help="Windows: playback device for the voice, a virtual cable "
                                          "(default: the first VB-CABLE / Virtual Audio Cable found)")
    p.add_argument("--rvc-model", help="Applio voice model (name under Applio's logs, or a .pth) the "
                                       "voice is converted to; 'none' turns it off (remembered)")
    p.add_argument("--rvc-pitch", type=int, help="pitch shift in semitones for --rvc-model (remembered)")
    p.add_argument("--always-move", action=argparse.BooleanOptionalAction, default=None,
                   help="keep walking between model turns, avoiding walls and looking around "
                        "(the model can still `roam off`); remembered")
    p.add_argument("--keyboard-layout", help="XKB layout for typing chat, e.g. de or fr(azerty) (default: detected)")
    p.add_argument("--no-focus-guard", action="store_true", help="send input even if the game is not focused")
    p.add_argument("--no-instincts", action="store_true", help="disable the fast local reactions")
    p.add_argument("--compact", default="auto",
                   help="at every round end: auto (opencode: compact the session; Claude Code: fresh "
                        "session via `gmod-agent play`), opencode, none, or a shell command")
    p.add_argument("--no-listen", action="store_true")
    p.add_argument("--no-speak", action="store_true")
    p.add_argument("--no-hear-voice", action="store_true",
                   help="don't play the model's voice on your own speakers or headphones")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.gpu_voice:
        os.environ["GMOD_AGENT_GPU_VOICE"] = "1"
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .winutil import state_dir

    settings_file = state_dir() / "settings.json"
    try:
        settings = json.loads(settings_file.read_text())
    except (OSError, ValueError):
        settings = {}
    if args.auth is not None:
        settings["auth"] = args.auth
        settings_file.write_text(json.dumps(settings, indent=2))
    if args.lan is not None:
        settings["lan"] = args.lan
        settings_file.write_text(json.dumps(settings, indent=2))
    if settings.get("lan"):
        args.host = "0.0.0.0" if args.host == "127.0.0.1" else args.host
        if not settings.get("token"):
            settings["token"] = secrets.token_urlsafe(12)
            settings_file.write_text(json.dumps(settings, indent=2))
    for key in ("name", "voice", "rvc_model", "rvc_pitch", "always_move", "scout"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
            settings_file.write_text(json.dumps(settings, indent=2))
    cfg = Config(game_dir=args.game_dir, player_name=settings.get("name", ""),
                 voice=settings.get("voice", Config.voice), window_class=args.window_class, fov=args.fov,
                 sensitivity=args.sensitivity, image_width=args.image_width, ptt_key=args.ptt_key,
                 keyboard_layout=args.keyboard_layout, voice_device=args.voice_device,
                 rvc_model=None if settings.get("rvc_model") in (None, "", "none") else settings["rvc_model"],
                 rvc_pitch=int(settings.get("rvc_pitch") or 0), scout=settings.get("scout", "auto"),
                 always_move=bool(settings.get("always_move", False)), instincts=not args.no_instincts,
                 compact=args.compact, hear_voice=not args.no_hear_voice,
                 focus_guard=not args.no_focus_guard, listen=not args.no_listen, speak=not args.no_speak)
    game = Game(cfg)
    game.start()
    mcp = build(game)
    log.info("Two-agent endpoints: /strategist/mcp and /pilot/mcp")
    log.info("MCP: http://%s:%d/mcp   Web UI: http://%s:%d/", args.host, args.port, args.host, args.port)
    import uvicorn

    app = combined_app(game, mcp)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        token = settings.get("token") or secrets.token_urlsafe(12)
        if settings.get("auth", True):
            app = TokenGate(app, token)
        else:
            token = ""
            log.warning("No access token: anyone who can reach port %d can watch and control the bot", args.port)
        for iface, ip in lan_addresses():
            url = f"http://{ip}:{args.port}/" + (f"?token={token}" if token else "")
            log.info("Web UI on %s: %s", iface, url)
        lan = next((ip for iface, ip in lan_addresses() if not iface.startswith("tailscale")), None)
        if lan:
            import shutil
            import subprocess

            if shutil.which("qrencode"):
                qr = subprocess.run(["qrencode", "-t", "UTF8",
                                     f"http://{lan}:{args.port}/" + (f"?token={token}" if token else "")],
                                    capture_output=True, text=True).stdout
                print("Scan with your phone:\n" + qr, flush=True)
    # Short graceful shutdown: the video and event streams never finish on their own.
    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            SHUTDOWN.set()
            super().handle_exit(sig, frame)

    server = Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning",
                                   timeout_graceful_shutdown=2))
    def interrupt(*_):
        raise KeyboardInterrupt

    # uvicorn re-raises the signal it caught after shutting down; make that reach the cleanup
    # below instead of killing the process (SIGTERM's default) with keys possibly held.
    signal.signal(signal.SIGTERM, interrupt)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        game.stop()
        log.info("Stopped; all keys released.")
        logging.shutdown()
        # Tool calls blocked in worker threads (wait_for_focus can wait minutes) would keep
        # the process alive; everything is cleaned up by now.
        os._exit(0)


if __name__ == "__main__":
    main()
