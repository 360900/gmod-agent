"""MCP server (streamable HTTP) plus the web UI, sharing one port."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import threading
import time
from pathlib import Path

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse

from . import audio, view
from .game import ACTIONS_HELP, Config, Game, InputBlocked, Reflex

log = logging.getLogger("gmod_agent")
WEB_DIR = Path(__file__).parent / "web"
SHUTDOWN = threading.Event()  # ends the never-ending web streams so shutdown is quick

INSTRUCTIONS = f"""\
You are playing Garry's Mod (Trouble in Terrorist Town) on a live multiplayer server with real
people, through these tools. Speed matters: every call returns a fresh frame, so plan a short
burst of actions, call act once, look at the result, repeat. Keep your thinking short.

Seeing: images are {{width}}px wide; the crosshair is the centre. Yellow rulers on the edges
are view angles in degrees (top/bottom = yaw, left/right = pitch). To aim, use
`aimat x y` with pixel coordinates of the last image (exact, accounts for any turning since),
or `aim yaw pitch` in degrees. Use zoom to inspect distant things.

Hearing: game sounds arrive as events with a bearing relative to the crosshair (+right,
-left). Stereo cannot tell front from back: '40° right' may be 140° right behind you; if
you can't see the source after facing it, turn the rest of the way. Several sounds at once
are reported separately. Voice chat from other players arrives as 'heard' events with text.
Reflexes (set_reflexes) react locally within ~50-500 ms without waiting for you; use them
for sounds you always want the same reaction to, and leave the rest to your judgement.

Talking: say() speaks in voice chat (push-to-talk is handled), chat() types in text chat.
Keep it short and natural.

Rules of TTT and of this server: don't kill people without a reason (RDM gets you banned).
As innocent/detective only shoot someone you saw kill an innocent, who shot you, or who is
proven traitor. As traitor, kill innocents without being seen and don't shoot fellow
traitors (red T icon over their heads). Identify bodies with E. Check your role on the HUD.

Menus: when a cursor or a menu is on screen (round summary, map vote, rules or idle popups,
shop, scoreboard with mouse), mouse look does nothing. Read it (zoom for small text), then
`click x y` on buttons/entries in the last image, or `tap esc` to close it. Close popups that
block your view quickly; vote in map votes if you have a preference. Don't use click x y during
normal play: it moves the cursor, not the view.

If a tool says the game is not focused or paused, the user is taking a break: stop acting
and call wait_for_focus.

{ACTIONS_HELP}
"""


def build(game: Game) -> MCPServer:
    width = game.cfg.image_width
    mcp = MCPServer("gmod-agent", instructions=INSTRUCTIONS.replace("{width}", str(width)))

    def result(lines: list[str], image: bytes | None, snaps: list[bytes] | None = None):
        game.last_call = time.monotonic()
        parts: list = []
        text = "\n".join(lines)
        digest = game.digest()
        status = game.status_line()
        parts.append("\n".join(x for x in (text, digest, status) if x))
        for s in snaps or []:
            parts.append(Image(data=s, format="jpeg"))
        if image is not None:
            parts.append(Image(data=image, format="jpeg"))
        return parts

    def blocked(exc: Exception):
        game.last_call = time.monotonic()
        return [f"BLOCKED: {exc}\n{game.status_line()}"]

    def note_event(kind: str, text: str, **data):
        game.events.add(kind, text, **data)

    @mcp.tool(structured_output=False)
    async def look(note: str = "") -> list:
        """Get the current frame and everything that happened since your last call.
        `note`: optional one-line intent, shown to the human watching."""
        if note:
            note_event("note", note)
        data, _ = await anyio.to_thread.run_sync(game.snapshot)
        return result([], data)

    @mcp.tool(structured_output=False)
    async def act(commands: str, note: str = "", look: bool = True) -> list:
        """Run a batch of input commands in order at full speed, then return a fresh frame.
        Example: "aimat 512 300; fire 3 90; down w; aim -30". See the server instructions for
        all commands. `note`: one-line intent shown to the human watching. `look`: set false
        to skip the frame (faster) when you don't need to see the result."""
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
            image, _ = await anyio.to_thread.run_sync(game.snapshot, t)
        return result(lines, image, snaps)

    @mcp.tool(structured_output=False)
    async def zoom(x: float, y: float, factor: float = 3.0) -> list:
        """Magnify the last image around pixel (x, y) at full game resolution (factor 2-8).
        Coordinates in the zoomed image are NOT valid for aimat; aim using the normal image."""
        if game.model_frame is None:
            return ["No image yet; call look first."]
        factor = max(1.5, min(8.0, factor))
        data = await anyio.to_thread.run_sync(
            lambda: view.crop_zoom(game.model_frame, x, y, factor, 768, game.model_proj.width))
        return [f"zoom x{factor:g} around ({x:g},{y:g})", Image(data=data, format="jpeg")]

    @mcp.tool(structured_output=False)
    async def wait_for(what: str = "any", timeout: float = 5.0, look: bool = True) -> list:
        """Wait until something happens instead of polling: `what` is 'any', 'sound',
        'voice' (someone talks), or a regex matched against sound labels (e.g. 'gun|explosion').
        Returns early on the first match, else after `timeout` seconds (max 15)."""
        timeout = max(0.1, min(15.0, timeout))
        if what in ("any", ""):
            kinds, label = {"sound", "heard", "reflex", "system"}, None
        elif what == "sound":
            kinds, label = {"sound"}, None
        elif what == "voice":
            kinds, label = {"heard"}, None
        else:
            kinds, label = {"sound"}, what
        hits = await anyio.to_thread.run_sync(game.wait_for_event, kinds, label, timeout)
        image = None
        if look:
            image, _ = await anyio.to_thread.run_sync(game.snapshot)
        return result([] if hits else [f"Nothing matching '{what}' within {timeout:g}s."], image)

    @mcp.tool(structured_output=False)
    async def say(text: str) -> list:
        """Speak in voice chat (text-to-speech, push-to-talk handled). Returns immediately;
        you can keep acting while it talks."""
        if game.speech is None or not game.speech.can_speak:
            return ["Voice is unavailable: " + (game.speech.why_not if game.speech else "not started")]
        try:
            game.check_input()
        except InputBlocked as exc:
            return blocked(exc)
        game.speech.say(text)
        return result([f"speaking: {text}"], None)

    @mcp.tool(structured_output=False)
    async def chat(text: str, team: bool = False) -> list:
        """Type a message in text chat (team=true for team/traitor chat)."""
        text = text.replace("\n", " ")[:200]

        def run():
            game.check_input()
            with game.act_lock:
                game.input.release_all()
                game.input.tap(game.input.code("u" if team else "y"), 0.04)
                time.sleep(0.15)
                game.input.type_text(text)
                time.sleep(0.05)
                game.input.tap(game.input.code("enter"), 0.04)

        try:
            await anyio.to_thread.run_sync(run)
        except InputBlocked as exc:
            return blocked(exc)
        except ValueError as exc:
            return [f"Could not type that: {exc}"]
        note_event("said", f"{'team ' if team else ''}chat: {text}")
        return result([f"chat sent: {text}"], None)

    @mcp.tool(structured_output=False)
    async def set_reflexes(rules: str) -> list:
        """Replace the local reflex rules (JSON list; [] clears). Each rule:
        {"label": "gunshot|explosion" (regex on the sound label, "" = any),
         "action": "face" | "crouch" | "jump" | "stop" | "none",
         "min_db": -35 (only louder sounds), "impulsive_only": false,
         "on_onset": false (true = fire at onset in ~20 ms, before a label exists; label is ignored),
         "cooldown": 1.5, "max_bearing": 90}
        Only matching sounds trigger; everything else just reaches you as events."""
        try:
            items = json.loads(rules)
            if not isinstance(items, list):
                raise ValueError("expected a JSON list")
            allowed = set(Reflex().as_dict())
            new = []
            for item in items:
                bad = set(item) - allowed
                if bad:
                    raise ValueError(f"unknown fields {sorted(bad)}")
                r = Reflex(**item)
                if r.action not in ("face", "crouch", "jump", "stop", "none"):
                    raise ValueError(f"unknown action {r.action!r}")
                new.append(r)
        except (ValueError, TypeError) as exc:
            return [f"Invalid rules: {exc}"]
        game.reflexes = new
        note_event("system", f"Reflexes set: {json.dumps([r.as_dict() for r in new])}")
        return [f"{len(new)} reflex rule(s) active."]

    @mcp.tool(structured_output=False)
    async def focus_game() -> list:
        """Bring the game window to the front. Only at the start of a session or when the
        user asks; if focus was lost mid-game, the user did that on purpose."""
        ok = await anyio.to_thread.run_sync(game.focus.activate)
        return [("Game focused." if ok else "Could not focus the game window.") + "\n" + game.status_line()]

    @mcp.tool(structured_output=False)
    async def wait_for_focus(timeout: float = 60.0) -> list:
        """Block until the user focuses the game again (max 300 s)."""
        ok = await anyio.to_thread.run_sync(game.focus.wait_focused, max(1.0, min(300.0, timeout)))
        if ok and not game.paused:
            image, _ = await anyio.to_thread.run_sync(game.snapshot)
            return result(["Game focused, you can continue."], image)
        return [f"Still not available ({game.status_line()}). Wait again or stop."]

    # web UI ----------------------------------------------------------------------------
    @mcp.custom_route("/", methods=["GET"])
    async def index(_: Request) -> Response:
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
            "live_sounds": live, "reflexes": [r.as_dict() for r in game.reflexes],
            "last_call_ago": round(now - game.last_call, 1),
            "links": game.links.status if game.links else {},
            "capture_fps_age": round(game.capture.frame_age, 3),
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

    @mcp.custom_route("/api/pause", methods=["POST"])
    async def pause(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        game.set_paused(bool(body.get("paused", not game.paused)))
        return JSONResponse({"paused": game.paused})

    return mcp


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
    p = argparse.ArgumentParser(prog="gmod-agent", description="Let an LLM play Garry's Mod through MCP.",
                                epilog="Run 'gmod-agent calibrate' while the daemon runs to measure aim accuracy.")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; the web UI can pause input)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--game-dir", type=Path, help="garrysmod/ folder (auto-detected from Steam)")
    p.add_argument("--window-class", default=Config.window_class, help="regex for the game window class")
    p.add_argument("--fov", type=float, help="fov_desired (default: from the game config)")
    p.add_argument("--sensitivity", type=float, help="mouse sensitivity (default: from the game config)")
    p.add_argument("--image-width", type=int, default=Config.image_width)
    p.add_argument("--ptt-key", default=Config.ptt_key, help="push-to-talk key bound to +voicerecord")
    p.add_argument("--keyboard-layout", help="XKB layout for typing chat, e.g. de or fr(azerty) (default: detected)")
    p.add_argument("--no-focus-guard", action="store_true", help="send input even if the game is not focused")
    p.add_argument("--no-listen", action="store_true")
    p.add_argument("--no-speak", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config(game_dir=args.game_dir, window_class=args.window_class, fov=args.fov,
                 sensitivity=args.sensitivity, image_width=args.image_width, ptt_key=args.ptt_key,
                 keyboard_layout=args.keyboard_layout,
                 focus_guard=not args.no_focus_guard, listen=not args.no_listen, speak=not args.no_speak)
    game = Game(cfg)
    game.start()
    mcp = build(game)
    log.info("MCP: http://%s:%d/mcp   Web UI: http://%s:%d/", args.host, args.port, args.host, args.port)
    import uvicorn

    app = mcp.streamable_http_app(host=args.host)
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


if __name__ == "__main__":
    main()
