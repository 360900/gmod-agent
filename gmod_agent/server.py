"""The daemon: starts the game session (senses, actor, planner, body) and serves the web UI."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import secrets
import signal
import threading
import time
from pathlib import Path

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import audio, settings as opts, view
from .game import Config, Game, InputBlocked

log = logging.getLogger("gmod_agent")
WEB_DIR = Path(__file__).parent / "web"
SHUTDOWN = threading.Event()


LOOPBACK = ("127.0.0.1", "::1", "localhost")


def settings_payload(game: Game, store: opts.Store | None, running: dict) -> dict:
    """Every option with the value the running bot uses and the one settings.json keeps for the
    next start (they differ after a change that waits for a restart)."""
    saved = opts.effective(store.read() if store else {}, {})
    items = []
    for o in opts.OPTIONS:
        why = opts.live_now(game, o.key)
        now = opts.current(game, o.key) if o.live and not why else running.get(o.key, o.default)
        items.append({"key": o.key, "group": o.group, "label": o.label, "help": o.help, "kind": o.kind,
                      "live": o.live, "nullable": o.nullable, "min": o.lo, "max": o.hi,
                      "suggestions": list(o.suggestions), "value": now, "saved": saved[o.key],
                      "live_now": not why, "note": why, "pending": saved[o.key] != now})
    return {"options": items, "file": str(store.path) if store else None}


def write_allowed(request: Request, remote_writes: bool) -> str:
    """"" when this request may change settings, else why not. The browser itself must have
    sent it (a JSON body, which a page from another site can't send without asking first;
    an Origin, when given, of this very address), and from another machine only behind the
    access token."""
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        return "send the settings as application/json"
    origin = request.headers.get("origin")
    if origin and origin.split("://", 1)[-1] != request.headers.get("host", ""):
        return "a page from another site may not change settings"
    client = request.client.host if request.client else ""
    if client in LOOPBACK:
        host = request.url.hostname or ""
        if host not in LOOPBACK and host != "[::1]":
            return "open the web UI at 127.0.0.1 to change settings"
        return ""
    if not remote_writes:
        return "settings can be changed from other devices only with the access token on (--auth)"
    return ""


def build_app(game: Game, store: opts.Store | None = None, running: dict | None = None,
              remote_writes: bool = False) -> Starlette:
    """The web UI: live view, what the actor saw, state, events, pause, settings.
    `running`: every option's value at start; `remote_writes`: other machines pass the access
    token (TokenGate), so they may change settings."""
    running = dict(running or {})
    for o in opts.OPTIONS:
        running.setdefault(o.key, o.default)

    async def index(_: Request) -> Response:
        return FileResponse(WEB_DIR / "index.html")

    async def asset(request: Request) -> Response:
        path = (WEB_DIR / request.path_params["name"]).resolve()
        if path.parent != WEB_DIR.resolve() or not path.is_file():
            return Response(status_code=404)
        return FileResponse(path)

    async def stream(request: Request) -> Response:
        fps = float(request.query_params.get("fps", 20))
        width = int(request.query_params.get("w", 1280))

        async def gen():
            last = 0.0
            while not SHUTDOWN.is_set():
                if await request.is_disconnected():
                    break
                start = time.monotonic()
                try:
                    data = await anyio.to_thread.run_sync(lambda: _jpeg(game, width, last))
                except InputBlocked:
                    await anyio.sleep(0.5)
                    continue
                last = start
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                await anyio.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    async def actor_jpg(_: Request) -> Response:
        im = game.actor.image
        if im is None:
            return Response(status_code=404)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def state(_: Request) -> Response:
        an = game.analyzer
        now = time.monotonic()
        live = [tr.ev.as_dict() for tr in list(an.tracks.values())] if an else []
        actor, planner = game.actor, game.planner
        return JSONResponse({
            "focused": game.focus.focused, "focus_backend": game.focus.backend,
            "active_window": game.focus.active_caption or game.focus.active_class,
            "paused": game.paused, "watch": game.cfg.watch, "pitch": round(game.input.pitch, 1),
            "held": game.held_names(), "speaking": bool(game.speech and game.speech.speaking),
            "listening": bool(game.speech and game.speech.can_listen and game.cfg.listen),
            "hfov": round(view.Projection(game.fov, game.capture.width or 16, game.capture.height or 9).hfov, 1),
            "actor_on": actor.enabled, "acting": now - actor.last_t < 1.5, "actor_looks": actor.looks,
            "actor_age": round(now - actor.last_t, 1) if actor.last_t else None,
            "actor_latency": round(actor.latency, 2), "answer": actor.last,
            "actor_size": list(actor.image.size) if actor.image is not None else None,
            "planner_on": planner.enabled, "goal": planner.goal, "planner_latency": round(planner.latency, 1),
            "level_db": round(an.level_db, 1) if an else None,
            "directions": [round(float(v), 1) for v in an.histogram_db] if an else [],
            "direction_centers": [float(c) for c in audio.DIR_CENTERS],
            "live_sounds": live,
            "hud": {"role": game.body.hud.role, "hp": game.body.hud.hp, "ammo": game.body.hud.ammo},
            "walking": game.body.walking(), "shooting": game.body.shooting, "instincts": game.body.instincts,
            "space": game.depth.text().removeprefix("space: ") if getattr(game, "depth", None) else "",
            "where": " ".join(x for x in ((game.pose.text() if game.pose else ""),
                                          (game.maps.text() if game.maps else "")) if x),
            "doing": game.brain.text(),
            "known": " | ".join(game.world.people()),
            "links": game.links.status if game.links else {},
            # no frame yet (Windows: the game isn't in front) is infinite age, which JSON can't carry
            "capture_fps_age": (round(game.capture.frame_age, 3)
                                if game.capture.frame_age != float("inf") else None),
        })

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

    async def calibrate_route(_: Request) -> Response:
        from . import calibrate

        if game.act_lock.locked():
            return JSONResponse({"error": "busy: a calibration is running"}, status_code=409)
        if not await anyio.to_thread.run_sync(game.focus.wait_focused, 30.0):
            return JSONResponse({"error": "the game window was not focused within 30 s"}, status_code=409)
        lines: list[str] = []
        try:
            res = await anyio.to_thread.run_sync(lambda: calibrate.run(game, lines.append))
        except (InputBlocked, calibrate.NotResponding) as exc:
            return JSONResponse({"error": str(exc), "log": lines}, status_code=409)
        game.events.add("system", "Calibration: " + "; ".join(lines))
        return JSONResponse({"result": res, "log": lines})

    async def open_overlay(request: Request) -> Response:
        base = f"{request.url.scheme}://{request.url.netloc}/"
        try:
            await anyio.to_thread.run_sync(game.open_overlay, base)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"ok": True})

    async def pause(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        game.set_paused(bool(body.get("paused", not game.paused)))
        return JSONResponse({"paused": game.paused})

    async def get_settings(_: Request) -> Response:
        return JSONResponse(settings_payload(game, store, running), headers={"Cache-Control": "no-store"})

    async def post_settings(request: Request) -> Response:
        why = write_allowed(request, remote_writes)
        if why:
            return JSONResponse({"error": why}, status_code=403)
        if store is None:
            return JSONResponse({"error": "no settings file"}, status_code=409)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "not JSON"}, status_code=400)
        if not isinstance(body, dict) or not body:
            return JSONResponse({"error": "send an object of settings to change"}, status_code=400)
        values, errors = {}, {}
        for key, value in body.items():
            ok, problem = opts.check(key, value)
            if problem:
                errors[key] = problem
            else:
                values[key] = ok
        if errors:   # nothing changes unless every value is fine
            return JSONResponse({"errors": errors}, status_code=400)
        store.update(values)
        applied, next_start = [], []
        for key, value in values.items():
            if opts.live_now(game, key):
                next_start.append(key)
                continue
            if opts.current(game, key) != value:
                opts.apply(game, key, value)
            applied.append(key)
        return JSONResponse({"applied": applied, "next_start": next_start,
                             **settings_payload(game, store, running)})

    return Starlette(routes=[
        Route("/api/settings", get_settings), Route("/api/settings", post_settings, methods=["POST"]),
        Route("/", index), Route("/gmod-agent-overlay", index), Route("/assets/{name}", asset),
        Route("/stream.mjpg", stream), Route("/api/actor.jpg", actor_jpg), Route("/api/state", state),
        Route("/api/events", events), Route("/api/calibrate", calibrate_route, methods=["POST"]),
        Route("/api/overlay", open_overlay, methods=["POST"]), Route("/api/pause", pause, methods=["POST"]),
    ])


class TokenGate:
    """Requests from other machines must carry the access token (?token=..., then a cookie, or
    an Authorization: Bearer header). The web UI shows the game and can pause the bot, so nobody
    else on the network may use it. This machine is always allowed."""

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


def calibrate_cli(argv: list[str]) -> None:
    import urllib.error
    import urllib.request

    p = argparse.ArgumentParser(prog="gmod-agent calibrate",
                                description="Measure aim accuracy in the running game (the daemon must be running).")
    from .winutil import state_dir

    saved = opts.effective(opts.Store(state_dir() / "settings.json").read(), {})
    p.add_argument("--port", type=int, default=saved["port"])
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



def _jpeg(game: Game, width: int, after: float) -> bytes:
    from PIL import Image as PILImage

    if game.overlay_open:   # the user's Steam (chats, friends) is on screen: never stream it
        raise InputBlocked(game.OVERLAY_MSG)
    frame = game.capture.frame(after=after, timeout=0.5)
    h = round(frame.height * width / frame.width)
    buf = io.BytesIO()
    frame.resize((width, h), PILImage.BILINEAR, reducing_gap=2.0).save(buf, "JPEG", quality=70)
    return buf.getvalue()


def main() -> None:
    import sys

    if sys.argv[1:2] == ["calibrate"]:
        return calibrate_cli(sys.argv[2:])
    if sys.argv[1:2] == ["train-sounds"]:
        from .train_sounds import main as train

        return train(sys.argv[2:])
    if sys.argv[1:2] == ["map"]:
        from .world.cli import main as map_cli

        return map_cli(sys.argv[2:])
    p = argparse.ArgumentParser(prog="gmod-agent", description="Let models play Garry's Mod (TTT) like a person.",
                                epilog="Run 'gmod-agent calibrate' while the daemon runs to measure aim accuracy.")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1; the web UI can pause input)")
    p.add_argument("--auth", action=argparse.BooleanOptionalAction, default=None,
                   help="require the access token from other devices (default on; --no-auth for a trusted "
                        "network; remembered)")
    p.add_argument("--lan", action=argparse.BooleanOptionalAction, default=None,
                   help="serve on all interfaces (0.0.0.0) so phones and tablets can open the web UI, "
                        "behind an access token; remembered (--no-lan to stop)")
    p.add_argument("--port", type=int, help="web UI port (default 8765; saved from the Settings panel)")
    p.add_argument("--open", action="store_true", help="open the web UI in the browser once it is up")
    p.add_argument("--game-dir", type=Path, help="garrysmod/ folder (auto-detected from Steam)")
    p.add_argument("--window-class", help="regex for the game window class")
    p.add_argument("--fov", type=float, help="fov_desired (default: from the game config)")
    p.add_argument("--sensitivity", type=float, help="mouse sensitivity (default: from the game config)")
    p.add_argument("--ptt-key", help="push-to-talk key bound to +voicerecord")
    p.add_argument("--gpu-voice", action="store_true",
                   help="speak with the GPU (faster; off by default, see README)")
    p.add_argument("--voice", help="TTS voice: pocket (MrHat), pocket:<Greggy|STONE|developer-1|file.wav>, "
                                   "kokoro:am_michael, piper:0 (remembered)")
    p.add_argument("--name", help="your in-game name, so the planner recognizes itself (remembered)")
    p.add_argument("--actor", help="the small vision model that plays: auto (llama.cpp's `llama serve`, started "
                                   "by the daemon), off, or an OpenAI-compatible chat URL (remembered)")
    p.add_argument("--actor-model", help=f"Hugging Face GGUF for --actor auto (default {Config.actor_model}; "
                                         "remembered)")
    p.add_argument("--planner-model", help="Claude model (sonnet, opus), or OpenCode provider/model#variant (default sonnet; "
                                           "remembered)")
    p.add_argument("--planner-api-key", action="store_true",
                   help="let the planner's Claude Code use ANTHROPIC_API_KEY (per-token billing) instead of its login")
    p.add_argument("--watch", action="store_true",
                   help="send no input: the models decide and log what they would do while you play (testing)")
    p.add_argument("--no-shoot", action="store_true",
                   help="never pull the trigger: no shooting by the actor, no shooting back (to try walking and looking)")
    p.add_argument("--voice-device", help="Windows: playback device for the voice, a virtual cable "
                                          "(default: the first VB-CABLE / Virtual Audio Cable found)")
    p.add_argument("--rvc-model", help="Applio voice model (name under Applio's logs, or a .pth) the "
                                       "voice is converted to; 'none' turns it off (remembered)")
    p.add_argument("--rvc-pitch", type=int, help="pitch shift in semitones for --rvc-model (remembered)")
    p.add_argument("--keyboard-layout", help="XKB layout of your keyboard, e.g. de or fr(azerty): letter keys go where the game binds them "
                                           "(default: detected)")
    p.add_argument("--no-focus-guard", action="store_true", help="send input even if the game is not focused")
    p.add_argument("--no-instincts", action="store_true", help="disable the shoot-back reflex")
    p.add_argument("--no-listen", action="store_true")
    p.add_argument("--no-speak", action="store_true")
    p.add_argument("--no-hear-voice", action="store_true",
                   help="don't play the bot's voice on your own speakers or headphones")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    from .winutil import state_dir

    # What the command line says wins for this run; the rest comes from settings.json (the web
    # UI's Settings panel writes it), else the defaults. The remembered flags are saved too.
    given = {k: getattr(args, k) for k in opts.BY_KEY if getattr(args, k, None) is not None}
    for flag, key in (("no_shoot", "shoot"), ("no_instincts", "instincts"), ("no_listen", "listen"),
                      ("no_speak", "speak"), ("no_hear_voice", "hear_voice"), ("no_focus_guard", "focus_guard")):
        if getattr(args, flag):
            given[key] = False
    for key in ("watch", "gpu_voice", "planner_api_key", "verbose"):
        if not getattr(args, key):
            given.pop(key, None)    # store_true flags not given say nothing
    if "game_dir" in given:
        given["game_dir"] = str(given["game_dir"])
    store = opts.Store(state_dir() / "settings.json")
    settings = store.read()
    for key in opts.REMEMBERED_FLAGS:
        if key in given:
            settings[key] = given[key]
    st = opts.effective(settings, given)
    if st["lan"]:
        args.host = "0.0.0.0" if args.host == "127.0.0.1" else args.host
        settings.setdefault("token", secrets.token_urlsafe(12))
    store.write(settings)
    if st["gpu_voice"]:
        os.environ["GMOD_AGENT_GPU_VOICE"] = "1"
    logging.basicConfig(level=logging.DEBUG if st["verbose"] else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = st["port"]
    cfg = Config(game_dir=Path(st["game_dir"]).expanduser() if st["game_dir"] else None,
                 player_name=st["name"], voice=st["voice"], window_class=st["window_class"], fov=st["fov"],
                 sensitivity=st["sensitivity"], ptt_key=st["ptt_key"],
                 keyboard_layout=st["keyboard_layout"], voice_device=st["voice_device"],
                 rvc_model=None if st["rvc_model"] in (None, "", "none") else st["rvc_model"],
                 rvc_pitch=int(st["rvc_pitch"] or 0), actor=st["actor"], actor_model=st["actor_model"],
                 planner_model=st["planner_model"], planner_api_key=st["planner_api_key"], watch=st["watch"],
                 shoot=st["shoot"], instincts=st["instincts"], hear_voice=st["hear_voice"],
                 focus_guard=st["focus_guard"], listen=st["listen"], speak=st["speak"])
    game = Game(cfg)
    game.start()
    log.info("Web UI: http://%s:%d/", args.host, port)
    import uvicorn

    remote = args.host not in LOOPBACK
    gated = remote and st["auth"]
    app = build_app(game, store, st, remote_writes=gated)
    if remote:
        token = settings.get("token") or secrets.token_urlsafe(12)
        if gated:
            app = TokenGate(app, token)
        else:
            token = ""
            log.warning("No access token: anyone who can reach port %d can watch and pause the bot "
                        "(settings change only on this machine)", port)
        for iface, ip in lan_addresses():
            url = f"http://{ip}:{port}/" + (f"?token={token}" if token else "")
            log.info("Web UI on %s: %s", iface, url)
        lan = next((ip for iface, ip in lan_addresses() if not iface.startswith("tailscale")), None)
        if lan:
            import shutil
            import subprocess

            if shutil.which("qrencode"):
                qr = subprocess.run(["qrencode", "-t", "UTF8",
                                     f"http://{lan}:{port}/" + (f"?token={token}" if token else "")],
                                    capture_output=True, text=True).stdout
                print("Scan with your phone:\n" + qr, flush=True)

    # Short graceful shutdown: the video and event streams never finish on their own.
    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            SHUTDOWN.set()
            super().handle_exit(sig, frame)

    server = Server(uvicorn.Config(app, host=args.host, port=port, log_level="warning",
                                   timeout_graceful_shutdown=2))
    if args.open:
        def open_when_up():
            import webbrowser

            while not server.started and not SHUTDOWN.is_set():
                time.sleep(0.2)
            if server.started:
                webbrowser.open(f"http://127.0.0.1:{port}/")
        threading.Thread(target=open_when_up, daemon=True, name="open-browser").start()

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
        # Worker threads blocked on a frame or a model call would keep the process alive;
        # everything is cleaned up by now.
        os._exit(0)


if __name__ == "__main__":
    main()
