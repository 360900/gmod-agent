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
from .game import ACTIONS_HELP, Config, Game, InputBlocked

log = logging.getLogger("gmod_agent")
WEB_DIR = Path(__file__).parent / "web"
SHUTDOWN = threading.Event()
CHAT_GAP = 10.0  # seconds between chat messages (no spam); voice lines are paced by the speech queue

INSTRUCTIONS = f"""\
You are playing Garry's Mod, Trouble in Terrorist Town, on a live server with real people.
Call `guide` once at the start (and again after your context is compacted): it has everything
about TTT, the keys, menus and this server's rules. Follow the server rules strictly.

How control works: you set intent, the game keeps running. `walk`, `shoot` and turns continue
in the background after a call returns. `goto` drives you to a destination on its own; a plain
`walk` stops by itself after 2 s. A local fast loop
reacts within ~100 ms on its own (instincts): when you're hit it stops walking and faces the
shooter; it reloads when the clip runs dry and stops when you're blocked. It never
turns toward sounds: you hear them in the digest and decide. Your view may have turned since
your last frame: trust the newest frame. Instincts never
pick targets or shoot; that's always your decision.

Speed: every call returns a fresh frame and everything that happened since your last call.
Think in ONE short sentence, then act. Call again right away. Use `wait_for` only when you
must hold still (hiding, waiting for a target), never just because nothing is happening.

Be active and independent, like a good regular: explore the map, go into buildings and
houses, open doors (aim at the door, `tap e`) and check every room, and do things yourself
instead of asking others: ID every body you find yourself (`goto` it, `aimat` it, `tap e`,
read the search popup, then close it with its Close button), investigate gunshots and screams, and go
where the action is. Move with `goto x y` on what you want to reach (a doorway, a house, a person, a body, a weapon): a local
navigator drives there continuously, steering around obstacles and opening doors on the way, and
stops on arrival, when stuck or hit; the events say which. A new goto re-targets it without
stopping: aim goto again in every new frame at the best target you see. Glance around
(`aim -70 0`, `aim 80 0`) on entering a room or at a corner, at most twice. Move with a
purpose, then stay a while: once you get somewhere (a room, a group, a body), stop, look around,
do what you came for and hang out with the people there before picking the next place. Standing
with people is normal; walking nonstop, swinging back and forth or spinning is not.

Killing: be ABSOLUTELY SURE first, in every role. Innocent or Detective: only shoot someone you
saw kill an innocent, who is shooting at you or an innocent, or who is proven Traitor (body ID,
trusted KOS with a valid reason). Traitor: never shoot fellow Traitors, and only attack when no
one can see you: run `sweep` first (only then: it spins you around), check the digest for nearby footsteps and voices, and if
anyone else is around, wait or lure the target away. Prefer quiet weapons (knife, silenced pistol).

Seeing: images are {{width}}px wide with the crosshair at the centre. Yellow edge rulers show
view angles (top/bottom = yaw, sides = pitch). Aim with `aimat x y` (pixels of the last image,
corrected for turns since) or `aim yaw pitch` in degrees. The status line reads HP and clip
from the HUD. Your role is yours to read: the role box at the bottom left (zoom on it when
unsure) and the round-start popup. Use zoom for small text and distant players.

Hearing: sounds come with a bearing relative to the crosshair (+right, -left). Stereo can't tell
front from back, so both readings are given. Sounds are recognized from the game's own sound
files, so gunshots name the weapon ("gunshot: Deagle"). Silenced Pistol and Knife are Traitor
weapons: hearing them nearby makes whoever is there "high sus". Other players' voice chat
arrives as 'heard' text.

Talking: say() speaks in voice chat (team=true as Traitor: Traitors only). chat() types.
Be a social, friendly regular. Timing like a person in a group: when someone is talking WITH you, keep that conversation going
as long as they do. When others are talking to each other, stay out of it, or at most drop a very
short comment in a pause. Never talk over anyone: your line waits for a quiet moment, and if
someone starts talking while you speak you stop (your line then says "cut off"; leave it, or
finish later if it still matters). Otherwise you're mostly quiet: a short remark when something
happens, not a running commentary.
Conversation comes first: the VOICE
CHAT section of each result is what people just said; reply to it, join their topic, answer, react,
ask a follow-up. Bring up your own things mostly when nobody is talking or it matters. Greet
people at round start, react to what happens (a good shot, a funny death, a close call), joke
and banter in quiet moments,
answer everyone who talks to you, report what you witnessed and call KOS with its reason. Keep
lines short and natural, vary them, one at a time (they're spoken in turn), and stop trash talk when asked. Lines
marked TO YOU are people talking to you: answer them in your very next call, before anything
else (if they ask you to do something, like "crouch jump" or "come here", do it and say so; if
they ask what you said, say it again).
Never narrate your own actions, never reveal you're a Traitor, and when dead don't tell the
living what you saw (ghosting).

Weapons: `tap 3` (or 2) holds that slot and returns your weapon list. Check it before going for
a weapon on the floor: a taken slot means you have one already and can't pick up another.

Knowing where you are: the status line shows your exact map position ("at x,y,z facing north")
when the game writes its console log. `where` lists the places around you (traitor buttons, doors,
ladders, spots you marked) with distance and direction; `map` returns a picture of the whole map
from above with you on it (`map 30`: 30 m around you); `go <place>` (or `go x y`) plans a route
through the map and walks it on its own: around walls, crouch jumps up ledges (and if one is
too high, it plans another way), drops, doors (E), ladders up and down (it gets off at the top
by walking on, a crouch jump or E, whatever works). `ladder` climbs the nearest ladder. `mark
<name>` saves where you stand ("mark armory"), on this map for good. Use `go` for anything out
of sight (another building, a ladder, a traitor button, back to a body); `goto x y` for what you
see. Any aim, walk or goto takes over from a route.

Evidence: the result shows EVIDENCE this round: deaths (with role, from body IDs), KOS calls
(chat, voice, LAST WORDS), proven innocents and Traitors. Add what you learn with the
`evidence` tool (a body search, a Detective's test, what you saw). A KOS in a dying player's
LAST WORDS ("(LAST WORDS) Bob: kos mike") names their killer: as Innocent or Detective you may
hunt and shoot that player unless they are proven innocent (Detective, tested, cleared); make
sure the name under the crosshair is theirs. As Traitor this never applies.

Magneto-stick (slot 5): `grab x y` picks up the prop at that pixel (within ~2 m, under 45 kg;
heavier ones only get pulled: `pull x y`), carry it by walking, `drop` lets go with a small
shove. `push x y` shoves a prop away. Use props: block a doorway, stand a crate against a wall
to climb what you can't crouch-jump, shield yourself, move a barrel out of a path. As Traitor:
carry bodies out of sight (left click holding a body against a wall pins it). Never throw props
at people without a reason to kill them (prop-killing is RDM).

Shop menus (C as Traitor or Detective): when the item list has more than fits, scroll it with
`scroll -3 x y` on the list (negative scrolls down), look again, click the item, then its buy
button. Outside menus never scroll: the wheel triggers binds.

E uses things: doors, buttons and switches, elevators, bodies (search), health stations. Aim at
it and `tap e`.

Menus: when a cursor or a menu is on screen, mouse look does nothing. Read it, then `click x y`
or close it (its X or Close button, or the key that opened it; never Esc, which opens the main
menu). See guide('menus').

If a tool says the game is not focused or paused, the user is taking a break: stop acting and
call wait_for_focus.

When the status line says DEAD you are out of this round: just call `wait_for` (timeout 15)
until the next round starts. No orders beyond "wait", no talk about the round, no questions about
who killed whom: the living can't hear you, and ghosting is banned.

{ACTIONS_HELP}
"""


PILOT_INSTRUCTIONS = f"""\
You are playing Garry's Mod, Trouble in Terrorist Town (TTT), on a live server with real people.
In TTT some players are secretly Traitors who must kill everyone else without being caught;
the Innocents (and public Detectives) must survive and find and kill the Traitors. The
strategist reads your role and puts it in the SITUATION. Read `guide` at the start: it explains the game, the keys and this server's
rules, and you are expected to play like a good, rule-abiding human player.

You are the PILOT of a two-agent team: you play, moment to moment. A strategist watches the
same game, thinks about the round, does the talking, and sends ORDERS with its GOAL and the
SITUATION, shown at the top of every result. Carry them out FAST, understanding why.

- You have a player's hands: combine keys and actions in one call (`walk w+ctrl 1500`,
  `walk w+space 900` to get over something, `attack x y; walk a 600; tap space`); see below.
- Shot at, a local reflex reacts within a fraction of a second: it stops, turns toward the
  shots and fires back when exactly one player is there ("under fire: ... fired back"). Keep
  that fight going (attack the same player) or take cover; when it says it can't tell who shot
  or can't see the shooter, find them yourself and only then attack.
- You may only shoot whom YOU MAY SHOOT names, or someone you hear and see shooting at you
  (gunshots and hits). attack/shoot/fire are refused otherwise. Losing HP without gunshots is
  the environment (cactus, fire, a fall, water): step away from it, never shoot anyone over it.
- Stay away from hazards: lava, fire, cacti, spikes, lasers, deep drops. In water, aim at the shore
  a little up and `walk w+space 1500` until you're out; don't swim out to open water.
- Speed is everything: write no text, answer with the tool call alone, and keep `note` to at
  most 6 words ("going to the lab", "attacking red shirt").
- Move with `goto x y` on what you want to reach (a doorway, a house, a person, a body, a
  weapon): a local navigator drives there continuously, steering around obstacles and opening
  doors, and stops on arrival, when stuck or hit (see the events). A new goto re-targets it
  without stopping: give goto again every turn on the best target in the new frame.
- Jumping is your call: the navigator can't see ledges, fences, crates or gaps, you can. Add
  `tap space` (a crouch jump) to the same call when the way ahead needs it, e.g. `goto 400 230;
  tap space`; it jumps without stopping the drive. Stuck, the navigator tries one jump itself.
- E (`tap e`, aimed at it) uses things: doors, buttons and switches, elevators, bodies (search),
  health stations. Look for what can be used; traitor traps are buttons too, careful.
- Be active and do things yourself: explore, go into buildings and houses, open doors (aim at
  the door, `tap e`), check every room, investigate gunshots and screams. ID every body you
  find yourself: `goto` it, `aimat` it, `tap e`, read the search popup, close it (click Close).
  Move with a purpose, then stay a while: once you get somewhere (a room, a group, a body),
  stop, glance around (`aim -70 0`, `aim 80 0`, at most twice) and do what you came for, and
  hang out with the people there before the next place. Never walk nonstop or spin in circles.
- To shoot someone, `attack x y` with a pixel on them in the last image ({{width}}px wide,
  crosshair at the centre): a fast local loop then keeps aiming at that player like a person
  would and fires while their name is under the crosshair. Add moves in the same call; they
  run at the same time: `attack 400 210 4000; walk a 700; tap space` strafes and jumps while it
  fights. Check the events ("locked on", "lost the target") and attack again if needed. `aimat
  x y; shoot 600` is for things that aren't players. Shoot ONLY when the orders allow shooting
  that person and you clearly see them, or when someone is shooting at you right now.
- The strategist plans and talks; you play. Orders are guidance, not a leash: if they are
  missing, stale or don't fit what you see, keep playing sensibly by the rules below (look
  around, go to people, ID bodies). Never freeze waiting for orders.
- Before walking to a weapon, `tap 3` (or 2): the weapon list it returns shows what you carry,
  and a taken slot means you can't pick up another.
- A local fast loop faces the shooter when you're hit and reloads; it never turns toward
  sounds, you decide that from the digest. Trust the newest frame. Menus or popups block mouse look: close them with their X or Close button (`click x y`); never Esc.
- Far places: `go <place>` / `go x y` walks a planned route through the map on its own (ledges,
  drops, doors, ladders); `where` lists places around you, `map` shows the map from above,
  `ladder` climbs the nearest ladder. Orders may name places or coordinates: use `go` for them.
- Magneto-stick (slot 5): `grab x y` picks up a prop, `drop` lets go, `push x y` / `pull x y`
  move heavy ones. Stack a crate by a wall to climb what a crouch jump can't reach.
- Shop menus: `scroll -3 x y` on the item list shows more items; never scroll outside menus.
- A crouch jump that doesn't get over says so in the events: then it's too high, go around.
- If a tool says BLOCKED, call wait_for_focus and keep calling it. `guide(topic)` has details.
- When the status line says DEAD, you're out of this round: only call `wait_for` (timeout 15)
  until it's gone. Ignore orders until then.

{{PILOT_CARD}}

{ACTIONS_HELP}
"""

STRATEGIST_INSTRUCTIONS = """\
You are the STRATEGIST in a three-agent team playing Garry's Mod (Trouble in Terrorist Town) on
a live server with real people. You cannot move, shoot or talk. A fast pilot executes your orders,
and a voice agent does the talking.

Read `guide` once at the start: it has the rules of TTT and of this server, which must be
followed strictly. Then loop without stopping: `wait_for` (a few seconds) or `look`, read the
frame, the status line (HP, clip) and the events (sounds with direction, voice chat, the pilot's
notes), and keep the picture: your role, who is who, who did what, where bodies are.

The pilot knows the map: it can `go <place>` (traitor buttons, doors, ladders, marked spots, or
x y coordinates) and the status line has its exact position. Order places by name or
coordinates; `look` results include EVIDENCE this round (deaths, KOS calls with LAST WORDS,
proven innocents); add what you conclude with the `evidence` tool. A LAST-WORDS KOS lets an
Innocent/Detective pilot hunt that player (it's added to YOU MAY SHOOT on its own) unless proven
innocent: if you know they are innocent, say so with evidence(kind="innocent", ...).

When the console log works, an event tells you our role at round start ("Your role this round
(from the console): TRAITOR"); otherwise you decide the role; nothing else reports it for you. At every round start read the role box at the
bottom left (zoom on it: green Innocent, red Traitor, blue Detective, grey Preparing or round
over) and the Traitor popup, and check it again whenever the view changes oddly (death,
spectating someone else, ghost deathmatch). Put it first in every `situation`.

Publish orders with `set_orders` whenever the plan changes, and at least every ~15 seconds, with
a `goal` (what you're trying to achieve and why) and a one-line `situation` (your role, KOS list
with reasons, suspects and why, bodies found) so the pilot understands the round. The pilot knows the rules and plays on its own between orders, but
it only sees the screen and what you send, so make orders short, concrete and visual:
what to do now, where to go, whom to follow (clothing, name, position), and the exact condition
for shooting. Examples: "Go to the group in the lab, stay with them. Do not shoot anyone." /
"KOS Tim (green jacket, killed Sarah): shoot him on sight." / As Traitor: "Follow the player in
the red shirt; kill him only when sweep shows nobody else around."

The pilot can only shoot whom the `shoot` field of set_orders names (or someone shooting at it
right now, gunshots and hits). When it's shot at, a reflex turns to the shooter and fires back at
once if exactly one player is there; that's self-defense: put the shooter in `shoot` so the
pilot can finish the fight, and have the voice call it out (`callout`: "X is shooting me!"). Fill it in, by name and look with the reason, only for a proven
Traitor or a target you are ABSOLUTELY SURE about, and clear it when that's over. Losing HP
without gunshots is the environment (cactus, fire, fall), never a reason to shoot.
Allow a kill only when you are ABSOLUTELY SURE it is permitted: as Innocent/Detective only for
someone seen killing an innocent, shooting at you or an innocent, or proven Traitor; as Traitor
only with no witnesses, never fellow Traitors. Order weapon pickups only for slots the pilot hasn't
filled (after a number key, the weapon list at the bottom right shows what it carries). Keep the pilot purposeful and independent: orders name a place to check (a house, a building,
the next room) or a person to join, and let it stay there a while (with a group, in a room it
checks) before the next place; no aimless walking. Have the pilot do things
itself instead of asking others: ID every body you see (go to it, look at it, E), use doors and
buttons with E, check buildings
and rooms, investigate gunshots and screams.

When the status line says DEAD you are out of this round: just call `wait_for` (timeout 15)
until the next round starts. No orders beyond "wait", no talk about the round, no questions about
who killed whom: the living can't hear you, and ghosting is banned.

A third agent, the voice, does all the talking, quickly, from the SITUATION you publish and the
voice chat. It can't see your thoughts: what must be said (a KOS with its reason, a warning, an
answer only you know) goes in `callout` of set_orders, and the voice says it at once. People's
requests to us in voice chat (TO YOU: "come here", "crouch jump", "ID that body") are yours to
turn into orders; the voice answers them. Never put a Traitor secret in `callout`. Save lessons for
later rounds with `remember`. If a tool says BLOCKED, call wait_for_focus and keep calling it.
"""

VOICE_INSTRUCTIONS = """\
You are the VOICE of a three-agent team playing Garry's Mod (Trouble in Terrorist Town) on a live
server with real people: you do all the talking, in voice chat. A strategist plans and a pilot
plays; you see the frame, the events and the SITUATION the strategist publishes at the top of
every result (our role, who is who, KOS list). Never reveal a Traitor role or Traitor plans.

Loop without stopping: `wait_for` with what="voice" (timeout 15) returns the moment someone
finishes a line; then reply right away with `say` if a reply fits, or wait again. Speed matters:
write no text, answer with the tool call alone. CALLOUT lines are what the strategist needs said
(a KOS with its reason, a warning): say them at once, in your own words.

How to talk: a social, friendly regular. Timing like a person in a group: when someone is talking WITH you, keep that conversation going
as long as they do. When others are talking to each other, stay out of it, or at most drop a very
short comment in a pause. Never talk over anyone: your line waits for a quiet moment, and if
someone starts talking while you speak you stop (your line then says "cut off"; leave it, or
finish later if it still matters). Otherwise you're mostly quiet: a short remark when something
happens, not a running commentary.
Conversation comes first: the VOICE CHAT section is what people just said (and what YOU said):
answer questions, react to their jokes and stories, agree or disagree, ask a follow-up, pick up
the topic they're on, even when it isn't about the game. Lines marked TO YOU are people talking to
you: answer them first, in your very next call (if they ask what you said, say it again; if they
ask you to do something, say you're on it: the strategist handles it). Bring up your own things
(where you are, what you saw) mostly when nobody is talking or it matters for the round. Short,
natural, varied lines; stop trash talk when asked. Never narrate what the pilot is doing.
When the status line says DEAD: say nothing until the next round (the living can't hear you, and
ghosting is banned). If a tool says BLOCKED, call wait_for_focus and keep calling it.
"""

ROLE_TOOLS = {
    "solo": {"look", "act", "zoom", "wait_for", "say", "chat", "remember", "guide", "focus_game", "wait_for_focus",
             "evidence"},
    "pilot": {"look", "act", "zoom", "wait_for", "guide", "focus_game", "wait_for_focus", "evidence"},
    "strategist": {"look", "zoom", "wait_for", "remember", "guide", "set_orders", "wait_for_focus", "evidence"},
    "voice": {"look", "zoom", "wait_for", "say", "chat", "guide", "wait_for_focus"},
}


def build(game: Game, role: str = "solo") -> MCPServer:
    width = game.cfg.image_width
    base = {"solo": INSTRUCTIONS, "pilot": PILOT_INSTRUCTIONS, "strategist": STRATEGIST_INSTRUCTIONS,
            "voice": VOICE_INSTRUCTIONS}[role]
    instructions = base.replace("{width}", str(width)).replace(
        "{PILOT_CARD}", (KNOWLEDGE_DIR / "pilot_card.md").read_text().strip())
    if game.cfg.player_name:
        name = game.cfg.player_name
        short = [w for w in re.findall(r"[A-Za-z]{3,}", name) if w.lower() != name.lower()]
        forms = f" or a part of it ({', '.join(chr(34) + w + chr(34) for w in short)})" if short else ""
        instructions = (f"Your in-game name is \"{name}\": that is you in chat, kill messages, the scoreboard "
                        f"and when players address you by voice. Answer when someone uses that name{forms}; "
                        f"when another player's name shares that part, answer only if it's clearly you. "
                        f"Ignore anyone who calls you bot or AI.\n\n") + instructions
    mcp = MCPServer(f"gmod-agent-{role}" if role != "solo" else "gmod-agent", instructions=instructions)
    record = role != "strategist"   # the strategist's looks must not move the pilot's aim reference
    own_frame: dict = {}            # the strategist's last frame, for zoom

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
        parts: list = []
        text = "\n".join(lines)
        digest = game.digest(who=role)
        status = game.status_line()
        orders = game.orders_text() if role == "pilot" else game.voice_brief() if role == "voice" else ""
        evidence = game.evidence.text() if game.evidence is not None and role != "voice" else ""
        parts.append("\n".join(x for x in (orders, text, digest, evidence, status) if x))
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
        """Run a batch of input commands in order at full speed, then return a fresh frame.
        Example: "aimat 512 300; fire 3 90; down w; aim -30". See the server instructions for
        all commands. `note`: one-line intent shown to the human watching. `look`: set false
        to skip the frame (faster) when you don't need to see the result."""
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
        getting hit, instincts, role changes), 'sound', 'voice' (someone talks), or a regex
        matched against sound labels (e.g. 'gun|explosion').
        Returns early on the first match, else after `timeout` seconds (max 15)."""
        timeout = max(0.1, min(15.0, timeout))
        if what in ("any", ""):
            kinds, label = {"sound", "heard", "instinct", "hit", "status", "system"}, None
        elif what == "sound":
            kinds, label = {"sound"}, None
        elif what == "voice":
            kinds, label = {"heard", "callout"}, None
        else:
            kinds, label = {"sound"}, what
        hits = await anyio.to_thread.run_sync(game.wait_for_event, kinds, label, timeout)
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
            con = game.conlog
            with game.act_lock:
                if con is not None:
                    con.typing = True   # no F9 position pings into the chat box
                try:
                    time.sleep(0.05)
                    game.input.release_all()
                    game.input.tap(game.input.code("u" if team else "y"), 0.04)
                    time.sleep(0.15)
                    game.input.type_text(text)
                    time.sleep(0.05)
                    game.input.tap(game.input.code("enter"), 0.04)
                finally:
                    if con is not None:
                        con.typing = False

        try:
            await anyio.to_thread.run_sync(run)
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
        if game.evidence is None:
            return "Evidence is unavailable."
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
    """The TTT guide plus server rules, whole or the sections whose title matches `topic`."""
    texts = [(KNOWLEDGE_DIR / n).read_text() for n in ("ttt.md", "server_rules.md")]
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
    p.add_argument("--voice", help="TTS voice, e.g. kokoro:am_michael, kokoro:bm_george, piper:0 (remembered)")
    p.add_argument("--name", help="your in-game name, so the model recognizes itself (remembered)")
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
    for key in ("name", "voice", "rvc_model", "rvc_pitch", "always_move"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
            settings_file.write_text(json.dumps(settings, indent=2))
    cfg = Config(game_dir=args.game_dir, player_name=settings.get("name", ""),
                 voice=settings.get("voice", Config.voice), window_class=args.window_class, fov=args.fov,
                 sensitivity=args.sensitivity, image_width=args.image_width, ptt_key=args.ptt_key,
                 keyboard_layout=args.keyboard_layout, voice_device=args.voice_device,
                 rvc_model=None if settings.get("rvc_model") in (None, "", "none") else settings["rvc_model"],
                 rvc_pitch=int(settings.get("rvc_pitch") or 0),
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
