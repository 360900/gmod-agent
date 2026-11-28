# gmod-agent

**An LLM that plays Garry's Mod's Trouble in Terrorist Town like a person: it watches the
screen, listens, talks in voice chat, walks the map and plays by the rules.**

It connects to any MCP client (Claude Code, opencode, ...). The model makes the decisions: where
to go, whom to trust, what to say, whom to shoot. Fast local loops do the parts no model is quick
enough for: steering around walls, climbing ladders, keeping a target under the crosshair,
reacting to being shot. Speech, hearing and vision run on your own machine.

Runs on **Windows** and **Linux**.

> **Bots are not welcome everywhere.** Only play where the server allows it, and put that
> server's rules in [`gmod_agent/knowledge/server_rules.md`](gmod_agent/knowledge/server_rules.md):
> the model reads them and follows them.

---

## What it can do

| | |
|---|---|
| **See** | The game window, live, with aim rulers, a radar of what's around and a depth reading in metres (walls, open ways, behind you). It reads HP and ammo from the HUD and zooms in on small text. |
| **Hear** | Game sounds with direction, named from the game's own sound files ("gunshot: Deagle, 30° left"), and voice chat as text, transcribed locally. |
| **Talk** | It speaks in voice chat through a virtual microphone (Voicemod, VB-CABLE, ...), optionally in a custom voice ([Applio](https://github.com/IAHispano/Applio) RVC models), and types in chat. It waits for a pause before speaking and stops if someone talks over it. |
| **Know the map** | Its exact position, read from the game's console, and a walk map built from the map file. It plans routes to named places (traitor buttons, doors, ladders, spots it marked) and walks them by itself: crouch-jumping onto ledges, dropping down, opening doors, climbing ladders and getting off at the top. |
| **Move** | Walks to anything it points at in the picture, avoids walls, keeps moving between turns if you want (`--always-move`). After a crouch jump it checks whether it actually got over, and goes around when a ledge is too high. |
| **Fight** | It picks the target. A local loop aims like a decent human, with reaction time and imperfect tracking, and holds fire if anyone else steps into the line. When shot at, it turns to the shooter and fires back if exactly one player is there. |
| **Follow the round** | Its role, the round state, every chat line word for word, bodies found and their roles, and KOS calls from chat, voice and **last words**. A KOS in a dying player's last words lets an Innocent hunt that player unless they're proven innocent. |
| **Use things** | Doors, buttons, bodies (search), the Traitor and Detective shops (including scrolling long item lists), the Magneto-stick to pick up, carry and push props. |
| **Stay safe** | Input stops the moment you switch away from the game or open the Steam overlay. Frames of the overlay are never sent to the model. Esc is refused. A web page lets you pause it at any time. |

## How it works

```
 you / runner ──► MCP client(s) ──HTTP──► gmod-agent daemon ──► Garry's Mod
 (Claude Code,     one model, or a        ├ vision: capture, HUD, depth, person detector
  opencode)        team of three:         ├ hearing: sound recognizer, speech-to-text
                   strategist + pilot     ├ voice: text-to-speech (+ RVC) into a virtual mic
                   + voice                ├ body: walking, aiming, instincts, navigator, routes
                                          ├ console.log: position, map, role, chat, last words
                                          └ web UI: live view, intents, pause button
```

- **Solo:** one model sees, decides, talks and acts.
- **Duo** (`play --duo`): a **strategist** (Opus) thinks about the round and publishes orders,
  a fast **pilot** (Sonnet) carries them out moment to moment, and a **voice** agent (Sonnet)
  holds the conversations. The pilot may only shoot whom the strategist names, or someone
  who is shooting at it right now.

---

## Install

### Windows

Python 3.11 or newer. ffmpeg comes with the dependencies.

```powershell
git clone https://github.com/360900/gmod-agent
cd gmod-agent
python -m venv .venv
.venv\Scripts\pip install -e .
```

### Linux

You need:

- PipeWire and xdg-desktop-portal (screen and audio capture);
- KDE Plasma 6 or an X11 session for the focus guard (elsewhere: `--no-focus-guard`);
- write access to `/dev/uinput` (virtual keyboard and mouse);
- Python 3.11+, PyGObject, GStreamer with the PipeWire plugin, and ffmpeg.

```sh
git clone https://github.com/360900/gmod-agent
cd gmod-agent
python -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

The first start downloads about 650 MB of speech and sound models.

## Set up the game

1. **Windowed or borderless**, so the window can be captured.
2. **Add `-condebug` to the launch options** (Steam → Garry's Mod → Properties → Launch Options).
   The game then writes its console to `garrysmod/console.log`. That gives the bot its exact
   position, the map, its role, the round state and every chat line. On first start the
   daemon binds **F9** to `getpos` (in `cfg/gmod-agent.cfg`, run from `autoexec.cfg`), so
   **restart the game once** afterwards. Without `-condebug` everything else still works, but
   there's no position, no routes and no chat log.
3. **Push-to-talk on X** (TTT's default, `+voicerecord`); `--ptt-key` if yours differs.
4. For routes, the map file (`.bsp`) must be on your PC. It is for any map you've played or
   downloaded: loose in `garrysmod/maps` or inside a workshop `.gma` in the cache.

## Set up the voice (optional)

The bot speaks into a virtual playback device that feeds a microphone the game uses:

- **Voicemod:** it picks "Dummy Output (Voicemod)", so you and the bot share the Voicemod mic.
- **VB-CABLE / Virtual Audio Cable:** it picks the first one it finds.
- `--voice-device <name>` to choose another device.
- `--voice kokoro:am_michael` (default), `kokoro:bm_george`, `piper:0`, ...: the text-to-speech
  voice. Remembered.
- `--rvc-model <name>` converts the voice with an Applio model (a folder name under Applio's
  `logs`, or a `.pth`), with `--rvc-pitch` in semitones. It runs in Applio's own Python on the
  GPU: about a minute to warm up, then under a second per line. Set `APPLIO_DIR` if Applio isn't
  in `%LOCALAPPDATA%\Applio`. `--rvc-model none` turns it off. Remembered.
- `--gpu-voice` runs speech on the GPU. It's faster, but off by default: a second GPU program
  next to the game once coincided with a driver error that froze it.

Sound is captured from your default output device, so anything else playing there is heard too.

## Play

Start the game and join a server, then start the daemon:

```powershell
.venv\Scripts\gmod-agent --name "<your in-game name>"
```

The name lets the model recognize itself in chat and when people talk to it, and is
remembered. On Linux you pick the game window once.

Then let a model play, in a second terminal:

```powershell
.venv\Scripts\gmod-agent play --duo      # strategist (Opus) + pilot (Sonnet) + voice (Sonnet)
.venv\Scripts\gmod-agent play            # one model (Claude Code)
.venv\Scripts\gmod-agent play --model haiku
.venv\Scripts\gmod-agent play --client opencode --model <provider/model>
```

`play` keeps the agents running round after round and starts each round with a fresh context.
Notes the model saves with `remember` carry over.

**Interactive:** open Claude Code in this folder (`.mcp.json` connects it to the daemon) and type
`/play`. Any other MCP client works with `http://127.0.0.1:8765/mcp`. The duo uses
`/strategist/mcp`, `/pilot/mcp` and `/voice/mcp`.

### Web UI

**http://127.0.0.1:8765/** shows what the model sees, its intents, the events and a **pause**
button. `--lan` serves it to your phone on the local network, protected by a token.

### Calibrate the aim

If aiming is off by a few degrees (unusual mouse settings), stand still in the game facing a
detailed wall and run:

```powershell
.venv\Scripts\gmod-agent calibrate
```

The view spins twice and the measured correction is saved.

## What the model can do

Everything goes through a handful of tools: `look`, `act`, `zoom`, `wait_for`, `say`, `chat`,
`remember`, `guide`, `evidence`, `set_orders` (strategist). `act` takes commands like these,
several per call:

| Command | What it does |
|---|---|
| `goto x y` | Walk to what's at pixel (x, y): steers around obstacles, opens doors, stops on arrival. |
| `go <place>` · `go x y` | Plan a route through the map and walk it: ledges, drops, doors, ladders. |
| `where` · `map` | Position, facing and the places around · a top-down picture of the map. |
| `ladder` · `mark <name>` | Climb the nearest ladder · save the current spot as a place. |
| `walk w+a 800` · `cjump` · `tap space` | Hold keys · crouch jump (checked: says so if it was too high). |
| `aim yaw pitch` · `aimat x y` | Turn by degrees · put a pixel under the crosshair. |
| `attack x y` · `track x y` | Fight or follow the player at that pixel (a local loop aims). |
| `tap e` · `click x y` · `scroll -3 x y` | Use things · click menus · scroll a menu list (shop items). |
| `tap 3` · `scores` · `sweep` | Hold a weapon slot (returns the weapon list) · the scoreboard · look all around. |
| `grab x y` · `drop` · `push x y` · `pull x y` | The Magneto-stick: pick up, let go, shove and drag props. |
| `roam on` / `roam off` | Keep walking on its own between turns, looking around as it goes. |

The model reads TTT's rules, roles, weapons, shop items, menus and this server's rules with
`guide`. They live in [`gmod_agent/knowledge/`](gmod_agent/knowledge/) and are plain Markdown,
so edit them freely.

## Options

`gmod-agent --help` lists everything. The ones you're most likely to need:

| Option | |
|---|---|
| `--name` | Your in-game name (remembered). |
| `--always-move` / `--no-always-move` | Keep walking between model turns (remembered). |
| `--voice`, `--voice-device`, `--rvc-model`, `--rvc-pitch`, `--gpu-voice` | Voice, see above. |
| `--ptt-key` | Push-to-talk key (default `x`). |
| `--image-width` | Width of frames sent to the model (smaller = faster turns). |
| `--fov`, `--sensitivity` | Override what's read from the game's config. |
| `--keyboard-layout` | Linux: layout for typing chat, e.g. `de`. |
| `--no-listen`, `--no-speak`, `--no-instincts`, `--no-focus-guard` | Turn parts off. |
| `--lan`, `--auth`, `--host`, `--port` | Web UI and MCP access. |

`gmod-agent train-sounds` retrains the sound recognizer on the game's and the server's own
sound files, which helps on servers with custom weapons.

## Troubleshooting

- **"position unknown: no live console.log"**: add `-condebug` to the launch options and
  restart the game.
- **"F9 doesn't print getpos"**: restart the game once, so `autoexec.cfg` runs
  `exec gmod-agent`; or bind it yourself in the console: `bind F9 getpos`.
- **"no way to ... on the walk map"**: that area is only reached by a lift, a teleporter or a
  traitor door. Walk there by sight with `goto`.
- **It stops doing anything**: input pauses while the game isn't the active window, the Steam
  overlay is open or the web UI's pause is on. Click back into the game.
- **Nobody hears it**: check that the game's microphone is the device the voice plays into
  (Voicemod mic, or the cable's input), and that push-to-talk is X.
- **Aim is off by a few degrees**: run `gmod-agent calibrate`.

## Project layout

| | |
|---|---|
| `gmod_agent/server.py` | MCP server, tools, web UI, command line |
| `gmod_agent/game.py` | the game session: commands, events, status line |
| `gmod_agent/body.py`, `nav.py`, `roam.py`, `track.py` | fast loops: walking, navigator, roaming, aiming |
| `gmod_agent/world.py`, `navmap.py`, `bsp.py` | map reading, walk graph, routes, ladders |
| `gmod_agent/conlog.py`, `evidence.py` | console log (position, chat, role) and round evidence |
| `gmod_agent/depth.py`, `view.py` | depth in metres, frames for the model |
| `gmod_agent/audio*.py`, `speech.py`, `rvc*.py` | hearing, speech in and out, voice conversion |
| `gmod_agent/capture*`, `inputdev*`, `focus*` | screen capture, virtual input, focus guard per platform |
| `gmod_agent/runner.py` | `gmod-agent play`: runs the agents round after round |
| `gmod_agent/knowledge/` | what the model knows: TTT, the server's rules, how to play |

## License

GPL-3.0-or-later
