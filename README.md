# gmod-agent

**An LLM that plays Garry's Mod's Trouble in Terrorist Town like a person: it watches the
screen, listens, talks in voice chat, walks the map and plays by the rules.**

It connects to any MCP client (Claude Code, opencode, ...). The model makes the decisions: where
to go, whom to trust, what to say, whom to shoot. A local brain carries them out 30 times a
second: every action is an intent on a part of the body (gaze, legs, stance, trigger, hands,
voice), so they combine (follow someone, talk and fire back at once), and each is re-checked
every tick against what it knows (the trigger holds the moment someone else is under the
crosshair). It only uses what a player sees and hears. Speech, hearing and vision run on your
own machine.

Runs on **Windows** and **Linux**.

> **Bots are not welcome everywhere.** Only play where the server allows it, and put that
> server's rules in [`gmod_agent/knowledge/server_rules.md`](gmod_agent/knowledge/server_rules.md):
> the model reads them and follows them.

---

## What it can do

| | |
|---|---|
| **See** | The game window, live, with aim rulers, a radar of what's around and a depth reading in metres. It finds players on screen, places them on the map and reads their names (under the crosshair, on the voice chat panels), and reads HP and ammo from the HUD. |
| **Hear** | Game sounds with direction, named from the game's own sound files ("gunshot: Deagle, 30° left"), and voice chat as text, transcribed locally. |
| **Talk** | It speaks in voice chat through a virtual microphone (Voicemod, VB-CABLE, ...) with [Pocket TTS](https://github.com/kyutai-labs/pocket-tts), optionally in a custom voice ([Applio](https://github.com/IAHispano/Applio) RVC models), and types in chat. It knows who said each line, waits for a pause before speaking and stops if someone talks over it. |
| **Know the map** | Its exact position (from the game's console, or the `cl_showpos` numbers on screen) and the map's walls, floors, lava, water, doors and ladders, read from the map file the game already has. Hidden things a player can't see (traps that are off, traitor-only doors) are left out. |
| **Move** | Routes to anything it points at, a named area or a marked place: around walls, never into lava or off a deadly drop, crouch-jumping onto ledges, opening doors, climbing ladders, swimming. It looks where it walks and glances around, learns obstacles it bumps into, and keeps walking when a fight holds the view. |
| **Fight** | It picks the target. The brain aims like a decent human, with reaction time and imperfect tracking, and fires only while that player, by box and by name, is under the crosshair. When shot at, it turns to the shooter and fires back if exactly one player is there. |
| **Follow the round** | Its role, the round state, every chat line word for word, bodies found and their roles, and KOS calls from chat, voice and **last words**. A KOS in a dying player's last words lets an Innocent hunt that player unless they're proven innocent. |
| **Use things** | Doors, buttons, bodies (search), the Traitor and Detective shops (including scrolling long item lists), the Magneto-stick to pick up, carry and push props. |
| **Stay safe** | Input stops the moment you switch away from the game or open the Steam overlay. Frames of the overlay are never sent to the model. Esc is refused. A web page lets you pause it at any time. |

## How it works

```
 you / runner ──► MCP client(s) ──HTTP──► gmod-agent daemon ──► Garry's Mod
 (Claude Code,     one model, or a        ├ vision: capture, HUD, depth, person detector, scout
  opencode)        team of three:         ├ hearing: sound recognizer, speech-to-text
                   strategist + pilot     ├ voice: text-to-speech (+ RVC) into a virtual mic
                   + voice                ├ brain: intents on body tracks, routes, reflexes
                                          ├ world model: map, players, bodies, places
                                          ├ console.log: position, map, role, chat, last words
                                          └ web UI: live view, intents, pause button
```

- **Solo:** one model sees, decides, talks and acts.
- **Duo** (`play --duo`): a **strategist** (Opus) thinks about the round and publishes orders,
  a fast **pilot** (Sonnet) carries them out moment to moment, and a **voice** agent (Sonnet)
  holds the conversations. The pilot may only shoot whom the strategist names, or someone
  who is shooting at it right now.
- **Scout** (optional): a small local vision model looks at the screen several times a second
  and calls out threats, people and what's ahead; a confirmed threat turns the body and sends
  it to cover at once, and every change wakes the pilot. It needs
  [llama.cpp](https://github.com/ggml-org/llama.cpp) with a GPU; the daemon starts
  `llama serve` with Qwen3.5-2B (about 2 GB of VRAM, downloaded on first use) by itself.
- **Local pilot** (`play --duo --pilot-model local`): no model pilot. The scout's model gives
  the orders about four times a second, choosing a behaviour (stay with the group, search
  bodies, explore, hunt a target, take cover, hold), and the body carries it out on its own
  through the brain. The strategist still plans the round, and shooting follows the same
  rules.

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

The first start downloads about 700 MB of speech, sound and text models.

## Set up the game

1. **Windowed or borderless**, so the window can be captured.
2. **Add `-condebug` to the launch options** (Steam → Garry's Mod → Properties → Launch Options).
   The game then writes its console to `garrysmod/console.log`. That gives the bot its exact
   position, the map, its role, the round state and every chat line. On first start the
   daemon binds **F9** to `getpos` (in `cfg/gmod-agent.cfg`, run from `autoexec.cfg`), so
   **restart the game once** afterwards. Also type `cl_showpos 1` in the console once (it's
   saved): without `-condebug` the bot reads its position from those numbers and recognizes the
   map by where it walks. Without either it still plays, steering by sight alone.
3. **Push-to-talk on X** (TTT's default, `+voicerecord`); `--ptt-key` if yours differs.
4. For routes, the map file (`.bsp`) must be on your PC. It is for any map you've played or
   downloaded: loose in `garrysmod/maps` or inside a workshop `.gma` in the cache. The first
   visit to a map takes a few seconds to learn it; after that it's cached.

## Set up the voice (optional)

The bot speaks into a virtual playback device that feeds a microphone the game uses:

- **Voicemod:** it picks "Dummy Output (Voicemod)", so you and the bot share the Voicemod mic.
- **VB-CABLE / Virtual Audio Cable:** it picks the first one it finds.
- `--voice-device <name>` to choose another device.
- `--voice pocket` (default: [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) speaking as
  MrHat, a CC0 voice from Kyutai's voice donations), `pocket:Greggy`, `pocket:STONE`,
  `pocket:developer-1`, `pocket:<file.wav>` (any clean recording of a few seconds),
  `kokoro:am_michael` (the fallback), `piper:0`, ...: the text-to-speech voice. Remembered.
  Pocket TTS is by Kyutai (CC-BY-4.0); the sherpa-onnx export is pinned and checked by SHA-256.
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
.venv\Scripts\gmod-agent play --duo --pilot-model local   # the local model gives the orders (needs the scout)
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
`remember`, `guide`, `evidence`, `set_orders` (strategist). `act` takes commands: `;` runs them
side by side, `>` chains them, each answers with an intent id, and every result shows what the
body is DOING and which players, bodies and places it KNOWS (`p3`, `b2`, ...). For example
`crouch; id b2 > attack p4`. Targets are ids, names, pixels of the picture, `area C4` or
`dir yaw`.

| Command | What it does |
|---|---|
| `move <target>` · `follow <target>` | Walk there on a planned route · keep near a player. |
| `look <target>` · `aim yaw pitch` | Keep looking at it (a player is tracked) · turn by degrees. |
| `attack <target>` · `fire` · `shoot` | Aim and fire only while that player is under the crosshair · pull the trigger. |
| `id <target>` · `use <target>` | Walk to a body, search it and get the search window · walk up to something and press E. |
| `crouch` · `stand` · `jump` · `walk w+a 800` | Stance · a crouch jump (says so if it was too high) · raw keys. |
| `cover` · `explore` | Out of the attacker's sight · to the nearest unvisited part of the map. |
| `where` · `map` · `mark <name>` · `ladder` | Where you are · a picture from above · save a place · climb the nearest ladder. |
| `cancel #5` · `stop` | End one intent · all of yours. |
| `tap e` · `click x y` · `scroll -3 x y` | Raw keys · click menus · scroll a menu list (shop items). |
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
| `--scout` | `auto` (llama.cpp if installed), `off`, or an OpenAI-compatible chat URL (remembered). |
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
- **"no way there on the map"**: that area is only reached by a lift, a button-opened door or a
  traitor door. Pick another target.
- **"position unknown"** without `-condebug`: type `cl_showpos 1` in the game's console.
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
| `gmod_agent/brain.py`, `commands.py` | intents on body tracks, the executive, the command language |
| `gmod_agent/worldmodel.py`, `perceive.py`, `ocr.py` | players, bodies and places; the detector and name reading |
| `gmod_agent/navigator.py`, `reflex.py`, `roam.py` | routes, reflexes (shot at, lava), roaming |
| `gmod_agent/world/` | map files: geometry, walkable grid, route planner, map identification |
| `gmod_agent/pose.py`, `showpos.py`, `maps.py` | exact position and the current map |
| `gmod_agent/conlog.py`, `evidence.py` | console log (position, map, chat, role) and round evidence |
| `gmod_agent/body.py`, `track.py`, `nav.py` | HUD, hits and deaths; the person detector; depth steering |
| `gmod_agent/depth.py`, `view.py` | depth in metres, frames for the model |
| `gmod_agent/scout.py`, `localpilot.py`, `behave.py` | the scout and the local pilot (a small local vision model), and the behaviours it orders |
| `gmod_agent/audio*.py`, `speech.py`, `rvc*.py` | hearing, speech in and out, voice conversion |
| `gmod_agent/capture*`, `inputdev*`, `focus*` | screen capture, virtual input, focus guard per platform |
| `gmod_agent/runner.py` | `gmod-agent play`: runs the agents round after round |
| `gmod_agent/knowledge/` | what the model knows: TTT, the server's rules, how to play |

## License

GPL-3.0-or-later
