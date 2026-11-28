# gmod-agent

Lets an LLM play Garry's Mod (Trouble in Terrorist Town) through MCP. It sees the game window,
hears sounds with direction, listens and talks in voice chat, and moves, aims and shoots with
virtual input. A local loop handles fast reactions (walking around walls, reloading); picking
targets is always the model's call. Speech and sound recognition run locally.

Runs on Linux and Windows.

## Windows

Needs Python 3.11+; ffmpeg comes with the `imageio-ffmpeg` dependency. Run the game in a window
or borderless.

```powershell
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\gmod-agent --name <in-game name>
```

- Sound is captured from the default output device, so other apps playing on it are heard too.
- Talking plays into the virtual device that feeds your default microphone: Voicemod ("Dummy
  Output (Voicemod)"), VB-CABLE or Virtual Audio Cable. With Voicemod you and the model share
  the mic. `--voice-device` picks another playback device.
- `--rvc-model <name>` converts the voice with an [Applio](https://github.com/IAHispano/Applio)
  model (a name under Applio's `logs` folder, or a `.pth`; `--rvc-pitch` shifts it, `none` turns
  it off). It runs in Applio's own Python on the GPU, under a second per line after a ~1 min
  warm-up; set `APPLIO_DIR` if Applio isn't in `%LOCALAPPDATA%\Applio`.
- The floating overlay is Linux-only; use the web UI.

## Map, position and chat (all platforms)

Add `-condebug` to Garry's Mod's launch options (Steam: Properties, Launch Options). The game
then writes its console to `garrysmod/console.log`, which gives the bot its exact position
(F9 is bound to `getpos` through `cfg/gmod-agent.cfg`, set up on first start; restart the game
once), the map, its role, the round state and every chat line, last words included. With the
map's `.bsp` on disk (maps you've played are), it plans routes through the map: `where`, `go
<place>`, `map`, `ladder`. Without `-condebug` all of that is off and the rest still works.

## Linux requirements

- Linux with PipeWire and xdg-desktop-portal
- KDE Plasma 6 or any X11 session for the focus guard (`--no-focus-guard` elsewhere)
- Write access to `/dev/uinput`
- Python 3.11+, PyGObject, GStreamer with the PipeWire plugin, ffmpeg

## Linux install

```sh
python -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

The first start downloads about 650 MB of speech and sound models.

## Use

```sh
.venv/bin/gmod-agent --name <in-game name>   # start the game first, pick its window once
.venv/bin/gmod-agent play --duo              # Opus strategist, Sonnet pilot and Sonnet voice
```

`play` without `--duo` runs one model (`--model haiku`, or `--client opencode`). Interactive
use: `claude` then `/play` in this folder. The web UI at http://127.0.0.1:8765/ shows the view,
the model's intents and a pause button; `--lan` serves it to your phone.

Switching away from the game pauses all input. `gmod-agent --help` lists the options,
`gmod-agent train-sounds` trains the sound recognizer on the game's own files.

Many servers don't allow bots. Check the rules of the server you play on, and edit
`gmod_agent/knowledge/server_rules.md` for yours.

## License

GPL-3.0-or-later
