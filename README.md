# gmod-agent

Lets an LLM play Garry's Mod (Trouble in Terrorist Town) through MCP. It sees the game window,
hears sounds with direction, listens and talks in voice chat, and moves, aims and shoots with
virtual input.

The models decide; a local brain carries it out 30 times a second. It knows the map (read from
the map file the game already has), its exact position (`cl_showpos`), and the players it has
seen, by name. Every action is an intent on a part of the body (gaze, legs, stance, trigger,
hands, voice), so they combine: follow someone while talking and firing back. Routes go around
walls, lava and deadly drops and open doors; reflexes fire back when shot and step out of lava.
It only uses what a player sees and hears. Speech, sound and text recognition run locally.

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

The first start downloads about 680 MB of speech and sound models (Kokoro, 350 MB more, only if
the default voice can't be loaded). They are kept in `~/.local/share/gmod-agent/models`
(`%LOCALAPPDATA%\gmod-agent\models` on Windows) and work offline after that.

## Use

Type `cl_showpos 1` in the game's console once (it's saved): the bot reads its exact position
from those numbers. Without it, it still plays, but steers by sight alone.

```sh
.venv/bin/gmod-agent --name <in-game name>   # start the game first, pick its window once
.venv/bin/gmod-agent play --duo              # Opus strategist, Sonnet pilot and Sonnet voice
```

`play` without `--duo` runs one model (`--model haiku`, or `--client opencode`). Interactive
use: `claude` then `/play` in this folder. The web UI at http://127.0.0.1:8765/ shows the view,
the model's intents and a pause button; `--lan` serves it to your phone.

The voice is [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (english_2026-10) speaking
as MrHat, a CC0 voice from Kyutai's voice donations. `--voice` picks another, and is remembered:

- `pocket:Greggy`, `pocket:STONE`, `pocket:developer-1`: other CC0 voices. `pocket:<file.wav>`:
  any clean recording of a few seconds. Pocket TTS keeps the pace of the recording.
- `kokoro:am_michael` (the fallback when Pocket TTS can't be downloaded or loaded),
  `kokoro:bm_george` and the other Kokoro voices; `piper:<speaker id>`.

Pocket TTS is by Kyutai (CC-BY-4.0); the sherpa-onnx export used is
[Duf-1/pocket-tts-sherpa-onnx](https://huggingface.co/Duf-1/pocket-tts-sherpa-onnx), pinned to
one revision and checked by SHA-256.

Switching away from the game pauses all input. `gmod-agent --help` lists the options,
`gmod-agent train-sounds` trains the sound recognizer on the game's own files,
`gmod-agent map <name> --render map.png` draws what the bot knows about a map.

Many servers don't allow bots. Check the rules of the server you play on, and edit
`gmod_agent/knowledge/server_rules.md` for yours.

## License

GPL-3.0-or-later
