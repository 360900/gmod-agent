# gmod-agent

Lets an LLM play Garry's Mod (built for Trouble in Terrorist Town) through MCP. Works with
Claude Code, opencode, or any MCP client that accepts images in tool results.

- **Sees** the game window continuously (PipeWire screen capture, ~1% CPU) and gets a frame with
  degree rulers after every action.
- **Aims in degrees** (`aim 12 -3`) or at pixels (`aimat 530 290`), exact to the game's
  sensitivity and FOV, and corrected for turns made since the frame. Clicks menus at pixels.
- **Acts fast**: one call runs a batch (`down w; aimat 530 290; fire 3 90`) at native speed.
- **Hears** with direction: every sound gets a label (gunshot, footsteps, explosion, ...) and a
  bearing; simultaneous sounds from different directions are reported separately.
- **Listens and talks** in voice chat: other players are transcribed, `say` speaks with
  push-to-talk.
- **Reflexes** the model can set (for example: face gunshots) run locally in under 0.5 s.
- **Web UI** with the live view, the model's intents and inputs, what it saw and where it aimed,
  a sound radar, and a pause button.

Speech, sound labels and TTS run locally on the CPU with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
(Parakeet v3, Piper, CED). No audio leaves your machine.

## Requirements

- Linux with PipeWire and xdg-desktop-portal (any desktop with a ScreenCast portal)
- KDE Plasma 6 (Wayland or X11) or any X11 session, to know which window has focus.
  Elsewhere, `--no-focus-guard` sends input regardless of focus.
- Write access to `/dev/uinput` (Steam's `steam-devices` udev rules usually grant it)
- Python 3.11+, PyGObject, GStreamer with the PipeWire plugin
  (Arch: `python-gobject gst-plugin-pipewire`, Debian/Ubuntu: `python3-gi gstreamer1.0-pipewire`)

## Install

```sh
python -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

The first start downloads about 650 MB of speech and sound models to
`~/.local/share/gmod-agent/models`.

## Use

1. Start the game, then the daemon. The first time, pick the Garry's Mod window in the screen
   share dialog; the choice is remembered.
   ```sh
   .venv/bin/gmod-agent
   ```
2. Optional: while alive in game and standing still, run `.venv/bin/gmod-agent calibrate` and
   switch to the game. It spins the view and measures from the image whether aiming is exact.
3. Open the web UI at http://127.0.0.1:8765/.
4. Start a model from this folder:
   - Claude Code: `claude`, then `/play`. The MCP server comes from `.mcp.json`.
   - opencode: `opencode --agent gmod` (DeepSeek V4.1 Flash; edit `opencode.json` to change it).

The game window must stay focused while the model plays. Switching to another window pauses
all input and releases held keys, and so does the pause button in the web UI (or Space).
Held keys are also released if the model goes quiet for 8 seconds.

Options: `gmod-agent --help` (FOV, sensitivity and push-to-talk key are read from the game
config; `--keyboard-layout` overrides the detected layout used to type chat).

## Tools

| Tool | What it does |
|---|---|
| `look` | Current frame and everything since the last call |
| `act` | Run commands (`aim`, `aimat`, `fire`, `down`/`up`, `hold`, `tap`, `click x y`, `scroll`, `wait`, `level`, `snap`), then return a fresh frame |
| `zoom` | Full-resolution crop for reading small text or spotting distant players |
| `wait_for` | Block until a sound, a voice line, or a matching event |
| `say` / `chat` | Voice chat (TTS with push-to-talk) / text chat |
| `set_reflexes` | Local reactions to labeled sounds |
| `focus_game` / `wait_for_focus` | Start a session / resume after the user paused it |

## Limits

- Stereo can't tell front from back. Bearings are reported with both readings.
- A model turn takes seconds, so reflexes handle what must be instant. Everything else runs at
  the model's pace.
- Pixel aiming assumes the normal FOV; while zoomed through a scope, use small `aim` steps.
- Many servers don't allow bots. Check the rules of the server you play on.

## License

GPL-3.0-or-later
