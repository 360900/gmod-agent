# gmod-agent

Lets an LLM play Garry's Mod (built for Trouble in Terrorist Town) through MCP. Works with
Claude Code, opencode, or any MCP client that accepts images in tool results.

- **Sees** the game window continuously (PipeWire screen capture, ~1% CPU) and gets a frame with
  degree rulers after every action.
- **Aims in degrees** (`aim 12 -3`) or at pixels (`aimat 530 290`), exact to the game's
  sensitivity and FOV, and corrected for turns made since the frame. Clicks menus at pixels.
- **Keeps going between turns**: walking and shooting are continuous states (`walk w`,
  `aimat 530 290; shoot 800`) that run until the model changes them, so the player never
  freezes while the model thinks.
- **Reacts fast on its own**: a local loop faces gunshots, screams and footsteps from behind (and
  resolves front/back with a second turn), faces the shooter when hit, reloads an empty clip,
  and stops when walking into a wall. It reads role, HP and clip from the HUD. It never picks
  targets or shoots; that stays with the model.
- **Knows TTT**: a guide built from the gamemode source (roles, keys, shop, bodies, karma, menus,
  what to do when) plus the server's rules, in `gmod_agent/knowledge/` (edit `server_rules.md`
  for another server).
- **Hears** with direction: every sound gets a label (gunshot, footsteps, explosion, ...) and a
  bearing; simultaneous sounds from different directions are reported separately.
- **Listens and talks** in voice chat: other players are transcribed, `say` speaks with
  push-to-talk.
- **Web UI** with the live view, the model's intents and inputs, what it saw and where it aimed,
  a sound radar, and a pause button.

Speech, sound labels and TTS run locally with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
(Parakeet v3, Kokoro, CED). No audio leaves your machine. The voice is Kokoro's `am_michael`;
`--voice kokoro:<name>` picks another (male: am_adam, am_echo, am_eric, am_fenrir, am_liam,
am_michael, am_onyx, am_puck, bm_daniel, bm_fable, bm_george, bm_lewis) and `--voice piper:<id>`
the lighter Piper voices. With sherpa-onnx's CUDA build and `--gpu-voice` it speaks about 5x
faster on an NVIDIA GPU; it's off by default because a second GPU client next to the game
coincided with a driver error that froze the game once:

```sh
.venv/bin/pip install "sherpa-onnx==2.0.3+cuda13.cudnn9.onnxruntime1.28.2" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
```

## Requirements

- Linux with PipeWire and xdg-desktop-portal (any desktop with a ScreenCast portal)
- KDE Plasma 6 (Wayland or X11) or any X11 session, to know which window has focus.
  Elsewhere, `--no-focus-guard` sends input regardless of focus.
- Write access to `/dev/uinput` (Steam's `steam-devices` udev rules usually grant it)
- Python 3.11+, PyGObject, GStreamer with the PipeWire plugin, ffmpeg
  (Arch: `python-gobject gst-plugin-pipewire ffmpeg`, Debian/Ubuntu: `python3-gi gstreamer1.0-pipewire ffmpeg`)
- For the overlay on Wayland: a Chromium-based browser, `xdotool` and `xprop`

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
   .venv/bin/gmod-agent --name <your in-game name>
   ```
   The name is remembered for later starts.
2. Optional: while alive in game and standing still, run `.venv/bin/gmod-agent calibrate` and
   switch to the game. It spins the view and measures from the image whether aiming is exact.
3. Open the web UI at http://127.0.0.1:8765/. With one monitor, watch it on a phone or tablet
   instead: start the daemon with `--lan`, scan the printed QR code, or open the printed link
   (it carries an access token; without it other devices get nothing; `--no-auth` drops the
   token on a network you trust). If a firewall is
   active, allow the port on your local network, for example with ufw:
   `sudo ufw allow in on <interface> to any port 8765 proto tcp`.
4. Start a model:
   - `.venv/bin/gmod-agent play` runs Claude Code headless with only the game tools
     (`--model haiku` is fastest). `--client opencode` runs opencode with DeepSeek V4.1 Flash.
   - Or interactively from this folder: `claude` then `/play`, or `opencode --agent gmod`.

Every round end, the model's context is compacted so each round starts lean: opencode sessions
are compacted in place, and `gmod-agent play` gives Claude Code a fresh session (Claude Code
can't be compacted from outside, so interactive Claude Code sessions just keep growing). Notes
the model saves with `remember` carry over either way. `--compact` changes this.

The game window must stay focused while the model plays. Switching to another window pauses
all input and releases held keys, and so does the pause button in the web UI (or Space).
Held keys are also released if the model goes quiet for 15 seconds, and `--no-instincts`
turns the local reactions off.

Options: `gmod-agent --help` (FOV, sensitivity and push-to-talk key are read from the game
config; `--keyboard-layout` overrides the detected layout used to type chat).

## Sound recognition

Sounds are recognized from the game's own sound files (Source and GMod archives plus the
workshop content the server sent you), so gunshots name the weapon. Train the recognizer once,
and again when you join a server with new content:

```sh
.venv/bin/pip install -e '.[train]' --extra-index-url https://download.pytorch.org/whl/cu130  # NVIDIA GPU
.venv/bin/gmod-agent train-sounds        # ~10 min on a recent GPU, much longer on CPU
```

It trains a small network on those files under simulated in-game conditions (distance, echo,
pitch, overlapping sounds, noise) and saves it to `~/.local/share/gmod-agent/`; playing only
needs the CPU. Without a trained model, sounds are matched against the files directly, which is
less accurate. `tools/eval_sounds.py` measures recognition through the live audio pipeline.

## Tools

| Tool | What it does |
|---|---|
| `look` | Current frame and everything since the last call |
| `guide` | TTT knowledge and server rules, whole or by topic |
| `remember` | Notes that survive the per-round context compaction |
| `act` | Run commands (`walk`, `shoot`, `stop`, `aim`, `aimat`, `fire`, `tap`, `click x y`, `scroll`, `wait`, ...), then return a fresh frame |
| `zoom` | Full-resolution crop for reading small text or spotting distant players |
| `wait_for` | Block until a sound, a voice line, or a matching event |
| `say` / `chat` | Voice chat (TTS with push-to-talk; Traitor-only voice with `team`) / text chat |
| `focus_game` / `wait_for_focus` | Start a session / resume after the user paused it |

## Limits

- Stereo can't tell front from back. Bearings are reported with both readings.
- A model turn takes seconds. Instincts and continuous states cover the gap, but decisions
  (who to shoot, where to go) happen at the model's pace.
- HUD reading expects the vanilla TTT HUD; with a custom HUD the status line omits role/HP/clip.
- Pixel aiming assumes the normal FOV; while zoomed through a scope, use small `aim` steps.
- Many servers don't allow bots. Check the rules of the server you play on.

## License

GPL-3.0-or-later
