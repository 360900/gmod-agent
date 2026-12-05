# gmod-agent

Models that play Garry's Mod's Trouble in Terrorist Town (TTT) like a person, on public servers
with real people: they watch the screen, listen, talk in voice chat, walk the map, fight and follow
the server's rules. `README.md` is the user-facing description and every module's docstring is that
part's exact contract. This file is what I want and how we work.

## Scope

- One body, two models. A small local vision model (the **actor**) decides what the body does right
  now, several times a second. Claude (the **planner**) follows the round, writes the actor's
  long-term GOAL and does all the talking. Code carries decisions out and decides nothing.
- TTT, on servers that allow bots. Linux and Windows.
- Later the same system should drive real robots, by presenting the real world to the models as
  gameplay. A mechanism that only works because this is GMod is the wrong mechanism.
- Out of scope: training on GMod data; a generalist navigation model (NitroGen takes no commands,
  DualVLN failed on GMod frames); anything that reads or changes the game from inside.

## What I want

1. **Generalization above everything.** Generalist models and generalist actions. No constructed
   actions, no programmed behaviours (scout, roam, unstick, behaviour modes), no scenario-specific
   prompt rules. The models get context and decide. Scenarios implemented one by one leave it ready
   for nothing else: that is the entire point of one brain made of models. Test every proposal with
   "does this hardcode a situation?"
2. **The model is in total control, only assisted.** Code may help carry out what the actor chose:
   drive the route it picked, open the door on that route, get unstuck, offer the ways it can walk.
   Code never starts anything on its own.
3. **Fast and local.** The actor answers several times a second or the whole thing is pointless.
   What happens on the screen right now (a fight, a kill, someone shooting, an excuse for a kill) is
   its call; it never waits for the planner. Expected to come out of its context and the GOAL, never
   out of code: after a kill it puts the crosshair on the killer and the victim to read their names;
   the killer of an identified innocent is shot unless they explain quickly, and the actor judges
   the explanation; whoever shoots a detective is shot on the spot.
4. **The planner is not the pilot.** Long-term only: where to be in general, whom to stay with, who
   may be shot and why, what to say. It never names keys or movements. It runs on my Claude
   subscription through Claude Code, not the paid API. If it ever runs on the API: log the costs, at
   most one call a second, and tell me how fast each $10 went.
5. **Knowledge instead of rules.** Don't tell the planner to check its surroundings: it infers from
   TTT what the actor must do and tells it. The reason for a behaviour goes into the planner's
   knowledge, never into code. Example: with no destination a player roams new places, looking
   around, to find bodies, events and people; a group of people ends the roaming, because something
   to watch and take part in was what it was for.
6. **The small model is an imbecile.** About 4B, very hard to prompt, good for this constrained
   task. Tell it everything literally and strictly, with a fixed answer form; the planner's prompt
   makes the planner write for it the same way. Keep the generality in what it may decide, not in
   vague wording. Qwen is only the current pick: choose the model by benchmark.
7. **One manual action: shooting back.** Shot at, the body turns to the shooter at once and fires
   back; no model decides that. Every trigger, the reflex's and the actor's, fires only while that
   very person is under the crosshair and stops when someone else steps in front. We can't kill
   people at random: the actor keeps checking whom it shoots and why.
8. **Fair play, a hard rule.** Only what a player sees and hears: the screen, the sound, the game's
   own console, map geometry a player can see. No memory reading, injection or Lua addons, no
   positions of unseen players, no hidden map knowledge (switched-off traps, traitor buttons and
   doors, secret rooms). Nothing that could count as hacking. Check every new sense against this.
9. **Player-like autonomy.** Actions compose and end independently: crouch, search a body, shoot,
   stop, stand up; follow someone while talking and shooting; see the wrong person under the
   crosshair and stop at once.
10. **Nothing about a player is fixed.** Names and looks change mid-game (renames, copied names,
    disguises). Names are short-term and read again constantly; nothing durable hangs on one.
11. **Every map, automatically.** There will always be new maps: it takes what it needs from the map
    file the client already has and learns the rest by walking. Never per-map work.
12. **Root causes.** A live failure is traced in the recordings to the part that failed before
    anything changes. No symptom patches.

## How we work

- **Evidence loop:** watch, replay, walk-only live run, trace, fix.
  - `gmod-agent --watch` runs both models while I play and sends no input. A mismatch with what I
    do might be a problem, not always: standing still in a fire is one; dying to kill whoever lit
    it is a valid choice.
  - Every look (with its frame) and every planner turn is recorded in the data folder
    (`~/.local/share/gmod-agent/{actor,planner}`, `%LOCALAPPDATA%\gmod-agent` on Windows).
  - A change to a prompt, a model or a server setting is replayed on recorded looks with
    `tools/replay.py` and kept only when the numbers say so. Test with real inputs.
  - During a run, check the results every 5 minutes, not at the end.
- **Live runs** take my keyboard and mouse on a public server: say what will start and wait for my
  go, every run. Until I lift it: `--no-shoot --no-speak`, walking and looking only. Watching and
  replaying need no go.
- **While I play**, my game shares the CPU and GPU with you: `nice`, one thread, small samples,
  and borrow the daemon's model (`tools/replay.py --port 9932`) instead of loading a second one.
  I approve commands mid-game: one purpose per command, readable at a glance, deletions alone.
- **Prompting the actor:** facts about now (STATE, BLOCKED, MARKED, WAYS) in short literal lines,
  and choices offered as marked things. Measured on Qwen3.5-4B: it picks well among marked things
  and cannot steer with raw keys; it copies whatever of its own answers it is shown; a line late in
  the text wins (the hurt line is last on purpose); told of a deadly drop it walks on.
- **Tests:** `.venv/bin/python -m unittest discover -s tests` (no pytest). The real-map tests skip
  without the game's maps or with `GMOD_AGENT_FAST=1`.
- What nothing uses is deleted, not kept dormant: git has the history.
- Platform parts come in pairs (`capture.py` / `capture_win.py`, also `inputdev`, `focus`,
  `audio`): a change to one side keeps the other working.

## Implementation

```
senses -> world model -> actor (3 looks/s) -> executor -> brain (30 Hz) -> keys and mouse
   |                        ^ GOAL                           ^
   +-> events -> planner (on events, else every 12 s) -> voice    reflex
```

- **Session** (`game.py`): senses, guards, the event log and the state lines both models read.
  Input reaches the game only while it is focused, the Steam overlay is closed and the web UI's
  pause is off (`Game.driving()`); `--watch` never sends any.
- **Senses:** screen capture; the person detector (D-FINE-N in its own process, `perceive.py`,
  `track.py`) run on the very frame the actor gets, a follower between its looks (`follow.py`),
  names read under the crosshair (`ocr.py`); the game's console with `-condebug` (`conlog.py`:
  exact position from `getpos`, map, role, round, chat, renames), else `cl_showpos` off the screen
  (`pose.py`, `showpos.py`); HUD, hits, death, blocked legs (`body.py`); sounds named with their
  direction and voice chat as text (`audio.py`, `soundmodel.py`, `speech.py`).
- **Position key:** Scroll Lock is bound to `getpos` and tapped a few times a second. Virtual taps
  combine with keys I hold (Ctrl+F9 opened the desktop overview, Shift+keypad 0 pasted), so the tap
  is skipped while a real modifier is down. Ask before changing a bind.
- **World model** (`worldmodel.py`): players only, each with a stable id, placed on the map. A name
  is dropped 30 s after it was last read.
- **Actor** (`actor.py`): llama.cpp, one look at a time. A look is the frame with a numbered box on
  every person (a person keeps their number) and a lettered circle on every way, plus the lines
  GOAL, STATE, HEARD, BLOCKED, SHOOTING, ROLE, MARKED, REMEMBERED, WAYS, NEWS, its last answers and
  the hurt line. The answer is one schema-bound JSON `{see, go, look, point, shoot, key}` whose
  choices are what that look offers. A GOAL the planner hasn't renewed for 45 s is dropped.
- **Ways** (`ways.py`): what lies beyond the room the body is in (the places in sight within
  10 m), from the nav mesh, a letter each, marked "leaves this room" or "inside this room" and
  "new" until it has been there this round. Picking one look after look is roaming.
- **Executor** (`executor.py`): the answer as intents, held until the next one. The trigger and a
  change of way each need two looks in a row.
- **Brain** (`brain.py`): the one executive, 30 ticks a second. Intents on tracks (GAZE, LEGS,
  STANCE, TRIGGER, HANDS) with a priority (`NAV < MODEL < COMBAT < REFLEX < SURVIVAL`) and a guard
  checked every tick, merged into one set of keys and one mouse move. Composition comes from here.
- **Navigation** (`navigator.py`, `world/`): the map file becomes a walkable grid, a nav mesh and
  routes with an action per step (door, jump, ladder, drop, swim), without what a player can't see.
  The route driver probes for danger every tick, reports blocked legs, and floor the mesh lacks is
  learned from where the body stands.
- **Reflex** (`reflex.py`): shooting back, and the one refusal: legs about to carry the body into
  lava, open air or a deadly drop stop, step back, and the actor is told.
- **Planner** (`planner.py`): one `claude -p` per turn on the Claude Code login, no tools, with the
  actor's marked frame, the events, the people seen, the actor's reports and its own notes; answers
  `{goal, say, notes}`. A turn comes 1 s after something happens to us or is said to us, 6 s after
  talk around us, else every 12 s. Its prompt ends with `knowledge/ttt.md` and
  `knowledge/server_rules.md`.
- **Voice** (`speech.py`, `rvc.py`): local speech to text and text to speech into a virtual
  microphone, push-to-talk, waiting for a pause.
- **Daemon** (`server.py`): the command line and the web UI with its pause button. Subcommands:
  `calibrate`, `train-sounds`, `map`.
