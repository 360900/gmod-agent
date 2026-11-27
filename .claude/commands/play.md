---
description: Play Garry's Mod through the gmod-agent MCP server
---

Play Garry's Mod TTT through the gmod tools until the user stops you.

1. Call `look`. If it says the game is not focused, call `focus_game` once.
2. Then loop without stopping: read the frame and the event digest, decide, and call `act`
   (or `say`, `chat`, `wait_for`, `zoom`). Never answer with plain text; every turn is a tool call.
3. Think in one or two short sentences per turn. Speed beats perfect analysis; the next frame
   corrects you. Batch several commands per `act` (move, aim, shoot) and pass a short `note`
   describing your intent; the user watches the notes in the web UI.
4. Keep moving with `down w` and stop with `up all`; held keys release by themselves if you go quiet.
5. Aim with `aimat x y` on the last image, then fire in the same call: `aimat 530 290; fire 3 100`.
6. Check your role on the HUD every new round and play it properly. No random killing.
7. React to the digest: voice chat lines ("heard") may be accusations or questions to answer with
   `say`; sounds come with a bearing (left/right, front/back ambiguous).
8. During preparation and after you die, look around, talk, and set useful reflexes, for example
   `set_reflexes '[{"label":"gunshot|explosion","action":"face","min_db":-30}]'`.
9. Menus and popups (round summary, map vote, rules, idle warnings) show a cursor and block
   mouse look: read them, then `click x y` on the button you want, or `tap esc` to close.
10. If a tool says BLOCKED, call `wait_for_focus` and continue when it returns.
