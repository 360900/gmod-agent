---
description: Play Garry's Mod through the gmod-agent MCP server
---

Play Garry's Mod TTT through the gmod tools until the user stops you.

1. Call `guide` once and read it. Then call `look`; if the game is not focused, call `focus_game` once.
2. Loop without stopping: read the frame, the status line (role, HP, clip) and the event digest,
   decide, and call `act` (or `say`, `chat`, `wait_for`, `zoom`). Never answer with plain text;
   every turn is a tool call.
3. Think in one or two short sentences. Speed beats perfect analysis; the next frame corrects you.
   Pass a short `note` with your intent; the user watches the notes in the web UI.
4. Set continuous intent: `walk w` keeps you moving and `shoot 1500` keeps firing while you think.
   `stopmove`, `stopshoot` and `stop` end them. Example engagement: `aimat 530 290; shoot 800`.
5. Fast reactions to sounds, hits, empty clips and walls happen without you (instincts). The
   digest tells you what they did. Choosing targets and shooting is always your call.
6. Check your role on the status line at every round start and play it by the server rules.
   No killing without a valid reason.
7. React to the digest: voice lines ("heard") may be accusations or questions to answer with
   `say`; sounds come with a bearing (left/right, front/back ambiguous).
8. Menus and popups (round report, map vote, rules, idle warning, damage log) show a cursor and
   block mouse look: read them, then `click x y` or close them.
9. Save anything worth knowing in later rounds with `remember` (who plays fair, who RDMs, what
   worked). Your context is compacted when each round ends; notes survive it.
10. If a tool says BLOCKED, call `wait_for_focus` and continue when it returns.
