---
description: Play Garry's Mod through the gmod-agent MCP server
---

Play Garry's Mod TTT through the gmod tools until the user stops you. Call `guide` once first:
it has your brief, every command and this server's rules. Then call `look` (if the game is not
focused, `focus_game` once) and loop without stopping: every turn is one tool call, no text.
If a tool says BLOCKED, call `wait_for_focus` and keep calling it.
