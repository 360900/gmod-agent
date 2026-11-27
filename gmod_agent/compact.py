"""Compact the playing model's context at every round boundary.

- opencode: the running session is compacted through opencode's own API
  (POST /api/session/{id}/compact with delivery "steer": before its next model call).
- Claude Code has no way to trigger compaction from outside a running session, so
  `gmod-agent play` (runner.py) starts a fresh session instead when it sees the "compact" event.
- Anything else: a shell command given with --compact, run with GMOD_AGENT_ROUND set.

The model first gets a chance to save notes (remember tool): compaction waits until it made two
calls after the round ended, or 20 seconds passed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time

log = logging.getLogger(__name__)


def _wait_for_model(game, calls: int = 2, timeout: float = 20.0) -> None:
    start = game.calls
    deadline = time.monotonic() + timeout
    while game.calls - start < calls and time.monotonic() < deadline:
        time.sleep(0.2)


def _opencode_session() -> str | None:
    """The most recently active opencode session, preferring ones using the gmod agent."""
    out = subprocess.run(["opencode", "api", "session.list"], capture_output=True, text=True, timeout=20).stdout
    sessions = json.loads(out).get("data", [])
    if not sessions:
        return None
    sessions.sort(key=lambda s: (s.get("agent") == "gmod", s.get("time", {}).get("updated", 0)), reverse=True)
    return sessions[0]["id"]


def compact_opencode() -> str:
    if not shutil.which("opencode"):
        return "opencode is not installed"
    sid = _opencode_session()
    if not sid:
        return "no opencode session found"
    res = subprocess.run(["opencode", "api", "session.compact", "--param", f"sessionID={sid}",
                          "-d", json.dumps({"delivery": "steer"})], capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        return f"opencode compaction failed: {(res.stderr or res.stdout).strip()[:200]}"
    return f"compacted opencode session {sid}"


def run(game) -> None:
    mode = game.cfg.compact
    if mode == "none":
        return
    _wait_for_model(game)
    client = game.client_name.lower()
    try:
        if mode == "opencode" or (mode == "auto" and "opencode" in client):
            what = compact_opencode()
        elif mode == "auto":
            # Claude Code and others: a `gmod-agent play` runner restarts the session on this event.
            what = "fresh session requested" if game.runner_attached() else (
                f"can't compact {game.client_name or 'this client'} from outside; run it through "
                "`gmod-agent play` to get a fresh context every round")
        else:
            res = subprocess.run(mode, shell=True, capture_output=True, text=True, timeout=120,
                                 env={**os.environ, "GMOD_AGENT_ROUND": str(game.round_no)})
            what = f"ran compaction command (exit {res.returncode})"
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        what = f"compaction failed: {exc}"
    game.events.add("system", f"Context compaction: {what}", compact=True, round=game.round_no)
    game.notes_pending = True  # the next digest repeats the notes into the fresh context
