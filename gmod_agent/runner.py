"""`gmod-agent play`: keep a model playing, with a fresh context every round.

Starts Claude Code (`claude -p`) or opencode (`opencode run`) against the running daemon and
restarts it whenever it stops. With Claude Code, which can't be compacted from outside, it
also starts a fresh session at every round end, handing over the notes the model saved with
remember(). opencode sessions are compacted in place by the daemon instead.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

KNOWLEDGE = Path(__file__).resolve().parent / "knowledge"
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
ROLES = {  # role -> MCP path
    "solo": "/mcp",
    "pilot": "/pilot/mcp",
    "strategist": "/strategist/mcp",
    "voice": "/voice/mcp",
}
# Each role's whole brief, the command reference and the TTT guide are its system prompt.
# Claude Code shows only the first 4096 characters of an MCP server's instructions (the rest of
# the pilot's rules never arrived), and its default system prompt is written for a coding
# assistant ("confirm outward-facing actions", "text is shown to the user").
START = {
    "solo": "Play now. Call `look` for the first frame (if the game is not focused, `focus_game` once), "
            "then keep acting.",
    "pilot": "Play now. Call `look` for the first frame (if the game is not focused, `focus_game` once), "
             "then keep calling `act`.",
    "strategist": "The round is running. Call `look`, publish first orders with `set_orders` right away "
                  "(even just \"Go to the nearest group; don't shoot anyone\"), then keep going.",
    "voice": "Start listening: call `wait_for` with what=\"voice\".",
}
# Claude Code features a game agent doesn't need or that cost time every turn, and nothing of the
# user's own setup (their CLAUDE.md, memory, git status) may leak into a public voice chat.
LEAN_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
    "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
    "ENABLE_TOOL_SEARCH": "false",            # the game tools load up front
    "DISABLE_AUTO_COMPACT": "1",              # never stall a round on a summary; the runner restarts
    "CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH": "16384",
}


def _get(port: int, path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return json.loads(r.read())


def system_prompt(role: str) -> str:
    """Static per role (no names, notes or rounds), so it stays in the prompt cache."""
    parts = [(KNOWLEDGE / f"{role}_system.md").read_text().strip()]
    if role in ("solo", "pilot"):
        parts.append((KNOWLEDGE / "commands.md").read_text().strip())
    parts.append("# Guide\n\n" + "\n\n".join((KNOWLEDGE / n).read_text().strip()
                                              for n in ("ttt.md", "server_rules.md")))
    return "\n\n".join(parts)


def _system_file(role: str) -> Path:
    """Written to the user's state folder: ~25 kB is too long for a Windows command line."""
    from .winutil import state_dir

    f = state_dir() / f"system-{role}.md"
    text = system_prompt(role)
    if not f.exists() or f.read_text(encoding="utf-8") != text:
        f.write_text(text, encoding="utf-8")
    return f


def _prompt(port: int, role: str = "solo") -> str:
    base = START[role]
    try:
        b = _get(port, "/api/briefing")
    except (urllib.error.URLError, OSError, ValueError):
        b = {"notes": [], "round": 0}
    extra = []
    if b.get("name"):
        extra.append(f"Your in-game name is \"{b['name']}\".")
    if b.get("round"):
        extra.append(f"This is a fresh session for a new round: earlier rounds were played in "
                     f"previous sessions (round boundary #{b['round']}).")
    if b.get("notes") and role != "pilot":
        extra.append("Your notes from earlier rounds:\n" + "\n".join(f"- {n}" for n in b["notes"]))
    return base + ("\n\n" + "\n\n".join(extra) if extra else "")


def _claude_cmd(port: int, model: str | None, prompt: str, path: str = "/mcp",
                effort: str | None = None, system_file: Path | None = None) -> list[str]:
    mcp = {"mcpServers": {"gmod": {"type": "http", "url": f"http://127.0.0.1:{port}{path}"}}}
    # Only the game tools: no shell, files or web for a model that is playing a game. dontAsk:
    # the game tools run and anything else is refused without a prompt, whatever the user's
    # default mode (auto mode adds a safety evaluation that delays every turn).
    cmd = ["claude", "-p", prompt, "--mcp-config", json.dumps(mcp), "--strict-mcp-config", "--tools", "",
           "--allowedTools", "mcp__gmod__*", "--permission-mode", "dontAsk", "--disable-slash-commands",
           "--output-format", "stream-json", "--verbose"]
    if system_file is not None:
        cmd += ["--system-prompt-file", str(system_file)]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def _opencode_cmd(model: str | None, prompt: str) -> list[str]:
    cmd = ["opencode", "run", "--agent", "gmod", "--title", "gmod-agent"]
    if model:
        cmd += ["--model", model]
    return cmd + [prompt]


def _show_claude(line: str, prefix: str = "") -> None:
    try:
        msg = json.loads(line)
    except ValueError:
        return
    if msg.get("type") != "assistant":
        return
    for part in msg.get("message", {}).get("content", []):
        if part.get("type") == "text" and part.get("text", "").strip():
            print(f"{prefix}  " + part["text"].strip().replace("\n", " ")[:200], flush=True)
        elif part.get("type") == "tool_use":
            args = part.get("input", {})
            short = (args.get("commands") or args.get("orders") or args.get("text") or args.get("note")
                     or args.get("topic") or "")
            print(f"{prefix}  -> {part.get('name', '').removeprefix('mcp__gmod__')} {str(short)[:120]}", flush=True)


class Runner:
    def __init__(self, client: str, port: int, model: str | None, role: str = "solo", effort: str | None = None,
                 think: bool = True):
        self.client, self.port, self.model, self.role, self.effort = client, port, model, role, effort
        self.think = think
        self.prefix = {"solo": "", "pilot": "[P]", "strategist": "[S]", "voice": "[V]"}[role]
        self.proc: subprocess.Popen | None = None
        self.restart_reason = ""
        self.stopping = False

    def watch_rounds(self) -> None:
        """Follow the daemon's events; restart Claude Code with a fresh context on compaction."""
        cursor = 0
        while not self.stopping:
            try:
                req = urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/events?after={cursor}", timeout=30)
                for raw in req:
                    if self.stopping:
                        return
                    line = raw.decode().strip()
                    if not line.startswith("data: "):
                        continue
                    for ev in json.loads(line[6:]):
                        cursor = max(cursor, ev["id"])
                        if ev["data"].get("compact") and self.client == "claude":
                            self.restart("new round: fresh context")
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(2)

    def daemon_up(self) -> bool:
        try:
            _get(self.port, "/api/briefing")
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def heartbeat(self) -> None:
        """Also ends the session when the daemon goes away: without its tools the model can
        only flail. The main loop starts a new one once the daemon is back."""
        down_since = None
        while not self.stopping:
            if self.daemon_up():
                down_since = None
            else:
                down_since = down_since or time.monotonic()
                if time.monotonic() - down_since > 5 and self.proc and self.proc.poll() is None:
                    self.restart("daemon went away")
            time.sleep(2)

    def restart(self, reason: str) -> None:
        self.restart_reason = reason
        p = self.proc
        if p and p.poll() is None:
            if sys.platform == "win32":
                p.terminate()
            else:
                p.send_signal(signal.SIGINT)
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()

    def run(self) -> None:
        threading.Thread(target=self.watch_rounds, daemon=True).start()
        threading.Thread(target=self.heartbeat, daemon=True).start()
        while not self.stopping:
            if not self.daemon_up():
                print("[gmod-agent play] waiting for the daemon ...", flush=True)
                while not self.stopping and not self.daemon_up():
                    time.sleep(2)
            prompt = _prompt(self.port, self.role)
            cmd = (_claude_cmd(self.port, self.model, prompt, ROLES[self.role], self.effort,
                               _system_file(self.role))
                   if self.client == "claude"
                   else _opencode_cmd(self.model, prompt))
            print(f"[gmod-agent play]{self.prefix} starting {self.client} ({self.role}, {self.model or 'default model'}"
                  + (f", effort {self.effort}" if self.effort else "") + ("" if self.think else ", no thinking")
                  + ")"
                  + (f" ({self.restart_reason})" if self.restart_reason else ""), flush=True)
            self.restart_reason = ""
            started = time.monotonic()
            env = dict(os.environ)
            if self.client == "claude":
                env.update(LEAN_ENV)
                if self.effort:   # the variable outranks --effort: a user's own setting would win
                    env["CLAUDE_CODE_EFFORT_LEVEL"] = self.effort
            if not self.think:
                env["MAX_THINKING_TOKENS"] = "0"  # answer straight away, no extended thinking
            cmd = [shutil.which(cmd[0]) or cmd[0]] + cmd[1:]  # Windows: claude.exe / claude.cmd
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                         cwd=Path(__file__).resolve().parent.parent, env=env)
            for line in self.proc.stdout:
                if self.client == "claude":
                    _show_claude(line, self.prefix)
                else:
                    print("  " + line.rstrip()[:200], flush=True)
            self.proc.wait()
            if self.stopping:
                break
            if not self.restart_reason:
                self.restart_reason = f"{self.client} exited with {self.proc.returncode}"
                if time.monotonic() - started < 10:
                    time.sleep(5)  # failing fast: don't spin


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gmod-agent play",
                                description="Keep a model playing through the running daemon, fresh context every round.")
    p.add_argument("--client", choices=["claude", "opencode"], default="claude")
    p.add_argument("--model", help="e.g. haiku or sonnet (claude), opencode-go/deepseek-v4.1-flash (opencode)")
    p.add_argument("--duo", action="store_true",
                   help="two agents: a strategist that sets orders and a fast pilot that carries them out")
    p.add_argument("--effort", choices=EFFORTS, help="Claude Code effort level (solo)")
    p.add_argument("--strategist-model", default="opus")
    p.add_argument("--strategist-effort", choices=EFFORTS, default="high")
    p.add_argument("--pilot-model", default="sonnet",
                   help="the pilot's model; 'local' lets the daemon's small vision model drive (the scout, "
                        "several decisions a second) and starts no pilot session")
    p.add_argument("--pilot-thinking", action="store_true", help="let the pilot think before acting (slower)")
    p.add_argument("--voice-model", default="sonnet", help="the agent that does the talking (duo)")
    p.add_argument("--pilot-effort", choices=EFFORTS, default="low", help="low keeps the pilot quick")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)
    exe = "claude" if args.client == "claude" else "opencode"
    if not shutil.which(exe):
        raise SystemExit(f"{exe} is not installed")
    if args.duo and args.client != "claude":
        raise SystemExit("--duo runs Claude Code sessions")
    try:
        _get(args.port, "/api/briefing")
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"The daemon isn't running on port {args.port} ({exc}). Start `gmod-agent` first.")
    runners = ([Runner("claude", args.port, args.strategist_model, "strategist", args.strategist_effort)]
               + ([] if args.pilot_model == "local" else      # the daemon's local pilot drives
                  [Runner("claude", args.port, args.pilot_model, "pilot", args.pilot_effort, think=args.pilot_thinking)])
               + [Runner("claude", args.port, args.voice_model, "voice", "low", think=False)] if args.duo
               else [Runner(args.client, args.port, args.model, effort=args.effort)])
    threads = [threading.Thread(target=r.run, daemon=True, name=f"runner-{r.role}") for r in runners]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        for r in runners:
            r.stopping = True
            r.restart("stopping")
        print("\n[gmod-agent play] stopped", file=sys.stderr)
