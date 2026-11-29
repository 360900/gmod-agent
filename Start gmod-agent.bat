@echo off
rem Double-click to start gmod-agent and open its web UI; change its settings there (Settings).
rem Options given here are passed on, e.g. "Start gmod-agent.bat" --watch
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo No .venv in %~dp0
  echo Install gmod-agent first: see "Install" in README.md.
  pause
  exit /b 1
)
title gmod-agent
echo Starting gmod-agent. Close this window or press Ctrl+C to stop it.
".venv\Scripts\python.exe" -m gmod_agent.server --open %*
if errorlevel 1 pause
