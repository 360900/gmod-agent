"""Replay recorded looks through the actor's model, or recorded turns through the planner.

A change to a prompt or to the model server is tried on what really happened before it is kept:

    python tools/replay.py actor RUN [--system FILE] [--flags "-np 2 ..."] [--where TEXT] [--drop TEXT] [--every N] [--reps N]
    python tools/replay.py planner RUN [--first I] [--turns N]

RUN is an actor log of the daemon (<data>/actor/<run>.jsonl, its frames next to it in <run>/), a
planner log (<data>/planner/<run>.jsonl), or a folder of the first watch harness
(decisions.jsonl, looks/, planner.jsonl). `actor` asks the model again about every recorded frame
with the text it had then, and prints what it decides, how often that differs from the recording
and how fast it answers. `planner` plays the recorded turns in order, each with the frame of its
moment, carrying the notes and the GOAL forward as the daemon does (real Claude calls).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import re
import shlex
import statistics
import sys
import tempfile
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gmod_agent import actor as A  # noqa: E402
from gmod_agent import planner as PL  # noqa: E402
from gmod_agent.game import shoot_back  # noqa: E402

PORT = 9942      # a server of its own, next to the daemon's


def rows(path: Path) -> list[dict]:
    return sorted((json.loads(line) for line in open(path)), key=lambda r: r["t"])


def looks(run: Path) -> list[dict]:
    """The recorded looks: frame file, the text the actor had, the marks on it, what it answered."""
    if run.is_dir():     # the first watch harness: the text is rebuilt the way the actor writes it now
        goals = rows(run / "planner.jsonl")
        at = [g["t"] for g in goals]
        out = []
        for d in rows(run / "decisions.jsonl"):
            i = bisect.bisect_right(at, d["t"]) - 1
            hurt = re.search(r"lost (\d+) health", d["hit"] or "")
            seen = "health" in d["state"] and "not visible" not in d["state"]
            lines = [f"GOAL: {goals[i]['goal'] if i >= 0 else A.NO_GOAL}", f"STATE: {d['state']}",
                     "HEARD: gunshot ahead/behind (or behind)" if hurt else "HEARD: nothing loud.", "SHOOTING: nobody."]
            if d["role"] and d["round"] == 3:
                lines.append(f"ROLE: {d['role']}")
            lines.append("MARKED: " + ("; ".join(f"{x} = " + ("body on the floor" if x[0] == "B" else "name not read")
                                                 for x in d["labels"]) or "nobody"))
            if hurt:
                lines.append(f"YOU ARE BEING HURT by a gunshot: lost {hurt.group(1)} health just now. "
                             + shoot_back(d["labels"]))
            elif seen:
                lines.append("Nobody is hurting the player.")
            out.append({"t": d["t"], "frame": run / "looks" / d["img"], "context": "\n".join(lines),
                        "labels": d["labels"], "answer": d["answer"]})
        return out
    return [{"t": r["t"], "frame": run.with_suffix("") / r["frame"], "context": r["context"],
             "labels": r.get("seen", list(r["ids"])), "away": [x for x in r["ids"] if x not in r.get("seen", r["ids"])],
             "ways": r.get("ways", []), "aim": r.get("aim", [None, ""]), "answer": r["answer"]}
            for r in rows(run) if r.get("frame") and (run.with_suffix("") / r["frame"]).exists()]


def actor(args) -> None:
    todo = [x for x in looks(args.run) if args.where in x["context"]][::args.every] * args.reps
    for x in todo:      # lines the actor is no longer given
        x["context"] = "\n".join(line for line in x["context"].split("\n") if not line.startswith(tuple(args.drop)))
        lab, name = x.get("aim", [None, ""])
        if lab is not None and not name and "GAME SHOWS NO PLAYER NAME" not in x["context"]:
            x["context"] += (f"\nTHE CROSSHAIR IS ON {lab}, AND THE GAME SHOWS NO PLAYER NAME: {lab} is scenery, "
                             "not a player. Do not follow, watch or shoot it.")
            x["labels"] = [v for v in x["labels"] if str(v) != str(lab)]
            x["away"] = [v for v in x.get("away", ()) if str(v) != str(lab)]
    a = A.Actor(None, "auto")
    a.url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    a.flags = shlex.split(args.flags)
    if not a._ensure_server():
        sys.exit("the model server did not start")
    system = args.system.read_text() if args.system else ""
    got, t0 = [], time.monotonic()
    try:
        for x in todo:
            ans = a.ask(x["frame"].read_bytes(), x["context"], x["labels"], system, x.get("away", ()), x.get("ways", ()))
            if ans:
                got.append((x, ans, a.latency, dict(a.timings)))
    finally:
        a.stop()
    n = len(got)
    if not n:
        sys.exit("no answers")
    med = lambda k: statistics.median(tm.get(k, 0) for *_, tm in got)  # noqa: E731
    share = lambda f: f"{100 * sum(1 for x, ans, *_ in got if f(x, ans)) / n:.0f}%"  # noqa: E731
    hurt = lambda x: "YOU ARE BEING HURT" in x["context"]  # noqa: E731
    turns = ("left", "right", "behind", "up", "down")
    print(f"{n} looks, {n / (time.monotonic() - t0):.2f} a second, each {statistics.median(lat for _, _, lat, _ in got):.3f} s "
          f"(prompt {med('prompt_n'):.0f} tokens in {med('prompt_ms'):.0f} ms, {med('predicted_n'):.0f} out in "
          f"{med('predicted_ms'):.0f} ms)")
    print(f"look: a person {share(lambda x, ans: ans['look'] in x['labels'])}, keep {share(lambda x, ans: ans['look'] == 'keep')}, "
          f"a turn {share(lambda x, ans: ans['look'] in turns)}, a spot {share(lambda x, ans: ans['look'] == 'point')}")
    print(f"go: a person {share(lambda x, ans: ans['go'] in x['labels'])}, stay {share(lambda x, ans: ans['go'] == 'stay')}, "
          f"a way {share(lambda x, ans: ans['go'] in x.get('ways', ()))}, a spot {share(lambda x, ans: ans['go'] == 'point')}, "
          f"raw {share(lambda x, ans: ans['go'] in ('forward', 'back', 'left', 'right'))}")
    shots = [(x, ans) for x, ans, *_ in got if ans["shoot"] != "-"]
    print(f"shoot: {len(shots)} of {n} ({sum(not hurt(x) for x, _ in shots)} while nobody was hurting it); "
          f"hurt in {sum(hurt(x) for x, *_ in got)} looks, shot back in {sum(hurt(x) for x, _ in shots)}")
    print("keys:", dict(collections.Counter(ans["key"] for _, ans, *_ in got)))
    print("same as recorded: " + ", ".join(f"{k} {share(lambda x, ans, k=k: ans[k] == x['answer'].get(k))}"
                                           for k in ("go", "look", "shoot", "key")))
    for x, ans in shots[:args.show]:
        print(f"  shoot {ans['shoot']} at {x['frame'].name}: {ans['see']!r}")


def planner(args) -> None:
    run = args.run
    turns = rows(run / "planner.jsonl" if run.is_dir() else run)[args.first:args.first + args.turns]
    logs = [run] if run.is_dir() else sorted((run.parent.parent / "actor").glob("*.jsonl"))
    frames = sorted((x for log in logs for x in looks(log)), key=lambda x: x["t"])
    at = [x["t"] for x in frames]
    if not frames:
        sys.exit("no recorded frames for these turns")
    p = PL.Planner(types.SimpleNamespace(), "sonnet")
    p._file = Path(tempfile.gettempdir()) / "gmod-agent-replay-planner.md"
    p._file.write_text(PL.system_text())
    notes = goal = ""
    kept = 0
    for turn in turns:
        frame = frames[min(len(frames) - 1, bisect.bisect_left(at, turn["t"]))]["frame"]
        text = turn["input"].split("\nYOUR NOTES:")[0] + f"\nYOUR NOTES: {notes or 'none'}\nCURRENT GOAL: {goal or 'none'}"
        t = time.perf_counter()
        d = p._call(frame.read_bytes(), text)
        new, memo = d["goal"].strip(), d["notes"].strip()
        kept += new.lower() == "same"
        print(f"[{time.perf_counter() - t:4.1f} s] GOAL: {new}\n         SAY: {d['say']!r}  NOTES: {memo[:160]}")
        goal = goal if new.lower() in ("same", "") else new
        notes = notes if memo.lower() == "same" else memo
    print(f"{kept} of {len(turns)} turns kept the GOAL; ${p.spent:.2f} at API prices")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("actor")
    a.add_argument("run", type=Path)
    a.add_argument("--system", type=Path, help="a prompt to try instead of the actor's")
    a.add_argument("--flags", default="", help="more llama.cpp flags for the server it starts, e.g. \"-np 2\"")
    a.add_argument("--port", type=int, default=PORT, help="the model server's port: its own by default; 9932 borrows "
                                                        "the running daemon's")
    a.add_argument("--where", default="", help="only looks whose text contains this, e.g. \"YOU ARE BEING HURT\" or \"MARKED: 1\"")
    a.add_argument("--drop", action="append", default=[], help="leave out the text lines that start with this "
                                                              "(repeatable), e.g. \"YOUR LAST ANSWERS\"")
    a.add_argument("--every", type=int, default=1, help="every Nth look")
    a.add_argument("--reps", type=int, default=1, help="ask about each look this often")
    a.add_argument("--show", type=int, default=10, help="list this many shoot answers")
    a.set_defaults(func=actor)
    pl = sub.add_parser("planner")
    pl.add_argument("run", type=Path)
    pl.add_argument("--first", type=int, default=0)
    pl.add_argument("--turns", type=int, default=8)
    pl.set_defaults(func=planner)
    args = ap.parse_args()
    args.func(args)
