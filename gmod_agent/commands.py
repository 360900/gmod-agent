"""What the models say the body should do, as intents for the brain.

A command line holds commands separated by ';' (they run side by side, each on its own tracks)
and chains joined by '>' (each starts when the one before has finished successfully):

    crouch; id b2 > fire p3 every 400; say "found him"
    follow p3 near 150; look p3
    cancel #5

Targets: an entity of the world model (p3, b2, x1; a known player's name works too), pixels of
the last image (`412 300`: a person there becomes a player entity, a body or thing a point),
`area B3` (a part of the map), `dir <yaw> [pitch]` (degrees from where we look now, + right/up).

Every command answers with the intent it made ("#7 move p3") so it can be cancelled or chained;
the DOING line of every result shows what is going on and why something waits. The old
commands (goto, aimat, attack, shoot, stopshoot, ...) are kept as names for the same intents.
"""

from __future__ import annotations

import math
import re
import shlex

from .brain import P, T, fire_guard

INTENT_OPS = {"look", "move", "goto", "go", "follow", "crouch", "stand", "fire", "attack", "shoot", "use", "id",
              "say", "cancel", "stop", "stopmove", "stopshoot", "stoptrack", "walk", "jump", "cjump",
              "track", "aim", "aimat", "cover", "explore", "wait"}


class Commands:
    def __init__(self, game):
        self.game = game

    # parsing --------------------------------------------------------------------------------------
    def handles(self, op: str) -> bool:
        """Body commands; `wait` alone stays the old blocking pause between raw commands, and is
        an intent only inside a '>' chain."""
        return op in INTENT_OPS and op != "wait"

    def run_chain(self, chain: str, owner: str = "model") -> list[str]:
        """One '>'-chain. Returns a line per command."""
        out: list[str] = []
        prev = None
        for raw in [c.strip() for c in chain.split(">") if c.strip()]:
            try:
                parts = shlex.split(raw)
            except ValueError:
                parts = raw.split()
            op, args = parts[0].lower(), parts[1:]
            msg, it = self.one(op, args, owner, after=prev)
            out.append(f"{raw}: {msg}")
            if it is None and prev is not None and op not in ("cancel", "stop"):
                break
            prev = it.id if it is not None else prev
        return out

    # targets ----------------------------------------------------------------------------------------
    def target(self, args: list[str], kind_hint: str = "") -> tuple[dict, list[str], str]:
        """(target, remaining args, label) from the start of args."""
        g = self.game
        if not args:
            raise ValueError("which target? (p3, a name, x y pixels, area B3, dir yaw)")
        a0 = args[0].lstrip("#")
        if a0.lower() == "area" and len(args) > 1:
            nav = g.maps.nav if g.maps else None
            if nav is None:
                raise ValueError("areas need a known map")
            r = next((r for r in nav.regions() if str(r.get("label")).lower() == args[1].lower()), None)
            if r is None:
                raise ValueError(f"no area {args[1]}")
            return {"point": tuple(r["center"]), "label": f"area {args[1]}"}, args[2:], f"area {args[1]}"
        if a0.lower() == "dir" and len(args) > 1:
            yaw = float(args[1])
            pitch = float(args[2]) if len(args) > 2 and _num(args[2]) else 0.0
            rest = args[3:] if len(args) > 2 and _num(args[2]) else args[2:]
            # absolute (the daemon's own heading), so it holds while we turn
            return ({"abs": (g.yaw_total + yaw, g.input.pitch + pitch), "label": f"dir {yaw:+.0f}"}, rest,
                    f"dir {yaw:+.0f}")
        if len(args) >= 2 and _num(args[0]) and _num(args[1]):
            x, y = float(args[0]), float(args[1])
            return self._pixel(x, y, kind_hint), args[2:], f"{x:g},{y:g}"
        e = g.world.get(a0)
        if e is None:
            raise ValueError(f"I don't know {args[0]!r} (known: {', '.join(sorted(g.world.entities)) or 'nobody yet'})")
        return {"entity": e.id, "ref": e.label()}, args[1:], e.label()

    def _pixel(self, x: float, y: float, kind_hint: str) -> dict:
        """A pixel of the model's last image: the player there, or the point of the map there
        (a new body/thing entity for id/use), or, without a map, a direction."""
        g = self.game
        proj = g.model_proj
        if proj is None:
            raise ValueError("no image yet; call look first")
        if not (0 <= x <= proj.width and 0 <= y <= proj.height):
            raise ValueError(f"({x:g},{y:g}) is outside the {proj.width}x{proj.height} image")
        g.model_markers.append({"x": x, "y": y})
        W, H = g.capture.width or 2560, g.capture.height or 1440
        fx, fy = x * W / proj.width, y * H / proj.height
        if kind_hint not in ("body", "thing"):
            e = self._player_at(fx, fy)
            if e is not None:
                return {"entity": e.id, "ref": e.label()}
        hit = g.interact.world_point(x, y) if g.interact is not None else None
        if hit is not None:
            point = hit[0]
            if kind_hint in ("body", "thing"):
                e = g.world.add(kind_hint, point)
                return {"entity": e.id, "ref": e.label()}
            return {"point": point, "label": f"{x:g},{y:g}"}
        ty, tp = g._pixel_turn(x, y)
        return {"abs": (g.yaw_total + ty, g.input.pitch + tp), "label": f"{x:g},{y:g}"}

    def _player_at(self, fx: float, fy: float):
        """The player whose screen box in the model's frame held the pixel: each player's box
        from the frame closest to the model's (not where they are now: someone else may have
        walked into that spot since)."""
        g = self.game
        frame_t = g.model_frame_t
        w = g.world
        best, best_h = None, 0.0
        for e in w.players():
            seen = w.at_time(e, frame_t)
            if seen is None:
                continue
            b = seen[0]
            if b[0] - 10 <= fx <= b[2] + 10 and b[1] - 0.2 * (b[3] - b[1]) <= fy <= b[3] and b[3] - b[1] > best_h:
                best, best_h = e, b[3] - b[1]
        if best is not None or g.model_frame is None:
            return best
        per = getattr(g, "perception", None)
        if per is None or not per.detector.available:
            return None
        # not seen in that frame yet: look for a person right there in the model's frame
        r = (g.capture.height or 1440) * 0.15
        try:
            boxes = per.detector.detect(g.model_frame, (max(0, fx - r), max(0, fy - 2 * r), fx + r, fy + 2 * r))
        except Exception:
            return None
        inside = [b for b in boxes if b[0] <= fx <= b[2] and b[1] - 10 <= fy <= b[3]]
        if not inside:
            return None
        b = max(inside, key=lambda b: b[4])
        W, H = g.model_frame.size
        pos = w._place(b, W, H, g.model_pose)
        # one we know from around then, close to where that box puts them; else someone new
        for e in w.players():
            seen = w.at_time(e, frame_t, within=0.5)
            if seen is not None and pos is not None and seen[1] is not None and math.dist(pos[:2], seen[1][:2]) < 64:
                return e
        e = w.add("player", pos)
        e.box, e.box_t = tuple(float(v) for v in b[:4]), frame_t
        e.yaw_total_at_box = g.yaw_total - sum(y for t, y, _ in list(g.turn_log) if t > frame_t)
        e.pitch_at_box = g.model_pitch
        e.history.append((frame_t, e.box, pos))
        return e

    # commands ---------------------------------------------------------------------------------------
    def one(self, op: str, a: list[str], owner: str, after: int | None):
        g, brain = self.game, self.game.brain
        def add(kind, tracks, prio, target=None, args=None, **kw):
            return brain.add(kind, tracks, prio, owner, target, args, after=after, **kw)

        opt = _options(a)
        if op in ("cancel",):
            ended = brain.cancel(a[0] if a else "all", owner=owner, why="by the model")
            return (f"cancelled {', '.join('#' + str(i) for i in ended)}" if ended else "nothing to cancel"), None
        if op == "stop":
            brain.cancel("all", owner=owner, why="stop")
            return "stopped everything I was doing", None
        if op in ("stopmove",):
            brain.cancel("legs", owner=owner, why="stopmove")
            return "stopped moving", None
        if op in ("stopshoot",):
            brain.cancel("trigger", owner=owner, why="stopshoot")
            return "stopped firing", None
        if op == "stoptrack":
            brain.cancel("look", owner=owner, why="stoptrack")
            return "stopped looking at them", None
        if op == "crouch":
            it = add("stance", T.STANCE, P.MODEL, args={"crouch": True}, why="crouch")
            return f"#{it.id} crouching until `stand`", it
        if op == "stand":
            brain.cancel("stance", owner=owner, why="stand")
            return "standing", None
        if op == "wait":
            ms = float(a[0]) if a and _num(a[0]) else 500.0
            it = add("wait", 0, P.MODEL, args={"timed": True}, ttl=ms / 1000, supersede=False)
            return f"#{it.id} wait {ms:g} ms", it
        if op in ("look", "aimat", "track"):
            tgt, rest, label = self.target(a)
            once = op == "aimat" or "once" in rest
            it = add("look", T.GAZE, P.MODEL, tgt, {"once": once, "combat": op == "track"}, why=f"look at {label}",
                     ttl=opt.get("for", 60000) / 1000)
            return f"#{it.id} look at {label}" + (" (then done)" if once else " (keeps looking; cancel to stop)"), it
        if op == "aim":
            yaw = float(a[0]) if a else 0.0
            pitch = float(a[1]) if len(a) > 1 and _num(a[1]) else 0.0
            clamped = max(-89.0, min(89.0, g.input.pitch + pitch)) - g.input.pitch
            note = " (pitch clamped: the game stops at 89° up or down)" if abs(clamped - pitch) > 0.05 else ""
            it = add("look", T.GAZE, P.MODEL, {"rel": (yaw, clamped), "label": f"{yaw:+g} {clamped:+g}"},
                     {"once": True}, why="aim", ttl=3)
            return f"#{it.id} turn {yaw:+g} {clamped:+g}{note}", it
        if op == "go" and len(a) >= 2 and _num(a[0]) and _num(a[1]):
            # go x y [z]: map coordinates (Source units), as `where` prints them
            nav = g.maps.nav if g.maps else None
            pose = g.pose.current(1.0) if g.pose else None
            if nav is None:
                raise ValueError("go x y needs a known map")
            z = float(a[2]) if len(a) > 2 and _num(a[2]) else (pose.feet[2] if pose else 0.0)
            p = nav.nearest_walkable((float(a[0]), float(a[1]), z), 256.0)
            if p is None:
                raise ValueError("nothing walkable near those coordinates")
            tgt, label = {"point": tuple(float(v) for v in p), "label": f"{a[0]},{a[1]}"}, f"{a[0]},{a[1]}"
            it = add("move", T.LEGS, P.MODEL, tgt, {"near": 32.0}, why=f"go {label}", ttl=60)
            return f"#{it.id} go to {label}{self._distance(tgt)}", it
        if op in ("move", "goto", "go", "follow"):
            tgt, rest, label = self.target(a)
            follow = op == "follow"
            near = opt.get("near", 110.0 if follow else (56.0 if "entity" in tgt else 28.0))
            it = add("move", T.LEGS, P.MODEL, tgt, {"near": near, "follow": follow}, why=f"{op} {label}",
                     ttl=opt.get("for", 600000 if follow else 30000) / 1000)
            return (f"#{it.id} {'follow' if follow else 'move to'} {label}" + self._distance(tgt)
                    + (" (keeps following; cancel to stop)" if follow else "")), it
        if op in ("fire", "shoot", "attack"):
            tgt = {}
            label = "whatever is in front"
            if op == "attack" or (a and not _num(a[0]) and a[0].lower() not in ("every", "for")) or (len(a) >= 2 and _num(a[0]) and _num(a[1]) and op != "shoot"):
                tgt, a, label = self.target(a)
                if "entity" not in tgt or g.world.get(tgt["entity"]).kind != "player":
                    return (f"refused: no player at {label} (the detector found nobody there). Fire only at a "
                            "player: look again, or `shoot` for things that aren't players"), None
            if op == "shoot" and a and _num(a[0]):   # old: shoot <ms> [every_ms]
                opt.setdefault("for", float(a[0]))
                if len(a) > 1 and _num(a[1]):
                    opt.setdefault("every", float(a[1]))
            if why := g.may_shoot():
                return f"refused: {why}", None
            ms = opt.get("for", 3000.0 if tgt else 1500.0)
            look = None
            if tgt and op == "attack":
                look = add("look", T.GAZE, P.COMBAT, tgt, {"combat": True}, why=f"aim at {label}", ttl=ms / 1000)
            it = brain.add("fire", T.TRIGGER, P.COMBAT if tgt else P.MODEL, owner=owner, after=after, target=tgt,
                           args={"every": opt.get("every", 0.0), "timed": True}, why=f"fire at {label}",
                           ttl=ms / 1000, guard=fire_guard if tgt else _shoot_guard)
            extra = f" (aiming #{look.id})" if look else ""
            return (f"#{it.id} fire at {label} for {ms:g} ms{extra}: only while "
                    + ("they're under the crosshair" if tgt else "allowed")), it
        if op in ("use", "id"):
            tgt, rest, label = self.target(a, kind_hint="body" if op == "id" else "thing")
            reach = 46.0 if op == "id" else 60.0
            mv = add("move", T.LEGS, P.MODEL, tgt, {"near": reach}, why=f"go to {label}", ttl=30)
            use = brain.add("use", T.GAZE | T.HANDS, P.INTERACT + 6, owner=owner, after=mv.id, target=tgt,
                            args={"low": op == "id", "watch": op == "id"}, why=f"{op} {label}", ttl=10,
                            supersede=False)
            last = use
            if op == "id":
                last = brain.add("popup", T.HANDS, P.INTERACT + 6, owner=owner, after=use.id,
                                 args={"use": use.id}, why="read and close the search window", ttl=3,
                                 supersede=False)
            return (f"#{mv.id} > #{use.id}" + (f" > #{last.id}" if last is not use else "")
                    + f": {op} {label}{self._distance(tgt)}"), last
        if op == "say":
            if not a:
                raise ValueError("say what?")
            if g.orders.get("t"):
                return "refused: the voice agent does the talking; put what must be said in your note", None
            text = " ".join(x for x in a if x not in ("team",))
            it = add("say", T.VOICE, P.MODEL, args={"text": text, "team": "team" in a}, why="talk", ttl=30,
                     supersede=False)
            return f"#{it.id} say: {text}", it
        if op in ("jump", "cjump"):
            it = add("jump", T.HANDS, P.MODEL, args={"crouch": True}, why="jump", ttl=1, supersede=False)
            return f"#{it.id} jump (a crouch jump, plain in a fight)", it
        if op == "walk":
            keys = a[0].lower().split("+") if a else ["w"]
            ms = min(float(a[1]) if len(a) > 1 and _num(a[1]) else 2000.0, 2000.0)
            if "space" in keys and ms < 500:      # walk w+space 300: a jump while walking
                it = add("keys", T.LEGS, P.MODEL, args={"keys": [k for k in keys if k != "space"], "timed": True},
                         why=f"walk {'+'.join(keys)}", ttl=0.7)
                brain.add("jump", T.HANDS, P.MODEL, owner=owner, args={"crouch": True}, supersede=False, ttl=1)
                return f"#{it.id} walk {'+'.join(keys)} with a jump", it
            it = add("keys", T.LEGS, P.MODEL, args={"keys": keys, "timed": True},
                     why=f"walk {'+'.join(keys)}", ttl=ms / 1000)
            held = " (holding jump: swims up, climbs out of water, hops onto ledges)" if "space" in keys else ""
            return f"#{it.id} walk {'+'.join(keys)} {ms:g} ms{held}", it
        if op == "cover":
            return g.interact.cover(owner, after)
        if op == "explore":
            return g.interact.explore(owner, after)
        raise ValueError(f"unknown command {op!r}")

    def _distance(self, tgt: dict) -> str:
        g = self.game
        pose = g.pose.current(1.0) if g.pose else None
        p = None
        if "entity" in tgt:
            e = g.world.get(tgt["entity"])
            p = e.pos if e else None
        elif "point" in tgt:
            p = tgt["point"]
        if pose is None or p is None:
            return ""
        return f", {math.dist(pose.feet, p) * 0.0254:.0f} m away"


def _num(s: str) -> bool:
    return bool(re.fullmatch(r"[-+]?\d+(\.\d+)?", s))


def _options(a: list[str]) -> dict:
    """Trailing `every 400`, `for 3000`, `near 120` options."""
    out = {}
    for k in ("every", "for", "near"):
        if k in a:
            i = a.index(k)
            if i + 1 < len(a) and _num(a[i + 1]):
                out[k] = float(a[i + 1])
    return out


def _shoot_guard(ctx, it) -> str | None:
    return "not allowed to shoot (orders/self-defence)" if ctx.game.may_shoot() else None
