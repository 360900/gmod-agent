"""Knowing where we are on the map, and walking routes through it.

The map's walk graph (navmap.py) plus our exact position and heading from the console
(conlog.py) give:
- `where`: map, position, facing, and the named places around (traitor buttons, doors, ladders,
  places the model marked) with distance and direction;
- `go <place>` / `go x y`: a route planned through the map and driven 25 times a second: turning
  toward the next point, steering around props with the depth reading, a crouch jump where the
  route climbs a ledge (and a check that it got over: if not, that way is too high and another
  is planned), drops, doors (E when stuck at one), and ladders: walk in, look up and climb, then
  get off at the top by walking forward, a crouch jump or E;
- `map`: a picture of the map from above with us, the route and the places.
"""

from __future__ import annotations

import io
import json
import logging
import math
import threading
import time

import numpy as np

from . import navmap
from .navmap import DROPDOWN, JUMP, LADDER, UP, WALK

log = logging.getLogger(__name__)

RATE = 25.0
ARRIVE = 28.0          # units: close enough to a route point
TURN_RATE = 220.0      # degrees per second while walking a route
COMPASS = ("east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east")


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def compass(yaw: float) -> str:
    return COMPASS[round(((yaw % 360) + 360) % 360 / 45.0) % 8]


class World:
    def __init__(self, game):
        self.game = game
        self.nav: navmap.NavMap | None = None
        self.map_name: str | None = None
        self.loading = ""
        self.user_places: dict[str, list[float]] = {}
        self.router = Router(self)

    # map loading ------------------------------------------------------------------------
    def on_console(self, kind: str, data) -> None:
        if kind == "map":
            self.load(str(data))

    def load(self, name: str) -> None:
        if name == self.map_name and (self.nav is not None or self.loading):
            return
        self.map_name, self.nav, self.loading = name, None, f"reading {name}"
        self.router.stop()
        self.user_places = self._load_places(name)

        def work():
            try:
                nav = navmap.get(self.game.cfg.game_dir, name, progress=lambda s: setattr(self, "loading", s))
            except Exception as exc:
                log.exception("map %s", name)
                self.loading = ""
                self.game.events.add("system", f"Map {name}: could not read it ({exc}); no routes")
                return
            if self.map_name != name:
                return
            self.nav, self.loading = nav, ""
            if nav is None:
                self.game.events.add("system", f"Map {name}: its .bsp isn't on this PC; no routes, `where` "
                                               "gives coordinates only")
            else:
                self.game.events.add("system", f"Map {name} loaded: {len(nav.pos)} spots, {len(nav.ladders)} "
                                               f"ladders, {sum(p['kind'] == 'tbutton' for p in nav.places)} "
                                               "traitor buttons. `where`, `go <place>` and `map` work now")

        threading.Thread(target=work, daemon=True, name="navmap").start()

    def _places_file(self, name: str):
        from .winutil import state_dir

        return state_dir() / "maps" / f"{name.lower()}-places.json"

    def _load_places(self, name: str) -> dict[str, list[float]]:
        try:
            return json.loads(self._places_file(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def mark(self, label: str) -> str:
        con = self.game.conlog
        p = con.feet() if con else None
        if p is None:
            raise ValueError(con.problem() if con else "position unknown")
        label = " ".join(label.split())[:60]
        if not label or not self.map_name:
            raise ValueError("give the place a name, e.g. mark armory")
        self.user_places[label] = [round(v, 1) for v in p]
        try:
            f = self._places_file(self.map_name)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(self.user_places, indent=1), encoding="utf-8")
        except OSError as exc:
            log.warning("places not saved: %s", exc)
        return f"marked '{label}' at {p[0]:.0f} {p[1]:.0f} {p[2]:.0f} (kept for this map, also next time)"

    # places -----------------------------------------------------------------------------
    def places(self) -> list[dict]:
        out = [{"name": n, "pos": p, "kind": "yours"} for n, p in self.user_places.items()]
        if self.nav is not None:
            out += self.nav.places
        return out

    def find_place(self, query: str) -> dict | None:
        q = query.lower().strip()
        ps = self.places()
        for exact in (True, False):
            for p in ps:
                n = p["name"].lower()
                if (n == q) if exact else (q in n):
                    return p
        words = set(q.split())
        best = max(ps, key=lambda p: len(words & set(p["name"].lower().replace("(", " ").replace(")", " ").split())),
                   default=None)
        if best and words & set(best["name"].lower().split()):
            return best
        return None

    def describe_rel(self, target, here, yaw: float | None) -> str:
        dx, dy, dz = target[0] - here[0], target[1] - here[1], target[2] - here[2]
        dist_m = math.hypot(dx, dy) * 0.01905   # 1 unit = 0.75 inch
        bearing = math.degrees(math.atan2(dy, dx))
        if yaw is not None:
            rel = wrap(bearing - yaw)   # + = to the left
            side = ("ahead" if abs(rel) < 22.5 else "behind" if abs(rel) > 157.5 else
                    ("ahead-left" if rel > 0 else "ahead-right") if abs(rel) < 67.5 else
                    ("left" if rel > 0 else "right") if abs(rel) < 112.5 else
                    ("behind-left" if rel > 0 else "behind-right"))
        else:
            side = compass(bearing)
        up = f", {dz * 0.01905:+.0f} m {'up' if dz > 0 else 'down'}" if abs(dz) > 60 else ""
        return f"{dist_m:.0f} m {side}{up}"

    def where(self, limit: int = 8) -> str:
        con = self.game.conlog
        here = con.feet() if con else None
        if here is None:
            return con.problem() if con else "position unknown"
        yaw = con.yaw_now()
        facing = f"{compass(yaw)} (yaw {yaw:.0f}°)" if yaw is not None else "?"
        lines = [f"map {self.map_name or '?'}; you're at {here[0]:.0f} {here[1]:.0f} {here[2]:.0f} (feet), "
                 f"facing {facing}"]
        if self.loading:
            lines.append(f"(map still loading: {self.loading})")
        ps = sorted(self.places(), key=lambda p: math.dist(p["pos"][:2], here[:2]) + abs(p["pos"][2] - here[2]) * 2)
        doors = [p for p in ps if p["kind"] == "door"][:3]
        ps = [p for p in ps if p["kind"] != "door"][:limit - len(doors)] + doors
        ps.sort(key=lambda p: math.dist(p["pos"][:2], here[:2]))
        if ps:
            lines.append("places: " + "; ".join(f"{p['name']}: {self.describe_rel(p['pos'], here, yaw)}"
                                                 for p in ps[:limit]))
        if self.nav is None and not self.loading:
            lines.append("no walk map for this map (its .bsp isn't on this PC): go to coordinates still works "
                         "roughly, by heading")
        return "\n".join(x for x in lines if x)

    def text(self) -> str:
        """Short form for the status line."""
        con = self.game.conlog
        here = con.feet() if con else None
        if here is None:
            return ""
        yaw = con.yaw_now()
        out = f"at {here[0]:.0f},{here[1]:.0f},{here[2]:.0f} facing {compass(yaw) if yaw is not None else '?'}"
        if self.router.active:
            out += " | " + self.router.text()
        return out

    # picture ----------------------------------------------------------------------------
    def render(self, size: int = 900, around: float | None = None) -> bytes:
        from PIL import Image, ImageDraw

        nav = self.nav
        if nav is None:
            raise ValueError("no walk map loaded" + (f" ({self.loading})" if self.loading else ""))
        con = self.game.conlog
        here = con.feet() if con else None
        pos = nav.pos
        if around and here is not None:
            lo = np.array([here[0] - around, here[1] - around])
            hi = np.array([here[0] + around, here[1] + around])
        else:
            lo, hi = pos[:, :2].min(0) - 64, pos[:, :2].max(0) + 64
        scale = size / max(hi - lo)
        w, h = int((hi[0] - lo[0]) * scale) + 1, int((hi[1] - lo[1]) * scale) + 1
        img = Image.new("RGB", (w, h), (18, 18, 22))
        d = ImageDraw.Draw(img)
        zs = pos[:, 2]
        z0, z1 = np.percentile(zs, 2), np.percentile(zs, 98)
        r = max(1, math.ceil(navmap.CELL * scale / 2))
        sel = np.all((pos[:, :2] >= lo) & (pos[:, :2] <= hi), axis=1)
        # our storey on top; floors far above us (upper storeys, roofs) only faintly
        level = here[2] if here is not None else z0
        above = zs[sel] > level + 100
        order = np.lexsort((zs[sel], ~above))
        for p, up in zip(pos[sel][order], above[order]):
            t = float(np.clip((p[2] - z0) / max(1.0, z1 - z0), 0, 1))
            col = (int(40 + 120 * t), int(70 + 110 * (1 - abs(t - 0.5) * 2)), int(160 - 110 * t))
            if up:
                col = tuple(int(c * 0.35) for c in col)
            x, y = (p[0] - lo[0]) * scale, (hi[1] - p[1]) * scale
            d.rectangle([x - r, y - r, x + r, y + r], fill=col)
        R = self.router
        if R.active and R.points:
            pts = [((p.x - lo[0]) * scale, (hi[1] - p.y) * scale) for p in R.points[R.i:]]
            if here is not None:
                pts.insert(0, ((here[0] - lo[0]) * scale, (hi[1] - here[1]) * scale))
            if len(pts) > 1:
                d.line(pts, fill=(255, 255, 255), width=3)
        for k, p in enumerate(self.places()):
            x, y = (p["pos"][0] - lo[0]) * scale, (hi[1] - p["pos"][1]) * scale
            if not (0 <= x < w and 0 <= y < h):
                continue
            col = {"tbutton": (255, 60, 60), "door": (230, 200, 60), "ladder": (80, 230, 255)}.get(p["kind"], (255, 140, 255))
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col)
            if p["kind"] != "door":
                d.text((x + 6, y - 6), p["name"][:28], fill=col)
        if here is not None:
            x, y = (here[0] - lo[0]) * scale, (hi[1] - here[1]) * scale
            yaw = con.yaw_now() or 0.0
            a = math.radians(yaw)
            tip = (x + 16 * math.cos(a), y - 16 * math.sin(a))
            left = (x + 8 * math.cos(a + 2.5), y - 8 * math.sin(a + 2.5))
            right = (x + 8 * math.cos(a - 2.5), y - 8 * math.sin(a - 2.5))
            d.polygon([tip, left, right], fill=(255, 255, 255), outline=(0, 0, 0))
        d.text((6, 4), f"{self.map_name}: north is up; colour = height (blue low, red high); white arrow = you; "
                       "red = traitor buttons, cyan = ladders, yellow = doors, pink = your marks", fill=(230, 230, 230))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        return buf.getvalue()


class Router:
    """Drives a planned route (see the module text)."""

    def __init__(self, world: World):
        self.world = world
        self.game = world.game
        self.points: list[navmap.Waypoint] = []
        self.i = 0
        self.goal_name = ""
        self.active = False
        self.until = 0.0
        self.avoid: dict[tuple[int, int], float] = {}
        self.replans = 0
        self.mode = ""              # "", "jump", "ladder-in", "ladder-climb", "ladder-off", "unstick"
        self.mode_t = 0.0
        self.mode_data: dict = {}
        self.stuck_t = 0.0
        self.last_good = 0.0
        self._lock = threading.RLock()
        self._wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="router").start()

    def text(self) -> str:
        if not self.active:
            return ""
        left = len(self.points) - self.i
        extra = f", {self.mode}" if self.mode else ""
        return f"ROUTE to {self.goal_name} ({left} points left{extra})"

    # control ----------------------------------------------------------------------------
    def climb_nearest(self) -> str:
        """Take the closest ladder (within 6 m) up or down, whichever end is the other one."""
        con = self.game.conlog
        here = con.feet() if con else None
        nav = self.world.nav
        if here is None or nav is None or not nav.ladders:
            raise ValueError("no ladder known here" if here is not None else (con.problem() if con else "position unknown"))
        best = min(nav.ladders, key=lambda l: min(math.dist(here, l["bottom"]), math.dist(here, l["top"])))
        near_bottom = math.dist(here, best["bottom"]) <= math.dist(here, best["top"])
        if min(math.dist(here, best["bottom"]), math.dist(here, best["top"])) > 320:
            raise ValueError("no ladder within 6 m; `where` lists the ladders on this map")
        far = best["top"] if near_bottom else best["bottom"]
        return self.go(tuple(far), f"ladder {best['id'] + 1} ({'top' if near_bottom else 'bottom'})")

    def go(self, target: tuple[float, float, float], name: str) -> str:
        w = self.world
        con = self.game.conlog
        here = con.feet() if con else None
        if here is None:
            raise ValueError(con.problem() if con else "position unknown")
        nav = w.nav
        if nav is None:
            raise ValueError("no walk map for this map yet" + (f" ({w.loading})" if w.loading else ""))
        a = nav.nearest(*here)
        b = nav.nearest(*target, radius=8)
        if a is None or b is None:
            raise ValueError("that place isn't on the walk map" if b is None else "you're off the walk map "
                             "(on a prop or in the air?): step down and try again")
        path = nav.route(a, b, self.avoid)
        if path is None:
            raise ValueError(f"no way to {name} on the walk map (an area reached by a lift, a teleport or a "
                             "traitor door?)")
        with self._lock:
            self.points = nav.waypoints(path)
            self.i = 1 if len(self.points) > 1 else 0
            self.goal_name, self.target = name, target
            self.active, self.mode, self.replans = True, "", 0
            length = sum(math.dist((p.x, p.y), (q.x, q.y)) for p, q in zip(self.points, self.points[1:]))
            self.until = time.monotonic() + 12 + length / 120
            self.last_good = self.stuck_t = time.monotonic()
        self._wake.set()
        kinds = [navmap.KIND_NAMES[p.kind] for p in self.points if p.kind in (JUMP, DROPDOWN, LADDER)]
        dist_m = length * 0.01905
        return (f"route to {name}: {dist_m:.0f} m" + (f", with {', '.join(kinds)}" if kinds else "")
                + "; driving it now (check the status line and events)")

    def stop(self, why: str = "") -> None:
        with self._lock:
            was, self.active = self.active, False
            self.mode = ""
        if was:
            g = self.game
            try:
                g.body.stop_move()
                if g.input.code("w") in g.input.held:
                    g.input.release(g.input.code("w"))
            except Exception:
                pass
            if why:
                g.events.add("instinct", f"route: {why}")

    # loop -------------------------------------------------------------------------------
    def _loop(self) -> None:
        while True:
            if not self.active:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            t0 = time.monotonic()
            try:
                with self._lock:
                    if self.active:
                        self.tick(t0)
            except Exception as exc:
                log.exception("router")
                self.stop(f"stopped ({exc})")
            time.sleep(max(0.0, 1 / RATE - (time.monotonic() - t0)))

    def _turn(self, yaw_right: float, pitch: float = 0.0) -> None:
        g = self.game
        g.body.last_model_aim = time.monotonic()
        g.turn(yaw_right, pitch, 1000 / RATE * 0.8 if abs(yaw_right) > 3 else 0.0)

    def _walk(self, keys=("w",), ms: float = 300) -> None:
        self.game.body.walk(list(keys), ms)

    def tick(self, now: float) -> None:
        g = self.game
        con = g.conlog
        if now > self.until:
            return self.stop("time up before arriving; look and try again")
        if not g.input_allowed():
            return self.stop("input paused")
        if g.body.dead:
            return self.stop("dead")
        if g.body.last_hit > self.last_good and g.body.under_fire(0.5):
            return self.stop("shot at: stopped (deal with it, then go again)")
        here = con.feet()
        yaw = con.yaw_now()
        if here is None or yaw is None or now - con.pos_t > 1.5:
            g.body.stop_move()
            if now - con.pos_t > 4:
                return self.stop("lost the position (no getpos answers)")
            return
        if self.mode.startswith("ladder"):
            return self._ladder(now, here, yaw)
        if self.mode == "jump":
            return self._jump_check(now, here)
        pts = self.points
        if self.i >= len(pts):
            return self.stop(f"arrived at {self.goal_name}")
        # skip ahead to the furthest close point on a plain stretch (cut corners a little)
        while self.i < len(pts) - 1:
            p = pts[self.i]
            if math.dist((p.x, p.y), here[:2]) < ARRIVE and abs(p.z - here[2]) < 40:
                self.i += 1
                self.last_good = now
            else:
                break
        p = pts[self.i]
        dist = math.dist((p.x, p.y), here[:2])
        if self.i == len(pts) - 1 and dist < ARRIVE * 1.5 and abs(p.z - here[2]) < 60:
            return self.stop(f"arrived at {self.goal_name}")
        if p.kind == LADDER:
            return self._start_ladder(now)
        # heading to the point; ours turns + right, Source yaw + left
        bearing = math.degrees(math.atan2(p.y - here[1], p.x - here[0]))
        rel_right = -wrap(bearing - yaw)
        heading = self._open_heading(rel_right)
        step = max(-TURN_RATE / RATE, min(TURN_RATE / RATE, 0.6 * heading))
        if abs(step) > 0.4:
            self._turn(step)
        if abs(g.input.pitch) > 8:   # keep the eyes level while walking
            self._turn(0.0, max(-6.0, min(6.0, -g.input.pitch)))
        if abs(heading) < 50:
            crouch = bool(self.world.nav is not None and self._needs_crouch(p))
            self._walk(("w", "ctrl") if crouch else ("w",), 300)
        else:
            g.body.stop_move()
        # a ledge on the way: crouch jump at its foot
        if p.kind == JUMP and dist < 44 and abs(heading) < 20 and not g.fighting():
            self.mode, self.mode_t = "jump", now
            self.mode_data = {"z0": here[2], "xy0": here[:2], "target_z": p.z, "from": self.i}
            g.body.crouch_jump(700)
            return
        self._stuck_check(now, here, p)

    def _needs_crouch(self, p) -> bool:
        nav = self.world.nav
        j = nav.nearest(p.x, p.y, p.z, radius=1)
        return bool(j is not None and nav.crouch[j])

    def _open_heading(self, rel_right: float) -> float:
        """Toward the point, bent around what the depth reading says is in the way (props)."""
        g = self.game
        depth = getattr(g, "depth", None)
        cols = depth.columns() if depth else None
        if cols is None or abs(rel_right) > 40:
            return rel_right
        from .depth import NEAR, WALL
        from .nav import choose

        closeness, yaws, t = cols
        turned = sum(y for when, y, _ in list(g.turn_log) if when > t)
        h, _ = choose(closeness, yaws - turned, rel_right, NEAR, WALL)
        return rel_right if h is None else h

    def _jump_check(self, now: float, here) -> None:
        """Did the crouch jump get us up there? If not, it's too high: plan around it."""
        g = self.game
        md = self.mode_data
        self._walk(("w",), 300)
        if now - self.mode_t < 0.9:
            return
        rise = here[2] - md["z0"]
        moved = math.dist(here[:2], md["xy0"])
        if rise >= min(12.0, (md["target_z"] - md["z0"]) * 0.5) or (moved >= 28 and rise > -16):
            self.mode = ""
            self.last_good = now
            return
        self.mode = ""
        if rise <= -16:   # fell off something instead: plan again from down here
            g.events.add("instinct", f"route: dropped {-rise:.0f} units, planning again from here")
            target, name = self.target, self.goal_name
            self.active = False
            try:
                self.go(target, name)
            except ValueError as exc:
                self.stop(str(exc))
            return
        g.events.add("instinct", f"route: crouch jump didn't get over the ledge (rose {rise:.0f} of "
                                 f"{md['target_z'] - md['z0']:.0f} units): too high, planning another way")
        self._block_and_replan(md["from"])

    def _block_and_replan(self, k: int) -> None:
        nav = self.world.nav
        pts = self.points
        if nav is not None and 0 < k < len(pts):
            a = nav.nearest(pts[k - 1].x, pts[k - 1].y, pts[k - 1].z, radius=1)
            b = nav.nearest(pts[k].x, pts[k].y, pts[k].z, radius=1)
            if a is not None and b is not None:
                self.avoid[(a, b)] = 5000.0
                for _, j, _ in nav.neighbours(a):   # the whole ledge edge, not one cell of it
                    if abs(float(nav.pos[int(j)][2]) - pts[k].z) < 16:
                        self.avoid[(a, int(j))] = 5000.0
        self.replans += 1
        if self.replans > 4:
            return self.stop("gave up after several tries; look around and pick another way")
        try:
            target, name, rp = self.target, self.goal_name, self.replans
            self.active = False
            self.go(target, name)
            self.replans = rp
        except ValueError as exc:
            self.stop(str(exc))

    def _stuck_check(self, now: float, here, p) -> None:
        g = self.game
        moved = g.conlog.moved_since(1.0)
        if moved is None or moved > 14 or not g.body.walking():
            self.stuck_t = now
            return
        if now - self.stuck_t < 1.0:
            return
        self.stuck_t = now
        tries = self.mode_data.get("stuck", 0) + 1
        self.mode_data["stuck"] = tries
        if tries == 1:
            g.input.tap(g.input.code("e"), 0.05)
            g.events.add("instinct", "route: not moving, pressed E (a door?)")
        elif tries == 2 and not g.fighting():
            self.mode, self.mode_t = "jump", now
            self.mode_data.update({"z0": here[2], "xy0": here[:2], "target_z": here[2] + 30, "from": self.i})
            g.body.crouch_jump(700)
            g.events.add("instinct", "route: not moving, crouch jumping over")
        elif tries == 3:
            g.body.walk(["s", "a" if int(now) % 2 else "d"], 450)
            g.events.add("instinct", "route: still stuck, stepped back and aside")
        else:
            self.mode_data["stuck"] = 0
            g.events.add("instinct", "route: stuck here (a prop or player in the way?): trying another way")
            self._block_and_replan(self.i)

    # ladders ----------------------------------------------------------------------------
    def _start_ladder(self, now: float) -> None:
        p = self.points[self.i]
        nav = self.world.nav
        lad = nav.ladders[p.ladder] if 0 <= p.ladder < len(nav.ladders) else None
        if lad is None:
            self.i += 1
            return
        prev = self.points[self.i - 1]
        up = p.z > prev.z
        self.mode, self.mode_t = "ladder-in", now
        mid = (np.array(lad["mins"]) + np.array(lad["maxs"])) / 2
        self.mode_data = {"lad": lad, "up": up, "mid": mid, "top_z": lad["top"][2], "bottom_z": lad["bottom"][2],
                          "exit": p, "z_t": now, "z_best": None, "off_try": 0}
        self.game.events.add("instinct", f"route: taking ladder {lad['id'] + 1} {'up' if up else 'down'}")

    def _ladder(self, now: float, here, yaw: float) -> None:
        g = self.game
        md = self.mode_data
        mid, up = md["mid"], md["up"]
        bearing = math.degrees(math.atan2(mid[1] - here[1], mid[0] - here[0]))
        rel_right = -wrap(bearing - yaw)
        if now - self.mode_t > 25:
            g.body.stop_move()
            return self.stop("ladder took too long; look and try again")
        if self.mode == "ladder-in":
            # face the ladder, then walk into it (looking up to climb, down to go down)
            want_pitch = 45.0 if up else -55.0
            dp = want_pitch - g.input.pitch
            turn = max(-12.0, min(12.0, rel_right))
            if abs(turn) > 0.5 or abs(dp) > 1:
                self._turn(turn, max(-8.0, min(8.0, dp)))
            if abs(rel_right) < 25:
                self._walk(("w",), 300)
            z_started = here[2] - (md["bottom_z"] if up else md["top_z"])
            if (up and z_started > 14) or (not up and z_started < -14):
                self.mode, self.mode_t = "ladder-climb", now
                md["z_best"], md["z_t"] = here[2], now
            elif now - self.mode_t > 6:
                g.body.stop_move()
                return self.stop("couldn't get onto the ladder; aim at its middle and walk into it")
            return
        if self.mode == "ladder-climb":
            want_pitch = 60.0 if up else -60.0
            dp = want_pitch - g.input.pitch
            if abs(dp) > 1 or abs(rel_right) > 6:
                self._turn(max(-6.0, min(6.0, rel_right)), max(-8.0, min(8.0, dp)))
            self._walk(("w",), 300)
            better = here[2] > md["z_best"] + 2 if up else here[2] < md["z_best"] - 2
            if better:
                md["z_best"], md["z_t"] = here[2], now
            done = here[2] >= md["top_z"] - 10 if up else here[2] <= md["bottom_z"] + 12
            stalled = now - md["z_t"] > 0.8
            if done or (stalled and up and here[2] > md["top_z"] - 48):
                self.mode, self.mode_t = "ladder-off", now
                md["off_t"], md["off_xy"], md["off_z"] = now, here[:2], here[2]
            elif stalled:
                g.events.add("instinct", "route: stopped moving on the ladder, trying again")
                md["z_t"] = now
                g.body.walk(["s"], 200)
            return
        # ladder-off: level the view and step off; at some tops forward isn't enough
        exit_p = md["exit"]
        bearing = math.degrees(math.atan2(exit_p.y - here[1], exit_p.x - here[0]))
        rel_exit = -wrap(bearing - yaw)
        dp = -g.input.pitch
        if abs(dp) > 1 or abs(rel_exit) > 3:
            self._turn(max(-15.0, min(15.0, rel_exit)), max(-10.0, min(10.0, dp)))
        self._walk(("w",), 300)
        lad = md["lad"]
        lo, hi = np.array(lad["mins"]), np.array(lad["maxs"])
        in_ladder = (np.all(np.array(here[:2]) >= lo[:2] - 20) and np.all(np.array(here[:2]) <= hi[:2] + 20)
                     and lo[2] - 8 <= here[2] <= hi[2] + 4)
        at_exit = abs(here[2] - exit_p.z) < 14 and math.dist(here[:2], (exit_p.x, exit_p.y)) < 40
        if at_exit or (not in_ladder and abs(here[2] - exit_p.z) < 40):
            off = True
        else:
            off = False
        if off:
            self.mode = ""
            self.i += 1
            self.last_good = now
            g.events.add("instinct", f"route: off the ladder at the {'top' if up else 'bottom'}")
            return
        if now - md["off_t"] > 0.8:
            md["off_t"] = now
            md["off_try"] += 1
            if md["off_try"] == 1:
                g.body.crouch_jump(600)
                g.events.add("instinct", "route: ladder top: crouch jumping off")
            elif md["off_try"] == 2:
                g.input.tap(g.input.code("e"), 0.05)
                g.events.add("instinct", "route: ladder top: pressed E to get off")
            elif md["off_try"] == 3:
                g.body.walk(["w", "space"], 600)
            else:
                g.body.stop_move()
                return self.stop("couldn't get off the ladder: look at the top and try walk w+space, cjump or E")


def go_command(game, args: list[str]) -> str:
    """`go <place>` / `go x y [z]`."""
    w: World = game.world
    if not args:
        raise ValueError("go <place name> or go <x> <y> [z]")
    try:
        nums = [float(a) for a in args]
    except ValueError:
        nums = []
    if len(nums) in (2, 3):
        here = game.conlog.feet()
        z = nums[2] if len(nums) == 3 else (here[2] if here else 0.0)
        return w.router.go((nums[0], nums[1], z), f"{nums[0]:.0f} {nums[1]:.0f}")
    query = " ".join(args)
    p = w.find_place(query)
    if p is None:
        names = ", ".join(sorted({x["name"] for x in w.places()})[:20]) or "none yet"
        raise ValueError(f"no place called {query!r}; known: {names}")
    return w.router.go(tuple(p["pos"]), p["name"])


__all__ = ["World", "Router", "go_command", "UP", "WALK"]
