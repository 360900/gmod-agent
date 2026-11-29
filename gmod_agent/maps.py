"""Which map we're on, and its navigation data.

The client has every map it can play on disk (workshop GMAs, download/maps), but nothing says
which one is loaded. The exact eye positions from cl_showpos say it: an eye position must be in
open space inside the world, with a floor under the feet, and a trail of them fits only one map.
So this collects positions while playing, asks world.mapid which map they fit, and loads that
map's navigation (world.mapnav: built in a background thread on first sight, then cached).
With the console log (-condebug, conlog.py) the game names the map outright, and that wins.

Until a map is identified with confidence, `nav` is None and `move` falls back to steering by
the depth reading: an uncertain match never becomes hard collision truth. After that every
position is checked against the map; if positions stop fitting (map change, wrong match) it
lets go of the map and identifies again.
"""

from __future__ import annotations

import logging
import math
import threading
import time

log = logging.getLogger(__name__)

SAMPLE_SPACING = 48.0     # units between position samples kept for identification
MIN_SAMPLES = 12         # spread-out positions before guessing: a few fit too many maps
MAX_SAMPLES = 60
MISFIT_LIMIT = 8          # positions in a row that don't fit the loaded map: identify again


class MapManager:
    def __init__(self, game):
        self.game = game
        self.name: str | None = None
        self.nav = None                 # world.mapnav.MapNav once loaded
        self.state = "unknown"          # unknown | identifying | loading | ready | failed
        self.detail = ""
        self.samples: list[tuple[float, float, float]] = []
        self._misfits = 0
        self._busy = threading.Lock()
        self._last_check = 0.0
        self._rejected: set[str] = set()
        self._last_try = 0.0
        self._tried_with = 0
        self.named = False        # the console named the current map (not a guess from positions)
        self._off_since = 0.0     # standing off the mesh since then
        self._tried: list = []    # places it stood off the mesh that were tried to learn

    # status -------------------------------------------------------------------------------------
    def text(self) -> str:
        if self.state == "ready":
            return f"map {self.name}"
        if self.state == "loading":
            return f"learning map {self.name}{' ' + self.detail if self.detail else ''}"
        if self.state == "identifying":
            return "identifying the map"
        return ""

    # input ---------------------------------------------------------------------------------------
    def on_pose(self, pose) -> None:
        """Called by the pose tracker for every new position. Only positions of our own living
        body count: a spectator's camera flies through walls and fits any map."""
        body = getattr(self.game, "body", None)
        if body is not None and (body.dead or body.hud.role in (None, "ghost")):
            return
        eye = pose.eye
        if not self.samples or math.dist(eye, self.samples[-1]) >= SAMPLE_SPACING:
            self.samples.append(eye)
            del self.samples[:-MAX_SAMPLES]
        now = time.monotonic()
        if self.state == "ready":
            if now - self._last_check > 0.5:
                self._last_check = now
                self._check_fit(pose)
            return
        if (self.state in ("unknown", "failed") and len(self.samples) >= MIN_SAMPLES and not self._busy.locked()
                and now - self._last_try > 3.0 and len(self.samples) != self._tried_with):
            self._last_try, self._tried_with = now, len(self.samples)   # new samples since: try again
            threading.Thread(target=self._identify, daemon=True, name="map-identify").start()

    def set_name(self, name: str) -> None:
        """The console named the map: load it, no guessing (in a background thread)."""
        if not name or name == self.name and self.state in ("loading", "ready"):
            return
        if self.nav is not None:
            self.forget("the map changed")
        self.named = True

        def run():
            with self._busy:
                try:
                    self._load(name)
                except Exception as exc:
                    log.exception("map load")
                    self.state, self.detail = "failed", str(exc)

        threading.Thread(target=run, daemon=True, name="map-load").start()

    def new_round(self) -> None:
        """Round over (maybe a map change too): positions from before don't vouch for what comes."""
        if self.state != "ready":
            self.samples.clear()
            self._tried_with = 0

    def forget(self, why: str) -> None:
        """Map change or a match that stopped fitting: identify again from fresh samples."""
        self.named = False
        if self.nav is not None:
            log.info("letting go of map %s: %s", self.name, why)
            self.game.events.add("system", f"Map knowledge dropped ({why}); identifying the map again")
            if self.name:
                self._rejected.add(self.name)
        self.nav, self.name, self.state, self.detail = None, None, "unknown", ""
        self.samples = self.samples[-2:]
        self._misfits = 0
        # routes planned on the old map are wrong now
        self.game.brain.cancel("move", why="map knowledge dropped")

    def _check_fit(self, pose) -> None:
        nav = self.nav
        if nav is None:
            return
        # Only a position inside solid rock says it's the wrong map. (A "feet must be on this
        # map's walkable floor" rule dropped the right map: real positions on props, ledges and
        # displacements often aren't on the walkable grid.)
        if nav.fits(pose.eye):
            self._misfits = 0
            self._rejected.clear()
            self._check_floor(nav, pose)
            return
        self._misfits += 1
        # a map the console named takes much more to overrule (it can be stale only after a game
        # restart, and then position after position lands in solid rock)
        if self._misfits >= MISFIT_LIMIT * (3 if self.named else 1):
            self.forget("positions don't fit the map")

    def _check_floor(self, nav, pose) -> None:
        """Standing still on floor the mesh lacks: the body being there is the proof that it is
        reached."""
        now = time.monotonic()
        if nav.locate(pose.feet) is not None or abs(pose.vel[2]) > 20:
            self._off_since = 0.0
            return
        self._off_since = self._off_since or now
        if now - self._off_since >= 1.0:
            self.learn_at(pose.feet)

    def learn_at(self, feet) -> None:
        """Someone stands there (the body, or a player it sees) and the mesh has no floor there:
        the mesh is built again with it (a second or two, in the background)."""
        nav, name = self.nav, self.name
        if (nav is None or feet is None or self._busy.locked() or nav.locate(feet) is not None
                or any(math.dist(feet, p) < 64 for p in self._tried)):
            return
        self._tried.append(tuple(feet))

        def run():
            with self._busy:
                try:
                    new = nav.learn(feet)
                except Exception:
                    log.exception("map learn")
                    return
                if new is not None and self.nav is nav and self.name == name:
                    self.nav = new
                    self.game.events.add("system", f"Map {name}: learned the floor at ({feet[0]:.0f}, {feet[1]:.0f}, "
                                                   f"{feet[2]:.0f}): {nav.G.N} -> {new.G.N} spots to stand on")

        threading.Thread(target=run, daemon=True, name="map-learn").start()

    # identification and loading --------------------------------------------------------------------
    def _identify(self) -> None:
        if not self._busy.acquire(blocking=False):
            return
        try:
            from .world import mapid

            self.state = "identifying"
            name, confidence, why = mapid.identify(list(self.samples), game_dir=self.game.cfg.game_dir,
                                                   prefer=self._last_known(), exclude=self._rejected)
            # mapid already says None when the samples fit several maps or none; a weak but
            # unambiguous match is taken, and every later position re-checks it (_check_fit)
            if name is None or confidence < 0.5:
                self.state, self.detail = "unknown", why
                log.info("map not identified yet: %s", why)
                return
            self._load(name)
        except Exception as exc:
            log.exception("map identification")
            self.state, self.detail = "failed", str(exc)
        finally:
            self._busy.release()

    def _load(self, name: str) -> None:
        from .world.mapnav import MapNav

        self.state, self.name, self.detail = "loading", name, ""
        self.game.events.add("system", f"Map identified: {name}; loading its walkable areas")
        t0 = time.monotonic()

        def progress(text: str) -> None:
            self.detail = text

        nav = MapNav.load(name, progress=progress)
        if self.name != name:   # forgotten while loading
            return
        self.nav, self.state, self.detail = nav, "ready", ""
        self._remember(name)
        self.game.events.add("system", f"Map {name} ready ({time.monotonic() - t0:.1f} s): goto plans paths "
                                       "on the map, around walls, lava and deadly drops")

    def _last_known(self) -> str | None:
        """A hint: the last map the console named (old lines read at start-up), else the last
        map we played."""
        con = getattr(self.game, "conlog", None)
        return (con.map_name if con is not None and con.map_name else None) or self._state().get("last_map")

    def _remember(self, name: str) -> None:
        st = self._state()
        st["last_map"] = name
        self._save(st)

    @staticmethod
    def _save(st: dict) -> None:
        import json

        from .winutil import state_dir

        try:
            (state_dir() / "maps.json").write_text(json.dumps(st))
        except OSError:
            pass

    @staticmethod
    def _state() -> dict:
        try:
            from .winutil import state_dir
            import json

            return json.loads((state_dir() / "maps.json").read_text())
        except (OSError, ValueError):
            return {}

    # questions for the reflexes ------------------------------------------------------------------
    def environment_at(self, feet, hurting: bool = False) -> str:
        """'hazard' inside a hurt volume, 'water' under water, else ''. Traitor traps (hurt
        volumes that start off) count only while they're hurting us: knowing where hidden
        traps are would be an advantage no player has."""
        nav = self.nav
        if nav is None:
            return ""
        return nav.environment_at(feet, hurting=hurting)
