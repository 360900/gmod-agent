"""Finding and reading the game's files without extracting anything.

GMod keeps maps and models in several places: loose files under garrysmod/, VPK paks of GMod and
of the games mounted through cfg/mountdepots.txt (HL2, CS:S, ...), workshop addons (GMAD
archives) that servers sent (garrysmod/cache/workshop) or the user subscribed to
(steamapps/workshop/content/4000), and the map's own embedded pakfile. Every archive is read in
place by offset, so a map inside a 200 MB addon costs one seek and one read.

The map catalog (name -> file, offset, size) is cached as JSON and refreshed per archive when
its size or mtime changes, because indexing ~600 addons on every start takes seconds.
"""

from __future__ import annotations

import json
import logging
import os
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

CATALOG_VERSION = 1

# depots GMod can mount (cfg/mountdepots.txt key) -> (Steam folder, game dir)
MOUNTABLE = {"cstrike": ("Counter-Strike Source", "cstrike"), "tf": ("Team Fortress 2", "tf"),
             "hl2": ("Half-Life 2", "hl2"), "episodic": ("Half-Life 2", "episodic"),
             "ep2": ("Half-Life 2", "ep2"), "lostcoast": ("Half-Life 2", "lostcoast"),
             "hl2mp": ("Half-Life 2 Deathmatch", "hl2mp"), "dod": ("Day of Defeat Source", "dod"),
             "portal": ("Portal", "portal"), "bms": ("Black Mesa", "bms"),
             "hl1": ("Half-Life 1 Source Deathmatch", "hl1"), "zps": ("Zombie Panic Source", "zps")}


def default_game_dir() -> Path | None:
    """garrysmod/ of the Steam install (native, Flatpak, Windows registry, extra libraries)."""
    from ..game import find_game_dir      # lazy: game.py pulls in the capture and input backends

    return find_game_dir()


def cache_dir(kind: str) -> Path:
    """Where built map data lives: <data dir>/world/<kind> (XDG data dir or %LOCALAPPDATA%)."""
    from ..winutil import data_dir

    path = data_dir() / "world" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def _norm(name: str) -> str:
    name = name.lower().replace("\\", "/")
    while name.startswith(("./", "/")):
        name = name[2:] if name.startswith("./") else name[1:]
    return name


# ------------------------------------------------------------------------------------------------
# archives

class GMA:
    """GMAD addon archive: the file index only; files are read on demand."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.files: dict[str, tuple[int, int]] = {}
        with open(self.path, "rb") as f:
            buf = bytearray(f.read(1 << 16))
            if buf[:4] != b"GMAD":
                raise ValueError(f"{path}: not a GMAD archive")
            pos = 5 + 16                    # magic, version, steamid, timestamp

            def need(n: int) -> None:
                while len(buf) - pos < n:
                    more = f.read(1 << 16)
                    if not more:
                        raise ValueError(f"{path}: truncated index")
                    buf.extend(more)

            def cstr() -> str:
                nonlocal pos
                while (end := buf.find(b"\0", pos)) < 0:
                    need(len(buf) - pos + 1)
                s = buf[pos:end].decode("utf-8", "replace")
                pos = end + 1
                return s

            if buf[4] > 1:                  # required content list
                while cstr():
                    pass
            self.title = cstr()
            cstr(), cstr()                  # description, author
            pos += 4                        # addon version
            entries = []
            while True:
                need(4)
                (num,) = struct.unpack_from("<I", buf, pos)
                pos += 4
                if num == 0:
                    break
                name = cstr()
                need(12)
                size, _crc = struct.unpack_from("<qI", buf, pos)
                pos += 12
                entries.append((name, size))
        off = pos
        for name, size in entries:
            self.files[_norm(name)] = (off, size)
            off += size

    def read(self, name: str) -> bytes:
        off, size = self.files[_norm(name)]
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(size)


class VPK:
    """Valve pak, v1/v2 directory file (*_dir.vpk); only entries under `prefixes` with one of
    `exts` are indexed (the model collision files), which keeps the big HL2 paks cheap."""

    def __init__(self, dir_path: Path | str, prefixes=("models/",), exts=("mdl", "phy")):
        self.path = Path(dir_path)
        self.files: dict[str, tuple[int, int, int, bytes]] = {}
        data = self.path.read_bytes()
        sig, ver, tree = struct.unpack_from("<III", data, 0)
        if sig != 0x55AA1234:
            raise ValueError(f"{dir_path}: not a VPK")
        hdr = 12 if ver == 1 else 28
        self._data_base = hdr + tree
        pos = hdr

        def cstr() -> str:
            nonlocal pos
            end = data.index(b"\0", pos)
            s = data[pos:end].decode("utf-8", "replace")
            pos = end + 1
            return s

        while ext := cstr():
            want_ext = ext.lower() in exts
            while path := cstr():
                want = want_ext and (path.lower() + "/").startswith(prefixes)
                while name := cstr():
                    _crc, pre, arc, off, ln, _term = struct.unpack_from("<IHHIIH", data, pos)
                    pos += 18
                    if want:
                        full = (f"{name}.{ext}" if path == " " else f"{path}/{name}.{ext}").lower()
                        self.files[full] = (arc, off, ln, data[pos:pos + pre])
                    pos += pre

    def read(self, name: str) -> bytes:
        arc, off, ln, pre = self.files[_norm(name)]
        if ln == 0:
            return pre
        if arc == 0x7FFF:                   # stored in the directory file itself
            p, off = self.path, off + self._data_base
        else:
            p = self.path.with_name(self.path.name.replace("_dir.vpk", f"_{arc:03d}.vpk"))
        with open(p, "rb") as f:
            f.seek(off)
            return pre + f.read(ln)


def workshop_gmas(gmod: Path) -> list[Path]:
    """Addon archives GMod mounts: the ones servers sent and the user's subscriptions."""
    out = sorted((gmod / "cache" / "workshop").glob("*.gma"))
    if len(gmod.parents) > 2:               # .../steamapps/common/GarrysMod/garrysmod
        out += sorted((gmod.parents[2] / "workshop" / "content" / "4000").glob("*/*.gma"))
    return out


def steam_libraries(steamapps: Path) -> list[Path]:
    """steamapps/ of every Steam library listed next to this one."""
    libs = [steamapps]
    try:
        vdf = (steamapps / "libraryfolders.vdf").read_text(errors="replace")
    except OSError:
        return libs
    for p in re.findall(r'"path"\s+"([^"]+)"', vdf):
        lib = Path(p.replace("\\\\", "/")) / "steamapps"
        if lib not in libs:
            libs.append(lib)
    return libs


def mounted_game_dirs(gmod: Path) -> list[Path]:
    """Game dirs of the depots enabled in cfg/mountdepots.txt that are installed."""
    try:
        txt = (gmod / "cfg" / "mountdepots.txt").read_text(errors="replace")
    except OSError:
        return []
    if len(gmod.parents) <= 2:
        return []
    enabled = [k for k, v in re.findall(r'"([^"]+)"\s+"([^"]+)"', txt) if v == "1"]
    libs = steam_libraries(gmod.parents[2])
    out: list[Path] = []
    for k in enabled:
        if k not in MOUNTABLE:
            continue
        folder, game = MOUNTABLE[k]
        for lib in libs:
            d = lib / "common" / folder / game
            if d.is_dir() and d not in out:
                out.append(d)
                break
    return out


class GameFS:
    """Model lookup in roughly GMod's order: the map's pakfile, loose garrysmod/ files, GMod's and
    the bundled sourceengine/ VPKs, the mounted games, then workshop addons."""

    def __init__(self, game_dir: Path | None = None, extra_dirs=(), workshop: bool = True,
                 mounts: bool = True):
        self.gmod = Path(game_dir) if game_dir else default_game_dir()
        self.sources: list[GMA | VPK] = []
        self.loose: list[Path] = []
        self.pak: zipfile.ZipFile | None = None
        self._pak_names: dict[str, str] = {}
        if self.gmod is None:
            return
        self.loose = [self.gmod, self.gmod / "download"]
        vpks = sorted(self.gmod.glob("*_dir.vpk")) + sorted((self.gmod.parent / "sourceengine").glob("*_dir.vpk"))
        dirs = [Path(d) for d in extra_dirs] + (mounted_game_dirs(self.gmod) if mounts else [])
        for d in dirs:
            vpks += sorted(d.glob("*_dir.vpk"))
            self.loose.append(d)
        for p in vpks:
            try:
                self.sources.append(VPK(p))
            except (OSError, ValueError, struct.error) as exc:
                log.debug("skipping %s: %s", p, exc)
        if workshop:
            for p in workshop_gmas(self.gmod):
                try:
                    g = GMA(p)
                except (OSError, ValueError, struct.error) as exc:
                    log.debug("skipping %s: %s", p, exc)
                    continue
                if any(n.startswith("models/") for n in g.files):
                    self.sources.append(g)

    def set_pak(self, pak: zipfile.ZipFile | None) -> None:
        """The current map's embedded pakfile, searched first."""
        self.pak = pak
        self._pak_names = {_norm(n): n for n in pak.namelist()} if pak else {}

    def read(self, name: str) -> bytes | None:
        name = _norm(name)
        if name in self._pak_names:
            return self.pak.read(self._pak_names[name])
        for d in self.loose:
            p = d / name
            if p.is_file():
                return p.read_bytes()
        for s in self.sources:
            if name in s.files:
                return s.read(name)
        return None


# ------------------------------------------------------------------------------------------------
# maps

@dataclass(frozen=True)
class MapFile:
    """Where a map's BSP lives: a loose .bsp (offset 0) or a range inside a GMA."""
    name: str
    path: str
    offset: int
    size: int

    def read(self) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            return f.read(self.size)

    def stat_key(self) -> str:
        """Changes when the file holding the map changes (cheap: no hashing)."""
        st = os.stat(self.path)
        return f"{self.size}-{self.offset}-{st.st_mtime_ns}"

    def where(self) -> str:
        return self.path if self.offset == 0 else f"{self.path}:maps/{self.name}.bsp"


def map_sources(gmod: Path) -> list[Path]:
    """Every file that can hold maps, in lookup order (first one wins)."""
    out = sorted((gmod / "download" / "maps").glob("*.bsp")) + sorted((gmod / "maps").glob("*.bsp"))
    return out + workshop_gmas(gmod)


class MapCatalog:
    """Every map on disk: name -> MapFile. Cached in a JSON file; each source is re-read only
    when its size or mtime changed."""

    def __init__(self, game_dir: Path | None = None, cache_file: Path | None = None):
        self.gmod = Path(game_dir) if game_dir else default_game_dir()
        self.cache_file = cache_file
        self.maps: dict[str, MapFile] = {}
        self.refresh()

    def refresh(self) -> bool:
        """Re-scan the sources; True when anything changed."""
        if self.gmod is None:
            self.maps = {}
            return False
        old: dict = {}
        cf = self.cache_file if self.cache_file is not None else cache_dir("maps") / "catalog.json"
        try:
            data = json.loads(cf.read_text())
            if data.get("version") == CATALOG_VERSION and data.get("game_dir") == str(self.gmod):
                old = data["sources"]
        except (OSError, ValueError, KeyError):
            pass
        sources: dict[str, dict] = {}
        changed = False
        for p in map_sources(self.gmod):
            try:
                st = p.stat()
            except OSError:
                continue
            key = [st.st_size, st.st_mtime_ns]
            prev = old.get(str(p))
            if prev and prev["stat"] == key:
                sources[str(p)] = prev
                continue
            changed = True
            maps: dict[str, list[int]] = {}
            if p.suffix.lower() == ".bsp":
                maps[p.stem.lower()] = [0, st.st_size]
            else:
                try:
                    g = GMA(p)
                except (OSError, ValueError, struct.error) as exc:
                    log.debug("skipping %s: %s", p, exc)
                    g = None
                for n, (off, size) in (g.files.items() if g else ()):
                    if n.startswith("maps/") and n.endswith(".bsp") and n.count("/") == 1:
                        maps[n[5:-4]] = [off, size]
            sources[str(p)] = {"stat": key, "maps": maps}
        changed |= set(old) != set(sources)
        self.maps = {}
        for path, src in sources.items():
            for name, (off, size) in src["maps"].items():
                self.maps.setdefault(name, MapFile(name, path, off, size))
        if changed:
            tmp = cf.with_name(cf.name + ".tmp")
            try:
                tmp.write_text(json.dumps({"version": CATALOG_VERSION, "game_dir": str(self.gmod),
                                           "sources": sources}))
                os.replace(tmp, cf)
            except OSError as exc:
                log.warning("could not write the map catalog %s: %s", cf, exc)
        return changed

    def get(self, name: str) -> MapFile | None:
        return self.maps.get(name.lower())

    def names(self) -> list[str]:
        return sorted(self.maps)


def find_map(name_or_path: str, game_dir: Path | None = None,
             catalog: MapCatalog | None = None) -> MapFile:
    """A map by name (download/maps, maps, then workshop addons) or a .bsp / .gma path."""
    p = Path(name_or_path)
    if p.suffix.lower() == ".bsp" and p.is_file():
        return MapFile(p.stem.lower(), str(p), 0, p.stat().st_size)
    if p.suffix.lower() == ".gma" and p.is_file():
        g = GMA(p)
        bsp = next((n for n in g.files if n.startswith("maps/") and n.endswith(".bsp")), None)
        if bsp is None:
            raise FileNotFoundError(f"{p} holds no map")
        off, size = g.files[bsp]
        return MapFile(Path(bsp).stem, str(p), off, size)
    cat = catalog or MapCatalog(game_dir)
    mf = cat.get(name_or_path)
    if mf is None:
        raise FileNotFoundError(f"map {name_or_path!r} not found under {cat.gmod}")
    return mf
