"""Character -> key mapping for the user's keyboard layout, so typed chat comes out right.

uinput sends physical key codes; the compositor and the game turn them into characters with
the active XKB layout. We build the same layout with libxkbcommon and invert it.
"""

from __future__ import annotations

import configparser
import ctypes
import ctypes.util
import logging
import os
import re
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


class _RuleNames(ctypes.Structure):
    _fields_ = [(n, ctypes.c_char_p) for n in ("rules", "model", "layout", "variant", "options")]


def detect_layout() -> tuple[str, str]:
    """(layout, variant) of the user's first configured keyboard layout."""
    if os.environ.get("XKB_DEFAULT_LAYOUT"):
        return os.environ["XKB_DEFAULT_LAYOUT"].split(",")[0], os.environ.get("XKB_DEFAULT_VARIANT", "").split(",")[0]
    kxkbrc = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "kxkbrc"
    if kxkbrc.exists():
        cp = configparser.ConfigParser(interpolation=None)
        try:
            cp.read(kxkbrc)
            layouts = cp.get("Layout", "LayoutList", fallback="")
            if layouts:
                variants = cp.get("Layout", "VariantList", fallback="")
                return layouts.split(",")[0], variants.split(",")[0]
        except configparser.Error:
            pass
    try:
        out = subprocess.run(["gsettings", "get", "org.gnome.desktop.input-sources", "sources"],
                             capture_output=True, text=True, timeout=2).stdout
        m = re.search(r"\('xkb', '([^']+)'\)", out)
        if m:
            layout, _, variant = m.group(1).partition("+")
            return layout, variant
    except (OSError, subprocess.SubprocessError):
        pass
    return "us", ""


def build(layout: str | None = None) -> dict[str, tuple[int, tuple[str, ...]]]:
    """Map each typeable character to (evdev key code, modifier names to hold)."""
    if layout:
        name, _, variant = layout.partition("(")
        lay, var = name, variant.rstrip(")")
    else:
        lay, var = detect_layout()
    path = ctypes.util.find_library("xkbcommon")
    if not path:
        raise OSError("libxkbcommon not found")
    x = ctypes.CDLL(path)
    x.xkb_context_new.restype = ctypes.c_void_p
    x.xkb_keymap_new_from_names.restype = ctypes.c_void_p
    x.xkb_keymap_new_from_names.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RuleNames), ctypes.c_int]
    for fn in ("xkb_keymap_min_keycode", "xkb_keymap_max_keycode"):
        getattr(x, fn).argtypes = [ctypes.c_void_p]
        getattr(x, fn).restype = ctypes.c_uint32
    x.xkb_keymap_num_levels_for_key.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    x.xkb_keymap_key_get_syms_by_level.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                                   ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32))]
    x.xkb_keymap_key_get_mods_for_level.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
    x.xkb_keymap_mod_get_index.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    x.xkb_keymap_mod_get_index.restype = ctypes.c_uint32
    x.xkb_keysym_to_utf32.argtypes = [ctypes.c_uint32]
    x.xkb_keysym_to_utf32.restype = ctypes.c_uint32
    x.xkb_keymap_unref.argtypes = [ctypes.c_void_p]
    x.xkb_context_unref.argtypes = [ctypes.c_void_p]

    ctx = x.xkb_context_new(0)
    names = _RuleNames(b"evdev", b"pc105", lay.encode(), var.encode() or None, None)
    keymap = x.xkb_keymap_new_from_names(ctx, ctypes.byref(names), 0)
    if not keymap:
        x.xkb_context_unref(ctx)
        raise ValueError(f"unknown keyboard layout {lay!r} {var!r}")
    try:
        mod_names = {}
        for xkb_name, ours in (("Shift", "shift"), ("Mod5", "altgr"), ("LevelThree", "altgr")):
            idx = x.xkb_keymap_mod_get_index(keymap, xkb_name.encode())
            if idx != 0xFFFFFFFF:
                mod_names[idx] = ours
        table: dict[str, tuple[int, tuple[str, ...]]] = {}
        syms = ctypes.POINTER(ctypes.c_uint32)()
        masks = (ctypes.c_uint32 * 8)()
        for kc in range(x.xkb_keymap_min_keycode(keymap), x.xkb_keymap_max_keycode(keymap) + 1):
            for level in range(x.xkb_keymap_num_levels_for_key(keymap, kc, 0)):
                n = x.xkb_keymap_key_get_syms_by_level(keymap, kc, 0, level, ctypes.byref(syms))
                if n != 1:
                    continue
                cp = x.xkb_keysym_to_utf32(syms[0])
                if not cp:
                    continue
                ch = chr(cp)
                nm = x.xkb_keymap_key_get_mods_for_level(keymap, kc, 0, level, masks, len(masks))
                for i in range(nm):
                    bits = [b for b in range(32) if masks[i] >> b & 1]
                    if all(b in mod_names for b in bits):
                        mods = tuple(sorted({mod_names[b] for b in bits}))
                        best = table.get(ch)
                        evcode = kc - 8
                        # prefer fewer modifiers and the main keyboard block over the keypad
                        if best is None or (len(mods), evcode >= 71) < (len(best[1]), best[0] >= 71):
                            table[ch] = (evcode, mods)
                        break
        log.info("Keyboard layout for typing: %s%s (%d characters)", lay, f"({var})" if var else "", len(table))
        return table
    finally:
        x.xkb_keymap_unref(keymap)
        x.xkb_context_unref(ctx)
