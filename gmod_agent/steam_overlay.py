"""Seeing the Steam overlay (Shift+Tab) in the game picture.

The overlay draws inside the game's own window, so the focus guard can't tell it from the game:
keys, clicks and typed chat would land in Steam (a friend's chat window) instead of the game,
and frames sent to the model would show the user's Steam chats. It always has a "Back to Game"
close button in the top-right corner: a white X standing alone on a dark square, with the
"Back to Game" text to its left. Nothing in TTT's own HUD draws a lone X there.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def _components(mask: np.ndarray, max_size: int = 4000) -> list[np.ndarray]:
    """Connected groups of True pixels (8-neighbour), as arrays of (row, col)."""
    seen = np.zeros_like(mask, bool)
    out = []
    h, w = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        q, pts = deque([(r0, c0)]), []
        while q:
            r, c = q.popleft()
            pts.append((r, c))
            if len(pts) > max_size:
                break
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        q.append((rr, cc))
        out.append(np.array(pts))
    return out


def find_close_x(frame) -> tuple[float, float, float] | None:
    """The overlay's close button: (x, y, size) of its X in frame pixels, or None."""
    w, h = frame.size
    side = int(h * 0.11)
    x0, y0 = w - side, 0
    g = np.asarray(frame.crop((x0, y0, w, side)).convert("L"), np.int16)
    bright = g > 190
    for pts in _components(bright):
        if len(pts) < 12:
            continue
        r, c = pts[:, 0], pts[:, 1]
        top, bottom, left, right = r.min(), r.max(), c.min(), c.max()
        sh, sw = bottom - top + 1, right - left + 1
        s = max(sh, sw)
        if not (h * 0.010 <= s <= h * 0.04) or not (0.75 < sh / sw < 1.33):
            continue
        fill = len(pts) / (sh * sw)
        if not 0.12 <= fill <= 0.6:
            continue
        # an X: its pixels lie on the two diagonals and reach all four corners
        u, v = (c - left) / max(1, sw - 1), (r - top) / max(1, sh - 1)
        on_diag = (np.abs(u - v) < 0.22) | (np.abs(u + v - 1) < 0.22)
        if on_diag.mean() < 0.85:
            continue
        quads = [((u < 0.5) & (v < 0.5)).mean(), ((u >= 0.5) & (v < 0.5)).mean(),
                 ((u < 0.5) & (v >= 0.5)).mean(), ((u >= 0.5) & (v >= 0.5)).mean()]
        if min(quads) < 0.12:
            continue
        # alone on a plain dark square: nothing else bright around it, the square itself dark
        pad = int(s * 0.7)
        t2, b2, l2, r2 = max(0, top - pad), min(g.shape[0], bottom + pad + 1), max(0, left - pad), min(g.shape[1], right + pad + 1)
        ring = bright[t2:b2, l2:r2].sum() - len(pts)
        if ring > 0.1 * len(pts):
            continue
        box = g[t2:b2, l2:r2]
        dark = box[~bright[t2:b2, l2:r2]]
        if dark.size == 0 or not (10 <= np.median(dark) <= 110) or np.std(dark) > 30:
            continue
        # the "Back to Game" text to its left, on the same rows
        text = np.asarray(frame.crop((max(0, x0 + left - int(7 * s)), y0 + top - int(0.3 * s),
                                      x0 + left - int(1.2 * s), y0 + bottom + int(0.3 * s))).convert("L"), np.int16)
        if text.size == 0 or (text > 190).mean() < 0.03:
            continue
        return x0 + (left + right) / 2, y0 + (top + bottom) / 2, float(s)
    return None


def is_open(frame) -> bool:
    return find_close_x(frame) is not None
