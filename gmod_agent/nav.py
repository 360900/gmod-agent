"""Steering by the depth reading alone: the open direction closest to where we want to go.

The fallback for `move` when the exact position (cl_showpos) or the map is unknown
(navigator.RouteDriver._without_map). With both, routes are planned on the map instead.
"""

from __future__ import annotations

import numpy as np

BODY_COLS = 0        # neighbouring columns that must be open too (0: a distant doorway is one column)


def choose(closeness: np.ndarray, yaws: np.ndarray, goal: float, near: float, wall: float,
           hazard: np.ndarray | None = None) -> tuple[float | None, bool]:
    """The heading to walk: the open direction closest to the goal. Returns (yaw, clear) where
    clear says whether the way ahead along it is open; None when every direction is blocked."""
    n = len(closeness)
    blocked = closeness >= wall
    wide = blocked.copy()
    for k in range(1, BODY_COLS + 1):   # a gap must fit the player
        wide[k:] |= blocked[:-k]
        wide[:-k] |= blocked[k:]
    cost = np.abs(yaws - goal) + 40.0 * np.clip((closeness - near) / max(wall - near, 1e-6), 0, 1)
    cost[wide] = np.inf
    if hazard is not None:
        cost[hazard] = np.inf   # directions ruled out by the caller
        wide = wide | hazard
    if not np.isfinite(cost).any():
        return None, False
    i = int(cost.argmin())
    return float(yaws[i]), not wide[n // 2]
