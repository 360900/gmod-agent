"""Screen geometry: pixel <-> view angle conversion, and the game's view settings.

Source defines `fov_desired` as the horizontal FOV of a 4:3 view and widens it for wider
screens while keeping the vertical FOV, so the projection depends only on fov and aspect.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Projection:
    fov_43: float  # fov_desired
    width: int
    height: int

    @property
    def tan_half_v(self) -> float:
        return math.tan(math.radians(self.fov_43) / 2) * 0.75

    @property
    def tan_half_h(self) -> float:
        return self.tan_half_v * self.width / self.height

    @property
    def hfov(self) -> float:
        return math.degrees(2 * math.atan(self.tan_half_h))

    @property
    def vfov(self) -> float:
        return math.degrees(2 * math.atan(self.tan_half_v))

    @property
    def focal(self) -> float:
        """Focal length in pixels of this image."""
        return (self.height / 2) / self.tan_half_v

    def pixel_to_turn(self, x: float, y: float, pitch: float = 0.0) -> tuple[float, float]:
        """Yaw/pitch turn (degrees, +right, +up) that puts pixel (x, y) under the crosshair,
        exact for a camera currently pitched by `pitch` degrees."""
        f = self.focal
        rx, uy = x - self.width / 2, self.height / 2 - y
        p0 = math.radians(pitch)
        fwd = f * math.cos(p0) - uy * math.sin(p0)
        up = f * math.sin(p0) + uy * math.cos(p0)
        yaw = math.degrees(math.atan2(rx, fwd))
        new_pitch = math.degrees(math.atan2(up, math.hypot(fwd, rx)))
        return yaw, new_pitch - pitch

    def yaw_to_x(self, yaw: float) -> float:
        return self.width / 2 + self.focal * math.tan(math.radians(yaw))

    def pitch_to_y(self, pitch: float) -> float:
        return self.height / 2 - self.focal * math.tan(math.radians(pitch))


def read_source_cvars(cfg_dir: Path) -> dict[str, str]:
    """Read cvars from client.vdf (Lua convars), config.cfg and autoexec.cfg (later files win)."""
    cvars: dict[str, str] = {}
    for name in ("client.vdf", "config.cfg", "autoexec.cfg"):
        path = cfg_dir / name
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r'\s*"?([A-Za-z_][\w]*)"?\s+"?([-\d.]+)"?\s*$', line)
            if m:
                cvars[m.group(1).lower()] = m.group(2)
    return cvars
