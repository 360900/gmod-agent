"""Screen geometry: pixel <-> view angle conversion and the overlay the model sees.

Source defines `fov_desired` as the horizontal FOV of a 4:3 view and widens it for wider
screens while keeping the vertical FOV, so the projection depends only on fov and aspect.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def _font(size: int):
    if size not in _FONT_CACHE:
        for name in ("Inter-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
            try:
                _FONT_CACHE[size] = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw_radar(img: Image.Image, around, cx: float, cy: float, r: float) -> None:
    """A small radar of what's around you, view direction up: one wedge per direction, red wall,
    yellow near, green open, grey unknown; a wedge's length shows the distance (outer ring 8 m)."""
    from .depth import MAX_M, NEAR_M, WALL_M

    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0, 110), outline=(255, 255, 255, 120))
    n = len(around)
    for i, (_, dist, age) in enumerate(around):
        start = -90 + i * 360 / n - 180 / n + 2       # PIL angles: 0 = east, clockwise; ahead = up
        end = start + 360 / n - 4
        if dist is None:
            color, frac = (150, 150, 150, 120), 1.0
        else:
            color = ((230, 40, 40, 220) if dist < WALL_M else (240, 200, 0, 220) if dist < NEAR_M
                     else (40, 200, 70, 200))
            frac = min(1.0, max(0.25, dist / 8.0)) if dist < MAX_M else 1.0
            if age > 1.5:
                color = color[:3] + (130,)
        rr = r * frac
        draw.pieslice((cx - rr, cy - rr, cx + rr, cy + rr), start, end, fill=color)
    draw.polygon([(cx, cy - 4), (cx - 3, cy + 3), (cx + 3, cy + 3)], fill=(255, 255, 255, 230))


def render_for_model(frame: Image.Image, width: int, fov_43: float, rulers: bool = True,
                     quality: int = 72, space: list[float] | None = None,
                     around=None) -> tuple[bytes, Projection]:
    """Downscale, draw degree rulers along the edges, and JPEG-encode a frame."""
    height = round(frame.height * width / frame.width)
    img = frame.resize((width, height), Image.BILINEAR, reducing_gap=2.0)
    proj = Projection(fov_43, width, height)
    if rulers:
        draw = ImageDraw.Draw(img, "RGBA")
        font = _font(max(10, width // 85))
        half_h = proj.hfov / 2
        for deg in range(-int(half_h) // 10 * 10, int(half_h) + 1, 10):
            x = proj.yaw_to_x(deg)
            major = deg % 30 == 0
            ln = 10 if major else 5
            for y0, y1 in ((0, ln), (height - ln, height)):
                draw.line([(x, y0), (x, y1)], fill=(255, 255, 0, 220), width=2 if major else 1)
            if major and deg:
                draw.text((x + 2, ln - 1), f"{deg:+d}", fill=(255, 255, 0, 230), font=font,
                          stroke_width=2, stroke_fill=(0, 0, 0, 200))
        half_v = proj.vfov / 2
        for deg in range(-int(half_v) // 10 * 10, int(half_v) + 1, 10):
            y = proj.pitch_to_y(deg)
            major = deg % 30 == 0
            ln = 10 if major else 5
            for x0, x1 in ((0, ln), (width - ln, width)):
                draw.line([(x0, y), (x1, y)], fill=(255, 255, 0, 220), width=2 if major else 1)
            if major and deg:
                draw.text((ln + 2, y - 7), f"{deg:+d}", fill=(255, 255, 0, 230), font=font,
                          stroke_width=2, stroke_fill=(0, 0, 0, 200))
        cx, cy = width / 2, height / 2
        draw.line([(cx - 6, cy), (cx - 2, cy)], fill=(0, 255, 255, 200))
        draw.line([(cx + 2, cy), (cx + 6, cy)], fill=(0, 255, 255, 200))
        draw.line([(cx, cy - 6), (cx, cy - 2)], fill=(0, 255, 255, 200))
        draw.line([(cx, cy + 2), (cx, cy + 6)], fill=(0, 255, 255, 200))
    if space:
        # free space strip along the bottom: green open, yellow near, red wall
        from .depth import NEAR, WALL

        draw = ImageDraw.Draw(img, "RGBA")
        n = len(space)
        for i, c in enumerate(space):
            color = (230, 40, 40, 230) if c >= WALL else (240, 200, 0, 230) if c >= NEAR else (40, 200, 70, 230)
            x0, x1 = round(i * width / n) + 2, round((i + 1) * width / n) - 2
            draw.rectangle((x0, height - 7, x1, height - 2), fill=color)
    if around:
        r = max(18, width // 26)
        draw_radar(img, around, r + 42, r + 30, r)  # top left, clear of the degree rulers
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), proj


def crop_zoom(frame: Image.Image, cx: float, cy: float, factor: float, out_width: int,
              model_width: int, quality: int = 80) -> bytes:
    """Zoom into the frame around (cx, cy) given in model-image coordinates."""
    scale = frame.width / model_width
    fx, fy = cx * scale, cy * scale
    w = frame.width / factor
    h = frame.height / factor
    left = min(max(0, fx - w / 2), frame.width - w)
    top = min(max(0, fy - h / 2), frame.height - h)
    img = frame.crop((round(left), round(top), round(left + w), round(top + h)))
    img = img.resize((out_width, round(out_width * h / w)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# TTT's weapon switcher (cl_wepswitch.lua): one 28 px bar per weapon, 30 px apart, stacked up
# from 20 px above the bottom edge, x from 324 to 15 px left of the right edge. A role-coloured
# tip on the left, the rest near-black.
WEAPON_LIST_W, WEAPON_LIST_H = 340, 300


def weapon_list_visible(frame: Image.Image) -> bool:
    """Whether TTT's weapon list is on screen: the bottom bar's dark body and coloured tip."""
    w, h = frame.size
    if w < 400 or h < 200:
        return False
    px = np.asarray(frame.crop((w - 324, h - 48, w - 15, h - 20)), np.int16)
    top = px[1:4]                   # the bar's top padding: above the slot number and name
    body = top[:, 34:284]
    dark = (body.max(-1) < 80) & ((body.max(-1) - body.min(-1)) < 20)
    tip = top[:, 10:22].reshape(-1, 3).mean(0)
    return dark.mean() > 0.9 and tip.max() - tip.min() > 40


def weapon_list(frame: Image.Image, scale: float = 1.5, quality: int = 85) -> bytes:
    """The bottom-right corner where TTT lists the weapons you carry, enlarged to be readable."""
    w, h = frame.size
    box = (max(0, w - WEAPON_LIST_W), max(0, h - WEAPON_LIST_H), w, h)
    img = frame.crop(box)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()
