"""Aim calibration measured from the game image.

1. Spin 360 degrees: the view must come back to the same place. The residual image shift
   gives the true degrees per mouse count (independent of FOV).
2. Spin 360 again slowly: a different result means mouse acceleration is on somewhere.
3. Turn a few degrees: the image must shift by the predicted number of pixels, which
   checks the FOV projection used for pixel aiming.
The measured scale factors are saved and applied on the next start.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
from PIL import Image

from .winutil import state_dir
from .view import Projection

CAL_FILE = "calibration.json"
WORK_W = 640


def load() -> dict:
    path = state_dir() / CAL_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    (state_dir() / CAL_FILE).write_text(json.dumps(data, indent=2))


def _gray(frame: Image.Image) -> np.ndarray:
    h = round(frame.height * WORK_W / frame.width)
    g = np.asarray(frame.convert("L").resize((WORK_W, h), Image.BILINEAR), np.float32)
    return g[: int(h * 0.6)]  # upper part only: the weapon and HUD at the bottom don't move with the view


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation (dx, dy) that maps image a onto b, with a confidence (peak sharpness)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    peak = corr[iy, ix]

    def sub(c_m, c_0, c_p):  # parabolic sub-pixel refinement
        d = c_m - 2 * c_0 + c_p
        return 0.0 if d == 0 else 0.5 * (c_m - c_p) / d

    dy = iy + sub(corr[iy - 1, ix], peak, corr[(iy + 1) % corr.shape[0], ix])
    dx = ix + sub(corr[iy, ix - 1], peak, corr[iy, (ix + 1) % corr.shape[1]])
    if dy > a.shape[0] / 2:
        dy -= a.shape[0]
    if dx > a.shape[1] / 2:
        dx -= a.shape[1]
    return float(dx), float(dy), float(peak / (corr.std() + 1e-9))


class NotResponding(RuntimeError):
    pass


def run(game, log=print) -> dict:
    """Run on a live game. The player should be alive, standing still, facing a static scene.
    Each step is measured and then undone; a step only counts if the view returns to where it
    started, so moving players or a spectator camera can't corrupt the result."""
    inp = game.input
    cap = game.capture
    proj = Projection(game.fov, WORK_W, round(cap.height * WORK_W / cap.width))
    f_px = proj.focal

    def grab(settle=0.3):
        time.sleep(settle)
        return _gray(cap.frame(after=time.monotonic(), timeout=0.5))

    def angle(a, b, axis):
        dx, dy, conf = phase_shift(a, b)
        # turning right moves the scene left; looking up moves it down
        v = -dx if axis == "yaw" else dy
        return math.degrees(math.atan(v / f_px)), conf

    def step(axis, deg, duration=0.0):
        """Turn, measure, turn back, verify the return. Returns (measured, confidence) or None."""
        base = grab(0.1)
        yaw, pitch = (deg, 0) if axis == "yaw" else (0, deg)
        inp.turn(yaw, pitch, duration)
        moved, conf = angle(base, grab(), "yaw" if axis == "yaw" else "pitch")
        inp.turn(-yaw, -pitch, duration)
        back, conf_b = angle(base, grab(), "yaw" if axis == "yaw" else "pitch")
        ok = abs(back) < 0.3 and min(conf, conf_b) > 8
        return (moved, min(conf, conf_b)) if ok else None

    def spin(duration):
        base = grab(0.1)
        inp.turn(360, 0, duration)
        res, conf = angle(base, grab(), "yaw")
        inp.turn(-360, 0, duration)
        back, conf_b = angle(base, grab(), "yaw")
        return (res, min(conf, conf_b)) if abs(back - 0) < 0.3 + abs(res) * 2 and min(conf, conf_b) > 8 else None

    res: dict = {"saved": []}
    with game.act_lock:
        game.check_input()
        inp.level()
        probe = step("yaw", 8)
        if probe is None or abs(probe[0]) < 4:
            raise NotResponding("The view did not follow the mouse (menu open, dead, or spectating someone?). "
                                "Stand still somewhere with a static view and try again.")
        log(f"yaw +8°: measured {probe[0]:+.2f}°")
        yaw_minus = step("yaw", -8)
        fast, slow = spin(0.0), spin(0.6)
        log(f"360° fast: {'residual %+.2f°' % fast[0] if fast else 'unreliable'}, "
            f"slow: {'residual %+.2f°' % slow[0] if slow else 'unreliable'}")
        pitch_up, pitch_down = step("pitch", 8), step("pitch", -8)
        log(f"pitch +8°: {'%+.2f°' % pitch_up[0] if pitch_up else 'unreliable'}, "
            f"-8°: {'%+.2f°' % pitch_down[0] if pitch_down else 'unreliable'}")

    cal = load()
    if fast and slow:
        res["acceleration_suspected"] = abs(fast[0] - slow[0]) > 3.6  # 1% of a turn
        if not res["acceleration_suspected"]:
            scale = 360 / (360 + (fast[0] + slow[0]) / 2)
            res["yaw_scale"] = scale
            cal["yaw_scale"] = cal.get("yaw_scale", 1.0) * scale
            res["saved"].append("yaw")
    if yaw_minus:
        # The probe was turned with the calibration of this run's start applied, so its true
        # size is 8° over this run's correction alone, not over the new cumulative scale.
        true_step = 8 / res["yaw_scale"] if "yaw" in res["saved"] else 8
        res["fov_check"] = (probe[0] - yaw_minus[0]) / 2 / true_step
    if pitch_up and pitch_down:
        up, down = pitch_up[0], -pitch_down[0]
        if abs(up - down) < 0.05 * max(abs(up), abs(down), 1e-6):
            res["pitch_scale"] = 8 / ((up + down) / 2)
            if 0.5 < res["pitch_scale"] < 2:
                cal["pitch_scale"] = cal.get("pitch_scale", 1.0) * res["pitch_scale"]
                res["saved"].append("pitch")
    if res["saved"]:
        cal["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save(cal)
        game.apply_calibration(cal)
    return res
