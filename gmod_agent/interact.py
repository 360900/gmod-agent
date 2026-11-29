"""Helpers that turn what the model points at into places, and a few composite intents.

- world_point: a pixel of the model's last image to the world point it shows (the map's
  geometry along that pixel's ray, from the exact pose the image was taken at).
- the `popup` step of `id`: after E on a body, TTT opens its search window; this grabs a sharp
  image of it for the model (who died, how, when, DNA) and closes it with a key (the window
  closes on any key but F5; Scroll Lock does nothing in the game, so a wrong guess is harmless,
  where a click with no window open would fire the gun).
- cover: a route out of the last attacker's sight, the shortest way the map knows.
- explore: a route to the nearest part of the map we haven't been in lately.

Only what the player sees is used: pixels on screen and the map's visible geometry.
"""

from __future__ import annotations

import io
import logging
import math
import time

from .brain import P, T, Out, controller

log = logging.getLogger(__name__)

POPUP_W, POPUP_H = 425, 260          # TTT's body search window: fixed pixels, centred


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class Interactions:
    def __init__(self, game):
        self.game = game
        self.pending_images: list[bytes] = []   # handed to the model with its next result
        self.visited: dict = {}                 # area label -> last time we were there
        self.attacker: tuple[float, float, float] | None = None   # last known attacker eye
        self.attacker_t = 0.0

    def take_images(self) -> list[bytes]:
        imgs, self.pending_images = self.pending_images, []
        return imgs

    def on_pose(self, pose) -> None:
        maps = self.game.maps
        if maps is not None and maps.nav is not None:
            try:
                self.visited[maps.nav.region_label(pose.feet)] = time.monotonic()
            except Exception:
                pass

    def note_attacker(self, eye) -> None:
        self.attacker, self.attacker_t = tuple(eye), time.monotonic()

    def world_point(self, x: float, y: float):
        """(world point, eye it was seen from) for pixel (x, y) of the model's last image, or
        None without the exact pose and the map."""
        g = self.game
        pose, proj, nav = g.model_pose, g.model_proj, g.maps.nav if g.maps else None
        if pose is None or proj is None or nav is None:
            return None
        W, H = g.capture.width or 2560, g.capture.height or 1440
        goal = nav.goal_from_pixel(x * W / proj.width, y * H / proj.height, pose.eye, pose.yaw, pose.pitch, W, H, g.fov)
        return None if goal is None else (tuple(float(v) for v in goal), pose.eye)

    # composite intents ------------------------------------------------------------------------
    def cover(self, owner: str = "model", after: int | None = None):
        g = self.game
        nav = g.maps.nav if g.maps else None
        pose = g.pose.current(0.6)
        if nav is None or pose is None:
            raise ValueError("cover needs the exact position and the map")
        threat = self.attacker if time.monotonic() - self.attacker_t < 20 else None
        threats = [threat] if threat is not None else []
        if threat is None:
            gs = g.body._last_gunshot
            yaw = g.pose.world_yaw()
            if gs is None or yaw is None or time.monotonic() - gs[0] > 10:
                raise ValueError("no known attacker to hide from")
            from .audio import mirror_behind

            # the shooter hit us or shot near us, so they see us: somewhere along the bearing,
            # before the first wall. Stereo can't tell front from back: hide from both readings.
            for bearing in (gs[1], mirror_behind(gs[1])):
                threats.append(self.along(nav, pose.eye, wrap(yaw - bearing)))
        res = nav.cover(threats, pose.feet)
        if res is None:
            raise ValueError("no cover found nearby")
        spot = tuple(float(v) for v in res["p"])
        for t in threats:
            nav.exposure(t, ttl=8.0)
        it = g.brain.add("move", T.LEGS, P.COMBAT, owner, {"point": spot, "label": "cover"}, {"near": 20.0},
                         why="get out of the attacker's sight", ttl=8, after=after)
        if res.get("crouch"):   # hidden only when crouched there: crouch once arrived
            g.brain.add("stance", T.STANCE, P.COMBAT, owner, args={"crouch": True}, after=it.id, ttl=8,
                        supersede=False, why="stay low in cover")
        return (f"#{it.id} taking cover {math.dist(pose.feet, spot) * 0.0254:.0f} m away, out of the attacker's "
                f"sight{' (crouched)' if res.get('crouch') else ''}"), it

    @staticmethod
    def along(nav, eye, world_yaw: float, far: float = 800.0) -> tuple[float, float, float]:
        """Where a shooter in direction world_yaw can be at most: `far` away, or just short of
        the first wall that way (they can see us, so not behind it)."""
        b = math.radians(world_yaw)
        d = (math.cos(b), math.sin(b), 0.0)
        hit = nav.raycast(eye, d, far, what="shot")
        r = min(far, hit["dist"] - 24.0) if hit else far
        r = max(r, 48.0)
        return (eye[0] + d[0] * r, eye[1] + d[1] * r, eye[2])

    def explore(self, owner: str = "model", after: int | None = None):
        g = self.game
        nav = g.maps.nav if g.maps else None
        pose = g.pose.current(0.6)
        if nav is None or pose is None:
            raise ValueError("explore needs the exact position and the map")
        now = time.monotonic()
        here = nav.region_label(pose.feet)
        best = None
        for r in nav.regions():
            label = r.get("label") or str(r.get("id"))
            if label == here or now - self.visited.get(label, -1e9) < 90:
                continue
            d = math.dist(pose.feet[:2], r["center"][:2])
            if d < 200:
                continue
            if best is None or d < best[0]:
                best = (d, r, label)
        if best is None:
            raise ValueError("every part of the map nearby was visited lately; pick a place yourself")
        it = g.brain.add("move", T.LEGS, P.MODEL, owner, {"point": tuple(best[1]["center"]), "label": f"area {best[2]}"},
                         {"near": 64.0}, why=f"explore area {best[2]}", ttl=30, after=after)
        return f"#{it.id} exploring: heading to area {best[2]}, {best[0] * 0.0254:.0f} m away", it


@controller("popup")
class Popup:
    """After a body search: wait for TTT's search window, grab it for the model, close it."""

    def step(self, brain, it, ctx) -> Out:
        g = ctx.game
        st = it.state
        if ctx.now - it.started > 1.2:
            brain.finish(it, "failed: no search window came up (aim was off, or someone else is searching)")
            return Out()
        if ctx.now - it.started < 0.35 or ctx.now - st.get("checked", 0.0) < 0.15:
            return Out()
        st["checked"] = ctx.now
        use = brain.get(it.args.get("use") or -1)
        before = use.state.get("frame_before") if use is not None else None
        frame = g.capture.frame(timeout=0.05)
        img = popup_image(frame, before)
        if img is None:
            return Out()
        g.interact.pending_images.append(img)
        st["closed"] = True
        ref = (use.target or {}).get("entity") if use is not None else None
        if ref:
            g.world.note(ref, "searched")     # behaviours don't go back to it
        g.events.add("instinct", "searched the body: the search window is attached (closed it)")
        brain.finish(it, "done: searched; window attached")
        return Out(taps=("scrolllock",))


def popup_image(frame, before=None) -> bytes | None:
    """A sharp crop of the search window if it just opened, else None: the centre of the view
    changed a lot since just before E (the body and the view hold still meanwhile)."""
    import numpy as np

    if before is None or before.size != frame.size:
        return None
    W, H = frame.size
    left, top = W // 2 - POPUP_W // 2, H // 2 - POPUP_H // 2
    rect = (left, top, left + POPUP_W, top + POPUP_H)
    box = frame.crop(rect)
    a = np.asarray(box.convert("L"), np.float32)
    b = np.asarray(before.crop(rect).convert("L"), np.float32)
    if np.abs(a - b).mean() < 20:
        return None
    buf = io.BytesIO()
    box.resize((POPUP_W * 2, POPUP_H * 2)).save(buf, "JPEG", quality=85)
    return buf.getvalue()
