"""Multi-step things the model asks for in one command, done locally.

Each of these used to take the model several turns of over a second, and the chain broke often
(about 100 body-related actions led to 3 searches): walk there, look at it, press E, read the
popup, close it. Now one command runs the whole chain here and reports how it went:

- `id x y`: walk to the body at that pixel, look at it (crouching if it lies far below the
  eyes), search it with E, grab a sharp image of the search popup for the model, close it.
- `use x y`: walk to a door, button or health station and press E on it.
- `follow x y`: keep near a player: the tracker keeps the view on them, the navigator follows
  their feet on the map.
- `cover`: get out of the last attacker's sight, the shortest way the map knows.
- `explore`: go to the nearest part of the map we haven't been in lately.

They all need the exact position and the map (pose.py, maps.py); without them the command says
so. Only what the player sees is used: pixels on screen, the map's visible geometry, sounds.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time

from .executive import Ch, Prio

log = logging.getLogger(__name__)

USE_REACH = 70.0         # +use reaches ~80 u from the eye; stand a little closer
SEARCH_REACH = 50.0      # bodies: 84 u from the eye along the crosshair (floor within ~54 u)
POPUP_W, POPUP_H = 425, 260          # TTT's body search window, fixed pixels, centred
CLOSE_X, CLOSE_Y = 359, 235          # its Close button, relative to the window


def heading(a, b) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class Interactions:
    def __init__(self, game):
        self.game = game
        self.job: threading.Thread | None = None
        self.cancel = threading.Event()
        self.pending_images: list[bytes] = []   # handed to the model with its next result
        self.visited: dict = {}                 # region label -> last time we were there
        self.attacker: tuple[float, float, float] | None = None   # last known attacker eye
        self.attacker_t = 0.0

    # status -----------------------------------------------------------------------------------
    def busy(self) -> bool:
        return self.job is not None and self.job.is_alive()

    def stop(self) -> None:
        self.cancel.set()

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

    # where a pixel of the model's image is in the world -------------------------------------
    def world_point(self, x: float, y: float, on_person: bool = False):
        """(feet point, eye point it was seen from) for pixel (x, y) of the model's last image.
        On a person the ray goes through them (players aren't in the map), so their feet are
        found from the bottom of their detected box instead."""
        g = self.game
        pose, proj, nav = g.model_pose, g.model_proj, g.maps.nav if g.maps else None
        if pose is None or proj is None or nav is None:
            return None
        W, H = g.capture.width or 2560, g.capture.height or 1440
        fx, fy = x * W / proj.width, y * H / proj.height
        if on_person and g.tracker is not None and g.tracker.detector.available and g.model_frame is not None:
            r = H * 0.25
            boxes = g.tracker.detector.detect(g.model_frame, (max(0, fx - r), max(0, fy - 2 * r),
                                                              min(W, fx + r), min(H, fy + 2 * r)))
            inside = [b for b in boxes if b[0] <= fx <= b[2] and b[1] - 10 <= fy <= b[3]]
            if inside:
                b = max(inside, key=lambda b: b[4])
                fx, fy = (b[0] + b[2]) / 2, b[3] - 2
        goal = nav.goal_from_pixel(fx, fy, pose.eye, pose.yaw, pose.pitch, W, H, g.fov)
        return None if goal is None else (tuple(float(v) for v in goal), pose.eye)

    # commands -----------------------------------------------------------------------------------
    def start(self, kind: str, *args) -> str:
        if self.busy():
            self.stop()
            self.job.join(0.5)
        self.cancel.clear()
        fn = {"id": self._id, "use": self._use}[kind]
        self.job = threading.Thread(target=self._run, args=(kind, fn, args), daemon=True, name=f"do-{kind}")
        self.job.start()
        return kind

    def _run(self, kind, fn, args) -> None:
        try:
            fn(*args)
        except Exception as exc:
            log.exception(kind)
            self.game.events.add("instinct", f"{kind}: failed ({exc})")

    def _walk_to(self, target, arrive: float, timeout: float = 15.0) -> bool:
        """Drive there with the map navigator and wait for the outcome."""
        g = self.game
        pose = g.pose.current(0.6)
        if pose is not None and math.dist(pose.feet[:2], target[:2]) < arrive and abs(pose.feet[2] - target[2]) < 48:
            return True
        gid = g.mapnav.go(target, timeout * 1000, why="interact", arrive=arrive)
        end = time.monotonic() + timeout + 1
        while time.monotonic() < end and not self.cancel.is_set():
            goal = g.mapnav.goal
            if goal is None or goal.id != gid:
                return g.mapnav.last_result.startswith("arrived")
            time.sleep(0.05)
        return False

    def _look_at(self, lease, point, crouch: bool = False) -> None:
        """Turn the view onto a world point (Source pitch is + down; the daemon's is + up)."""
        g = self.game
        pose = g.pose.current(0.6)
        yaw = g.pose.world_yaw()
        if pose is None or yaw is None:
            return
        eye = pose.eye if not crouch else (pose.eye[0], pose.eye[1], pose.feet[2] + 28)
        d = math.dist(eye[:2], point[:2])
        want_yaw = heading(eye, point)
        want_pitch = -math.degrees(math.atan2(point[2] - eye[2], max(1.0, d)))   # + down
        lease.turn(-wrap(want_yaw - yaw), -(want_pitch - g.pose.world_pitch()), 120)

    def _id(self, body_feet, seen_from) -> None:
        g = self.game
        if not self._walk_to(body_feet, SEARCH_REACH - 6):
            g.events.add("instinct", "id: couldn't reach the body (" + (g.mapnav.last_result or "cancelled") + ")")
            return
        lease = g.exe.acquire("id", Prio.INTERACT, Ch.VIEW | Ch.LEGS | Ch.HANDS, ttl=3.0)
        if lease is None:
            g.events.add("instinct", f"id: busy ({g.exe.text()})")
            return
        try:
            lease.stop_legs()
            pose = g.pose.current(0.6)
            crouch = pose is not None and math.dist(pose.feet[:2], body_feet[:2]) > 40
            if crouch:
                lease.press("ctrl", 1500)
                time.sleep(0.25)
            target = (body_feet[0], body_feet[1], body_feet[2] + 8)   # a body lies on the floor
            self._look_at(lease, target, crouch)
            time.sleep(0.15)
            lease.tap("e", 0.08)        # TTT searches on E release
            t = time.monotonic()
            time.sleep(0.45)
            frame = g.capture.frame(after=t + 0.3, timeout=0.5)
            img = self._popup(frame)
            if img is None:
                g.events.add("instinct", "id: pressed E on the body but no search window came up "
                                         "(aim was off, or it was already being searched); look and try again")
                return
            self.pending_images.append(img)
            self._close_popup(frame)
            g.events.add("instinct", "id: searched the body; the search window is attached (closed it)")
        finally:
            lease.release("id done")

    def _popup(self, frame) -> bytes | None:
        """A sharp crop of the search window, if it's open (a dark framed box in the centre)."""
        import numpy as np

        W, H = frame.size
        left, top = W // 2 - POPUP_W // 2, H // 2 - POPUP_H // 2
        box = frame.crop((left, top, left + POPUP_W, top + POPUP_H))
        a = np.asarray(box.convert("L"), np.float32)
        # the window is a flat panel: low texture over its body compared to the 3D world
        if a[30:200, 10:415].std() > 70 or a.mean() > 200:
            return None
        buf = io.BytesIO()
        box.resize((POPUP_W * 2, POPUP_H * 2)).save(buf, "JPEG", quality=85)
        return buf.getvalue()

    def _close_popup(self, frame) -> None:
        g = self.game
        W, H = frame.size
        fx = (W // 2 - POPUP_W // 2 + CLOSE_X) / W
        fy = (H // 2 - POPUP_H // 2 + CLOSE_Y) / H
        try:
            nx, ny = g.focus.to_desktop(fx, fy)
            g.input.click_at(nx, ny)
        except RuntimeError:
            pass

    def _use(self, point, seen_from) -> None:
        g = self.game
        if not self._walk_to(point, USE_REACH - 10):
            g.events.add("instinct", "use: couldn't get there (" + (g.mapnav.last_result or "cancelled") + ")")
            return
        lease = g.exe.acquire("use", Prio.INTERACT, Ch.VIEW | Ch.LEGS | Ch.HANDS, ttl=2.0)
        if lease is None:
            g.events.add("instinct", f"use: busy ({g.exe.text()})")
            return
        try:
            lease.stop_legs()
            self._look_at(lease, (point[0], point[1], point[2] + 40))
            time.sleep(0.15)
            lease.tap("e", 0.06)
            g.events.add("instinct", "use: pressed E on it; check the next frame")
        finally:
            lease.release("use done")

    # follow, cover, explore -------------------------------------------------------------------------
    def follow(self, x: float, y: float) -> str:
        g = self.game
        hit = self.world_point(x, y, on_person=True)
        if hit is None:
            raise ValueError("can't tell where that is (no exact position or map yet)")
        g._engage([str(x), str(y), "60000"], fire=False)   # the view stays on them

        def where():
            t = g.tracker.target if g.tracker else None
            if t is None or not t.locked or time.monotonic() - t.seen > 1.5:
                return None
            pose = g.pose.current(0.6)
            nav = g.maps.nav if g.maps else None
            if pose is None or nav is None:
                return None
            W, H = g.capture.width or 2560, g.capture.height or 1440
            b = t.box
            yaw = g.pose.world_yaw()
            p = nav.goal_from_pixel((b[0] + b[2]) / 2, b[3] - 2, pose.eye, yaw, g.pose.world_pitch(), W, H, g.fov)
            return None if p is None else tuple(float(v) for v in p)

        g.mapnav.go(hit[0], 60000, why="follow", arrive=110.0, follow=where)
        return "following them: the view stays on them and the legs keep about 3 m behind (stop ends it)"

    def note_attacker(self, eye) -> None:
        self.attacker, self.attacker_t = tuple(eye), time.monotonic()

    def cover(self) -> str:
        g = self.game
        nav = g.maps.nav if g.maps else None
        pose = g.pose.current(0.6)
        if nav is None or pose is None:
            raise ValueError("cover needs the exact position and the map")
        threat = self.attacker if time.monotonic() - self.attacker_t < 20 else None
        if threat is None:
            gs = g.body._last_gunshot
            yaw = g.pose.world_yaw()
            if gs is None or yaw is None or time.monotonic() - gs[0] > 10:
                raise ValueError("no known attacker to hide from")
            b = math.radians(wrap(yaw - gs[1]))   # the sound's bearing is + right
            threat = (pose.eye[0] + math.cos(b) * 800, pose.eye[1] + math.sin(b) * 800, pose.eye[2])
        spot = nav.cover(threat, pose.feet)
        if spot is None:
            raise ValueError("no cover found nearby")
        nav.exposure(threat, ttl=8.0)
        g.mapnav.go(spot, 8000, why="cover", arrive=20.0)
        return f"taking cover {math.dist(pose.feet, spot) * 0.0254:.0f} m away, out of the attacker's sight"

    def explore(self) -> str:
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
        g.mapnav.go(best[1]["center"], 15000, why=f"explore {best[2]}")
        return f"exploring: heading to area {best[2]}, {best[0] * 0.0254:.0f} m away"
