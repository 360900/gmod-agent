"""Top-down debug pictures of a map's nav data, for checking the planner by eye.

The highest walkable floor of each column is drawn shaded by height; walls are dark, the
ledge band orange, crouch-only spots purple, water blue, doors blue, teleports magenta, active
hurt volumes red, ladders green, spawns white. Paths are drawn over it, coloured per action.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import navgrid as NG

PATH_COLORS = [(255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 160, 0), (120, 255, 120), (255, 255, 255),
               (255, 90, 90), (150, 150, 255)]
ACTION_COLORS = {"crouch": (200, 120, 255), "drop": (255, 140, 0), "jump": (0, 255, 0), "ladder": (0, 200, 0),
                 "teleport": (255, 0, 255), "door": (60, 140, 255), "swim": (0, 200, 255)}


def _height_color(t):
    t = np.clip(t, 0, 1)
    stops = np.array([[30, 40, 90], [40, 120, 130], [150, 160, 110], [215, 205, 170], [250, 250, 245]], float)
    x = t * (len(stops) - 1)
    k = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - k)[..., None]
    return stops[k] * (1 - f) + stops[k + 1] * f


def _font(size=13):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


class TopDown:
    def __init__(self, nav, max_px: int = 2000):
        self.nav = nav
        G = nav.G
        self.G = G
        self.scale = max(1, min(4, max_px // max(G.nx, G.ny)))
        img = np.full((G.ny, G.nx, 3), (18, 18, 22), float)
        i, j = G.ij()
        zlo, zhi = (float(G.z.min()), float(G.z.max())) if G.N else (0.0, 1.0)
        col = _height_color((G.z - zlo) / max(zhi - zlo, 1.0))
        f = G.flags[:, None]
        tint = [(NG.F_WALL, None, 0.78), (NG.F_LEDGE, (255, 120, 0), 0.5), (NG.F_CROUCH, (170, 90, 255), 0.5),
                (NG.F_WADE | NG.F_SWIM, (0, 170, 255), 0.6), (NG.F_PAIN, (255, 40, 40), 0.6)]
        for bit, c, w in tint:
            on = (f & bit) != 0
            col = np.where(on, col * w if c is None else col * (1 - w) + np.array(c) * w, col)
        col = np.where((f & NG.F_DOOR) != 0, np.array([40, 110, 255]), col)
        col = np.where((f & NG.F_TELE) != 0, np.array([255, 0, 255]), col)
        img[j, i] = col                    # nodes are sorted by (column, z): the highest one wins
        self.im = Image.fromarray(img[::-1].astype(np.uint8)).resize((G.nx * self.scale, G.ny * self.scale),
                                                                     Image.NEAREST)
        self.dr = ImageDraw.Draw(self.im, "RGBA")
        self._overlays()

    def px(self, p) -> tuple[float, float]:
        p = np.asarray(p, float)
        return ((p[0] - self.G.x0) / NG.CS * self.scale, (self.G.ny - (p[1] - self.G.y0) / NG.CS) * self.scale)

    def _overlays(self) -> None:
        dr, G = self.dr, self.G
        for hv in self.nav.hazards():
            (x0, y1), (x1, y0) = self.px(hv["mins"]), self.px(hv["maxs"])
            dr.rectangle([x0, y0, x1, y1], fill=(255, 0, 0, 70 if hv["lethal"] else 40), outline=(255, 40, 40, 255))
        for lad in self.nav.ladders():
            a, b = self.px(lad["bottom"]), self.px(lad["top"])
            dr.line([a, b], fill=(0, 255, 0, 255), width=2)
            dr.ellipse([a[0] - 3, a[1] - 3, a[0] + 3, a[1] + 3], outline=(0, 255, 0, 255))
        L = G.links
        seen = set()
        for k in np.nonzero(L["kind"] == NG.K_TELE)[0]:
            if int(L["info"][k]) in seen:
                continue
            seen.add(int(L["info"][k]))
            a, b = self.px(self.nav.M.P[L["src"][k]]), self.px(self.nav.M.P[L["dst"][k]])
            dr.line([a, b], fill=(255, 0, 255, 120), width=1)
            dr.ellipse([b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4], outline=(255, 0, 255, 255), width=2)
        for s in self.nav.spawns():
            a = self.px(s)
            dr.ellipse([a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2], fill=(255, 255, 255, 255))

    def path(self, waypoints: list[dict], color=(255, 255, 0), width: int = 2) -> None:
        dr = self.dr
        pts = [self.px(w["p"]) for w in waypoints]
        for k in range(1, len(pts)):
            a = waypoints[k]
            c = ACTION_COLORS.get(a["action"]) or color
            if "from" in a:
                f = self.px(a["from"])
                dr.line([pts[k - 1], f], fill=color + (255,), width=width)
                dr.line([f, pts[k]], fill=c + (255,), width=width)
            else:
                dr.line([pts[k - 1], pts[k]], fill=c + (255,), width=width)
            if a["action"] not in ("walk", "start"):
                p = pts[k]
                dr.rectangle([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], outline=c + (255,), width=1)
        if pts:
            a, b = pts[0], pts[-1]
            dr.ellipse([a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5], outline=color + (255,), width=2)
            dr.rectangle([b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5], outline=color + (255,), width=2)

    def labels(self) -> None:
        font = _font(11)
        for r in self.nav.regions():
            if r["size"] >= 20000:
                p = self.px(r["center"])
                self.dr.text((p[0] + 3, p[1] - 6), r["label"], fill=(255, 255, 255, 200), font=font)

    def legend(self, title: str) -> None:
        lines = [(title, (0, 0, 0)), ("hurt volume", (255, 40, 40)), ("ledge band", (255, 120, 0)),
                 ("crouch only", (170, 90, 255)), ("water", (0, 170, 255)), ("door", (40, 110, 255)),
                 ("teleport", (255, 0, 255)), ("ladder / jump", (0, 255, 0)), ("drop", (255, 140, 0))]
        font = _font(13)
        w = max(self.dr.textlength(t, font=font) for t, _ in lines) + 30
        self.dr.rectangle([4, 4, 4 + w, 12 + 18 * len(lines)], fill=(0, 0, 0, 170))
        for k, (t, c) in enumerate(lines):
            if k:
                self.dr.rectangle([10, 10 + 18 * k, 22, 22 + 18 * k], fill=c)
            self.dr.text((28 if k else 10, 8 + 18 * k), t, fill=(255, 255, 255), font=font)

    def save(self, path) -> None:
        self.im.save(path)


def far_pairs(P: np.ndarray, k: int = 6) -> list[tuple[int, int]]:
    """k pairs of points, farthest apart first, each point used once."""
    D = np.linalg.norm(P[:, None, :2] - P[None, :, :2], axis=2)
    pairs, used = [], set()
    for idx in np.argsort(-D.ravel()):
        a, b = divmod(int(idx), len(P))
        if a == b or a in used or b in used:
            continue
        pairs.append((a, b))
        used.update((a, b))
        if len(pairs) >= k:
            break
    return pairs


def picture(nav, feet, yaw: float, world=None, around: float | None = None, size: int = 900,
            route: list[dict] | None = None) -> bytes:
    """The `map` command's picture for the model: the map from above (north up) with its areas
    labelled, us as an arrow, the players, bodies and places the brain knows, and the route
    being driven. Only active hurt volumes are drawn (what a player can see), never traps that
    are off. `around`: crop to that many units around us."""
    import io
    import math

    td = TopDown(nav, max_px=1800)
    td.labels()
    if route:
        td.path(route)
    dr = td.dr
    font = _font(13)
    if world is not None:
        for e in list(world.entities.values()):
            if e.pos is None:
                continue
            x, y = td.px(e.pos)
            col = {"player": (255, 220, 0), "body": (255, 80, 80)}.get(e.kind, (255, 140, 255))
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col + (255,))
            dr.text((x + 6, y - 7), e.label(), fill=col + (255,), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    x, y = td.px(feet)
    a = math.radians(yaw)           # north up: +y is up on the picture, so the arrow points (cos, -sin)
    tip = (x + 14 * math.cos(a), y - 14 * math.sin(a))
    left = (x + 7 * math.cos(a + 2.5), y - 7 * math.sin(a + 2.5))
    right = (x + 7 * math.cos(a - 2.5), y - 7 * math.sin(a - 2.5))
    dr.polygon([tip, left, right], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
    im = td.im
    if around:
        r = around / NG.CS * td.scale
        im = im.crop((max(0, int(x - r)), max(0, int(y - r)), min(im.width, int(x + r)), min(im.height, int(y + r))))
    k = size / max(im.width, im.height)
    if k < 1:
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.BILINEAR)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=80)
    return buf.getvalue()
