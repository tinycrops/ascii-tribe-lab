"""world/engine.py — a pseudo-3D ASCII stage.

Building block 1 of an embodied ASCII system. The premise that ties this to the
lab's prior results: **depth is resolution**. The resolution ladder we studied
(cols 500→23) is exactly what happens to a creature as it walks away from a
camera — far away it occupies few character columns, up close it occupies many.
So an entity's avatar is its hand-drawn ASCII source image, re-rasterised at a
column count set by its distance. Walk toward the camera and detail grows in;
walk away and it dissolves at the same cliff we measured in brain/embedding
space.

Everything here is pure and inspectable. No frame is drawn we can't print.

Coordinate model (deliberately minimal "pseudo-3D"):
  - Camera sits at the origin looking down +z. z>0 is depth (distance).
  - World x is left/right. The ground plane is at the bottom of the screen.
  - Projection is pinhole: apparent size ∝ 1/z, lateral offset ∝ x/z, and the
    ground-contact row rises toward a horizon line as z grows. That is the whole
    illusion — scale + vertical placement against a horizon read as depth.
"""
from __future__ import annotations
from dataclasses import dataclass
from PIL import Image
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transforms as T

# A denser ramp than transforms.RAMP: the source drawings are light-glyphs on a
# near-black field, so a short bright ramp keeps the figure and lets the dark
# background fall to ' ' (transparent) on its own.
SPRITE_RAMP = " .:oO8@"


# ── sprite: an ASCII drawing at a chosen detail level ────────────────────────
def sprite(img: Image.Image, cols: int, ramp: str = SPRITE_RAMP) -> list[str]:
    """Rasterise a source image to an ASCII sprite of width `cols`, trimmed to
    its non-blank bounding box. Blank (' ') cells are transparent when blitted.
    """
    text = T.image_to_ascii(img, cols=max(1, cols), ramp=ramp)
    return _trim(text.split("\n"))


def _trim(lines: list[str]) -> list[str]:
    """Drop fully-blank border rows/cols so the sprite's box hugs the ink."""
    def blank(s: str) -> bool:
        return s.strip("") .strip() == ""
    # rows
    top = 0
    while top < len(lines) and lines[top].strip() == "":
        top += 1
    bot = len(lines)
    while bot > top and lines[bot - 1].strip() == "":
        bot -= 1
    rows = lines[top:bot] or [""]
    # cols
    width = max(len(r) for r in rows)
    rows = [r.ljust(width) for r in rows]
    left = 0
    while left < width and all(r[left] == " " for r in rows):
        left += 1
    right = width
    while right > left and all(r[right - 1] == " " for r in rows):
        right -= 1
    return [r[left:right] for r in rows] or [""]


# ── camera / projection ──────────────────────────────────────────────────────
@dataclass
class Camera:
    w: int = 96            # screen width  in characters
    h: int = 40            # screen height in rows
    focal: int = 30        # bigger = stronger perspective / less falloff
    horizon: float = 0.42  # fraction of screen height where z→∞ vanishes
    detail: float = 900.0  # cols-per-unit-z numerator: sprite cols = detail / z

    def cols_at(self, z: float) -> int:
        """Character columns the avatar gets at depth z (its detail level)."""
        return max(1, round(self.detail / max(z, 1e-3)))

    def project(self, x: float, z: float):
        """Map a ground-standing entity at world (x, z) to screen placement.

        Returns (center_col, feet_row, cols) where cols is the avatar detail.
        Nearer (small z): big, low on screen, off-center scales with x.
        Farther (big z): small, near the horizon, lateral offset compresses.
        """
        cols = self.cols_at(z)
        center_col = self.w / 2 + self.focal * x / max(z, 1e-3)
        horizon_row = self.h * self.horizon
        feet_row = horizon_row + (self.h - horizon_row) * (self.focal / (self.focal + z))
        return center_col, feet_row, cols


# ── framebuffer ──────────────────────────────────────────────────────────────
class Frame:
    def __init__(self, w: int, h: int, fill: str = " "):
        self.w, self.h = w, h
        self.grid = [[fill] * w for _ in range(h)]

    def blit(self, spr: list[str], center_col: float, feet_row: float):
        """Stamp a sprite so its horizontal center is center_col and its BOTTOM
        row sits on feet_row (ground contact). Transparent on ' '. Clipped."""
        sh = len(spr)
        sw = max((len(r) for r in spr), default=0)
        top = int(round(feet_row)) - sh
        left = int(round(center_col - sw / 2))
        for r, row in enumerate(spr):
            yy = top + r
            if not (0 <= yy < self.h):
                continue
            for c, ch in enumerate(row):
                if ch == " ":
                    continue
                xx = left + c
                if 0 <= xx < self.w:
                    self.grid[yy][xx] = ch

    def hline(self, row: int, ch: str = "·"):
        if 0 <= row < self.h:
            self.grid[row] = [ch] * self.w

    def text(self) -> str:
        return "\n".join("".join(r) for r in self.grid)


# ── entity ───────────────────────────────────────────────────────────────────
@dataclass
class Entity:
    name: str
    img: Image.Image
    x: float = 0.0
    z: float = 8.0

    def sprite_for(self, cam: Camera) -> list[str]:
        cols = cam.cols_at(self.z)
        if hasattr(self.img, "at_sprite"):     # a world.canvas.Canvas (grid-native)
            return self.img.at_sprite(cols)
        return sprite(self.img, cols)          # a PIL image (pixel rasterise)


def render(cam: Camera, entities: list[Entity], ground: bool = True) -> str:
    """Compose one frame. Painter's algorithm: far entities first (occluded by
    near ones). The ground is a horizon rule the eye reads depth against."""
    fr = Frame(cam.w, cam.h)
    if ground:
        fr.hline(int(round(cam.h * cam.horizon)), "·")
    for e in sorted(entities, key=lambda e: -e.z):   # far→near
        cc, feet, _ = cam.project(e.x, e.z)
        fr.blit(e.sprite_for(cam), cc, feet)
    return fr.text()
