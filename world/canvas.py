"""world/canvas.py — the 2D ASCII CANVAS as a first-class object in the 3D world.

Every result says ASCII is a 2D visual object, not a character stream (cross-modal
grounding: an image of the drawing reaches the concept 92% vs 42% for raw text).
So the generative target — and the thing the RL agent navigates — should be a 2D
canvas, not a flattened sequence. This is that type, and its key operation is the
one the 3D world runs on: viewing the canvas AT A RESOLUTION (depth = resolution).

A Canvas separates the two things the world-model spec keeps apart:
  * spatial structure — the grid (which cell)
  * glyph appearance  — the character in each cell (what it looks like)

`at(cols)` resamples the GRID to width `cols` (the agent's distance), grid-native:
  - when a target cell maps to exactly one source cell, the original glyph is kept
    (appearance preserved at/above native resolution),
  - when several source cells merge (the object recedes), the block's average ink
    is mapped to a ramp glyph (graceful dissolve — the recognition cliff, in grids).

A future VQ/MaskGIT generator emits a Canvas; the engine projects it at depth via
`at_sprite`; coherence (generate/coherence.py) scores `to_image()`. One object,
one pipeline.
"""
from __future__ import annotations
import os, sys
from dataclasses import dataclass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import engine as E                       # _trim, sprite, SPRITE_RAMP

# ink ramp: increasing coverage. Matches engine.SPRITE_RAMP so a canvas built via
# from_image (which uses that ramp) downsamples tonally, not flat.
RAMP = E.SPRITE_RAMP
_INK = {c: i / (len(RAMP) - 1) for i, c in enumerate(RAMP)}


def ink_of(ch: str) -> float:
    if ch == " ":
        return 0.0
    return _INK.get(ch, 0.62)            # unknown glyph: assume fairly inky


def glyph_for(w: float) -> str:
    return RAMP[max(0, min(len(RAMP) - 1, round(w * (len(RAMP) - 1))))]


def _rect(rows: list[str]) -> list[str]:
    rows = rows or [""]
    w = max((len(r) for r in rows), default=0)
    return [r.ljust(w) for r in rows]


def resample(rows: list[str], cols: int) -> list[str]:
    """Grid-native resolution change to width `cols`. Rows scale proportionally
    (uniform cells preserve picture aspect). Identity-preserving at native scale,
    ink-averaged when cells merge."""
    rows = _rect(rows)
    H = len(rows); W = len(rows[0]) if H else 0
    if W == 0:
        return [""]
    ow = max(1, int(cols))
    oh = max(1, round(H * ow / W))
    out = []
    for oy in range(oh):
        sy0 = oy * H // oh; sy1 = max(sy0 + 1, (oy + 1) * H // oh)
        line = []
        for ox in range(ow):
            sx0 = ox * W // ow; sx1 = max(sx0 + 1, (ox + 1) * W // ow)
            if sy1 - sy0 == 1 and sx1 - sx0 == 1:
                line.append(rows[sy0][sx0])              # keep the artist's glyph
            else:
                tot = n = 0
                for y in range(sy0, sy1):
                    r = rows[y]
                    for x in range(sx0, sx1):
                        tot += ink_of(r[x]); n += 1
                line.append(glyph_for(tot / max(n, 1)))  # dissolve by ink
        out.append("".join(line))
    return out


@dataclass
class Canvas:
    """A rectangular 2D grid of glyphs — the first-class ASCII object."""
    rows: list[str]

    @classmethod
    def from_text(cls, text: str) -> "Canvas":
        return cls(_rect(text.split("\n")))

    @classmethod
    def from_image(cls, img, cols: int, ramp: str = E.SPRITE_RAMP) -> "Canvas":
        import transforms as T
        return cls(_rect(T.image_to_ascii(img, cols=max(1, cols), ramp=ramp).split("\n")))

    @property
    def w(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    @property
    def h(self) -> int:
        return len(self.rows)

    def to_text(self) -> str:
        return "\n".join(self.rows)

    def at(self, cols: int) -> "Canvas":
        """The canvas viewed at resolution `cols` (the world's depth operation)."""
        return Canvas(resample(self.rows, cols))

    def at_sprite(self, cols: int) -> list[str]:
        """Trimmed sprite at resolution `cols` — the engine's avatar hook.
        Grid-native (area-average ink → ramp glyph). Coherent as long as the
        canvas's native width >= the cols requested (downsampling); keep source
        detail high (a thin grid scaled UP looks blocky)."""
        return E._trim(resample(self.rows, cols))

    def to_image(self, cell_w: int = 8, cell_h: int = 14, pad: int = 8,
                 fg=(215, 255, 208), bg=(0, 0, 0)):
        """Render to a PNG-able PIL image in the validated green-on-black assembly
        (embed_assembly: best image rendering) for Gemini coherence scoring."""
        from PIL import Image, ImageDraw, ImageFont
        lines = self.rows or [""]
        W = max((len(l) for l in lines), default=1) * cell_w + 2 * pad
        Hh = len(lines) * cell_h + 2 * pad
        img = Image.new("RGB", (max(W, 16), max(Hh, 16)), bg)
        d = ImageDraw.Draw(img)
        try:
            from coherence import FONT
            font = ImageFont.truetype(FONT, 12)
        except Exception:
            font = ImageFont.load_default()
        for i, line in enumerate(lines):
            d.text((pad, pad + i * cell_h), line, fill=fg, font=font)
        return img


if __name__ == "__main__":
    cat = Canvas.from_text(" /\\_/\\\n( o.o )\n > ^ <")
    print(f"native {cat.w}x{cat.h}")
    for cols in (cat.w, 4, 2):
        v = cat.at(cols)
        print(f"\n@cols {cols} ({v.w}x{v.h}):\n{v.to_text()}")
