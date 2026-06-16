"""world/canvas_walk.py — a 2D CANVAS object navigating the 3D RL world.

Puts the first-class Canvas (world/canvas.py) into the pseudo-3D stage (engine.py)
as an entity, and walks it toward the camera. Unlike walk.py (whose avatar is a
PIL image re-rasterised per depth), here the avatar IS an ASCII grid, resampled
GRID-NATIVELY at each distance: glyphs are kept at native resolution and dissolve
to ink as the object recedes. This is the seam the generator will plug into — a
VQ/MaskGIT model emits a Canvas, and it lives in the world for free.

Each frame is tagged with the measured recognition band (perception.py, replayed
TRIBE+Gemini). Pure: no API, no model — just the canvas in the world.

  python3 world/canvas_walk.py --out world/canvas_walk.html
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import engine as E
import walk as W
from canvas import Canvas
from perception import Perceiver

LAB_TRIBE_CAT = os.path.join(os.path.dirname(_HERE), "tribe", "hand_cat.png")


def render_walk(canvas: Canvas, subject: str = "cat", n: int = 56):
    cam = E.Camera(w=168, h=78, focal=26, horizon=0.30, detail=560)
    per = Perceiver(subject)
    frames = []
    for x, z in W.walk_path(n, z_far=62, z_near=2.7):
        ent = E.Entity(subject, canvas, x=x, z=z)      # the CANVAS is the avatar
        cols = cam.cols_at(z)
        txt = E.render(cam, [ent])
        r = per.at(cols)
        frames.append({"ascii": txt, "z": round(z, 2), "cols": cols,
                       "tribe": round(r.tribe, 3), "gemini": round(r.gemini, 3),
                       "band": r.band})
    return cam, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("world/canvas_walk.html"))
    ap.add_argument("--frames", type=int, default=56)
    a = ap.parse_args()
    # A HIGH-DETAIL canvas (derived from the same source walk_cat uses) so depth
    # scaling stays coherent — a thin corpus grid upsamples into mush.
    from PIL import Image
    canvas = Canvas.from_image(Image.open(LAB_TRIBE_CAT), cols=210)
    print(f"canvas {canvas.w}x{canvas.h} glyphs — walking it through the 3D world")
    cam, frames = render_walk(canvas, "cat", n=a.frames)
    bands = W.build_html("cat · 2D canvas", frames, a.out)
    print(f"wrote {a.out}  ({len(frames)} frames)  bands={bands}")


if __name__ == "__main__":
    main()
