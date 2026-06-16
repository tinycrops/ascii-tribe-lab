"""ascii-tribe-lab — observable transforms on images / ASCII art.

Each function is one named step in the delta-mapping chain. Keep them small,
pure, and inspectable. No black boxes: if you can't read the function, it
doesn't belong here yet.

Vocabulary borrowed from the dataset READMEs so numbers stay comparable:
  density   = 1 - (space chars / total cells)        # how much ink
  diversity = 1 - (dot chars / non-space chars)       # how much *varied* ink
"""
from __future__ import annotations
import numpy as np
from PIL import Image

# dark -> bright luminance ramp. space = darkest, '@' = brightest.
RAMP = " .:-=+*#%@"


def image_to_ascii(img: Image.Image, cols: int | None = None,
                   ramp: str = RAMP, char_aspect: float = 0.5,
                   size: tuple[int, int] | None = None,
                   invert: bool = False,
                   bg_thresh: float | None = None) -> str:
    """Map a photo into ASCII by luminance bucketing. Fully deterministic.

    cols          : output width in characters. None = native full resolution,
                    one glyph per source pixel (max detail fidelity). On screen
                    use a line-height < 1 to undo monospace vertical stretch.
    char_aspect   : glyph width/height (~0.5 for monospace). Only used when
                    downsampling (cols set); ignored at native resolution.
    size          : explicit (cols, rows). Overrides cols/char_aspect — use to
                    land on a target grid (e.g. to match another art's W×H).
    invert        : apehex convention — dark pixels become ink, bright become
                    space. Use for dark-subject-on-light-background photos.
    bg_thresh     : 0..1 brightness above which a pixel is forced to blank
                    space (true figure/ground cut). Only clean when the
                    background is near-uniform bright (e.g. a white surface).
    """
    g = img.convert("L")
    w, h = g.size
    if size is not None:                   # exact grid, e.g. match target art
        cols, rows = size
        g = g.resize((cols, rows), Image.LANCZOS)
    elif cols is None:                     # one char per pixel, no resample
        cols, rows = w, h
    else:
        rows = max(1, int(cols * (h / w) * char_aspect))
        g = g.resize((cols, rows), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float32) / 255.0          # 0..1 brightness
    v = 1.0 - a if invert else a                         # ink driver
    idx = np.clip((v * (len(ramp) - 1)).round().astype(int), 0, len(ramp) - 1)
    chars = np.array(list(ramp))[idx]
    if bg_thresh is not None:                            # cut the background
        chars[a >= bg_thresh] = " "
    return "\n".join("".join(row) for row in chars)


def density(ascii_text: str) -> float:
    lines = ascii_text.split("\n")
    mw = max((len(l) for l in lines), default=1)
    n = len(lines)
    space = sum(l.count(" ") + (mw - len(l)) for l in lines)
    return 1 - space / (mw * n)


def diversity(ascii_text: str) -> float:
    non_space = sum(1 for c in ascii_text if c != " ")
    dots = ascii_text.count(".")
    return 1 - dots / non_space if non_space else 0.0


def metrics(ascii_text: str) -> dict:
    lines = ascii_text.split("\n")
    return {
        "w": max((len(l) for l in lines), default=0),
        "h": len(lines),
        "density": round(density(ascii_text), 3),
        "diversity": round(diversity(ascii_text), 3),
    }


# ── distance between two ASCII artifacts ─────────────────────────────────────
# The drawing uses arbitrary glyphs (/ \ _ ~), not the luminance ramp, so the
# only alphabet-independent thing to compare is ink occupancy: is a cell inked
# or blank. delta = fraction of cells where the two disagree (Hamming on the
# ink mask). Honest and crude — exactly what a baseline should be.

def _bounds(*texts) -> tuple[int, int]:
    w = max((len(l) for t in texts for l in t.split("\n")), default=0)
    h = max((t.count("\n") + 1 for t in texts), default=0)
    return w, h


def _mask(text: str, w: int, h: int) -> list[list[int]]:
    lines = text.split("\n")
    return [[1 if (r < len(lines) and c < len(lines[r]) and lines[r][c] != " ") else 0
             for c in range(w)] for r in range(h)]


def delta(a: str, b: str) -> float:
    """Fraction of cells where ink occupancy differs. 0 = identical footprint."""
    w, h = _bounds(a, b)
    ma, mb = _mask(a, w, h), _mask(b, w, h)
    diff = sum(ma[r][c] != mb[r][c] for r in range(h) for c in range(w))
    return round(diff / (w * h), 3) if w * h else 0.0


def fill(text: str, fillchar: str = "#") -> str:
    """Flood the interior of a line drawing: blank cells not reachable from the
    border become ink. Turns an outline into a solid silhouette — but only where
    the outline is *closed*. Leaks through gaps are themselves an observation.
    """
    lines = text.split("\n")
    h = len(lines)
    w = max((len(l) for l in lines), default=0)
    ink = [[c < len(lines[r]) and lines[r][c] != " " for c in range(w)] for r in range(h)]
    outside = [[False] * w for _ in range(h)]
    stack = [(r, c) for r in range(h) for c in (0, w - 1) if not ink[r][c]]
    stack += [(r, c) for c in range(w) for r in (0, h - 1) if not ink[r][c]]
    for r, c in stack:
        outside[r][c] = True
    while stack:
        r, c = stack.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not ink[nr][nc] and not outside[nr][nc]:
                outside[nr][nc] = True
                stack.append((nr, nc))
    out = []
    for r in range(h):
        row = []
        for c in range(w):
            ch = lines[r][c] if c < len(lines[r]) else " "
            row.append(ch if ch != " " else (" " if outside[r][c] else fillchar))
        out.append("".join(row))
    return "\n".join(out)


def overlay(a: str, b: str) -> str:
    """Visualise agreement: '#' both ink, '-' only a, '+' only b, ' ' both blank."""
    w, h = _bounds(a, b)
    ma, mb = _mask(a, w, h), _mask(b, w, h)
    glyph = {(1, 1): "#", (1, 0): "-", (0, 1): "+", (0, 0): " "}
    return "\n".join("".join(glyph[(ma[r][c], mb[r][c])] for c in range(w))
                     for r in range(h))
