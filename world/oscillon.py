"""world/oscillon.py — Ben Laposky's Oscillons, reborn as 3D ASCII space-curves.

Ben F. Laposky (1914-2000, Cherokee, Iowa) made what are widely called the first
electronic graphics: from ~1950 he fed sine / sawtooth / square / triangle waves
into the X and Y plates of a cathode-ray oscilloscope, layered modulation and
damping (harmonograph and pendulum tracings), and LONG-EXPOSURE PHOTOGRAPHED the
luminous beam. He called them *Oscillons* / *Electronic Abstractions* and numbered
them (Oscillon 3, 45 …). The defining look: one glowing trace on black, brighter
wherever the beam dwells or crosses itself — accumulated light.

Two things make them perfect ancestors for this lab's phosphor-green ASCII:
  1. they ARE luminous line-traces on black — exactly an ASCII ink ramp, and
  2. brightness = how often the trace revisits a spot = a natural glyph gradient.

My spin — the part that is ours, not his — is to lift the figures out of the
oscilloscope's flat screen into THREE dimensions: each axis (x, y, z) is its own
sum of (optionally damped) sinusoids, so an Oscillon is a parametric SPACE-CURVE
you can orbit. Render = accumulate the trace into a grid (overlaps brighten) and
map to the ramp. Drift the phase and it shimmers, the way his kinetic displays and
oscilloscope movies did. They are meant to LIVE in the 3D world as honored
inhabitants — `to_canvas()` yields a world.canvas.Canvas the engine projects at
depth like any creature; `orbit_frames()` shows the genuine 3-D by circling one.

  python3 world/oscillon.py            # print one + write the gallery HTML
"""
from __future__ import annotations
import math, os, sys, html
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from canvas import Canvas

GALLERY = Path(_HERE) / "oscillon_gallery.html"

# phosphor ramp: blank → faint trail → bright crossing. Denser than the sprite
# ramp because the whole point of an oscillogram is its tonal glow.
RAMP = " .:-=+*oO8@#"


# ── the figure ────────────────────────────────────────────────────────────────
# an axis is a sum of waves; each wave = (amplitude, frequency, phase, damping).
Wave = tuple  # (amp, freq, phase, damp)


@dataclass
class Oscillon:
    name: str
    fx: list           # waves summed for the x axis
    fy: list           # ... y
    fz: list           # ... z
    cycles: float = 1.0       # how many 2π periods of t to trace
    samples: int = 7000
    note: str = ""

    def curve(self, phase: float = 0.0, samples: int | None = None):
        """The space-curve as (X, Y, Z) arrays, each normalised to ~[-1, 1]."""
        n = samples or self.samples
        t = np.linspace(0.0, 2 * math.pi * self.cycles, n)

        def axis(waves):
            v = np.zeros_like(t)
            for amp, freq, ph, damp in waves:
                v += amp * np.sin(freq * t + ph + phase) * np.exp(-damp * t)
            return v

        X, Y, Z = axis(self.fx), axis(self.fy), axis(self.fz)
        # centre and scale to the largest extent so framing is uniform
        P = np.stack([X, Y, Z])
        P -= P.mean(axis=1, keepdims=True)
        s = np.abs(P).max()
        if s > 1e-9:
            P /= s
        return P[0], P[1], P[2]

    def to_canvas(self, cols: int = 92, rows: int = 34, phase: float = 0.0,
                  tilt: float = 0.45, spin: float = 0.0) -> Canvas:
        """Billboard view: orthographic projection of the 3-D curve to a phosphor
        canvas. A gentle tilt + spin reveals depth even in the still image; nearer
        points (toward +z after rotation) glow a touch brighter."""
        X, Y, Z = self.curve(phase)
        X, Y, Z = _rot_y(X, Y, Z, spin)
        X, Y, Z = _rot_x(X, Y, Z, tilt)
        depth = (Z - Z.min()) / (np.ptp(Z) + 1e-9)        # 0 far … 1 near
        w = 0.45 + 0.55 * depth                            # depth-cued intensity
        sx, sy = _fit(X, Y, cols, rows)
        return _phosphor(cols, rows, sx, sy, w)


# ── small 3-D helpers ─────────────────────────────────────────────────────────
def _rot_y(X, Y, Z, a):
    c, s = math.cos(a), math.sin(a)
    return X * c + Z * s, Y, -X * s + Z * c


def _rot_x(X, Y, Z, a):
    c, s = math.cos(a), math.sin(a)
    return X, Y * c - Z * s, Y * s + Z * c


def _fit(X, Y, cols, rows, margin=0.06):
    """Map curve x,y into cell coordinates filling the frame with a margin."""
    mx, Mx = X.min(), X.max()
    my, My = Y.min(), Y.max()
    spanx, spany = (Mx - mx) or 1.0, (My - my) or 1.0
    # keep aspect: characters are ~twice as tall as wide, so squash y by 0.5
    scale = min((cols * (1 - 2 * margin)) / spanx,
                (rows * (1 - 2 * margin)) / (spany * 0.5))
    cx = (mx + Mx) / 2
    cy = (my + My) / 2
    sx = cols / 2 + (X - cx) * scale
    sy = rows / 2 - (Y - cy) * scale * 0.5
    return sx, sy


def _phosphor(cols: int, rows: int, sx, sy, weight) -> Canvas:
    """Accumulate trace samples into a grid (bilinear splat), bloom slightly, then
    map to the ramp with a gamma so faint trails read as '.' and crossings as '#'."""
    acc = np.zeros((rows, cols), dtype=np.float64)
    x0 = np.floor(sx).astype(int); y0 = np.floor(sy).astype(int)
    fx = sx - x0; fy = sy - y0
    for dx, dy, wx, wy in ((0, 0, 1 - fx, 1 - fy), (1, 0, fx, 1 - fy),
                           (0, 1, 1 - fx, fy), (1, 1, fx, fy)):
        xi = x0 + dx; yi = y0 + dy
        m = (xi >= 0) & (xi < cols) & (yi >= 0) & (yi < rows)
        np.add.at(acc, (yi[m], xi[m]), (wx * wy * weight)[m])
    # bloom: tiny 3x3 box blur so the glow has body
    k = np.array([[0.05, 0.12, 0.05], [0.12, 1.0, 0.12], [0.05, 0.12, 0.05]])
    acc = _conv3(acc, k)
    if acc.max() > 0:
        g = (acc / acc.max()) ** 0.55                      # gamma lift
    else:
        g = acc
    idx = np.clip((g * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)
    rowsout = ["".join(RAMP[i] for i in r) for r in idx]
    return Canvas(rowsout)


def _conv3(a, k):
    out = np.zeros_like(a)
    R, C = a.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = k[dy + 1, dx + 1]
            if w == 0:
                continue
            ys0, ys1 = max(0, dy), R + min(0, dy)
            xs0, xs1 = max(0, dx), C + min(0, dx)
            yd0, yd1 = max(0, -dy), R + min(0, -dy)
            xd0, xd1 = max(0, -dx), C + min(0, -dx)
            out[yd0:yd1, xd0:xd1] += w * a[ys0:ys1, xs0:xs1]
    return out


# ── the genuine 3-D: orbit the space-curve ───────────────────────────────────
def orbit_frame(osc: Oscillon, az: float, cols: int = 96, rows: int = 40,
                phase: float = 0.0, tilt: float = 0.5, dist: float = 3.2,
                focal: float | None = None, scale: float | None = None) -> Canvas:
    """One perspective frame of `osc` seen from azimuth `az` — the camera circles
    the curve. Nearer arcs project larger AND glow brighter, so the rotation reads
    as solid depth, not a flat spin."""
    X, Y, Z = osc.curve(phase)
    X, Y, Z = _rot_y(X, Y, Z, az)
    X, Y, Z = _rot_x(X, Y, Z, tilt)
    Zc = dist + Z                                           # push in front of camera
    f = focal if focal is not None else cols * 0.9
    sc = scale if scale is not None else 1.0
    px = cols / 2 + f * (X * sc) / Zc
    py = rows / 2 - f * (Y * sc) / Zc * 0.5
    w = (dist / Zc) ** 2                                    # nearer → brighter
    return _phosphor(cols, rows, px, py, w)


def orbit_scale(osc: Oscillon, cols=96, rows=40, tilt=0.5, dist=3.2, focal=None):
    """Fixed scale so the figure fills the frame and does NOT breathe while it
    spins: solve from the widest projected extent over a turn."""
    f = focal if focal is not None else cols * 0.9
    worst = 0.0
    for az in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        X, Y, Z = osc.curve(0.0)
        X, Y, Z = _rot_y(X, Y, Z, az); X, Y, Z = _rot_x(X, Y, Z, tilt)
        Zc = dist + Z
        worst = max(worst, np.abs(f * X / Zc).max() / (cols / 2),
                    np.abs(f * Y / Zc * 0.5).max() / (rows / 2))
    return 0.88 / (worst + 1e-9)


# ── the catalog (homage to Laposky's numbered Oscillons) ─────────────────────
# (amp, freq, phase, damp) per wave. damp>0 = harmonograph/pendulum decay.
PI = math.pi
CATALOG = [
    Oscillon("Oscillon I · Lissajous knot",
             fx=[(1.0, 3, 0.0, 0.0)],
             fy=[(1.0, 2, PI / 2, 0.0)],
             fz=[(1.0, 5, PI / 4, 0.0)],
             cycles=1.0, note="pure sine on each axis, ratio 3:2:5 — a clean closed knot"),
    Oscillon("Oscillon II · pendulum rose",
             fx=[(1.0, 2, 0.0, 0.06), (0.5, 3, PI / 3, 0.05)],
             fy=[(1.0, 3, PI / 2, 0.06), (0.5, 2, 0.0, 0.05)],
             fz=[(0.7, 5, 0.0, 0.07)],
             cycles=3.0, note="damped harmonograph — the trace spirals inward like his pendulum tracings"),
    Oscillon("Oscillon III · modulated weave",
             fx=[(1.0, 4, 0.0, 0.0), (0.35, 9, 0.0, 0.0)],
             fy=[(1.0, 5, PI / 2, 0.0), (0.35, 11, 0.0, 0.0)],
             fz=[(0.8, 7, PI / 6, 0.0)],
             cycles=1.0, note="a carrier with a higher-frequency modulation riding on it"),
    Oscillon("Oscillon IV · standing lattice",
             fx=[(1.0, 5, 0.0, 0.0)],
             fy=[(1.0, 4, 0.0, 0.0)],
             fz=[(1.0, 3, 0.0, 0.0)],
             cycles=1.0, note="5:4:3 in phase — a tight woven lattice, his 'magic line' feel"),
    Oscillon("Oscillon V · decaying spiral star",
             fx=[(1.0, 6, 0.0, 0.04)],
             fy=[(1.0, 6, PI / 2, 0.04)],
             fz=[(1.0, 1, 0.0, 0.02)],
             cycles=4.0, note="a slowly-unwinding spiral drawn out along z"),
]
CATALOG_BY_NAME = {o.name: o for o in CATALOG}


# ── observable output: the gallery ───────────────────────────────────────────
def build_gallery():
    cards = ""
    for osc in CATALOG:
        c = osc.to_canvas(cols=92, rows=34, phase=0.0)
        art = html.escape(c.to_text())
        cards += (f"<div class=card><div class=ct>{html.escape(osc.name)}</div>"
                  f"<pre>{art}</pre>"
                  f"<div class=note>{html.escape(osc.note)}</div></div>")
    page = """<!doctype html><html><head><meta charset=utf-8>
<title>Oscillons — Laposky in 3D ASCII</title><style>
 body{background:#05060a;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:26px;max-width:1180px}
 h1{font-size:19px;margin:0 0 3px;color:#bfe9c6} .sub{color:#7d828c;max-width:880px;margin-bottom:18px;line-height:1.65}
 code{color:#f5c451} a{color:#7fd0ff}
 .cards{display:flex;gap:16px;flex-wrap:wrap}
 .card{background:#0a0d12;border:1px solid #1c2230;border-radius:9px;padding:12px;width:560px;box-shadow:0 0 22px #06140b inset}
 .ct{color:#8fe6ff;font-size:13px;margin-bottom:7px;letter-spacing:.4px}
 pre{margin:0;background:#000;padding:9px;border-radius:5px;color:#79f0a6;font-size:9px;line-height:1.0;white-space:pre;overflow:auto;
     text-shadow:0 0 4px #2ad17a88}
 .note{color:#7d828c;font-size:11.5px;margin-top:7px}
</style></head><body>
<h1>Oscillons — Ben Laposky's electronic abstractions, reborn as 3-D ASCII space-curves</h1>
<div class=sub>Laposky (1914–2000) traced luminous figures on a cathode-ray oscilloscope by combining
sine / sawtooth / square waves with modulation and harmonograph damping, then long-exposure photographed the glowing
beam — the first electronic art. Here each axis (x, y, z) is its own sum of (optionally damped) sinusoids, so every
Oscillon is a parametric <b>space-curve</b>; the trace is accumulated into a grid so crossings glow brighter
(<code> .:-=+*oO8@#</code>), exactly like his long exposures. These are meant to <b>live in the 3-D world</b> as honored
inhabitants — see the orbit footage for the genuine third dimension.</div>
<div class=cards>__CARDS__</div>
</body></html>"""
    GALLERY.write_text(page.replace("__CARDS__", cards))


def main():
    osc = CATALOG[1]
    print(f"=== {osc.name} ===\n{osc.to_canvas(cols=88, rows=32).to_text()}\n")
    build_gallery()
    print(f"wrote {GALLERY.relative_to(Path(_HERE).parent)}  ({len(CATALOG)} oscillons)")


if __name__ == "__main__":
    main()
