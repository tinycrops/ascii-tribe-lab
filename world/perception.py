"""world/perception.py — the world's recognition horizon, read from real data.

We do not invent a cliff. We replay the one we measured. For each subject the
lab ran two perceivers over a resolution ladder (the same cols our engine uses
for depth) and recorded, per resolution:

  tribe  — TRIBEv2 animate/face-region signal (FFA functional group). Positive =
           the naturalistic-video brain reads "an animate thing is here."
  gemini — Gemini Embedding 2 img_margin = sim(view, subject_photo) −
           sim(view, control_photo). Positive = reads as the subject, not the
           control.

Source of truth: <run>/ladder_results.json (ffa) and <run>/gemini_results.json
(img_margin), pulled 2026-06-13. A subject's avatar at depth z gets cols =
Camera.cols_at(z); we interpolate both signals at that cols. That makes the
world a literal playback of measured perception across distance.

The finding the world dramatises: there is a depth band where Gemini still reads
the creature but TRIBE has lost it (or inverted) — a naturalistic brain and a
web-scale semantic embedder disagree about whether the ASCII drawing is alive.
"""
from __future__ import annotations
from dataclasses import dataclass
from bisect import bisect_left

# Measured ladder points: cols → (tribe_ffa, gemini_img_margin).
# Plus `photo` = the real photograph baseline (tribe_ffa, gemini_img_margin),
# used to set a per-subject "this reads as the real thing" threshold.
LADDER = {
    "cat": {
        "photo": (0.152, 0.398),
        500: (0.158, 0.166),
        200: (0.083, 0.115),
        100: (0.004, 0.068),
        50:  (0.068, 0.071),
        23:  (0.053, 0.083),
    },
    "elephant": {
        "photo": (0.055, 0.396),
        500: (0.030, 0.195),
        200: (0.140, 0.127),
        100: (0.118, 0.118),
        50:  (0.068, 0.068),   # gem from elephant run
        23:  (0.186, 0.056),
    },
}


def _interp(points: list[tuple[float, float]], x: float) -> float:
    """Piecewise-linear interpolation in log(cols). points sorted by cols asc."""
    import math
    xs = [math.log(c) for c, _ in points]
    ys = [v for _, v in points]
    lx = math.log(max(x, 1e-3))
    if lx <= xs[0]:
        return ys[0]
    if lx >= xs[-1]:
        return ys[-1]
    i = bisect_left(xs, lx)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    t = (lx - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


@dataclass
class Read:
    cols: int
    tribe: float       # interpolated TRIBE animate-signal
    gemini: float      # interpolated Gemini subject-margin
    tribe_ok: bool     # brain reads it as animate
    gemini_ok: bool    # embedder reads it as the subject

    @property
    def band(self) -> str:
        if self.tribe_ok and self.gemini_ok:
            return "alive"           # both perceivers agree it is the creature
        if self.gemini_ok:
            return "uncanny"         # semantic yes, brain no — the disagreement
        return "dissolved"           # neither reads it


class Perceiver:
    """Replays measured recognition for one subject across depth/cols."""

    def __init__(self, subject: str):
        if subject not in LADDER:
            raise KeyError(f"no measured ladder for {subject!r}; have {list(LADDER)}")
        tbl = LADDER[subject]
        self.subject = subject
        self.photo = tbl["photo"]
        pts = sorted((c, v) for c, v in tbl.items() if isinstance(c, int))
        self._tribe = [(c, v[0]) for c, v in pts]
        self._gem = [(c, v[1]) for c, v in pts]
        # thresholds: TRIBE must clear half the photo's animate-signal;
        # Gemini must stay positive (reads subject over control at all).
        self.tribe_thresh = self.photo[0] * 0.5
        self.gem_thresh = 0.0

    def at(self, cols: int) -> Read:
        t = _interp(self._tribe, cols)
        g = _interp(self._gem, cols)
        return Read(cols=cols, tribe=t, gemini=g,
                    tribe_ok=t >= self.tribe_thresh, gemini_ok=g > self.gem_thresh)


if __name__ == "__main__":
    for sub in LADDER:
        p = Perceiver(sub)
        print(f"== {sub} (tribe_thresh={p.tribe_thresh:.3f}) ==")
        for cols in (500, 300, 150, 100, 60, 30, 15):
            r = p.at(cols)
            print(f"  cols {cols:4}  tribe {r.tribe:+.3f}  gem {r.gemini:+.3f}  → {r.band}")
