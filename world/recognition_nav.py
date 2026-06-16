"""world/recognition_nav.py — the recognition horizon as a navigation primitive.

One object, two readings (the project's thesis made literal):

  depth z  ──cols_at──▶  resolution  ──Perceiver──▶  recognition band
            (navigation)               (Platonic spectrum measurement)

Because `cols_at(z) = DETAIL/z` (the same depth-is-resolution law as
world/engine.py's Camera), an avatar's distance from the camera sets how many
character columns it gets, which sets whether two measured perceivers (a
naturalistic brain via TRIBE, a web-scale embedder via Gemini) still read it as
its creature. So:

  * moving in z is a 3D navigation action, and
  * each z yields a recognition Read across the measured ladder.

The reward `min(tribe_margin, gem_margin)` ties them together: its sign is the
band (>0 alive), and its ZERO contour is exactly the recognition horizon. An RL
agent maximizing it learns to hold its avatar where it still reads as alive —
embodiment as staying recognizable. Deliberately tiny and pure (depends only on
perception.py, no PIL/renderer), so it ports to the puffer RL box unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception import Perceiver, Read

DETAIL = 900.0                 # cols = DETAIL / z  (mirrors engine.Camera.detail)
Z_NEAR, Z_FAR = 2.2, 12.0      # how close / far the avatar may stand
X_LIM = 4.5                    # lateral bound (navigational; z is the spectrum axis)
STEP = 0.55                    # per-action move (matches the prototype scene step)
ACTIONS = ("approach", "retreat", "left", "right", "hold")


def cols_at(z: float) -> int:
    """Character columns the avatar gets at depth z — its resolution / detail."""
    return max(1, round(DETAIL / max(z, 1e-3)))


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


@dataclass(frozen=True)
class NavState:
    x: float = 0.0
    z: float = 11.0            # start far (creature small / hard to read)


def step(s: NavState, action: str) -> NavState:
    """Apply a navigation action. `approach` shrinks z (avatar nears the camera,
    gains columns); `retreat` grows it. Lateral moves do not change resolution."""
    x, z = s.x, s.z
    if action == "approach":
        z -= STEP
    elif action == "retreat":
        z += STEP
    elif action == "left":
        x -= STEP
    elif action == "right":
        x += STEP
    elif action == "hold":
        pass
    else:
        raise ValueError(f"unknown action: {action!r}")
    return NavState(_clip(x, -X_LIM, X_LIM), _clip(z, Z_NEAR, Z_FAR))


def recognition_at(perc: Perceiver, s: NavState) -> Read:
    """The navigation primitive AND the spectrum measurement: state → Read."""
    return perc.at(cols_at(s.z))


def recognition_reward(perc: Perceiver, read: Read) -> float:
    """Margin to the recognition horizon. >0 ⇔ both perceivers read the creature
    (alive); the zero contour IS the horizon. Used directly as an RL reward."""
    tribe_margin = read.tribe - perc.tribe_thresh
    gem_margin = read.gemini - perc.gem_thresh
    return min(tribe_margin, gem_margin)


def approach_trajectory(subject: str = "cat"):
    """Scripted walk from far to near: returns per-step recognition records.
    Observable proof that navigating in z sweeps the Platonic spectrum and that
    the reward changes sign exactly at the band boundary (the horizon)."""
    perc = Perceiver(subject)
    s = NavState(x=0.0, z=Z_FAR)
    out = []
    for _ in range(40):
        r = recognition_at(perc, s)
        out.append({"z": round(s.z, 2), "cols": r.cols,
                    "tribe": r.tribe, "gemini": r.gemini, "band": r.band,
                    "reward": recognition_reward(perc, r)})
        if s.z <= Z_NEAR:
            break
        s = step(s, "approach")
    return perc, out


# ── observable HTML demo ──────────────────────────────────────────────────────
def write_demo(subject: str = "cat", out_path: str | None = None) -> str:
    import html
    perc, traj = approach_trajectory(subject)
    rmax = max(abs(r["reward"]) for r in traj) or 1.0
    colour = {"alive": "#3ddc84", "uncanny": "#e0b24a", "dissolved": "#c8566a"}
    rows = ""
    crossed = False
    for r in traj:
        frac = abs(r["reward"]) / rmax
        pos = r["reward"] >= 0
        bar = (f"<div class=barwrap><div class='bar {'pos' if pos else 'neg'}' "
               f"style='width:{frac*48:.0f}%'></div></div>")
        mark = ""
        if pos and not crossed:
            mark = " ◀ horizon"; crossed = True
        rows += (f"<tr><td>{r['z']:.2f}</td><td>{r['cols']}</td>"
                 f"<td>{r['tribe']:+.3f}</td><td>{r['gemini']:+.3f}</td>"
                 f"<td style='color:{colour[r['band']]}'>{r['band']}</td>"
                 f"<td class=rw>{r['reward']:+.3f}{mark}</td><td>{bar}</td></tr>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>recognition nav — {html.escape(subject)}</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:30px;max-width:860px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;margin-bottom:18px;max-width:760px;line-height:1.55}}
 table{{border-collapse:collapse;width:100%}} td,th{{padding:5px 9px;border-bottom:1px solid #1b1d22;text-align:right}}
 th{{color:#7d828c;font-weight:600}} td:nth-child(5){{text-align:left}}
 .rw{{font-weight:700}} .barwrap{{width:120px;background:#14161b;border:1px solid #23262e;border-radius:4px;height:13px;position:relative}}
 .bar{{height:100%;border-radius:3px}} .pos{{background:#3ddc84}} .neg{{background:#c8566a}}
 b{{color:#7fd0ff}}
</style></head><body>
<h1>recognition navigation — {html.escape(subject)} crosses its own horizon</h1>
<div class=sub>One scripted <b>approach</b> walk (z {Z_FAR}→{Z_NEAR}). Each row is a navigation state AND a
Platonic-spectrum measurement: depth z sets <b>cols</b>=DETAIL/z, the measured perceivers read a
<b>band</b>, and <b>reward</b>=min(tribe−thr, gemini−thr). The reward's sign IS the band and its
<b>zero-crossing is the recognition horizon</b> — the same point where the avatar tips from uncanny
to alive. That single number is what an RL agent will maximize.</div>
<table><thead><tr><th>z</th><th>cols</th><th>tribe</th><th>gemini</th><th>band</th><th>reward</th><th></th></tr></thead>
<tbody>{rows}</tbody></table>
</body></html>"""
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"recognition_nav.html")
    with open(out_path, "w") as f:
        f.write(page)
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="cat")
    a = ap.parse_args()
    perc, traj = approach_trajectory(a.subject)
    print(f"approach walk · {a.subject} · tribe_thresh {perc.tribe_thresh:.3f}")
    print(f"{'z':>6} {'cols':>5} {'tribe':>7} {'gem':>7}  {'band':<9} {'reward':>8}")
    crossed = False
    for r in traj:
        mark = ""
        if r["reward"] >= 0 and not crossed:
            mark = "  ◀ horizon"; crossed = True
        print(f"{r['z']:6.2f} {r['cols']:5d} {r['tribe']:+7.3f} {r['gemini']:+7.3f}  "
              f"{r['band']:<9} {r['reward']:+8.3f}{mark}")
    p = write_demo(a.subject)
    print(f"wrote {p}")
