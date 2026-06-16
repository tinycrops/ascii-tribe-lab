"""world/walk.py — drive an ASCII avatar through depth and emit a playable page.

This is the first embodiment demo: an entity (its avatar = a hand-drawn apehex
ASCII drawing) walks toward the camera in the pseudo-3D stage. As it nears,
depth buys resolution and the creature condenses out of a few far dots into a
legible animal. Every frame is tagged with the measured recognition band
(world/perception.py): is this view ALIVE (both perceivers agree), UNCANNY
(Gemini reads the creature, the brain does not), or DISSOLVED (neither)?

Output: a single self-contained HTML file with a JS frame player. No build deps.

  python3 world/walk.py --subject cat  --out world/walk_cat.html
  python3 world/walk.py --subject elephant --out world/walk_elephant.html
"""
from __future__ import annotations
import argparse, json, math, sys, os
from pathlib import Path
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                      # allow flat `import engine`
import engine as E                             # noqa: E402
from perception import Perceiver               # noqa: E402

# subject → source ASCII-drawing image (the avatar) used by the engine.
AVATAR = {
    "cat": "tribe/hand_cat.png",
    "elephant": "elephant/tribe/ascii_elephant.png",
}


def walk_path(n: int, z_far: float, z_near: float):
    """Approach curve: ease in toward the camera, with a gentle lateral sway so
    the figure reads as moving, not just scaling. Returns list of (x, z)."""
    out = []
    for i in range(n):
        u = i / (n - 1)
        # ease-out in depth so the near frames (where detail matters) linger
        z = z_far + (z_near - z_far) * (1 - (1 - u) ** 2)
        x = 2.2 * math.sin(u * math.pi * 2)        # sway left↔right↔center
        out.append((x, z))
    return out


def render_walk(subject: str, n: int = 56):
    img = Image.open(AVATAR[subject])
    # Stage wide/tall enough that a near, high-detail avatar (the cols the brain
    # needs to read it as "alive") still fits. Depth spans cols ~9 (far dot) to
    # ~180 (looming close-up) so the walk crosses the measured recognition bands.
    cam = E.Camera(w=168, h=78, focal=26, horizon=0.30, detail=560)
    per = Perceiver(subject)
    frames = []
    for x, z in walk_path(n, z_far=62, z_near=2.7):
        ent = E.Entity(subject, img, x=x, z=z)
        cols = cam.cols_at(z)
        txt = E.render(cam, [ent])
        r = per.at(cols)
        frames.append({
            "ascii": txt,
            "z": round(z, 2), "cols": cols,
            "tribe": round(r.tribe, 3), "gemini": round(r.gemini, 3),
            "band": r.band,
        })
    return cam, frames


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>embody · {subject} walk</title>
<style>
 :root{{--alive:#3ddc84;--uncanny:#f0a330;--dissolved:#e0524d;--bg:#0c0d10;--fg:#cdd2da;}}
 body{{background:var(--bg);color:var(--fg);font:13px/1.0 ui-monospace,Menlo,Consolas,monospace;margin:0;padding:24px;}}
 h1{{font-size:15px;font-weight:600;margin:0 0 2px;letter-spacing:.3px}}
 .sub{{color:#7d828c;font-size:12px;margin-bottom:16px;max-width:760px;line-height:1.45}}
 #stage{{white-space:pre;line-height:1.0;font-size:11px;background:#000;padding:14px;border-radius:6px;
        border:2px solid var(--band);box-shadow:0 0 24px -8px var(--band);min-height:430px}}
 .row{{display:flex;gap:22px;align-items:center;margin:14px 0 6px;flex-wrap:wrap}}
 button{{background:#1b1d22;color:var(--fg);border:1px solid #2c2f37;border-radius:5px;padding:6px 12px;
        font:inherit;cursor:pointer}}
 button:hover{{border-color:#454a55}}
 input[type=range]{{width:340px}}
 .pill{{padding:2px 9px;border-radius:10px;font-weight:600;color:#000;background:var(--band)}}
 .stat{{color:#9aa0aa}} .stat b{{color:var(--fg);font-weight:600}}
 .legend{{font-size:11px;color:#7d828c;margin-top:10px}}
 .legend span{{display:inline-block;margin-right:14px}}
 .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}}
 #strip{{display:flex;height:10px;border-radius:3px;overflow:hidden;margin:8px 0 2px;width:560px}}
 #strip div{{flex:1}} #strip .cur{{outline:2px solid #fff;outline-offset:-2px;z-index:2}}
</style></head><body>
<h1>embody · {subject} approaches</h1>
<div class="sub">{blurb}</div>
<div id="stage"></div>
<div class="row">
 <button id="play">⏸ pause</button>
 <button id="prev">◀</button><button id="next">▶</button>
 <input type="range" id="seek" min="0" max="{last}" value="0">
 <span class="pill" id="band">—</span>
</div>
<div class="row stat">
 <span>z&nbsp;<b id="z">—</b></span>
 <span>cols&nbsp;<b id="cols">—</b></span>
 <span>TRIBE animate&nbsp;<b id="tribe">—</b></span>
 <span>Gemini margin&nbsp;<b id="gem">—</b></span>
</div>
<div id="strip"></div>
<div class="legend">
 <span><i class="dot" style="background:var(--alive)"></i>alive — brain & embedder agree</span>
 <span><i class="dot" style="background:var(--uncanny)"></i>uncanny — Gemini sees it, TRIBE doesn't</span>
 <span><i class="dot" style="background:var(--dissolved)"></i>dissolved — neither</span>
</div>
<script>
const F = {frames};
const COL = {{alive:'#3ddc84',uncanny:'#f0a330',dissolved:'#e0524d'}};
const stage=document.getElementById('stage'), seek=document.getElementById('seek');
let i=0, playing=true;
const strip=document.getElementById('strip');
F.forEach((f,k)=>{{const d=document.createElement('div');d.style.background=COL[f.band];d.dataset.k=k;strip.appendChild(d);}});
function show(k){{
  i=(k+F.length)%F.length; const f=F[i];
  stage.textContent=f.ascii;
  document.documentElement.style.setProperty('--band',COL[f.band]);
  document.getElementById('band').textContent=f.band;
  document.getElementById('z').textContent=f.z;
  document.getElementById('cols').textContent=f.cols;
  document.getElementById('tribe').textContent=(f.tribe>=0?'+':'')+f.tribe;
  document.getElementById('gem').textContent=(f.gemini>=0?'+':'')+f.gemini;
  seek.value=i;
  [...strip.children].forEach((d,k2)=>d.className=(k2==i)?'cur':'');
}}
document.getElementById('play').onclick=function(){{playing=!playing;this.textContent=playing?'⏸ pause':'▶ play';}};
document.getElementById('next').onclick=()=>{{playing=false;document.getElementById('play').textContent='▶ play';show(i+1);}};
document.getElementById('prev').onclick=()=>{{playing=false;document.getElementById('play').textContent='▶ play';show(i-1);}};
seek.oninput=()=>{{playing=false;document.getElementById('play').textContent='▶ play';show(+seek.value);}};
strip.onclick=e=>{{if(e.target.dataset.k){{playing=false;document.getElementById('play').textContent='▶ play';show(+e.target.dataset.k);}}}};
show(0);
setInterval(()=>{{if(playing)show(i+1);}},110);
</script></body></html>"""


def build_html(subject: str, frames: list[dict], out: Path):
    bands = {b: sum(1 for f in frames if f["band"] == b) for b in ("alive", "uncanny", "dissolved")}
    blurb = (f"The avatar is a hand-drawn apehex ASCII {subject}. It walks from far "
             f"(few columns, near the horizon) to near (detail condenses in). Each frame "
             f"is tagged with the recognition band measured today — TRIBEv2's animate "
             f"signal and Gemini Embedding 2's subject-margin, interpolated over the same "
             f"resolution ladder. Of {len(frames)} frames: "
             f"{bands['alive']} alive, {bands['uncanny']} uncanny, {bands['dissolved']} dissolved. "
             f"Depth is resolution; the recognition horizon is real, not invented.")
    html = PAGE.format(subject=subject, blurb=blurb, frames=json.dumps(frames),
                       last=len(frames) - 1)
    out.write_text(html)
    return bands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="cat", choices=list(AVATAR))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=56)
    a = ap.parse_args()
    out = a.out or Path(f"world/walk_{a.subject}.html")
    cam, frames = render_walk(a.subject, n=a.frames)
    bands = build_html(a.subject, frames, out)
    print(f"wrote {out}  ({len(frames)} frames)  bands={bands}")


if __name__ == "__main__":
    main()
