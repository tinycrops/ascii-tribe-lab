"""world/oscillon_orbit.py — orbit a 3-D Oscillon: the genuine third dimension.

A still oscillogram could be a flat curve. This circles the camera all the way
around the space-curve (azimuth 0→2π) while the phase drifts, so the figure
visibly turns in depth and shimmers — proving it is a 3-D object, and giving
Laposky's kinetic oscilloscope movies an honest ASCII descendant. Writes an
interactive HTML player and an MP4/GIF (green phosphor with bloom).

  python3 world/oscillon.py && python3 world/oscillon_orbit.py
"""
from __future__ import annotations
import json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE))
import oscillon as OSC

FRAMES = _HERE / "oscillon_frames"
MP4 = _HERE / "oscillon_orbit.mp4"
GIF = _HERE / "oscillon_orbit.gif"
PLAYER = _HERE / "oscillon_orbit.html"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

CW, CH = 7, 12
PAD = 18
NFRAMES = 54
COLS, ROWS = 96, 40


def render_frames(osc: OSC.Oscillon):
    scale = OSC.orbit_scale(osc, COLS, ROWS)
    out = []
    for i in range(NFRAMES):
        az = 2 * math.pi * i / NFRAMES
        phase = 2 * math.pi * i / NFRAMES * 0.5        # gentle shimmer
        c = OSC.orbit_frame(osc, az, COLS, ROWS, phase=phase, scale=scale)
        out.append(c.to_text())
    return out


def text_to_png(text: str, title: str, sub: str):
    lines = text.split("\n")
    W = PAD * 2 + COLS * CW
    H = PAD * 2 + 30 + ROWS * CH + 24
    img = Image.new("RGB", (W, H), (4, 5, 9))
    d = ImageDraw.Draw(img)
    mono = ImageFont.truetype(FONT_PATH, 11)
    big = ImageFont.truetype(FONT_PATH, 17)
    small = ImageFont.truetype(FONT_PATH, 12)
    d.text((PAD, 12), title, font=big, fill=(150, 235, 165))
    # phosphor: a blurred glow layer under a crisp layer
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    y0 = PAD + 30
    for i, ln in enumerate(lines):
        gd.text((PAD, y0 + i * CH), ln, font=mono, fill=(40, 200, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(2.4))
    img = Image.composite(Image.new("RGB", (W, H), (120, 255, 170)), img,
                          glow.convert("L").point(lambda v: min(255, int(v * 1.4))))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        d.text((PAD, y0 + i * CH), ln, font=mono, fill=(190, 255, 205))
    d.text((PAD, H - 22), sub, font=small, fill=(120, 205, 255))
    return img


def build_player(frames, osc):
    blob = json.dumps(frames)
    page = """<!doctype html><html><head><meta charset=utf-8>
<title>Oscillon orbit</title><style>
 body{background:#05060a;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:24px}
 h1{font-size:18px;margin:0 0 2px;color:#bfe9c6} .sub{color:#7d828c;max-width:820px;margin-bottom:14px;line-height:1.6}
 code{color:#f5c451}
 pre{margin:0;background:#000;padding:12px;border-radius:8px;border:1px solid #16203a;color:#79f0a6;
     font-size:11px;line-height:1.0;white-space:pre;display:inline-block;text-shadow:0 0 5px #2ad17a99}
 .controls{margin:12px 0}
 input[type=range]{width:520px;vertical-align:middle}
 button{background:#101626;color:#cdd2da;border:1px solid #243049;border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
</style></head><body>
<h1>__NAME__ — orbiting the 3-D space-curve</h1>
<div class=sub>The camera circles the curve (azimuth 0→360°) while the phase drifts, so the Oscillon turns in depth and
shimmers. Nearer arcs project larger and glow brighter — that depth cue is what makes the rotation read as solid,
not a flat spin. Ben Laposky's oscilloscope movies, one dimension richer. <code>__NOTE__</code></div>
<div class=controls>
 <button id=play>▶ play</button>
 <input type=range id=slide min=0 value=0>
 <span style="color:#7d828c"> az </span><span id=az style="color:#e7ecf3">0°</span>
</div>
<pre id=v></pre>
<script>
const F=__BLOB__, N=F.length;
const $=i=>document.getElementById(i);
function show(i){$('v').textContent=F[i];$('az').textContent=Math.round(360*i/N)+'°';$('slide').value=i;}
$('slide').max=N-1;$('slide').oninput=e=>show(+e.target.value);
let t=null;
$('play').onclick=()=>{if(t){clearInterval(t);t=null;$('play').textContent='▶ play';return;}
 $('play').textContent='⏸ pause';let i=+$('slide').value;
 t=setInterval(()=>{i=(i+1)%N;show(i);},90);};
show(0);
</script></body></html>"""
    page = (page.replace("__NAME__", osc.name).replace("__NOTE__", osc.note)
                .replace("__BLOB__", blob))
    PLAYER.write_text(page)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "Oscillon III · modulated weave"
    osc = OSC.CATALOG_BY_NAME.get(name, OSC.CATALOG[2])
    frames = render_frames(osc)
    build_player(frames, osc)

    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir()
    for i, txt in enumerate(frames):
        sub = f"azimuth {round(360 * i / len(frames))}°   ·   phosphor-accumulation ASCII   ·   homage to Ben Laposky"
        text_to_png(txt, osc.name, sub).save(FRAMES / f"f{i:04d}.png")

    fps = 14
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-crf", "20", str(MP4)], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
                    "-vf", "scale=iw*0.7:-1:flags=lanczos", str(GIF)], check=True, capture_output=True)
    print(f"{osc.name}: {len(frames)} frames")
    print(f"wrote {PLAYER.relative_to(_HERE.parent)}")
    print(f"wrote {MP4.relative_to(_HERE.parent)}  ({MP4.stat().st_size//1024} KB)")
    print(f"wrote {GIF.relative_to(_HERE.parent)}  ({GIF.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
