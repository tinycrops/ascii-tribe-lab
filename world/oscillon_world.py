"""world/oscillon_world.py — Oscillons as living inhabitants of the 3-D world.

The user's wish: make the world an honorable place for Ben Laposky's Oscillons to
live. So here they do — placed on the same ground plane as the creatures, walked
among with the very same first-person engine (imported from explore.py, nothing
overwritten). Two things make them feel alive rather than pinned to a wall:

  * depth = resolution — far Oscillons dissolve into faint phosphor ghosts and only
    bloom into full electronic abstractions as you approach (their recognition
    horizon), exactly the lab's cliff, now in service of atmosphere; and
  * a drifting phase — each Oscillon's canvas is regenerated every step, so the
    luminous trace shimmers and breathes as you move past, echoing Laposky's
    kinetic oscilloscope displays and movies.

The agent takes a gallery stroll, visiting each Oscillon (and the resident cat),
recording the full perception trace. Output: an interactive HTML player.

  python3 world/oscillon.py && python3 world/oscillon_world.py
"""
from __future__ import annotations
import json, math, os, shutil, subprocess, sys, html
from pathlib import Path

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import explore as EX
import oscillon as OSC

PLAYER = _HERE / "oscillon_world.html"
TRACE = _HERE / "oscillon_world_trace.json"
FRAMES = _HERE / "oscillon_world_frames"
MP4 = _HERE / "oscillon_world_walk.mp4"
GIF = _HERE / "oscillon_world_walk.gif"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def main():
    cam = EX.E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
    # residents: (Oscillon | "cat", world x, z). Oscillons shimmer; cat anchors it.
    residents = [
        (OSC.CATALOG_BY_NAME["Oscillon I · Lissajous knot"],   -9.0, 17.0),
        (OSC.CATALOG_BY_NAME["Oscillon II · pendulum rose"],    10.0, 24.0),
        ("cat",                                                  0.0, 31.0),
        (OSC.CATALOG_BY_NAME["Oscillon III · modulated weave"], -8.0, 39.0),
        (OSC.CATALOG_BY_NAME["Oscillon V · decaying spiral star"], 11.0, 47.0),
    ]
    cat_canvas = EX.hero_cat()

    def build_things(phase):
        things = []
        for r, x, z in residents:
            if r == "cat":
                things.append(EX.Thing("a cat", cat_canvas, x, z))
            else:
                c = r.to_canvas(cols=88, rows=32, phase=phase, spin=phase * 0.4)
                things.append(EX.Thing(r.name, c, x, z))
        return things

    # waypoints: stroll deeper, pausing to admire each resident
    tour = [(x, z) for _, x, z in residents]
    pose = EX.Pose(0.0, 0.0, 0.0)
    TURN, STEP, ARRIVE, LINGER = math.radians(14), 1.7, 11.0, 3

    frames = []
    wp = 0
    linger = 0
    for step in range(140):
        phase = step * 0.22
        things = build_things(phase)
        text, visible = EX.render_fpv(things, pose, cam)
        recog = EX.recognized(visible)

        done = wp >= len(tour)
        if done:
            action, status = "rest", "the stroll is complete"
        else:
            tx, tz = tour[wp]
            dist = math.hypot(tx - pose.x, tz - pose.z)
            target_label = residents[wp][0] if residents[wp][0] == "cat" else residents[wp][0].name
            nice = "the cat" if target_label == "a cat" else target_label.split("·")[-1].strip()
            if dist <= ARRIVE:
                if linger < LINGER:
                    action, status = "admire", f"admiring {nice}"
                    linger += 1
                else:
                    linger = 0
                    wp += 1
                    action, status = "move-on", "moving on toward the next resident"
            else:
                b = EX.bearing_to(pose, tx, tz)
                if abs(b) > TURN:
                    action = "turn-right" if b > 0 else "turn-left"
                else:
                    action = "forward"
                status = (f"approaching {nice}" if target_label in recog
                          else f"a phosphor ghost ahead — drawing closer to {nice}")

        frames.append({
            "step": step,
            "pose": {"x": round(pose.x, 2), "z": round(pose.z, 2),
                     "yaw_deg": round(math.degrees(pose.yaw) % 360, 1)},
            "fpv": text,
            "minimap": EX.minimap(things, pose, span=56.0),
            "visible": [{"label": (t.label if t.label in recog else "? ghost"),
                         "cols": c, "forward": round(f, 1),
                         "resolved": t.label in recog}
                        for t, r, f, c in sorted(visible, key=lambda r: r[2])],
            "action": action,
            "status": status,
        })
        if action == "rest" and step > 4:
            # hold the closing frame a couple beats then stop
            if sum(1 for fr in frames if fr["action"] == "rest") > 3:
                break

        if action in ("turn-right",):
            pose.yaw += TURN
        elif action == "turn-left":
            pose.yaw -= TURN
        elif action == "forward":
            pose.x += math.sin(pose.yaw) * STEP
            pose.z += math.cos(pose.yaw) * STEP
        elif action == "admire":
            pose.yaw += math.radians(3)        # slow head-turn while admiring

    TRACE.write_text(json.dumps({"frames": frames}))
    build_player(frames)
    if "--no-footage" not in sys.argv:
        build_footage(frames)
    print(f"steps={len(frames)}")
    for f in (frames[0], frames[len(frames) // 2], frames[-1]):
        print(f"\n── step {f['step']}  {f['action']}  | {f['status']}")
        print(f["fpv"])
    print(f"\nwrote {PLAYER.relative_to(_HERE.parent)}")


def build_footage(frames):
    """Phosphor-green walkthrough video (FPV bloom + cyan minimap + status)."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    CW, CH, MW, MH, PAD = 8, 13, 9, 14, 18
    fpv_rows = max(len(f["fpv"].split("\n")) for f in frames)
    fpv_cols = max(max(len(l) for l in f["fpv"].split("\n")) for f in frames)
    map_cols = max(len(l) for l in frames[0]["minimap"].split("\n"))
    W = PAD + fpv_cols * CW + 36 + map_cols * MW + 40
    H = 44 + fpv_rows * CH + 50
    big = ImageFont.truetype(FONT_PATH, 18)
    mono = ImageFont.truetype(FONT_PATH, 11)
    mmap = ImageFont.truetype(FONT_PATH, 12)
    small = ImageFont.truetype(FONT_PATH, 13)
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir()
    seq = list(frames) + [frames[-1]] * 6
    for i, f in enumerate(seq):
        img = Image.new("RGB", (W, H), (4, 5, 9))
        # bloom layer for the FPV
        glow = Image.new("RGB", (W, H), (0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for r, ln in enumerate(f["fpv"].split("\n")):
            gd.text((PAD, 44 + r * CH), ln, font=mono, fill=(40, 200, 110))
        glow = glow.filter(ImageFilter.GaussianBlur(2.0))
        img = Image.composite(Image.new("RGB", (W, H), (110, 250, 165)), img,
                              glow.convert("L").point(lambda v: min(255, int(v * 1.5))))
        d = ImageDraw.Draw(img)
        d.text((PAD, 12), "OSCILLON WORLD — a stroll among living oscillograms",
               font=big, fill=(150, 235, 165))
        for r, ln in enumerate(f["fpv"].split("\n")):           # crisp pass
            d.text((PAD, 44 + r * CH), ln, font=mono, fill=(190, 255, 205))
        mx = PAD + fpv_cols * CW + 30
        for r, ln in enumerate(f["minimap"].split("\n")):
            d.text((mx, 44 + r * MH), ln, font=mmap, fill=(120, 205, 255))
        iy = 44 + (len(f["minimap"].split("\n")) + 1) * MH
        d.text((mx, iy), f"step {f['step']:>3}   {f['action']}", font=small, fill=(245, 196, 80))
        d.text((PAD, H - 28), f["status"], font=big, fill=(143, 230, 255))
        img.save(FRAMES / f"f{i:04d}.png")
    fps = 7
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", "-crf", "20", str(MP4)], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(FRAMES / "f%04d.png"),
                    "-vf", "scale=iw*0.66:-1:flags=lanczos", str(GIF)], check=True, capture_output=True)
    print(f"wrote {MP4.relative_to(_HERE.parent)}  ({MP4.stat().st_size//1024} KB)")
    print(f"wrote {GIF.relative_to(_HERE.parent)}  ({GIF.stat().st_size//1024} KB)")


def build_player(frames):
    blob = json.dumps(frames)
    page = """<!doctype html><html><head><meta charset=utf-8>
<title>Oscillon world — a stroll among living oscillograms</title><style>
 body{background:#05060a;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:22px}
 h1{font-size:18px;margin:0 0 2px;color:#bfe9c6} .sub{color:#7d828c;max-width:880px;margin-bottom:14px;line-height:1.6}
 code{color:#f5c451}
 .wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
 .fpv{background:#000;border:1px solid #16203a;border-radius:8px;padding:12px}
 pre{margin:0;white-space:pre;font-size:10px;line-height:1.02;color:#79f0a6;text-shadow:0 0 4px #2ad17a77}
 .side{width:360px} .map pre{color:#7fd0ff;font-size:11px;text-shadow:none}
 .panel{background:#0a0d12;border:1px solid #16203a;border-radius:8px;padding:11px;margin-bottom:12px}
 .k{color:#7d828c} .v{color:#e7ecf3} .act{color:#f5c451;font-weight:bold}
 .badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin:2px 4px 2px 0}
 .res{background:#16361f;color:#7fe6a0} .ghost{background:#2a1f33;color:#c79be6}
 .controls{margin:12px 0} input[type=range]{width:560px;vertical-align:middle}
 button{background:#101626;color:#cdd2da;border:1px solid #243049;border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
 .status{color:#8fe6ff;min-height:18px}
</style></head><body>
<h1>Oscillon world — a stroll among living oscillograms</h1>
<div class=sub>Ben Laposky's Oscillons living as inhabitants of the ASCII world, walked with the same first-person engine
as the creatures. <code>depth = resolution</code>: distant Oscillons are faint phosphor <b>ghosts</b> that only bloom
into full electronic abstractions up close, and a drifting phase makes each one shimmer as you pass — his kinetic
oscilloscope, embodied. <code>@</code> = you, <code>*</code> = heading; <code>O</code> = Oscillon, <code>C</code> = the
resident cat. Scrub or play.</div>
<div class=controls>
 <button id=play>▶ play</button>
 <input type=range id=slide min=0 value=0>
 <span class=k>frame </span><span class=v id=fnum>0</span>
</div>
<div class=wrap>
 <div class=fpv><pre id=fpv></pre></div>
 <div class=side>
  <div class=panel><div class=k>minimap (top-down)</div><pre id=map class=map></pre></div>
  <div class=panel>
   <div><span class=k>action </span><span class=act id=action></span></div>
   <div class=status id=status></div>
   <div><span class=k>pose </span><span class=v id=pose></span></div>
   <div style="margin-top:7px" class=k>in view:</div>
   <div id=vis></div>
  </div>
 </div>
</div>
<script>
const F=__BLOB__;const $=i=>document.getElementById(i);
function show(i){const f=F[i];
 $('fpv').textContent=f.fpv;$('map').textContent=f.minimap;
 $('action').textContent=f.action;$('status').textContent=f.status;
 $('pose').textContent='x='+f.pose.x+'  z='+f.pose.z+'  yaw='+f.pose.yaw_deg+'°';
 $('fnum').textContent=i;$('slide').value=i;
 $('vis').innerHTML=f.visible.map(v=>'<span class="badge '+(v.resolved?'res':'ghost')+'">'+
   v.label+' · '+v.cols+'c · '+v.forward+'z</span>').join('');}
$('slide').max=F.length-1;$('slide').oninput=e=>show(+e.target.value);
let t=null;$('play').onclick=()=>{if(t){clearInterval(t);t=null;$('play').textContent='▶ play';return;}
 $('play').textContent='⏸ pause';let i=+$('slide').value;if(i>=F.length-1)i=0;
 t=setInterval(()=>{if(i>=F.length-1){clearInterval(t);t=null;$('play').textContent='▶ play';return;}show(i++);},180);};
show(0);
</script></body></html>"""
    PLAYER.write_text(page.replace("__BLOB__", blob))


if __name__ == "__main__":
    main()
