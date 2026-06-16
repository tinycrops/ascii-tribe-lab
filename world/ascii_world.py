"""world/ascii_world.py — the unified ASCII world: creatures + Oscillons, one place.

Everything the lab has made, in a single walkable scene, and exported so the very
same world + the agent's very same path can be re-rendered as a cinematic 3-D
flythrough in Blender (ascii_world_blender.py). Three things share the ground here:

  * the resident CAT (the embodied benchmark's goal), high-detail,
  * coarse CREATURE distractors (dog, horse) from the corpus, and
  * Ben Laposky's OSCILLONS as glowing scenery (3-D space-curves billboarded in the
    ASCII view, true neon tubes in the Blender view).

The agent runs the recognition-driven policy (depth = resolution → far things are
ghosts, identity unlocks up close), explores, finds the cat among the glow, and
touches it — contact judged from authoritative world state. Reuses explore.py and
oscillon.py wholesale; nothing is overwritten.

Outputs: ascii_world.html (scrub/play), ascii_world_trace.json, and the Blender
contract world_scene.json + billboards/*.png.

  python3 world/ascii_world.py
"""
from __future__ import annotations
import json, math, os, sys, html
from pathlib import Path

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import explore as EX
import oscillon as OSC

PLAYER = _HERE / "ascii_world.html"
TRACE = _HERE / "ascii_world_trace.json"
SCENE = _HERE / "world_scene.json"
BILLBOARDS = _HERE / "billboards"
EYE = 1.55          # camera eye height for the Blender flythrough


def build_world():
    """Returns (residents, things_factory). residents = list of dicts describing
    each inhabitant for export; things_factory(phase) builds the ASCII Things."""
    cat = EX.hero_cat()
    residents = [
        {"kind": "creature", "label": "a cat", "x": 7.0, "z": 33.0, "canvas": cat, "goal": True},
        {"kind": "creature", "label": "a dog", "x": -13.0, "z": 12.0,
         "canvas": EX.load_clean("a dog")},
        {"kind": "creature", "label": "a horse", "x": 15.0, "z": 18.0,
         "canvas": EX.load_clean("a horse")},
        {"kind": "oscillon", "label": "Oscillon I · Lissajous knot", "x": -7.0, "z": 23.0},
        {"kind": "oscillon", "label": "Oscillon II · pendulum rose", "x": 11.0, "z": 30.0},
        {"kind": "oscillon", "label": "Oscillon V · decaying spiral star", "x": -9.0, "z": 40.0},
    ]

    def things(phase):
        out = []
        for r in residents:
            if r["kind"] == "creature":
                out.append(EX.Thing(r["label"], r["canvas"], r["x"], r["z"]))
            else:
                osc = OSC.CATALOG_BY_NAME[r["label"]]
                c = osc.to_canvas(cols=88, rows=32, phase=phase, spin=phase * 0.4)
                out.append(EX.Thing(r["label"], c, r["x"], r["z"]))
        return out

    return residents, things


def navigate(residents, things_factory, cam):
    """Recognition-driven cat-seeking through the glow (mirrors explore.py's loop)."""
    goal = "a cat"
    gx = next(r["x"] for r in residents if r.get("goal"))
    gz = next(r["z"] for r in residents if r.get("goal"))
    pose = EX.Pose(0.0, 0.0, math.radians(-95))      # spawn facing away from the cat
    TURN, STEP, CONTACT, INSPECT, WANDER = math.radians(15), 1.7, 3.2, 8.0, 4.0
    frames = []
    cat_pos = None
    ruled = set()
    target = None                                    # committed: {'label','x','z'}
    status = "exploring the glow"

    def steer(tx, tz):
        b = EX.bearing_to(pose, tx, tz)
        return "turn-right" if b > TURN else "turn-left" if b < -TURN else "forward"

    for step in range(200):
        phase = step * 0.22
        things = things_factory(phase)
        text, visible = EX.render_fpv(things, pose, cam)
        recog = EX.recognized(visible)
        dist = math.hypot(gx - pose.x, gz - pose.z)
        contact = dist <= CONTACT
        if goal in recog and cat_pos is None:
            cat_pos = (gx, gz)

        # retire the committed target once reached (rule out non-cats; repick next)
        if target and target["label"] != "a cat":
            if math.hypot(target["x"] - pose.x, target["z"] - pose.z) <= \
               (WANDER if target["label"] == "__wander__" else INSPECT):
                if target["label"] != "__wander__":
                    ruled.add(target["label"])
                target = None

        if contact:
            action, status = "TOUCH", "contact — touched the cat"
        else:
            if cat_pos is not None:
                target = {"label": "a cat", "x": cat_pos[0], "z": cat_pos[1]}
                status = "the cat! — homing in"
            elif target is None:
                cands = [(f, t) for t, r, f, c in visible if t.label not in ruled]
                if cands:
                    t = min(cands, key=lambda c: c[0])[1]
                    target = {"label": t.label, "x": t.x, "z": t.z}
                    status = "drawn toward a shape in the glow"
                else:
                    target = {"label": "__wander__", "x": 4.0, "z": pose.z + 14.0}
                    status = "wandering deeper through the glow"
            action = steer(target["x"], target["z"])

        frames.append({
            "step": step,
            "pose": {"x": round(pose.x, 3), "z": round(pose.z, 3),
                     "yaw_deg": round(math.degrees(pose.yaw) % 360, 1),
                     "yaw": round(pose.yaw, 4)},
            "fpv": text,
            "minimap": EX.minimap(things, pose, span=60.0),
            "visible": [{"label": (t.label if t.label in recog else "? glow"),
                         "cols": c, "forward": round(f, 1), "resolved": t.label in recog}
                        for t, r, f, c in sorted(visible, key=lambda r: r[2])],
            "goal_dist": round(dist, 2), "action": action, "status": status,
            "contact": contact,
        })
        if contact:
            break
        if action in ("scan-turn", "turn-right"):
            pose.yaw += TURN
        elif action == "turn-left":
            pose.yaw -= TURN
        elif action == "forward":
            pose.x += math.sin(pose.yaw) * STEP
            pose.z += math.cos(pose.yaw) * STEP
    return frames


GENERATED_CAT = _HERE / "generated_cat.txt"


def _denoise(rows, min_neighbors=2):
    """Drop isolated speck glyphs (model output scatters stray '.* ~'), keeping the
    connected figure so the billboard trims tight to the cat instead of a few cols."""
    rows = [r.rstrip("\n") for r in rows]
    w = max((len(r) for r in rows), default=0)
    g = [r.ljust(w) for r in rows]
    H = len(g)
    out = []
    for y in range(H):
        line = []
        for x in range(w):
            ch = g[y][x]
            if ch == " ":
                line.append(" "); continue
            n = sum(1 for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if (dy or dx) and 0 <= y + dy < H and 0 <= x + dx < w
                    and g[y + dy][x + dx] != " ")
            line.append(ch if n >= min_neighbors else " ")
        out.append("".join(line))
    return out


def billboard_canvas(label):
    """The art rendered onto a creature's billboard. For the cat we use OUR MODEL'S
    generated cat (generated_cat.txt, from generate/generate_world_cat.py) so the
    entity the agent finds and touches is the generator's own creation — closing the
    loop. Other creatures use the bold corpus line-art. Generated art is denoised
    (isolated specks removed) then both are trimmed to hug the ink."""
    from canvas import Canvas
    if label == "a cat" and GENERATED_CAT.exists():
        rows = _denoise(Canvas.from_text(GENERATED_CAT.read_text()).rows, min_neighbors=1)
        rows = _largest_component(rows)            # isolate the cat from scattered junk
        c = Canvas(rows)
    else:
        c = EX.load_clean(label)
    return Canvas(EX.E._trim(c.rows))


def _largest_component(rows, dilate=2):
    """Keep only the bounding box of the biggest blob of ink. The model's line-art is
    fragmented, so we DILATE a working copy first (bridge 1-2 cell gaps) to group the
    cat's strokes into one component, then crop the ORIGINAL rows to that box —
    discarding scattered satellite marks."""
    w = max((len(r) for r in rows), default=0)
    orig = [r.ljust(w) for r in rows]
    H = len(orig)
    # dilated boolean grid for connectivity
    d = [[orig[y][x] != " " for x in range(w)] for y in range(H)]
    for _ in range(dilate):
        nd = [[d[y][x] for x in range(w)] for y in range(H)]
        for y in range(H):
            for x in range(w):
                if d[y][x]:
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if 0 <= y + dy < H and 0 <= x + dx < w:
                                nd[y + dy][x + dx] = True
        d = nd
    g = ["".join("#" if d[y][x] else " " for x in range(w)) for y in range(H)]
    seen = [[False] * w for _ in range(H)]
    best = []
    for y in range(H):
        for x in range(w):
            if g[y][x] == " " or seen[y][x]:
                continue
            stack, comp = [(y, x)], []
            seen[y][x] = True
            while stack:
                cy, cx = stack.pop(); comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < w and not seen[ny][nx] and g[ny][nx] != " ":
                            seen[ny][nx] = True; stack.append((ny, nx))
            if len(comp) > len(best):
                best = comp
    if not best:
        return rows
    ys = [p[0] for p in best]; xs = [p[1] for p in best]
    return [orig[y][min(xs):max(xs) + 1] for y in range(min(ys), max(ys) + 1)]


def export_blender(residents, frames):
    """Write the Blender contract: entities (oscillons by name + creature billboards)
    and the camera path from the agent's recorded pose. Coordinates map explore
    (x, z) → Blender (X, Y); height is up (Z)."""
    BILLBOARDS.mkdir(exist_ok=True)
    entities = []
    for r in residents:
        if r["kind"] == "oscillon":
            osc = OSC.CATALOG_BY_NAME[r["label"]]
            entities.append({"type": "oscillon", "name": r["label"],
                             "pos": [r["x"], r["z"], 2.4], "scale": 1.1})
        else:
            # render the creature's ASCII to a BOLD green-on-black billboard image.
            # Use the corpus LINE-ART (bold, connected strokes) rather than the wispy
            # high-detail phosphor canvas we keep for in-world recognition — thin
            # sparse glyphs vanish on a transparent plane in 3-D.
            slug = r["label"].replace(" ", "_")
            bold = billboard_canvas(r["label"])
            img = bold.to_image(cell_w=12, cell_h=18, pad=10)
            from PIL import ImageFilter
            img = img.filter(ImageFilter.MaxFilter(3))     # thicken thin strokes to read in 3-D
            p = BILLBOARDS / f"{slug}.png"
            img.save(p)
            h = 3.4 if r.get("goal") else 2.6
            entities.append({"type": "billboard", "label": r["label"],
                             "img": f"billboards/{slug}.png",
                             "pos": [r["x"], r["z"], h / 2 + 0.05],
                             "height": h, "aspect": img.width / max(1, img.height)})
    # camera path: a CHASE cam a few metres behind & above the agent, looking at the
    # point ahead of it. Keeps a comfortable distance from every inhabitant (never
    # rams a billboard) and reads cinematically — you follow the explorer.
    BACK, UP, AHEAD = 4.0, 1.4, 3.0
    path = []
    for f in frames:
        x, z, yaw = f["pose"]["x"], f["pose"]["z"], f["pose"]["yaw"]
        sx, sz = math.sin(yaw), math.cos(yaw)
        path.append({
            "cam": [x - sx * BACK, z - sz * BACK, EYE + UP],
            "target": [x + sx * AHEAD, z + sz * AHEAD, EYE - 0.2],
            "status": f["status"],
        })
    SCENE.write_text(json.dumps({"entities": entities, "camera_path": path,
                                 "contact": frames[-1]["contact"]}, indent=1))
    return entities


def build_player(frames):
    blob = json.dumps(frames)
    contact = "✅ touched the cat" if frames[-1]["contact"] else "✗ lost in the glow"
    page = ("""<!doctype html><html><head><meta charset=utf-8>
<title>the ASCII world</title><style>
 body{background:#05060a;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:22px}
 h1{font-size:18px;margin:0 0 2px;color:#bfe9c6} .sub{color:#7d828c;max-width:900px;margin-bottom:14px;line-height:1.6}
 code{color:#f5c451}
 .wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
 .fpv{background:#000;border:1px solid #16203a;border-radius:8px;padding:12px}
 pre{margin:0;white-space:pre;font-size:10px;line-height:1.02;color:#79f0a6;text-shadow:0 0 4px #2ad17a66}
 .side{width:360px} .map pre{color:#7fd0ff;font-size:11px;text-shadow:none}
 .panel{background:#0a0d12;border:1px solid #16203a;border-radius:8px;padding:11px;margin-bottom:12px}
 .k{color:#7d828c} .v{color:#e7ecf3} .act{color:#f5c451;font-weight:bold}
 .badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin:2px 4px 2px 0}
 .res{background:#16361f;color:#7fe6a0} .glow{background:#2a1f33;color:#c79be6}
 .controls{margin:12px 0} input[type=range]{width:560px;vertical-align:middle}
 button{background:#101626;color:#cdd2da;border:1px solid #243049;border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
 .status{color:#8fe6ff;min-height:18px}
</style></head><body>
<h1>the ASCII world <span class=k style="font-size:13px">(""" + contact + """)</span></h1>
<div class=sub>Creatures and Ben Laposky's Oscillons sharing one walkable world. <code>depth = resolution</code>: distant
inhabitants are faint ghosts that bloom into recognizable art (or full oscillograms) up close. The agent explores the
glow, identifies what it passes, finds the cat and touches it. This exact world + path is also rendered as a 3-D
Blender flythrough (<code>ascii_world_blender.mp4</code>). <code>@</code>=you, <code>O</code>=Oscillon,
<code>C</code>=cat. Scrub or play.</div>
<div class=controls><button id=play>▶ play</button>
 <input type=range id=slide min=0 value=0> <span class=k>frame </span><span class=v id=fnum>0</span></div>
<div class=wrap>
 <div class=fpv><pre id=fpv></pre></div>
 <div class=side>
  <div class=panel><div class=k>minimap (top-down)</div><pre id=map class=map></pre></div>
  <div class=panel>
   <div><span class=k>action </span><span class=act id=action></span></div>
   <div class=status id=status></div>
   <div><span class=k>pose </span><span class=v id=pose></span></div>
   <div style="margin-top:7px" class=k>in view:</div><div id=vis></div>
  </div>
 </div>
</div>
<script>
const F=__BLOB__;const $=i=>document.getElementById(i);
function show(i){const f=F[i];$('fpv').textContent=f.fpv;$('map').textContent=f.minimap;
 $('action').textContent=f.action;$('status').textContent=f.status;
 $('pose').textContent='x='+f.pose.x+'  z='+f.pose.z+'  yaw='+f.pose.yaw_deg+'°';
 $('fnum').textContent=i;$('slide').value=i;
 $('vis').innerHTML=f.visible.map(v=>'<span class="badge '+(v.resolved?'res':'glow')+'">'+
   v.label+' · '+v.cols+'c · '+v.forward+'z</span>').join('');}
$('slide').max=F.length-1;$('slide').oninput=e=>show(+e.target.value);
let t=null;$('play').onclick=()=>{if(t){clearInterval(t);t=null;$('play').textContent='▶ play';return;}
 $('play').textContent='⏸ pause';let i=+$('slide').value;if(i>=F.length-1)i=0;
 t=setInterval(()=>{if(i>=F.length-1){clearInterval(t);t=null;$('play').textContent='▶ play';return;}show(i++);},170);};
show(0);
</script></body></html>""")
    PLAYER.write_text(page.replace("__BLOB__", blob))


def main():
    cam = EX.E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
    residents, things_factory = build_world()
    frames = navigate(residents, things_factory, cam)
    TRACE.write_text(json.dumps({"frames": frames}))
    build_player(frames)
    entities = export_blender(residents, frames)
    print(f"steps={len(frames)}  contact={frames[-1]['contact']}  entities={len(entities)}")
    print(f"wrote {PLAYER.name}, {TRACE.name}, {SCENE.name}, billboards/")
    mid = frames[len(frames) // 2]
    print(f"\n── step {mid['step']}  {mid['action']}  | {mid['status']}")
    print(mid["fpv"])


if __name__ == "__main__":
    main()
