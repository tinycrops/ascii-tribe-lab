"""world/explore.py — a first-person, walkable ASCII world.

engine.py gave us a fixed camera at the origin looking down +z. That is a stage,
not a world: you can place creatures at a depth but you cannot move among them.
This module adds the one missing primitive that turns the stage into a place you
can EXPLORE — a camera POSE: a position (x, z) on the ground plane and a heading
(yaw). Walk forward, strafe, turn; entities ahead grow and resolve, entities
behind you leave the view, lateral ones slide past. The pinhole projection from
engine.py is reused verbatim — we only transform world coordinates into the
camera's frame first.

Why this matters for the lab: every prior result says **depth = resolution**, and
that recognition has a HORIZON — a creature is an unidentifiable blob until you
get close enough for its glyphs to resolve (the cliff, cols≈100-150). In a fixed
stage that horizon is a curve on a chart. Here it becomes a GAME MECHANIC: the
agent spawns not knowing where the cat is, must sweep the world, and can only
LOCK ONTO the cat once it has crossed the recognition horizon. Recognition drives
navigation. World state (true positions, true contact) stays the source of truth;
what the agent may use is only what it has resolved.

Pure and inspectable: every frame, minimap, and the whole trace can be printed.

  python3 world/explore.py            # run the touch-the-cat exploration, write HTML
"""
from __future__ import annotations
import json, math, os, re, sys, html
from dataclasses import dataclass, field
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import engine as E
import objects as OBJ
from canvas import Canvas

_WORD = re.compile(r"[A-Za-z]{3,}")   # 3+ consecutive letters = caption, not art


def declutter(canvas: "Canvas") -> "Canvas":
    """Strip embedded caption text from corpus art (e.g. 'I love big carrot!!!',
    ';Dog'). ASCII drawings almost never use runs of 3+ letters; captions always
    do. Blank those runs so the figure stays but the prose goes."""
    rows = [_WORD.sub(lambda m: " " * len(m.group()), r) for r in canvas.rows]
    return Canvas(rows)


def load_clean(label: str) -> "Canvas":
    return declutter(OBJ.load(label))

HTML_OUT = Path(_HERE) / "explore.html"
TRACE_OUT = Path(_HERE) / "explore_trace.json"

# Recognition horizon: a creature is identifiable only once the camera is close
# enough to resolve (most of) its avatar's NATIVE detail. We never invent detail
# the source lacks — the avatar caps at its native column width (no upscaling, the
# blocky-mush failure mode), so a high-detail drawing only "fully resolves" up
# close while a coarse one resolves from farther. Identity unlocks at this fraction
# of native detail; below it the agent sees a blob it cannot name.
RECOG_FRACTION = 0.85


# ── world ─────────────────────────────────────────────────────────────────────
@dataclass
class Thing:
    label: str          # ground-truth identity ("a cat")
    canvas: object      # a world.canvas.Canvas (depth-resampled avatar)
    x: float            # world position (ground plane)
    z: float

    @property
    def native_w(self) -> int:
        return max(1, self.canvas.w)

    def resolve_cols(self, requested: int) -> int:
        """Columns actually drawn: never upscale past the source's native detail."""
        return min(int(requested), self.native_w)

    def is_resolved(self, requested: int) -> bool:
        """True once the camera resolves enough native detail to identify it."""
        return self.resolve_cols(requested) >= RECOG_FRACTION * self.native_w

    def glyph(self) -> str:
        return self.label.split()[-1][0].upper()   # minimap marker: C, D, ...


@dataclass
class Pose:
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0    # radians; 0 looks down +z, +yaw turns toward +x

    def copy(self) -> "Pose":
        return Pose(self.x, self.z, self.yaw)


def camera_relative(pose: Pose, wx: float, wz: float):
    """World point -> (right, forward) in the camera's frame. forward>0 is ahead."""
    dx, dz = wx - pose.x, wz - pose.z
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    forward = dz * c + dx * s
    right = dx * c - dz * s
    return right, forward


# ── first-person render ───────────────────────────────────────────────────────
def render_fpv(world: list[Thing], pose: Pose, cam: E.Camera, near: float = 1.2,
               hud: bool = True):
    """Compose the first-person frame for `pose`. Returns (text, visible) where
    visible is [(thing, forward, cols)] for everything in front of the camera."""
    rel = []
    for t in world:
        right, forward = camera_relative(pose, t.x, t.z)
        if forward <= near:
            continue
        rel.append((t, right, forward))
    fr = E.Frame(cam.w, cam.h)
    fr.hline(int(round(cam.h * cam.horizon)), "·")
    visible = []
    for t, right, forward in sorted(rel, key=lambda r: -r[2]):   # far -> near
        cols = t.resolve_cols(cam.cols_at(forward))   # cap at native: never upscale
        cc, feet, _ = cam.project(right, forward)
        fr.blit(t.canvas.at_sprite(cols), cc, feet)
        visible.append((t, right, forward, cols))
    if hud:
        cx = cam.w // 2
        cy = int(round(cam.h * cam.horizon))
        for yy in (cy - 1, cy + 1):
            if 0 <= yy < cam.h:
                fr.grid[yy][cx] = "|"
        fr.grid[cy][cx] = "+"
    return fr.text(), visible


# ── recognition: what has the agent resolved? ─────────────────────────────────
def recognized(visible) -> dict:
    """Resolution-gated identity. `cols` is the avatar's resolve_cols (native-capped),
    so an entity is identifiable once that meets the recognition fraction of its
    native detail. Coarse/distant things stay anonymous blobs. -> {label: forward}."""
    return {t.label: forward for t, right, forward, cols in visible
            if cols >= RECOG_FRACTION * t.native_w}


# ── minimap (top-down ASCII) ──────────────────────────────────────────────────
def minimap(world: list[Thing], pose: Pose, w: int = 46, h: int = 22,
            span: float = 44.0):
    """Top-down ASCII map centred on the agent. @ + heading tick = agent."""
    grid = [[" "] * w for _ in range(h)]
    cx, cy = w // 2, h // 2

    def place(wx, wz, ch):
        # world +x -> right, world +z -> UP the page (forward is up)
        gx = int(round(cx + (wx - pose.x) / span * w))
        gy = int(round(cy - (wz - pose.z) / span * h))
        if 0 <= gx < w and 0 <= gy < h:
            grid[gy][gx] = ch

    for t in world:
        place(t.x, t.z, t.glyph())
    grid[cy][cx] = "@"
    # heading tick one cell ahead
    hx = cx + round(math.sin(pose.yaw) * 1.6)
    hy = cy - round(math.cos(pose.yaw) * 1.6)
    if 0 <= hx < w and 0 <= hy < h and grid[hy][hx] == " ":
        grid[hy][hx] = "*"
    border = "+" + "-" * w + "+"
    body = "\n".join("|" + "".join(r) + "|" for r in grid)
    return border + "\n" + body + "\n" + border


# ── the agent: explore, recognize, navigate, touch ────────────────────────────
def bearing_to(pose: Pose, wx: float, wz: float) -> float:
    """Signed heading error to a world point, in radians (+ = target to the right)."""
    right, forward = camera_relative(pose, wx, wz)
    return math.atan2(right, max(forward, 1e-6))


def hero_cat():
    """The goal cat as a HIGH-DETAIL canvas (native ~160) from the real source
    image, so it only fully resolves up close — the recognition horizon has teeth.
    Falls back to the corpus drawing if the image isn't present."""
    src = Path(_HERE).parent / "tribe" / "hand_cat.png"
    if src.exists():
        from PIL import Image
        return Canvas.from_image(Image.open(src), cols=160)
    return load_clean("a cat")


def run_touch_the_cat(seed: int = 0):
    """Spawn the agent facing away from the cat among distractors. It does NOT know
    where the cat is. It can see blobs (their bearing/depth) but cannot name one
    until it gets close enough to resolve the blob's native detail. So it explores:
    approach the nearest un-ruled-out blob, identify it, rule out non-cats, and
    finally find, approach and TOUCH the cat. Full perception-action trace recorded.
    Contact is judged from authoritative world state, not from perception."""
    def thing(label, x, z, canvas=None):
        return Thing(label, canvas if canvas is not None else load_clean(label), x, z)

    # distractors sit nearer the spawn and to the sides; the goal cat is deep and
    # isolated, so once the agent walks past the clutter to reach it the distractors
    # fall behind the camera and the climax frame is (mostly) just the cat.
    world = [
        thing("a cat", 8.0, 34.0, hero_cat()),  # goal — high detail, resolves up close
        thing("a dog", -14.0, 11.0),            # coarse distractors (resolve from afar)
        thing("a horse", 16.0, 14.0),
        thing("a bird", -2.0, 7.0),
        thing("a fish", -11.0, 24.0),
    ]
    goal = "a cat"
    cam = E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
    pose = Pose(x=0.0, z=0.0, yaw=math.radians(-120))   # facing away from the cat

    TURN = math.radians(15)
    STEP = 1.7
    CONTACT = 3.2
    INSPECT = 7.0          # close enough to call a resolved non-cat "inspected"
    frames = []
    ruled_out = set()      # blobs identified as not-the-cat
    cat_pos = None         # learned only after the cat resolves
    status = "exploring"

    for step in range(120):
        text, visible = render_fpv(world, pose, cam)
        recog = recognized(visible)
        gthing = next(t for t in world if t.label == goal)
        dist = math.hypot(gthing.x - pose.x, gthing.z - pose.z)
        contact = dist <= CONTACT

        # learn from whatever just resolved
        if goal in recog and cat_pos is None:
            cat_pos = (gthing.x, gthing.z)
            status = "cat recognized — homing in"
        for t, right, forward, cols in visible:
            if t.label in recog and t.label != goal and forward <= INSPECT:
                if t.label not in ruled_out:
                    status = f"identified {t.label} — not the cat, moving on"
                ruled_out.add(t.label)

        # choose a target to approach
        target = None
        if contact:
            action, status = "TOUCH", "contact — touched the cat"
        elif cat_pos is not None:
            target = cat_pos
        else:
            # nearest visible blob we haven't ruled out (its bearing/depth is seen,
            # its identity is not — that's the whole point of going to look)
            cands = [(forward, t.x, t.z) for t, right, forward, cols in visible
                     if t.label not in ruled_out]
            if cands:
                _, tx, tz = min(cands, key=lambda c: c[0])
                target = (tx, tz)
                if cat_pos is None:
                    status = "approaching a blob to identify it"

        if not contact:
            if target is None:
                action = "scan-turn"          # nothing in view → sweep
            else:
                b = bearing_to(pose, *target)
                if abs(b) > TURN:
                    action = "turn-right" if b > 0 else "turn-left"
                else:
                    action = "forward"

        frames.append({
            "step": step,
            "pose": {"x": round(pose.x, 2), "z": round(pose.z, 2),
                     "yaw_deg": round(math.degrees(pose.yaw) % 360, 1)},
            "fpv": text,
            "minimap": minimap(world, pose),
            "recognized": sorted(recog.keys()),
            "ruled_out": sorted(ruled_out),
            "visible": [{"label": (t.label if t.label in recog else "? blob"),
                         "forward": round(f, 1), "cols": c,
                         "resolved": t.label in recog}
                        for t, r, f, c in sorted(visible, key=lambda r: r[2])],
            "goal_dist": round(dist, 2),
            "action": action,
            "status": status,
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

    return frames, {"goal": goal, "recog_fraction": RECOG_FRACTION,
                    "contact": frames[-1]["contact"], "steps": len(frames),
                    "cam": {"w": cam.w, "h": cam.h}}


# ── observable output ─────────────────────────────────────────────────────────
def build_html(frames, meta):
    blob = json.dumps(frames)
    contact = "✅ touched the cat" if meta["contact"] else "✗ did not reach the cat"
    page = """<!doctype html><html><head><meta charset=utf-8>
<title>ASCII world — first-person exploration</title><style>
 body{background:#0a0b0e;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:22px}
 h1{font-size:18px;margin:0 0 2px} .sub{color:#7d828c;max-width:880px;margin-bottom:14px;line-height:1.6}
 code{color:#f5c451}
 .wrap{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}
 .fpv{background:#000;border:1px solid #23262e;border-radius:8px;padding:12px}
 pre{margin:0;white-space:pre;font-size:10px;line-height:1.02;color:#9fe6c0}
 .side{width:360px} .map pre{color:#7fd0ff;font-size:11px;line-height:1.0}
 .panel{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:11px;margin-bottom:12px}
 .k{color:#7d828c} .v{color:#e7ecf3} .act{color:#f5c451;font-weight:bold}
 .badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin:2px 4px 2px 0}
 .res{background:#16361f;color:#7fe6a0} .blob{background:#33260f;color:#f0b860}
 .controls{margin:12px 0} input[type=range]{width:560px;vertical-align:middle}
 button{background:#1d212b;color:#cdd2da;border:1px solid #2c313c;border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit}
 .status{color:#7fd0ff;min-height:18px}
</style></head><body>
<h1>ASCII world — first-person exploration <span class=k style="font-size:13px">(""" + contact + """)</span></h1>
<div class=sub>A walkable pseudo-3D ASCII world. The agent has a pose (position + heading) and explores from
the ground plane: <code>depth = resolution</code>, so far creatures are dissolved blobs and only resolve into
recognizable art once they cross the <b>recognition horizon</b> (≥ """ + str(int(meta["recog_fraction"] * 100)) + """% of native detail).
The agent does <b>not</b> know where the cat is — it sees blobs but can't name one until it gets close enough to
resolve its detail, so it explores, rules out the coarse distractors, and hunts down the real cat.
Left: first-person view (<code>+</code> crosshair). Right: top-down minimap
(<code>@</code> = agent, <code>*</code> = heading; C/D/H/R/B = creatures) and the perception-action trace.
Scrub or play.</div>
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
   <div><span class=k>goal dist </span><span class=v id=dist></span></div>
   <div style="margin-top:7px" class=k>in view:</div>
   <div id=vis></div>
  </div>
 </div>
</div>
<script>
const F = __BLOB__;
const $=id=>document.getElementById(id);
function show(i){
 const f=F[i];
 $('fpv').textContent=f.fpv;
 $('map').textContent=f.minimap;
 $('action').textContent=f.action;
 $('status').textContent=f.status;
 $('pose').textContent='x='+f.pose.x+'  z='+f.pose.z+'  yaw='+f.pose.yaw_deg+'°';
 $('dist').textContent=f.goal_dist;
 $('fnum').textContent=i;
 $('vis').innerHTML=f.visible.map(v=>
   '<span class="badge '+(v.resolved?'res':'blob')+'">'+
   (v.resolved?v.label:'? blob')+' · '+v.cols+'c · '+v.forward+'z</span>').join('');
 $('slide').value=i;
}
$('slide').max=F.length-1;
$('slide').oninput=e=>show(+e.target.value);
let timer=null;
$('play').onclick=()=>{
 if(timer){clearInterval(timer);timer=null;$('play').textContent='▶ play';return;}
 $('play').textContent='⏸ pause';
 let i=+$('slide').value; if(i>=F.length-1)i=0;
 timer=setInterval(()=>{ if(i>=F.length-1){clearInterval(timer);timer=null;$('play').textContent='▶ play';return;} show(i++); },220);
};
show(0);
</script>
</body></html>"""
    page = page.replace("__BLOB__", blob)
    HTML_OUT.write_text(page)


def main():
    frames, meta = run_touch_the_cat(seed=0)
    TRACE_OUT.write_text(json.dumps({"meta": meta, "frames": frames}))
    build_html(frames, meta)
    # terminal-observable summary + a couple of frames
    print(f"steps={meta['steps']}  contact={meta['contact']}  recog_fraction={meta['recog_fraction']}")
    for f in (frames[0], frames[len(frames) // 2], frames[-1]):
        print(f"\n── step {f['step']}  action={f['action']}  status={f['status']}  "
              f"dist={f['goal_dist']}  recog={f['recognized']}")
        print(f["fpv"])
    print(f"\nwrote {HTML_OUT.relative_to(Path(_HERE).parent)} and "
          f"{TRACE_OUT.relative_to(Path(_HERE).parent)}")


if __name__ == "__main__":
    main()
