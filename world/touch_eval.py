"""world/touch_eval.py — the first AGENT EVAL: "touch the cat".

The project's through-line is an agent that EXPLORES and INTERACTS with ASCII art
objects in a 3D world — and we had no way to score that. This is the first task:

  a scene holds two real ASCII objects (a cat, and a distractor — here a dog;
  "an amoeba on a skateboard" is the same shape once we can render one richly).
  The agent is told "touch the cat" and must reach the right object.

Recognition is the crux and it is RESOLUTION-GATED (the project's core finding):
far away both objects are low-res blobs and Gemini can't tell them apart (cat-read
is ambiguous, even inverted); only by APPROACHING — raising cols = detail/distance,
crossing the recognition horizon — does the cat resolve. So the task literally
requires exploration, not just homing.

  recognition(object, cols) = cos(img(object@cols), "a cat") − cos(img, "a dog")

is precomputed per object across cols (cached Gemini, ~12 calls) and frozen into
the env, so the eval is pure and cheap to run. Three policies show the eval has
teeth:
  random       — wander; touches either object ~by chance
  nearest      — home to the CLOSEST object (recognition-blind) ~ 50%
  recognizer   — approach the object currently reading most 'cat'; re-routes as
                 resolution sharpens → should solve it

  HF_HUB_OFFLINE=1 python3 world/touch_eval.py            # full eval + report
"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
LAB = Path(_HERE).parent
sys.path.insert(0, _HERE)
sys.path.insert(0, str(LAB / "generate"))
import objects
import coherence as CO
import cross_modal_ground as X

REC_CACHE = LAB / "world" / "touch_recognition.json"
REPORT = LAB / "world" / "touch_eval.html"
TARGET, DISTRACTOR = "a cat", "a dog"
COLS_SAMPLES = [33, 50, 75, 100, 150, 250]
DETAIL = 600.0                      # cols = DETAIL / distance
TOUCH_R = 1.5
STEP = 0.7
MAX_STEPS = 60
Z_RANGE = (4.0, 16.0)
X_RANGE = (-5.0, 5.0)
MIN_SEP = 5.0


def cols_at(d: float) -> int:
    return max(1, round(DETAIL / max(d, 1e-3)))


# ── recognition (precomputed, cached) ────────────────────────────────────────
def build_recognition(refresh: bool = False) -> dict:
    if REC_CACHE.exists() and not refresh:
        return json.loads(REC_CACHE.read_text())
    a_cat, a_dog = X.anchor_text(TARGET), X.anchor_text(DISTRACTOR)
    curves = {}
    for label in (TARGET, DISTRACTOR):
        canvas = objects.load(label)
        row = {}
        for cols in COLS_SAMPLES:
            v = CO.gembed(canvas.at(cols).to_text())
            row[str(cols)] = float(v @ a_cat - v @ a_dog)     # "cat-read"
        curves[label] = row
        print(f"  {label:7} cat-read: " +
              " ".join(f"{c}:{row[str(c)]:+.3f}" for c in COLS_SAMPLES))
    REC_CACHE.write_text(json.dumps(curves, indent=2))
    return curves


def _interp_logcols(row: dict, cols: int) -> float:
    xs = [math.log(c) for c in COLS_SAMPLES]
    ys = [row[str(c)] for c in COLS_SAMPLES]
    lx = math.log(max(cols, 1e-3))
    if lx <= xs[0]:
        return ys[0]
    if lx >= xs[-1]:
        return ys[-1]
    i = next(k for k in range(1, len(xs)) if xs[k] >= lx)
    t = (lx - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + t * (ys[i] - ys[i - 1])


# ── environment ───────────────────────────────────────────────────────────────
class TouchScene:
    """Two objects at fixed world positions; the agent moves in the (x,z) plane."""

    def __init__(self, curves, seed=0):
        self.curves = curves
        rng = np.random.default_rng(seed)
        while True:
            pos = {lab: (float(rng.uniform(*X_RANGE)), float(rng.uniform(*Z_RANGE)))
                   for lab in (TARGET, DISTRACTOR)}
            (tx, tz), (dx, dz) = pos[TARGET], pos[DISTRACTOR]
            if math.hypot(tx - dx, tz - dz) >= MIN_SEP:
                break
        self.pos = pos
        self.ax, self.az = 0.0, 0.0
        self.path = [(self.ax, self.az)]

    def dist(self, label):
        x, z = self.pos[label]
        return math.hypot(x - self.ax, z - self.az)

    def reading(self, label):
        """The agent's recognition reading of an object at its current distance."""
        return _interp_logcols(self.curves[label], cols_at(self.dist(label)))

    def step_toward(self, target_xy):
        tx, tz = target_xy
        dx, dz = tx - self.ax, tz - self.az
        n = math.hypot(dx, dz) or 1.0
        self.ax += STEP * dx / n
        self.az += STEP * dz / n
        self.path.append((self.ax, self.az))

    def step_random(self, rng):
        ang = rng.uniform(0, 2 * math.pi)
        self.ax += STEP * math.cos(ang)
        self.az += STEP * math.sin(ang)
        self.path.append((self.ax, self.az))

    def touched(self):
        """Closest object within touch radius, or None."""
        inside = [(self.dist(l), l) for l in self.pos if self.dist(l) <= TOUCH_R]
        return min(inside)[1] if inside else None


# ── policies ─────────────────────────────────────────────────────────────────
def policy_random(scene, rng):
    scene.step_random(rng)


def policy_nearest(scene, rng):
    tgt = min(scene.pos, key=scene.dist)            # recognition-blind
    scene.step_toward(scene.pos[tgt])


def policy_recognizer(scene, rng):
    tgt = max(scene.pos, key=scene.reading)         # most 'cat'-reading
    scene.step_toward(scene.pos[tgt])


POLICIES = {"random": policy_random, "nearest": policy_nearest, "recognizer": policy_recognizer}


def run_episode(curves, policy, seed):
    scene = TouchScene(curves, seed=seed)
    rng = np.random.default_rng(seed * 7 + 1)
    for _ in range(MAX_STEPS):
        policy(scene, rng)
        t = scene.touched()
        if t is not None:
            return {"touched": t, "success": t == TARGET, "steps": len(scene.path), "scene": scene}
    return {"touched": None, "success": False, "steps": MAX_STEPS, "scene": scene}


def evaluate(curves, seeds=40):
    out = {}
    for name, pol in POLICIES.items():
        eps = [run_episode(curves, pol, s) for s in range(seeds)]
        succ = np.mean([e["success"] for e in eps])
        steps = np.mean([e["steps"] for e in eps if e["success"]]) if any(e["success"] for e in eps) else None
        out[name] = {"success": float(succ), "mean_steps": steps, "n": seeds}
        print(f"  {name:11} success {succ*100:5.1f}%" + (f"  ({steps:.1f} steps)" if steps else ""))
    return out


# ── observable report ─────────────────────────────────────────────────────────
def build_html(curves, results, sample_seed=0):
    import html as H
    cat, dog = objects.load(TARGET), objects.load(DISTRACTOR)
    # sample episode for the recognizer
    ep = run_episode(curves, policy_recognizer, sample_seed)
    sc = ep["scene"]
    # map: x in X_RANGE, z in Z_RANGE -> svg
    W, Hh, m = 520, 360, 30
    def sx(x): return m + (W - 2*m) * (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0])
    def sy(z): return Hh - m - (Hh - 2*m) * (z - 0) / (Z_RANGE[1] + 1)
    pts = " ".join(f"{sx(x):.0f},{sy(z):.0f}" for x, z in sc.path)
    objsvg = ""
    for lab, (x, z) in sc.pos.items():
        col = "#3ddc84" if lab == TARGET else "#e0a13a"
        r = (TOUCH_R) / (X_RANGE[1]-X_RANGE[0]) * (W-2*m)
        objsvg += (f"<circle cx='{sx(x):.0f}' cy='{sy(z):.0f}' r='{r:.0f}' fill='none' stroke='{col}' stroke-dasharray='3,3' opacity=.5/>"
                   f"<circle cx='{sx(x):.0f}' cy='{sy(z):.0f}' r='6' fill='{col}'/>"
                   f"<text x='{sx(x):.0f}' y='{sy(z)-12:.0f}' fill='{col}' font-size='12' text-anchor='middle'>{H.escape(lab)}</text>")
    agent = f"<circle cx='{sx(0):.0f}' cy='{sy(0):.0f}' r='5' fill='#7fd0ff'/><text x='{sx(0):.0f}' y='{sy(0)+18:.0f}' fill='#7fd0ff' font-size='11' text-anchor='middle'>start</text>"
    verdict_ok = ep["success"]
    mapsvg = (f"<svg viewBox='0 0 {W} {Hh}' width='100%' style='max-width:{W}px;background:#0a0b0e;border:1px solid #23262e;border-radius:8px'>"
              f"<polyline points='{pts}' fill='none' stroke='#7fd0ff' stroke-width='2' opacity=.85/>{objsvg}{agent}"
              f"<text x='{m}' y='{Hh-8}' fill='#555b66' font-size='10'>x →</text>"
              f"<text x='8' y='{m}' fill='#555b66' font-size='10'>z (depth) ↑</text></svg>")
    # recognition curves
    allv = [curves[l][str(c)] for l in curves for c in COLS_SAMPLES]
    lo, hi = min(allv), max(allv); span = (hi-lo) or 1.0
    cw, chh, cm = 460, 180, 34
    def cxf(i): return cm + (cw-cm-10)*i/(len(COLS_SAMPLES)-1)
    def cyf(v): return 12 + (chh-12-cm)*(1-(v-lo)/span)
    def cpath(lab):
        return " ".join(("M" if i==0 else "L")+f"{cxf(i):.0f},{cyf(curves[lab][str(c)]):.0f}" for i,c in enumerate(COLS_SAMPLES))
    zero = f"<line x1='{cm}' y1='{cyf(0):.0f}' x2='{cw-10}' y2='{cyf(0):.0f}' stroke='#3a3f48' stroke-dasharray='2,4'/>" if lo<=0<=hi else ""
    xticks = "".join(f"<text x='{cxf(i):.0f}' y='{chh-cm+14}' fill='#7d828c' font-size='9' text-anchor='middle'>{c}</text>" for i,c in enumerate(COLS_SAMPLES))
    curvesvg = (f"<svg viewBox='0 0 {cw} {chh}' width='100%' style='max-width:{cw}px'>{zero}"
                f"<path d='{cpath(TARGET)}' fill='none' stroke='#3ddc84' stroke-width='2'/>"
                f"<path d='{cpath(DISTRACTOR)}' fill='none' stroke='#e0a13a' stroke-width='2'/>{xticks}"
                f"<text x='{cm}' y='{chh-4}' fill='#7d828c' font-size='9'>cols (← far · near →)</text></svg>")
    bars = ""
    for name, r in results.items():
        w = r["success"]*100
        col = "#3ddc84" if name=="recognizer" else "#6b7079"
        bars += (f"<div class=row><div class=nm>{name}</div>"
                 f"<div class=track><div class=fill style='width:{max(w,3):.0f}%;background:{col}'>{w:.0f}%</div></div>"
                 f"<div class=meta>{('%.1f steps'%r['mean_steps']) if r['mean_steps'] else '—'}</div></div>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>agent eval · touch the cat</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1040px}}
 h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:13px;color:#8a90a0;margin:24px 0 8px}}
 .sub{{color:#7d828c;max-width:840px;margin-bottom:16px;line-height:1.6}} code{{color:#f5c451}}
 .verdict{{padding:11px 14px;border-radius:8px;margin:6px 0 18px;font-weight:600;
   background:{'#13301f' if results['recognizer']['success']>max(results['nearest']['success'],results['random']['success']) else '#301717'};
   border:1px solid #2a6b48;color:#5fd39a}}
 .cols{{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-start}}
 .row{{display:flex;align-items:center;gap:10px;margin:6px 0}} .nm{{width:90px;color:#cdd2da}}
 .track{{flex:1;background:#14161b;border:1px solid #23262e;border-radius:6px;height:22px;overflow:hidden}}
 .fill{{height:100%;border-radius:5px;color:#04110a;font-weight:700;display:flex;align-items:center;justify-content:flex-end;padding-right:8px;font-size:11px}}
 .meta{{width:80px;color:#7d828c;font-size:11px}}
 pre{{background:#000;padding:8px;border-radius:5px;color:#9fe6c0;font-size:9px;line-height:1.05;white-space:pre;overflow:auto;max-height:200px}}
 .leg span{{margin-right:16px;font-size:11px}} .sw{{display:inline-block;width:10px;height:10px;border-radius:2px;vertical-align:middle;margin-right:4px}}
</style></head><body>
<h1>agent eval — “touch the cat”</h1>
<div class=sub>Two real ASCII objects in the 3D world; the agent is told to touch the cat. Recognition is
<b>resolution-gated</b>: <code>cos(img(obj@cols),"a cat") − cos(img,"a dog")</code> precomputed per object (frozen,
{len(COLS_SAMPLES)} cols, cached Gemini). Far away the objects are blobs and the reading is ambiguous; the agent
must approach to resolve which is the cat. {results['recognizer']['n']} random scenes per policy.</div>
<div class=verdict>recognizer {results['recognizer']['success']*100:.0f}% · nearest {results['nearest']['success']*100:.0f}% · random {results['random']['success']*100:.0f}% —
 {'recognition beats homing & chance: the eval has teeth and the agent must see, not just move.' if results['recognizer']['success']>max(results['nearest']['success'],results['random']['success']) else 'recognizer did not separate — signal too weak at these scales.'}</div>
<div class=cols>
 <div style='flex:1;min-width:330px'><h2>a recognizer episode (top-down) — {'✓ touched the cat' if verdict_ok else '✗ missed'}</h2>{mapsvg}
  <div class=leg style='margin-top:6px'><span><i class=sw style='background:#3ddc84'></i>cat (target)</span>
  <span><i class=sw style='background:#e0a13a'></i>dog (distractor)</span><span><i class=sw style='background:#7fd0ff'></i>agent path</span></div></div>
 <div style='flex:1;min-width:330px'><h2>success rate by policy</h2>{bars}
  <h2>recognition vs resolution (cat-read)</h2>{curvesvg}
  <div class=leg><span><i class=sw style='background:#3ddc84'></i>cat object</span><span><i class=sw style='background:#e0a13a'></i>dog object</span></div></div>
</div>
<h2>the objects (real corpus art)</h2>
<div class=cols><div><div class=sub>cat {cat.w}x{cat.h}</div><pre>{H.escape(cat.to_text())}</pre></div>
 <div><div class=sub>dog {dog.w}x{dog.h}</div><pre>{H.escape(dog.to_text())}</pre></div></div>
</body></html>"""
    REPORT.write_text(page)


def main():
    print("touch-the-cat eval · building resolution-gated recognition (cached Gemini):")
    curves = build_recognition()
    print(f"\nevaluating {len(POLICIES)} policies:")
    results = evaluate(curves)
    build_html(curves, results)
    print(f"\nwrote {REPORT.relative_to(LAB)}")


if __name__ == "__main__":
    main()
