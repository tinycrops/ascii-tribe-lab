"""world/coherence_journey.py — platonic coherence as a function of distance & parallax.

The RL agent's reward should be grounded in WHAT IT ACTUALLY SEES. Until now the
world replayed a pre-measured LADDER (world/perception.py) whose Gemini column was
scored on the original subject *photos*, not on the engine-rendered frames the
agent observes. This closes that gap: we render the agent's real view at each
depth and parallax, then score its platonic coherence with Gemini Embedding 2
(generate/coherence.py's image-to-image margin to a real-art prototype).

  distance  z → cols = detail/z          (resolution; the dominant axis)
  parallax  x → lateral framing/clipping (the agent's viewpoint offset)

Two worlds the agent navigates (the user's framing):
  * CONTROL world  — a high-signal object: the hand-drawn ASCII line-art avatar.
  * GENERATOR world — the same concept produced by our char-LM, re-rasterised
    through the camera (literally: viewing generated art from a distance).

The deliverable is the measured coherence curve — coherence(cols) for each world —
with the resolution cliff (cols 200→100, from step6) shaded. The GAP between the
two curves, especially around the cliff, is the training signal for a generator
that stays coherent at the dropoff. We do NOT distil a proxy yet: Gemini vectors
are cached by content-hash (traces/gemini/coherence/), so this measured curve IS
the hard-coded signal for now.

  HF_HUB_OFFLINE=1 python3 world/coherence_journey.py
"""
from __future__ import annotations
import io, json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
LAB = Path(_HERE).parent
sys.path.insert(0, _HERE)
sys.path.insert(0, str(LAB / "generate"))
from PIL import Image
import engine as E
import coherence as CO          # gembed + build_scorer (the Gemini reward)

SUBJECT = "cat"
LABEL = "a cat"
AVATAR = LAB / "tribe" / "hand_cat.png"
CONTRAST = LAB / "elephant" / "tribe" / "ascii_elephant.png"   # the not-cat object
ANCHOR_COLS = 300              # the agent's best (highest-res) view; held out of the ladder
REPORT = LAB / "world" / "coherence_journey.html"
SCORES = LAB / "world" / "coherence_journey.json"

# Distance axis: target column counts, sampled densely AROUND the cliff.
# z is recovered as detail/cols, so these ARE depths the agent can stand at.
COLS_LADDER = [200, 150, 120, 100, 80, 60, 40, 25]
CLIFF = (100, 200)              # cols where TRIBE collapses (step6_resolution_journey)
# Parallax axis: lateral offsets at a fixed just-above-cliff depth (cols≈120).
PARALLAX_X = [0.0, 1.1, 2.2, 3.3, 4.4]
PARALLAX_COLS = 120

CAM = E.Camera(w=240, h=96, focal=26, horizon=0.30, detail=900.0)


def _z_for(cols: int) -> float:
    return CAM.detail / cols


def render_object(img: Image.Image, cols: int) -> str:
    """The OBJECT at a given resolution — the avatar sprite trimmed to its ink
    box (the distance axis). No black ocean: this isolates how legible the figure
    is at `cols`, which is what depth z=detail/cols buys the agent."""
    return "\n".join(E.sprite(img, cols))


def render_view(img: Image.Image, x: float, z: float, ground: bool = False) -> str:
    """The agent's full framed view: the object placed at world (x, z) on the
    stage (the parallax axis — lateral offset changes framing/clipping)."""
    ent = E.Entity(SUBJECT, img, x=x, z=z)
    return E.render(CAM, [ent], ground=ground)


def build_anchor_scorer(anchor_cols: int = ANCHOR_COLS):
    """Platonic coherence in the AGENT'S OWN pipeline. The anchor is the agent's
    highest-resolution view of a real high-signal cat object; the contrast is its
    view of a real elephant object. coherence(view) = cos(g(view), cat_anchor) −
    cos(g(view), elephant_anchor): how much more this view reads as the real cat
    than the real not-cat, to Gemini Embedding 2. Rendered the same way the agent
    renders everything, so there is no style/scale mismatch with the corpus."""
    cat = Image.open(AVATAR).convert("L")
    ele = Image.open(CONTRAST).convert("L")
    a = CO.gembed(render_object(cat, anchor_cols))
    c = CO.gembed(render_object(ele, anchor_cols))

    def coh(frame, label=None):
        v = CO.gembed(frame)
        return float(v @ a - v @ c)
    return coh


def _gen_image():
    """Generate one char-LM 'a cat' and rasterise it to a PIL image so the camera
    can view it from a distance (the GENERATOR world's avatar)."""
    import charlm
    model, stoi, itos, dev = charlm.load_model()
    art = charlm.generate(model, stoi, itos, dev, LABEL, temperature=0.8, max_new=420)
    png = CO.render_png(art)
    return Image.open(io.BytesIO(png)).convert("L"), art


def journey(scorer=None, with_generator=True):
    """Measure coherence over distance (both worlds) and parallax (control world).
    scorer(ascii_frame, label)->float; if None, builds the real Gemini scorer."""
    if scorer is None:
        scorer = build_anchor_scorer()
    real_img = Image.open(AVATAR).convert("L")
    gen_img, gen_art = (_gen_image() if with_generator else (None, None))

    calls = {"n": 0}
    def score(frame):
        calls["n"] += 1
        return float(scorer(frame, LABEL))

    distance = []
    for cols in COLS_LADDER:
        z = _z_for(cols)
        rec = {"cols": cols, "z": round(z, 2),
               "in_cliff": CLIFF[0] <= cols <= CLIFF[1]}
        rframe = render_object(real_img, cols)
        rec["control"] = score(rframe)
        rec["control_frame"] = rframe
        if gen_img is not None:
            gframe = render_object(gen_img, cols)
            rec["generator"] = score(gframe)
            rec["generator_frame"] = gframe
        distance.append(rec)

    parallax = []
    pz = _z_for(PARALLAX_COLS)
    for x in PARALLAX_X:
        frame = render_view(real_img, x=x, z=pz)
        parallax.append({"x": x, "z": round(pz, 2), "cols": PARALLAX_COLS,
                         "control": score(frame)})

    return {"distance": distance, "parallax": parallax,
            "gen_art": gen_art, "gemini_calls": calls["n"]}


def summarize(out):
    d = out["distance"]
    ctrl = [r["control"] for r in d]
    peak = max(d, key=lambda r: r["control"])
    s = {"control_peak_cols": peak["cols"], "control_peak": peak["control"],
         "control_at_cliff_top": next(r["control"] for r in d if r["cols"] == CLIFF[1]),
         "control_at_cliff_bot": next(r["control"] for r in d if r["cols"] == CLIFF[0]),
         "control_range": [min(ctrl), max(ctrl)]}
    if any("generator" in r for r in d):
        gen = [r.get("generator") for r in d if "generator" in r]
        s["generator_peak"] = max(gen)
        # the training-signal gap: how far generator trails real art, by region
        gaps = [(r["control"] - r["generator"]) for r in d if "generator" in r]
        cliff_gaps = [(r["control"] - r["generator"]) for r in d
                      if "generator" in r and r["in_cliff"]]
        s["mean_gap"] = float(np.mean(gaps))
        s["cliff_gap"] = float(np.mean(cliff_gaps)) if cliff_gaps else None
    px = [r["control"] for r in out["parallax"]]
    s["parallax_spread"] = float(max(px) - min(px))
    return s


def build_html(out, s):
    import html as H
    d = out["distance"]
    has_gen = any("generator" in r for r in d)
    # shared y-scale across both curves
    vals = [r["control"] for r in d] + [r.get("generator", 0.0) for r in d]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    W, Hh, padL, padB = 720, 300, 52, 36
    xs = list(range(len(d)))

    def px_x(i):
        return padL + (W - padL - 18) * (i / max(len(d) - 1, 1))

    def px_y(v):
        return 14 + (Hh - 14 - padB) * (1 - (v - lo) / span)

    def path(key):
        pts = [(px_x(i), px_y(r[key])) for i, r in enumerate(d) if key in r]
        return " ".join(("M" if k == 0 else "L") + f"{x:.1f},{y:.1f}"
                        for k, (x, y) in enumerate(pts))

    # cliff shading (cols 100..200): find the x-span covering in_cliff points
    cliff_i = [i for i, r in enumerate(d) if r["in_cliff"]]
    cliff_rect = ""
    if cliff_i:
        x0 = px_x(min(cliff_i)) - 12
        x1 = px_x(max(cliff_i)) + 12
        cliff_rect = (f"<rect x='{x0:.0f}' y='14' width='{x1-x0:.0f}' height='{Hh-14-padB}' "
                      f"fill='#f0a33018' stroke='#f0a33055' stroke-dasharray='3,3'/>"
                      f"<text x='{(x0+x1)/2:.0f}' y='26' fill='#f0a330' font-size='10' "
                      f"text-anchor='middle'>resolution cliff (cols 200→100)</text>")
    zero_y = px_y(0.0) if lo <= 0 <= hi else None
    zline = (f"<line x1='{padL}' y1='{zero_y:.0f}' x2='{W-18}' y2='{zero_y:.0f}' "
             f"stroke='#3a3f48' stroke-dasharray='2,4'/>"
             f"<text x='{W-22}' y='{zero_y-3:.0f}' fill='#6b7079' font-size='9' "
             f"text-anchor='end'>0 (control)</text>") if zero_y else ""
    xticks = "".join(
        f"<text x='{px_x(i):.0f}' y='{Hh-padB+15}' fill='#7d828c' font-size='10' "
        f"text-anchor='middle'>{r['cols']}</text>"
        f"<line x1='{px_x(i):.0f}' y1='{Hh-padB}' x2='{px_x(i):.0f}' y2='{Hh-padB+4}' stroke='#3a3f48'/>"
        for i, r in enumerate(d))
    dots = "".join(
        f"<circle cx='{px_x(i):.1f}' cy='{px_y(r['control']):.1f}' r='3.5' fill='#3ddc84'/>"
        + (f"<circle cx='{px_x(i):.1f}' cy='{px_y(r['generator']):.1f}' r='3.5' fill='#e0524d'/>"
           if 'generator' in r else "")
        for i, r in enumerate(d))
    gen_path = (f"<path d='{path('generator')}' fill='none' stroke='#e0524d' stroke-width='2'/>"
                if has_gen else "")

    svg = f"""<svg viewBox='0 0 {W} {Hh}' width='100%' style='max-width:{W}px'>
      {cliff_rect}{zline}
      <path d='{path('control')}' fill='none' stroke='#3ddc84' stroke-width='2'/>
      {gen_path}{dots}{xticks}
      <text x='{padL}' y='{Hh-6}' fill='#7d828c' font-size='10'>distance →  (columns at depth; left = near/high-res, right = far/low-res)</text>
    </svg>"""

    # parallax mini-bars
    px = out["parallax"]
    pmin = min(r["control"] for r in px); pmax = max(r["control"] for r in px)
    pspan = (pmax - pmin) or 1.0
    pbars = "".join(
        f"<div class=pb><div class=pbar style='height:{8+44*((r['control']-pmin)/pspan):.0f}px'></div>"
        f"<div class=pl>x={r['x']}<br>{r['control']:+.3f}</div></div>" for r in px)

    peak = max(d, key=lambda r: r["control"])
    frame = peak.get("control_frame", "")
    gap_line = ""
    if has_gen:
        gap_line = (f"<b>Training signal:</b> mean control−generator gap "
                    f"<b>{s['mean_gap']:+.3f}</b>"
                    + (f", and <b>{s['cliff_gap']:+.3f}</b> inside the cliff" if s.get('cliff_gap') is not None else "")
                    + " — the deficit a coherence-trained generator must close, largest exactly where the agent's recognition is most fragile.")

    page = f"""<!doctype html><html><head><meta charset=utf-8><title>coherence journey — distance & parallax</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:840px}}
 h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:14px;color:#9aa0aa;margin:26px 0 8px}}
 .sub{{color:#7d828c;max-width:780px;margin-bottom:14px;line-height:1.6}}
 .key{{padding:11px 14px;border-radius:8px;margin:14px 0;background:#13211f;border:1px solid #2a5b53;color:#7fe0c8}}
 .leg span{{margin-right:18px}} .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:middle;margin-right:5px}}
 .parallax{{display:flex;gap:14px;align-items:flex-end;height:84px;margin:6px 0}}
 .pb{{display:flex;flex-direction:column;align-items:center;justify-content:flex-end}}
 .pbar{{width:34px;background:#3ddc84;border-radius:3px 3px 0 0}} .pl{{color:#7d828c;font-size:10px;margin-top:5px;text-align:center}}
 pre{{background:#000;padding:8px;border-radius:5px;color:#9fe6c0;font-size:7px;line-height:1.0;white-space:pre;overflow:auto;max-height:260px}}
 code{{color:#f5c451}} b{{color:#cdd2da}}
</style></head><body>
<h1>coherence journey — platonic coherence as a function of distance & parallax</h1>
<div class=sub>The RL agent renders the object from its own viewpoint; each frame is embedded with
<code>{CO.MODEL}</code> and scored as platonic coherence in the agent's OWN pipeline:
cos(view, real-cat anchor) − cos(view, real-elephant anchor), where the anchors are the agent's
highest-resolution (cols {ANCHOR_COLS}) views of real high-signal line-art objects. <b>Distance</b> =
depth → cols = detail/z (resolution). <b>Parallax</b> = lateral offset x. Measured on the frames the
agent actually sees — not the source photo. {out['gemini_calls']} Gemini calls (rest cached).</div>
<div class=leg><span><i class=sw style='background:#3ddc84'></i>control world (hand-drawn line art)</span>
{"<span><i class=sw style='background:#e0524d'></i>generator world (char-LM, viewed from distance)</span>" if has_gen else ""}</div>
{svg}
<div class=key>Control coherence peaks at <b>cols {s['control_peak_cols']}</b> ({s['control_peak']:+.3f}); across the
cliff it falls {s['control_at_cliff_top']:+.3f} → {s['control_at_cliff_bot']:+.3f} (cols 200→100). {gap_line}</div>
<h2>parallax — lateral viewpoint at cols {PARALLAX_COLS} (just above the cliff)</h2>
<div class=sub>Same object, same resolution, shifted sideways. Coherence spread across parallax =
<b>{s['parallax_spread']:.3f}</b> — small, as expected for a pinhole translation: in this world distance is the
dominant axis and parallax matters mainly through framing/clipping (the occlusion regime).</div>
<div class=parallax>{pbars}</div>
<h2>peak control frame — what the agent sees at cols {peak['cols']}</h2>
<pre>{H.escape(frame[:2600])}</pre>
</body></html>"""
    REPORT.write_text(page)


def main():
    print(f"coherence journey · {LABEL} · {CO.MODEL} (cached in traces/gemini/coherence/)")
    out = journey()
    s = summarize(out)
    print(f"\n  distance (cols → control coherence{' | generator' if any('generator' in r for r in out['distance']) else ''}):")
    for r in out["distance"]:
        cliff = " ◀ cliff" if r["in_cliff"] else ""
        g = f" | gen {r['generator']:+.3f}" if "generator" in r else ""
        print(f"   cols {r['cols']:4} (z={r['z']:5.2f})  control {r['control']:+.3f}{g}{cliff}")
    print(f"\n  control peaks at cols {s['control_peak_cols']} ({s['control_peak']:+.3f})")
    if "mean_gap" in s:
        print(f"  control−generator gap: mean {s['mean_gap']:+.3f}"
              + (f" | in-cliff {s['cliff_gap']:+.3f}" if s.get("cliff_gap") is not None else ""))
    print(f"  parallax spread at cols {PARALLAX_COLS}: {s['parallax_spread']:.3f}")
    SCORES.write_text(json.dumps({
        "summary": s,
        "distance": [{k: r[k] for k in r if not k.endswith("_frame")} for r in out["distance"]],
        "parallax": out["parallax"], "gemini_calls": out["gemini_calls"]}, indent=2))
    build_html(out, s)
    print(f"\nwrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
