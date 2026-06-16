"""Build the ascii-tribe-lab experiment as a navigable series of pages.

Each page is one step. Re-runnable and self-contained (photo embedded). The
nav bar lets you trace the progression: step 0 -> 1 -> 2 -> 3.
"""
import io, base64, html, requests
from pathlib import Path
import pandas as pd
from PIL import Image
from transforms import image_to_ascii, metrics, delta, overlay

LAB   = Path('/media/ath/video/ascii-tribe-lab')
UA    = {'User-Agent': 'ascii-tribe-lab/1.0 (mhendricks1290@gmail.com)'}
PHOTO = 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Cat_August_2010-4.jpg/500px-Cat_August_2010-4.jpg'

# ── inputs ───────────────────────────────────────────────────────────────────
df    = pd.read_parquet('/media/ath/video/ascii-datasets/apehex-ascii-art/asciiart/train/animals.parquet')
HAND  = df.loc[214]['content']
HCAP  = df.loc[214]['caption'] or '(unattributed)'
HM    = metrics(HAND)
RAW   = requests.get(PHOTO, headers=UA, timeout=30).content
IMG   = Image.open(io.BytesIO(RAW))
B64   = base64.b64encode(RAW).decode()
TW, TH = HM['w'], HM['h']                      # target grid = the drawing

PAGES = [
    ('step0_side_by_side.html', '0', 'first pairing'),
    ('step1_abc.html',          '1', 'common medium (A/B/C)'),
    ('step2_figure_ground.html','2', 'figure / ground'),
    ('step3_pose_delta.html',   '3', 'pose & delta'),
    ('step4_segmentation.html', '4', 'SAM3 segmentation'),
    ('step5_brain_space.html',  '5', 'Tribev2 brain space'),
    ('step6_resolution_journey.html', '6', 'resolution journey'),
    ('step7_model_compare.html', '7', 'TRIBE vs Gemini'),
]
esc = html.escape

def shell(active, title, lead, body):
    nav = " · ".join(
        (f'<a class="navc on" href="{f}">{n} {d}</a>' if n == active
         else f'<a class="navc" href="{f}">{n} {d}</a>')
        for f, n, d in PAGES)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ascii-tribe-lab · step {active}</title>
<style>
 :root {{ color-scheme:dark; }}
 body {{ margin:0; background:#0d0f12; color:#d7dae0; font-family:-apple-system,system-ui,sans-serif; }}
 .nav {{ padding:14px 32px; border-bottom:1px solid #20242b; font-size:12px; display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
 .nav .home {{ color:#7d96d6; font-weight:700; text-decoration:none; margin-right:10px; }}
 .navc {{ color:#79808b; text-decoration:none; padding:3px 9px; border-radius:5px; }}
 .navc.on {{ color:#0d0f12; background:#7d96d6; font-weight:700; }}
 header {{ padding:24px 32px 6px; }}
 h1 {{ margin:6px 0 0; font-size:19px; font-weight:600; }}
 .sub {{ color:#8b919c; font-size:13px; margin-top:6px; max-width:940px; line-height:1.5; }}
 .card {{ background:#15181d; border:1px solid #23272e; border-radius:12px; padding:16px 18px; }}
 .card h2 {{ margin:0 0 10px; font-size:11px; text-transform:uppercase; letter-spacing:1.1px; color:#7d96d6; font-weight:600; }}
 pre.art {{ margin:0; font-family:"DejaVu Sans Mono",Menlo,monospace; color:#e8eaed; white-space:pre; overflow:auto; }}
 .photo-wrap {{ display:flex; align-items:center; justify-content:center; }}
 img {{ max-width:100%; max-height:240px; border-radius:8px; }}
 .metr {{ margin-top:10px; font-size:11px; color:#79808b; font-family:"DejaVu Sans Mono",monospace; }}
 table {{ border-collapse:collapse; font-family:"DejaVu Sans Mono",monospace; font-size:12px; }}
 th,td {{ text-align:left; padding:5px 12px; border-bottom:1px solid #23272e; color:#aeb4be; }}
 th {{ color:#7d96d6; }}
 tr.hit td {{ color:#bfe6c2; background:#16241a; }}
 .note {{ margin:16px 32px 30px; padding:16px 20px; border-radius:10px; font-size:13px; line-height:1.6; max-width:980px; }}
 .note.amber {{ background:#161310; border:1px solid #3a2e1c; color:#c9b790; }}
 .note.green {{ background:#10160f; border:1px solid #244a26; color:#a7d6a9; }}
 .note b {{ color:#e8d4a0; }} .note.green b {{ color:#cdeccf; }}
 footer {{ padding:0 32px 44px; color:#5d636d; font-size:12px; }}
 a {{ color:#7d96d6; }}
</style></head><body>
<div class="nav"><a class="home" href="index.html">ascii-tribe-lab</a>{nav}</div>
<header><h1>{title}</h1><div class="sub">{lead}</div></header>
{body}
<footer>transforms.py · one observable function per step · target = apehex animals[214], {TW}×{TH}</footer>
</body></html>"""

def card(h2, inner, metr=""):
    m = f'<div class="metr">{metr}</div>' if metr else ""
    return f'<div class="card"><h2>{h2}</h2>{inner}{m}</div>'

def mline(m): return f"density {m['density']} · diversity {m['diversity']} · {m['w']}×{m['h']}"
def pre(t, fs, lh, color=None):
    c = f"color:{color};" if color else ""
    return f'<pre class="art" style="font-size:{fs}px;line-height:{lh};{c}">{esc(t)}</pre>'

# ── STEP 0 · first pairing ────────────────────────────────────────────────────
body0 = f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
 {card('ASCII art — "Cats"', pre(HAND,16,1.12), f'apehex animals[214] · {esc(HCAP)}')}
 {card('reference photo', f'<div class="photo-wrap"><img src="data:image/jpeg;base64,{B64}"></div>', 'Wikipedia "Cat"')}
</div>
<div class="note amber">The very first look: a human-drawn ASCII cat beside a real cat. They read as the same thing to <b>us</b> — but they live in different media (glyphs vs pixels), so nothing here is yet <b>measurable</b>. Everything after this page is about closing that gap one observable step at a time.</div>"""
(LAB/'step0_side_by_side.html').write_text(shell('0',
  'Step 0 — first pairing', 'Hand-drawn ASCII vs a real photograph. Recognisable to a person; not yet comparable to a machine.', body0))

# ── STEP 1 · common medium A/B/C ──────────────────────────────────────────────
b_raw = image_to_ascii(IMG, cols=60)            # naive ramp, saturated
body1 = f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;padding:18px 32px 8px;">
 {card('A · hand-drawn ASCII', pre(HAND,15,1.12), mline(HM))}
 {card('B · photo → ASCII', pre(b_raw,7,1.0), mline(metrics(b_raw))+' · image_to_ascii(cols=60)')}
 {card('C · source photo', f'<div class="photo-wrap"><img src="data:image/jpeg;base64,{B64}"></div>', 'Wikipedia "Cat"')}
</div>
<div class="note amber">First function: <code>image_to_ascii</code> drops the photo into the same medium as the drawing. But the naive bright→ink ramp makes the white background the <b>densest</b> ink (density {metrics(b_raw)['density']} vs the drawing's {HM['density']}). Same medium, opposite figure/ground. That mismatch is what steps 2 fixes.</div>"""
(LAB/'step1_abc.html').write_text(shell('1',
  'Step 1 — common medium', 'A: the drawing · B: photo converted to ASCII · C: the photo. Now two of the three are the same kind of object.', body1))

# ── STEP 2 · figure / ground ──────────────────────────────────────────────────
fg_leg = image_to_ascii(IMG, cols=70, invert=True, bg_thresh=0.85)
fg_mat = image_to_ascii(IMG, size=(TW,TH), invert=True, bg_thresh=0.85)
sweep  = [(t, metrics(image_to_ascii(IMG, cols=70, invert=True, bg_thresh=t))['density'])
          for t in [None,0.95,0.90,0.85,0.80,0.75]]
rows = "".join(f"<tr class='{'hit' if d is not None and abs(d-HM['density'])<0.12 else ''}'>"
               f"<td>{'—' if t is None else t}</td><td>{d}</td></tr>" for t,d in sweep)
body2 = f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
 {card('A · hand-drawn ASCII — target', pre(HAND,16,1.12,'#bfe6c2'), mline(HM))}
 {card('C · source photo (white surface)', f'<div class="photo-wrap"><img src="data:image/jpeg;base64,{B64}"></div>', '500×306')}
</div>
<div style="display:grid;grid-template-columns:2.4fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
 {card('B · figure/ground cut', pre(fg_leg,9,0.95), mline(metrics(fg_leg))+' · invert=True, bg_thresh=0.85')}
 {card('threshold sweep → density', f'<table><tr><th>bg_thresh</th><th>density</th></tr>{rows}</table>'
        + f'<div class="metr" style="margin-top:12px;">matched {TW}×{TH}:</div>' + pre(fg_mat,11,1.1,'#bfe6c2'),
        f"target density {HM['density']}")}
</div>
<div class="note green">Because the surface is near-uniform white, one threshold cuts figure from ground — the photo→ASCII becomes <b>ink-on-blank</b> like a drawing. Density falls to {metrics(fg_leg)['density']} (target {HM['density']}) as a <b>side effect</b> of a real operation, not by optimising the number. The matched-grid version (green) is now the same {TW}×{TH} shape as A — comparable at last.</div>"""
(LAB/'step2_figure_ground.html').write_text(shell('2',
  'Step 2 — figure / ground', 'apehex art is ink-on-blank. invert + a white-surface threshold make the photo match that composition.', body2))

# ── STEP 3 · pose & delta ─────────────────────────────────────────────────────
T = Image.Transpose
candidates = [
    ('unaligned',          None),
    ('mirror (vert. axis)', T.FLIP_LEFT_RIGHT),
    ('flip top/bottom',     T.FLIP_TOP_BOTTOM),
    ('rotate 90°',          T.ROTATE_90),
    ('rotate 270°',         T.ROTATE_270),
]
POSE_BEST = 'mirror (vert. axis)'              # best pose match BY EYE (human)
res = []
for name, op in candidates:
    im = IMG.transpose(op) if op is not None else IMG
    asc = image_to_ascii(im, size=(TW,TH), invert=True, bg_thresh=0.85)
    res.append((name, asc, delta(HAND, asc)))
best = min(res, key=lambda r: r[2])[2]          # δ-lowest (what the metric prefers)

def tag(n, d):
    t = []
    if n == POSE_BEST: t.append('<span style="color:#cdeccf;">◀ best pose (eye)</span>')
    if d == best:      t.append('<span style="color:#9aa0aa;">δ-lowest</span>')
    return ' '.join(t)

drow = "".join(
  f"<tr class='{'hit' if n==POSE_BEST else ''}'><td>{esc(n)}</td><td>{d}</td>"
  f"<td>{tag(n,d)}</td></tr>" for n,_,d in res)

panels = ""
for n, asc, d in res:
    ov = overlay(HAND, asc)
    border = '#cdeccf' if n == POSE_BEST else ('#244a26' if d == best else None)
    hit = f' style="border-color:{border};"' if border else ''
    col = '#bfe6c2' if n == POSE_BEST else None
    panels += (f'<div class="card"{hit}><h2>{esc(n)} · δ={d}</h2>'
               f'{pre(asc,12,1.12,col)}'
               f'<div class="metr">overlap map (# both · - drawing · + photo):</div>'
               f'{pre(ov,12,1.12)}</div>')

mirror_d = dict((n,d) for n,_,d in res)[POSE_BEST]
body3 = f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
 {card('the drawing (target)', pre(HAND,16,1.12,'#bfe6c2'), mline(HM))}
 {card('distances — and where they mislead', f'<table><tr><th>alignment</th><th>δ (ink-mask)</th><th></th></tr>{drow}</table>'
        + '<div class="metr" style="margin-top:12px;">δ = fraction of cells whose ink/blank state disagrees. 0 = identical footprint.</div>')}
</div>
<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:14px;padding:8px 32px 8px;">{panels}</div>
<div class="note amber"><b>The metric disagrees with the eye — and the eye is right.</b> Mirror (vertical axis) gives the best <b>pose</b> match: head and body axis line up with the drawing. Yet its δ is the <b>worst</b> ({mirror_d}), while δ prefers flip-top/bottom ({best}), which looks nothing like the drawing. So δ is not measuring what we mean by "closer."<br><br>
Why it fails: binarising every glyph to ink/blank collapses <b>three unrelated mismatches into one number</b> — (1) <b>outline vs fill</b>: the apehex cat is a line drawing, the photo→ASCII is a solid silhouette, so they disagree on interior cells even when perfectly posed; (2) <b>pose</b>; (3) <b>identity</b> (two different cats). A scalar that can't separate these rewards accidental ink coincidence, which is why a <i>better</i> pose can score <i>worse</i>.<br><br>
<b>Conclusion of the pixel era:</b> cell-overlap is the wrong distance for "same concept." Carry the <b>mirror</b> alignment forward (it's the right pose by eye) and measure concept distance where pose and outline-vs-fill stop mattering — Tribev2 activations, step 4.</div>"""
(LAB/'step3_pose_delta.html').write_text(shell('3',
  'Step 3 — pose & delta', 'A crude ink-mask distance, measured under each rigid pose transform — and the case where it disagrees with what you can plainly see.', body3))

# ── STEP 4 · SAM3 segmentation ────────────────────────────────────────────────
from transforms import fill as _fill
HF = _fill(HAND)
SAM = LAB / 'sam'
def b64f(p): return base64.b64encode((SAM/p).read_bytes()).decode()
mask_img   = Image.open(SAM/'mask.png').convert('L')
def sam_sil(op):
    im = mask_img.transpose(op) if op is not None else mask_img
    return image_to_ascii(im, size=(TW,TH))         # cat(bright)->ink, bg(black)->space
s4cands = [('unaligned',None),('mirror',T.FLIP_LEFT_RIGHT),('flip t/b',T.FLIP_TOP_BOTTOM),
           ('rotate 90°',T.ROTATE_90),('rotate 270°',T.ROTATE_270)]
old_thr = {'unaligned':0.391,'mirror':0.464,'flip t/b':0.333,'rotate 90°':0.453,'rotate 270°':0.417}
s4 = [(n, sam_sil(op), delta(HF, sam_sil(op))) for n,op in s4cands]
s4_best = min(s4, key=lambda r: r[2])[2]
MIRROR = next(a for n,a,_ in s4 if n=='mirror')
s4rows = "".join(
  f"<tr class='{'hit' if n=='mirror' else ''}'><td>{esc(n)}</td><td>{d}</td><td>{old_thr[n]}</td>"
  f"<td>{('<span style=\"color:#cdeccf;\">◀ best pose (eye)</span> ' if n=='mirror' else '')}"
  f"{('<span style=\"color:#9aa0aa;\">δ-min</span>' if d==s4_best else '')}</td></tr>" for n,_,d in s4)
body4 = f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;padding:18px 32px 8px;">
 {card('source photo', f'<div class="photo-wrap"><img src="data:image/png;base64,{b64f("photo.png")}"></div>', '500×306')}
 {card('SAM3 mask · prompt "cat"', f'<div class="photo-wrap"><img src="data:image/png;base64,{b64f("mask.png")}"></div>', 'coverage 0.196 · facebook/sam3 on 7a72')}
 {card('cutout (background removed)', f'<div class="photo-wrap"><img src="data:image/png;base64,{b64f("cutout.png")}"></div>', 'real segmentation, not a threshold')}
</div>
<div style="display:grid;grid-template-columns:1.3fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
 {card('δ vs filled drawing — SAM3 vs the old brightness threshold',
       f'<table><tr><th>alignment</th><th>SAM3 δ</th><th>threshold δ</th><th></th></tr>{s4rows}</table>'
       + '<div class="metr" style="margin-top:12px;">fill-vs-fill: SAM3 silhouette against the flood-filled drawing. Lower = better footprint match.</div>')}
 {card('mirror silhouette (best pose by eye) · overlap',
       pre(MIRROR,13,1.12,'#bfe6c2') + '<div class="metr">overlay vs filled drawing (# both · - drawing · + sam):</div>'
       + pre(overlay(HF, MIRROR),12,1.12))}
</div>
<div class="note green"><b>Segmentation paid off where it counts.</b> Replacing the brightness threshold with a real SAM3 mask moved <b>mirror</b> — your best-pose-by-eye — from δ=0.464 (worst) to {dict((n,d) for n,_,d in s4)['mirror']} (near-best). The old threshold was leaking background ink that <i>specifically</i> punished the correct pose; clean segmentation removed it and mirror snapped into contention. The pipeline <b>segment → img2ascii → overlap</b> works.<br><br>
<b>Honest caveat:</b> rotate-270° still edges mirror ({s4_best}). The drawn cat is sitting (vertical), the photo cat is lying (horizontal) — rotating it vertical coincidentally matches the sitting silhouette's <i>aspect ratio</i>. At 23×12 the metric rewards that coincidence over true pose. Pixel overlap is cleaner now, but still not a concept metric. That is step 5: Tribev2.</div>"""
(LAB/'step4_segmentation.html').write_text(shell('4',
  'Step 4 — SAM3 segmentation', 'Replace the brightness threshold with a real mask (facebook/sam3, prompt "cat"), then redo the pose overlap. Better input, less-wrong metric.', body4))

# ── STEP 5 · Tribev2 brain space ──────────────────────────────────────────────
import json as _json, numpy as _np
TR = LAB / 'tribe'
tres = _json.loads((LAB/'tribe_results.json').read_text())
cos, reg = tres['cosine'], tres['regions']
S5 = [('A','hand_cat','ASCII','cat'),('B','photo_cat','photo','cat'),
      ('C','ascii_house','ASCII','building'),('D','photo_house','photo','building')]
full = {k:f"{k} {n}" for k,n,_,_ in S5}                          # exact analyze_tribe keys
lbl = {k:f"{k} {n.replace('_',' ')}" for k,n,_,_ in S5}          # display only
def cd(a,b): return cos[f"{full[a]}|{full[b]}"]
def b64png(n): return base64.b64encode((TR/f'{n}.png').read_bytes()).decode()

# colour scale for distance: green(near)->red(far)
def dcell(v):
    t=max(0,min(1,v/0.7)); r=int(40+t*150); g=int(150-t*110)
    return f'<td style="background:rgb({r},{g},60);color:#0d0f12;font-weight:600;text-align:center;">{v:.3f}</td>'
mhdr="".join(f"<th>{k}</th>" for k,_,_,_ in S5)
mrows=""
for k,_,_,_ in S5:
    mrows+=f"<tr><th style='text-align:left;'>{lbl[k]}</th>"+"".join(dcell(cd(k,j)) for j,_,_,_ in S5)+"</tr>"

sc=[cd('A','B'),cd('C','D')]; sm=[cd('A','C'),cd('B','D')]
keys=['face_ffa','place_ppa','visual_ventral','visual_early']
def rcell(k,grp):
    v=reg[full[k]][grp]; pos=v>0
    col='#4ade80' if pos else '#f87171'
    return f'<td style="text-align:right;color:{col};font-family:monospace;">{v:+.3f}</td>'
rrows=""
for k,n,med,con in S5:
    rrows+=(f"<tr><td>{lbl[k]} <span style='color:#5d636d;'>· {con}/{med}</span></td>"
            +"".join(rcell(k,g) for g in keys)+"</tr>")

cards5="".join(
  f'<div class="card"><h2>{k} · {con} · {med}</h2>'
  f'<div class="photo-wrap"><img style="max-height:150px;" src="data:image/png;base64,{b64png(n)}"></div></div>'
  for k,n,med,con in S5)

body5=f"""<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;padding:18px 32px 8px;">{cards5}</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
 {card('cosine distance · 20484-vertex brain space',
   f'<table style="width:100%;"><tr><th></th>{mhdr}</tr>{mrows}</table>'
   +'<div class="metr" style="margin-top:10px;">green = close, red = far. Each artifact = mean over 6 TRs of the predicted whole-brain BOLD.</div>')}
 {card('category-selective regions',
   f'<table style="width:100%;"><tr><th style="text-align:left;">artifact</th><th>FFA</th><th>PPA</th><th>ventral</th><th>early</th></tr>{rrows}</table>'
   +'<div class="metr" style="margin-top:10px;">FFA = face/animate · PPA = place. Green positive, red negative.</div>')}
</div>
<div class="note amber"><b>The number that matters is A–C = {cd('A','C'):.3f}.</b> The ASCII cat and the ASCII house are the <b>same point</b> in brain space — TRIBE cannot tell them apart. Both sit at negative FFA: read as flat, non-animate marks. V-JEPA2 was trained on natural video; to it, "sparse white glyphs on black" is a single texture, and the cat-vs-house content carried in the glyph pattern is <b>invisible</b>.<br><br>
<b>But on photos it works.</b> photo-cat drives FFA highest ({reg[full['B']]['face_ffa']:+.3f} — cat = animate/face), photo-house drives PPA higher than the cat does ({reg[full['D']]['place_ppa']:+.3f} vs {reg[full['B']]['place_ppa']:+.3f} — house = place), and they separate ({cd('B','D'):.3f}) exactly as category-selective neuroscience predicts. The encoder represents <i>concept</i> — for natural images.<br><br>
<b>So the wall is located.</b> Same-concept-across-medium = {_np.mean(sc):.3f}; same-medium = {_np.mean(sm):.3f}. It reads as "medium dominates," but the truth is sharper: <b>a natural-vision brain encoder does not perceive ASCII as depiction at all.</b> Pixel metrics (steps 0–4) couldn't bridge ascii↔photo; now we know a pretrained brain encoder can't either — not because the metric is wrong, but because ASCII is out-of-distribution for what the encoder learned to see. The bridge has to be <i>built</i>, not assumed: convert ASCII into something photo-like (the silhouette/segmentation pipeline, or diffusion render) so the encoder can read it — then re-measure.</div>"""
(LAB/'step5_brain_space.html').write_text(shell('5',
  'Step 5 — Tribev2 brain space', 'Score all four artifacts through TRIBE v2, measure distance in 20484-vertex brain space. Does the brain see concept across the ascii/photo gap?', body5))

# ── STEP 6 · resolution journey ───────────────────────────────────────────────
lad = _json.loads((LAB/'ladder_results.json').read_text())
def b64any(p): return base64.b64encode(Path(p).read_bytes()).decode()
LCOLS=[500,200,100,50,23]
tj={d['name']:d for d in lad['traj']}
def jcell(v, ref, warm=False):
    return f'<td style="text-align:right;font-family:monospace;color:{"#4ade80" if v>0 else "#f87171"};">{v:+.3f}</td>'
jrows=""
for c in LCOLS:
    d=tj[f'ascii {c}']
    jrows+=(f"<tr><td>ascii {c}</td><td style='text-align:right;font-family:monospace;color:#00d4ff;'>{d['d_real']:.3f}</td>"
            f"{jcell(d['ffa'],0)}{jcell(d['ppa'],0)}</tr>")
photo_ffa=tj['REAL photo']['ffa']; hand_ffa=tj['HAND apehex']['ffa']
body6=f"""<div style="padding:18px 32px 4px;">
 {card('the ladder shown to TRIBE — img2ascii from photo-halftone (500) down to apehex size (23)',
   f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{b64any(LAB/"tribe/ladder_contact.png")}">')}
</div>
<div style="padding:8px 32px 4px;">
 {card('the journey through brain space',
   f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{b64any(LAB/"tribe/ladder_journey.png")}">')}
</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
 {card('distance to the real photo · the cat signal (FFA)',
   f'<table style="width:100%;"><tr><th style="text-align:left;">img2ascii</th><th>d→REAL</th><th>FFA</th><th>PPA</th></tr>{jrows}</table>'
   +f'<div class="metr" style="margin-top:10px;">reference FFA — REAL photo {photo_ffa:+.3f} · HAND apehex {hand_ffa:+.3f}</div>')}
 {card('what the trajectory says',
   '<div style="font-size:13px;line-height:1.6;color:#a7d6a9;">'
   '<b style="color:#cdeccf;">There is a perceptual resolution cliff.</b> At cols=500 the img2ascii is a halftone of the photo and TRIBE still reads the cat: '
   f'FFA={tj["ascii 500"]["ffa"]:+.3f}, matching the real photo at {photo_ffa:+.3f}. The cat-signal survives to cols=200, then '
   f'<b style="color:#cdeccf;">collapses between 200 and 100</b> (FFA {tj["ascii 200"]["ffa"]:+.3f} → {tj["ascii 100"]["ffa"]:+.3f}, distance jumps {tj["ascii 200"]["d_real"]:.2f} → {tj["ascii 100"]["d_real"]:.2f}). '
   'Below the cliff the point drifts into the abstract-marks regime.</div>')}
</div>
<div class="note green"><b>This resolves the step-5 confound.</b> Step 5 fed TRIBE a <i>thin, small</i> ASCII render and concluded the encoder is blind to ASCII. Not quite: at a resolution it can resolve, <b>TRIBE does perceive the concept in img2ascii</b> — cols=500 sits right next to the real photo in the PCA map, with a matching FFA. The "blindness" was largely <b>rendering resolution</b>, exactly as your question suspected.<br><br>
<b>But the apehex art lives below the cliff.</b> Hand-drawn apehex (23-wide, thin strokes) and the machine img2ascii at 23 both land far from the photo with the cat-signal gone — and the hand-drawn point is the most extreme outlier of all (FFA {hand_ffa:+.3f}). So the original instinct held in a precise way: a line-drawing cat is unreadable to a natural-vision encoder <b>not because ASCII is special, but because it is below the resolution where depiction survives.</b><br><br>
<b>The constructive consequence:</b> to make ASCII brain-readable you do not need a new encoder — you need to push it back above the cliff. img2ascii at ≥200 cols, or a filled/shaded render, or a diffusion up-render, all move it back toward the photo manifold. The cliff is the design target.</div>"""
(LAB/'step6_resolution_journey.html').write_text(shell('6',
  'Step 6 — resolution journey', 'img2ascii from photo-halftone down to apehex size, each scored through TRIBE. Map the path through brain space and find where the photo-percept dies.', body6))

# ── STEP 7 · TRIBE vs Gemini ──────────────────────────────────────────────────
cmp = _json.loads((LAB/'compare_results.json').read_text())
C7=["REAL photo","ascii 500","ascii 200","ascii 100","ascii 50","ascii 23","HAND apehex"]
def mc(v): return f'<td style="text-align:right;font-family:monospace;color:{"#4ade80" if v>0 else "#f87171"};">{v:+.3f}</td>'
c7rows=""
for k in C7:
    c7rows+=f"<tr><td>{k}</td>{mc(cmp['tribe_margin'][k])}{mc(cmp['gemini_margin'][k])}</tr>"
body7=f"""<div style="padding:18px 32px 6px;">
 {card('image cat-margin as the render degrades — same metric, both models',
   f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{base64.b64encode((LAB/"tribe/model_compare.png").read_bytes()).decode()}">')}
</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:6px 32px 8px;align-items:start;">
 {card('cat-margin = sim(·,cat) − sim(·,house)',
   f'<table style="width:100%;"><tr><th style="text-align:left;">render</th><th>TRIBEv2</th><th>Gemini-2</th></tr>{c7rows}</table>'
   +'<div class="metr" style="margin-top:10px;">positive = reads more cat than house · negative = mis-reads as house</div>')}
 {card('the answer',
   '<div style="font-size:13px;line-height:1.6;color:#a7d6a9;">'
   '<b style="color:#cdeccf;">Gemini perceives catness far lower — because it never inverts.</b> '
   'Both lose confidence as the cat dissolves, but the failure modes differ in kind:<br>'
   '<b style="color:#7fd4ff;">TRIBEv2</b> is sharper at high res (halftone margin 0.318 vs Gemini 0.166) '
   'then <b style="color:#f87171;">falls off a cliff at ~150 cols and inverts</b> — below it, the ascii cat reads as more <i>house</i> than cat (−0.23 → −0.30). Confident, then confidently wrong.<br>'
   '<b style="color:#fbbf24;">Gemini-2</b> decays gently to a <b>positive plateau (~0.08) and never crosses zero</b>, '
   'even for the hand-drawn apehex cat. Never very sure on stylised art, but never wrong.</div>')}
</div>
<div class="note green"><b>Is "which perceives catness better at low res" the right question?</b> Almost — it needs one refinement. Both decline, so the distinguishing fact isn't the height of the curve, it is <b>whether it crosses zero</b>. The curves <b>cross at ~cols 200</b>: above it TRIBE is the stronger cat-detector; below it TRIBE <b>inverts</b> while Gemini holds. So the precise answer: <b>TRIBE wins on photo-like renders, Gemini wins on stylised/low-res renders</b>, and only Gemini keeps a correct (positive) read all the way down to hand-drawn ASCII.<br><br>
<b>Why, and why it matters for the dream:</b> TRIBE learned from naturalistic movies — a halftone is in-distribution, a line drawing is not, so it doesn't just fail, it mis-classifies. Gemini learned from web-scale data <i>including</i> drawings, memes, and ASCII — so the apehex cat is something it has effectively seen before, and it stays on the right side of zero. <b>For making ASCII art legible to a machine, the semantic web-trained embedder is the right substrate; the perceptual brain-encoder is the wrong tool below the cliff.</b> Two different instruments, and we now know exactly which regime each owns.</div>"""
(LAB/'step7_model_compare.html').write_text(shell('7',
  'Step 7 — TRIBE vs Gemini', 'Same ladder, same cat-margin metric, two encoders. Where does each stop perceiving the cat — and do they fail the same way?', body7))

# ── index ─────────────────────────────────────────────────────────────────────
items = "".join(
  f'<a class="ix" href="{f}"><span class="n">{n}</span><span class="d">{esc(d)}</span></a>'
  for f, n, d in PAGES)
idx = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>ascii-tribe-lab</title>
<style>
 :root {{ color-scheme:dark; }}
 body {{ margin:0; background:#0d0f12; color:#d7dae0; font-family:-apple-system,system-ui,sans-serif; }}
 header {{ padding:40px 36px 8px; }} h1 {{ margin:0; font-size:24px; }}
 .sub {{ color:#8b919c; font-size:14px; margin-top:10px; max-width:720px; line-height:1.6; }}
 .list {{ padding:18px 36px 40px; display:flex; flex-direction:column; gap:10px; max-width:720px; }}
 .ix {{ display:flex; gap:18px; align-items:baseline; text-decoration:none; background:#15181d;
        border:1px solid #23272e; border-radius:10px; padding:16px 20px; }}
 .ix:hover {{ border-color:#7d96d6; }}
 .ix .n {{ color:#7d96d6; font-weight:700; font-size:18px; font-family:"DejaVu Sans Mono",monospace; }}
 .ix .d {{ color:#d7dae0; font-size:15px; }}
</style></head><body>
<header><h1>ascii-tribe-lab</h1>
<div class="sub">Closing the gap between a hand-drawn ASCII cat (apehex) and a real photograph, one observable, tested transform at a time — toward measuring the delta in concept space. Read the steps in order.</div></header>
<div class="list">{items}</div>
</body></html>"""
(LAB/'index.html').write_text(idx)

print("pose/delta results:")
for n,_,d in res: print(f"  {n:22} δ={d}")
print("\nwrote:", *[p for p,_,_ in PAGES], "index.html")
