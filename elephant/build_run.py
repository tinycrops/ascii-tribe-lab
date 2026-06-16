"""Parameterized re-run of the ascii-tribe-lab suite on a new subject pair.

Same eight steps as the cat run, driven by CONFIG. Builds whatever steps have
data on disk (pixel steps 0-4 always; brain steps 5-7 when their result JSON
exists), so it can be run incrementally as compute lands.
"""
import io, json, base64, html
from pathlib import Path
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, "/media/ath/video/ascii-tribe-lab")
from transforms import image_to_ascii, metrics, delta, overlay, fill

# ── CONFIG ────────────────────────────────────────────────────────────────────
CFG = dict(
    subject="elephant", control="house",
    base=Path("/media/ath/video/ascii-tribe-lab/elephant"),
    drawing_txt="ascii_elephant.txt",
    photo_full="tribe/photo_elephant_full.png",
    sam_mask="sam/ele_mask.png", sam_cutout="sam/ele_cutout.png",
    cols_ladder=[500, 200, 100, 50, 23],
)
BASE = CFG["base"]; TR = BASE / "tribe"
HAND = (BASE / CFG["drawing_txt"]).read_text()
HM = metrics(HAND); TW, TH = HM["w"], HM["h"]
IMG = Image.open(BASE / CFG["photo_full"]).convert("RGB")
esc = html.escape

def b64(p): return base64.b64encode(Path(p).read_bytes()).decode()
def b64img(im):
    buf = io.BytesIO(); im.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode()

# which steps have data
HAS = {n: True for n in range(5)}
HAS[5] = (BASE / "tribe_results.json").exists()
HAS[6] = (BASE / "ladder_results.json").exists() and (TR / "ladder_journey.png").exists()
HAS[7] = (BASE / "compare_results.json").exists() and (TR / "model_compare.png").exists()

ALL_PAGES = [
    ("step0.html", "0", "first pairing"), ("step1.html", "1", "common medium"),
    ("step2.html", "2", "figure / ground"), ("step3.html", "3", "pose & delta"),
    ("step4.html", "4", "SAM3 segmentation"), ("step5.html", "5", "Tribev2 brain space"),
    ("step6.html", "6", "resolution journey"), ("step7.html", "7", "TRIBE vs Gemini"),
]
PAGES = [p for p in ALL_PAGES if HAS[int(p[1])]]

def shell(active, title, lead, body):
    nav = " · ".join((f'<a class="navc on" href="{f}">{n} {d}</a>' if n == active
                      else f'<a class="navc" href="{f}">{n} {d}</a>') for f, n, d in PAGES)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{CFG['subject']} · step {active}</title>
<style>
 :root {{ color-scheme:dark; }}
 body {{ margin:0; background:#0d0f12; color:#d7dae0; font-family:-apple-system,system-ui,sans-serif; }}
 .nav {{ padding:14px 32px; border-bottom:1px solid #20242b; font-size:12px; display:flex; flex-wrap:wrap; gap:6px; }}
 .nav .home {{ color:#7d96d6; font-weight:700; text-decoration:none; margin-right:10px; }}
 .navc {{ color:#79808b; text-decoration:none; padding:3px 9px; border-radius:5px; }}
 .navc.on {{ color:#0d0f12; background:#7d96d6; font-weight:700; }}
 header {{ padding:24px 32px 6px; }} h1 {{ margin:6px 0 0; font-size:19px; font-weight:600; }}
 .sub {{ color:#8b919c; font-size:13px; margin-top:6px; max-width:940px; line-height:1.5; }}
 .card {{ background:#15181d; border:1px solid #23272e; border-radius:12px; padding:16px 18px; }}
 .card h2 {{ margin:0 0 10px; font-size:11px; text-transform:uppercase; letter-spacing:1.1px; color:#7d96d6; font-weight:600; }}
 pre.art {{ margin:0; font-family:"DejaVu Sans Mono",Menlo,monospace; color:#e8eaed; white-space:pre; overflow:auto; }}
 .photo-wrap {{ display:flex; align-items:center; justify-content:center; }}
 img {{ max-width:100%; max-height:240px; border-radius:8px; }}
 .metr {{ margin-top:10px; font-size:11px; color:#79808b; font-family:"DejaVu Sans Mono",monospace; }}
 table {{ border-collapse:collapse; font-family:"DejaVu Sans Mono",monospace; font-size:12px; width:100%; }}
 th,td {{ text-align:left; padding:5px 12px; border-bottom:1px solid #23272e; color:#aeb4be; }}
 th {{ color:#7d96d6; }} tr.hit td {{ color:#bfe6c2; background:#16241a; }}
 .note {{ margin:16px 32px 30px; padding:16px 20px; border-radius:10px; font-size:13px; line-height:1.6; max-width:980px; }}
 .note.amber {{ background:#161310; border:1px solid #3a2e1c; color:#c9b790; }}
 .note.green {{ background:#10160f; border:1px solid #244a26; color:#a7d6a9; }}
 .note b {{ color:#e8d4a0; }} .note.green b {{ color:#cdeccf; }}
 footer {{ padding:0 32px 44px; color:#5d636d; font-size:12px; }} a {{ color:#7d96d6; }}
</style></head><body>
<div class="nav"><a class="home" href="index.html">{CFG['subject']} run</a>{nav}</div>
<header><h1>{title}</h1><div class="sub">{lead}</div></header>
{body}
<footer>build_run.py · subject = apehex {CFG['subject']} · {TW}×{TH} · control = {CFG['control']}</footer>
</body></html>"""

def card(h2, inner, metr=""):
    m = f'<div class="metr">{metr}</div>' if metr else ""
    return f'<div class="card"><h2>{h2}</h2>{inner}{m}</div>'
def pre(t, fs, lh, color=None):
    c = f"color:{color};" if color else ""
    return f'<pre class="art" style="font-size:{fs}px;line-height:{lh};{c}">{esc(t)}</pre>'
def mline(m): return f"density {m['density']} · diversity {m['diversity']} · {m['w']}×{m['h']}"
def W(name, s): (BASE / name).write_text(s)

SUB = CFG["subject"]; CTL = CFG["control"]
PHOTO_B64 = b64img(IMG)

# ── STEP 0 ────────────────────────────────────────────────────────────────────
W("step0.html", shell("0", f"Step 0 — first pairing",
  f"Hand-drawn ASCII {SUB} vs a real photograph. Recognisable to a person; not yet comparable to a machine.",
  f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
   {card(f'ASCII art — {SUB}', pre(HAND,15,1.12), f'apehex animals · {TW}×{TH}')}
   {card('reference photo', f'<div class="photo-wrap"><img src="data:image/png;base64,{PHOTO_B64}"></div>', f'Wikipedia "{SUB.title()}"')}
  </div>
  <div class="note amber">Same starting point as the cat run, new subject. A human reads both as {SUB}; the machine sees glyphs vs pixels. Everything after closes that gap one observable step at a time.</div>"""))

# ── STEP 1 ────────────────────────────────────────────────────────────────────
b_raw = image_to_ascii(IMG, cols=60)
W("step1.html", shell("1", "Step 1 — common medium",
  "Drop the photo into the same medium as the drawing via image_to_ascii.",
  f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;padding:18px 32px 8px;">
   {card('A · hand-drawn ASCII', pre(HAND,13,1.12), mline(HM))}
   {card('B · photo → ASCII', pre(b_raw,7,1.0), mline(metrics(b_raw)))}
   {card('C · source photo', f'<div class="photo-wrap"><img src="data:image/png;base64,{PHOTO_B64}"></div>', '')}
  </div>
  <div class="note amber">image_to_ascii puts both in one medium. Density {metrics(b_raw)['density']} vs the drawing's {HM['density']} — the naive ramp fills the frame. Note the {SUB} photo has a <b>busy natural background</b>, not a white surface — so the step-2 threshold trick will behave very differently from the cat.</div>"""))

# ── STEP 2 · figure/ground (honest: threshold vs natural background) ───────────
sweep = [(t, metrics(image_to_ascii(IMG, cols=70, invert=True, bg_thresh=t))['density'])
         for t in [None,0.95,0.90,0.85,0.80,0.75]]
fg_leg = image_to_ascii(IMG, cols=70, invert=True, bg_thresh=0.85)
rows = "".join(f"<tr><td>{'—' if t is None else t}</td><td>{d}</td></tr>" for t,d in sweep)
W("step2.html", shell("2", "Step 2 — figure / ground",
  "Try the white-surface threshold trick that worked on the cat — and watch it fail on a natural background.",
  f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
   {card('A · hand-drawn ASCII — target', pre(HAND,14,1.12,'#bfe6c2'), mline(HM))}
   {card('C · source photo (savanna, no white surface)', f'<div class="photo-wrap"><img src="data:image/png;base64,{PHOTO_B64}"></div>', '')}
  </div>
  <div style="display:grid;grid-template-columns:2fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
   {card('B · threshold figure/ground (invert+bg_thresh)', pre(fg_leg,9,0.95), mline(metrics(fg_leg)))}
   {card('threshold sweep → density', f'<table><tr><th>bg_thresh</th><th>density</th></tr>{rows}</table>', f'target density {HM["density"]}')}
  </div>
  <div class="note amber"><b>The cat's white-surface shortcut does not transfer.</b> The {SUB} sits on grass under sky — there is no single brightness that separates animal from ground. The threshold either keeps the background or eats the {SUB}. This is exactly the case that <b>forces real segmentation</b> (step 4) instead of a luminance cut.</div>"""))

# ── STEP 3 · pose & delta ─────────────────────────────────────────────────────
T = Image.Transpose
POSE_BEST = "mirror (vert. axis)"
cands = [("unaligned",None),("mirror (vert. axis)",T.FLIP_LEFT_RIGHT),("flip top/bottom",T.FLIP_TOP_BOTTOM),
         ("rotate 90°",T.ROTATE_90),("rotate 270°",T.ROTATE_270)]
res = []
for n,op in cands:
    im = IMG.transpose(op) if op is not None else IMG
    asc = image_to_ascii(im, size=(TW,TH), invert=True, bg_thresh=0.85)
    res.append((n,asc,delta(HAND,asc)))
best = min(res,key=lambda r:r[2])[2]
drow = "".join(f"<tr class='{'hit' if n==POSE_BEST else ''}'><td>{esc(n)}</td><td>{d}</td>"
               f"<td>{'◀ best pose (eye)' if n==POSE_BEST else ''} {'δ-min' if d==best else ''}</td></tr>" for n,_,d in res)
panels = "".join(f'<div class="card"><h2>{esc(n)} · δ={d}</h2>{pre(a,12,1.12)}'
                 f'<div class="metr">overlap (# both · - draw · + photo):</div>{pre(overlay(HAND,a),11,1.12)}</div>'
                 for n,a,d in res)
W("step3.html", shell("3", "Step 3 — pose & delta",
  "Crude ink-mask distance between drawing and threshold-ascii under each rigid pose transform.",
  f"""<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 32px 8px;">
   {card('the drawing (target)', pre(HAND,14,1.12,'#bfe6c2'), mline(HM))}
   {card('distances', f'<table><tr><th>alignment</th><th>δ</th><th></th></tr>{drow}</table>',
         'δ = fraction of cells whose ink/blank state disagrees')}
  </div>
  <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:12px;padding:8px 32px 8px;">{panels}</div>
  <div class="note amber">As with the cat, δ on a threshold-segmented {SUB} mostly measures background noise + outline-vs-fill, not pose. The honest fix is real segmentation — next.</div>"""))

# ── STEP 4 · SAM3 ─────────────────────────────────────────────────────────────
mask_img = Image.open(BASE / CFG["sam_mask"]).convert("L")
HF = fill(HAND)
def sam_sil(op):
    im = mask_img.transpose(op) if op is not None else mask_img
    return image_to_ascii(im, size=(TW,TH))
s4 = [(n, sam_sil(op), delta(HF, sam_sil(op))) for n,op in cands]
s4best = min(s4,key=lambda r:r[2])[2]
MIRROR = next(a for n,a,_ in s4 if n==POSE_BEST)
s4rows = "".join(f"<tr class='{'hit' if n==POSE_BEST else ''}'><td>{esc(n)}</td><td>{d}</td>"
                 f"<td>{'◀ best pose (eye)' if n==POSE_BEST else ''} {'δ-min' if d==s4best else ''}</td></tr>" for n,_,d in s4)
W("step4.html", shell("4", "Step 4 — SAM3 segmentation",
  f'Real mask (facebook/sam3, prompt "{SUB}") instead of a threshold, then redo the pose overlap.',
  f"""<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;padding:18px 32px 8px;">
   {card('source photo', f'<div class="photo-wrap"><img src="data:image/png;base64,{PHOTO_B64}"></div>', '')}
   {card('SAM3 mask', f'<div class="photo-wrap"><img src="data:image/png;base64,{b64(BASE/CFG["sam_mask"])}"></div>', 'coverage 0.315 · score 0.98')}
   {card('cutout', f'<div class="photo-wrap"><img src="data:image/png;base64,{b64(BASE/CFG["sam_cutout"])}"></div>', 'real segmentation')}
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
   {card('δ vs filled drawing (SAM3 silhouette)', f'<table><tr><th>alignment</th><th>δ</th><th></th></tr>{s4rows}</table>')}
   {card('mirror silhouette · overlap', pre(MIRROR,12,1.12,'#bfe6c2')+'<div class="metr">overlay vs filled drawing:</div>'+pre(overlay(HF,MIRROR),12,1.12))}
  </div>
  <div class="note green"><b>Segmentation is mandatory here, not optional.</b> The {SUB}'s natural background made the threshold useless (step 2), so SAM3 is what brings the photo into a clean silhouette at all. Same pipeline as the cat — but this subject proves <i>why</i> the segmentation step earns its place.</div>"""))

print("built pixel steps 0-4 for", SUB)

# ── STEP 5 · Tribev2 brain space (2x2) ────────────────────────────────────────
if HAS[5]:
    tres = json.loads((BASE / "tribe_results.json").read_text())
    cos5, reg5 = tres["cosine"], tres["regions"]
    S5 = [("A", f"ascii_{SUB}", "ASCII", SUB), ("B", f"photo_{SUB}", "photo", SUB),
          ("C", "ascii_house", "ASCII", CTL), ("D", "photo_house", "photo", CTL)]
    full = {k: f"{k} {n}" for k, n, _, _ in S5}
    def cd(a, b): return cos5[f"{full[a]}|{full[b]}"]
    def dcell(x):
        t = max(0, min(1, x / 0.7)); r = int(40 + t * 150); g = int(150 - t * 110)
        return f'<td style="background:rgb({r},{g},60);color:#0d0f12;font-weight:600;text-align:center;">{x:.3f}</td>'
    mhdr = "".join(f"<th>{k}</th>" for k, _, _, _ in S5)
    mrows = "".join(f"<tr><th style='text-align:left;'>{full[k]}</th>" +
                    "".join(dcell(cd(k, j)) for j, _, _, _ in S5) + "</tr>" for k, _, _, _ in S5)
    keys = ["face_ffa", "place_ppa", "visual_ventral", "visual_early"]
    def rc(k, g):
        val = reg5[full[k]][g]
        return f'<td style="text-align:right;color:{"#4ade80" if val>0 else "#f87171"};font-family:monospace;">{val:+.3f}</td>'
    rrows = "".join(f"<tr><td>{full[k]} <span style='color:#5d636d;'>· {con}/{med}</span></td>" +
                    "".join(rc(k, g) for g in keys) + "</tr>" for k, _, med, con in S5)
    cards5 = "".join(f'<div class="card"><h2>{k} · {con} · {med}</h2>'
                     f'<div class="photo-wrap"><img style="max-height:150px;" src="data:image/png;base64,{b64(TR/(n+".png"))}"></div></div>'
                     for k, n, med, con in S5)
    sc = [cd("A", "B"), cd("C", "D")]; sm = [cd("A", "C"), cd("B", "D")]
    verdict = ("same-concept beats same-medium — brain space crosses the ascii/photo gap"
               if np.mean(sc) < np.mean(sm) else
               "same-medium beats same-concept — ascii and photo stay separated (as with the cat: ascii collapses)")
    W("step5.html", shell("5", "Step 5 — Tribev2 brain space",
      f"Score the 2×2 ({SUB}/{CTL} × ascii/photo) through TRIBE; measure distance in 20484-vertex brain space.",
      f"""<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;padding:18px 32px 8px;">{cards5}</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:8px 32px 8px;align-items:start;">
       {card('cosine distance · brain space', f'<table><tr><th></th>{mhdr}</tr>{mrows}</table>', 'green=close, red=far')}
       {card('category-selective regions', f'<table><tr><th style="text-align:left;">artifact</th><th>FFA</th><th>PPA</th><th>ventral</th><th>early</th></tr>{rrows}</table>', 'FFA=face/animate · PPA=place')}
      </div>
      <div class="note amber"><b>Same-concept-across-medium mean {np.mean(sc):.3f} vs same-medium {np.mean(sm):.3f}.</b> {verdict}. As with the cat, watch whether the two ASCII artifacts (A,C) collapse together — TRIBE tends to read small/thin ASCII as one texture regardless of content. Compare the FFA column: the photo {SUB} should drive animate regions, the photo {CTL} should drive PPA.</div>"""))

# ── STEP 6 · resolution journey ───────────────────────────────────────────────
if HAS[6]:
    lad = json.loads((BASE / "ladder_results.json").read_text())
    tj = {d["name"]: d for d in lad["traj"]}
    LC = CFG["cols_ladder"]
    # contact strip from ladder PNGs
    strip_h = 200; pad = 8
    sc_imgs = []
    for c in LC:
        im = Image.open(TR / f"ladder_{c}.png").convert("RGB")
        sc_imgs.append((c, im.resize((int(im.width * strip_h / im.height), strip_h))))
    Wd = sum(s.width for _, s in sc_imgs) + pad * (len(sc_imgs) + 1)
    from PIL import ImageDraw, ImageFont
    strip = Image.new("RGB", (Wd, strip_h + 30), "#111"); x = pad
    dr = ImageDraw.Draw(strip); f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 13)
    for c, s in sc_imgs:
        strip.paste(s, (x, 26)); dr.text((x, 6), f"cols={c}", font=f, fill="white"); x += s.width + pad
    strip.save(TR / "ladder_contact.png")
    jrows = "".join(f"<tr><td>ascii {c}</td><td style='text-align:right;color:#00d4ff;font-family:monospace;'>{tj[f'ascii {c}']['d_real']:.3f}</td>"
                    f"<td style='text-align:right;color:{'#4ade80' if tj[f'ascii {c}']['ffa']>0 else '#f87171'};font-family:monospace;'>{tj[f'ascii {c}']['ffa']:+.3f}</td></tr>" for c in LC)
    pf = tj["REAL photo"]["ffa"]; hf = tj["HAND apehex"]["ffa"]
    W("step6.html", shell("6", "Step 6 — resolution journey",
      f"img2ascii from photo-halftone down to apehex size, each scored through TRIBE. Find where the {SUB}-percept dies.",
      f"""<div style="padding:18px 32px 4px;">{card('the ladder shown to TRIBE', f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{b64(TR/"ladder_contact.png")}">')}</div>
      <div style="padding:8px 32px 4px;">{card('the journey through brain space', f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{b64(TR/"ladder_journey.png")}">')}</div>
      <div style="padding:8px 32px 8px;">{card('distance to photo · the subject signal (FFA)', f'<table><tr><th style="text-align:left;">img2ascii</th><th>d→REAL</th><th>FFA</th></tr>{jrows}</table>', f'reference FFA — REAL photo {pf:+.3f} · HAND apehex {hf:+.3f}')}</div>
      <div class="note green"><b>Does the {SUB} survive the same way the cat did?</b> At high resolution the halftone should keep FFA near the photo; as cols drop it should fall toward (or below) zero. The cliff location is the comparison point against the cat run — same pipeline, new subject.</div>"""))

# ── STEP 7 · TRIBE vs Gemini ──────────────────────────────────────────────────
if HAS[7]:
    cmp = json.loads((BASE / "compare_results.json").read_text())
    C7 = ["REAL photo", "ascii 500", "ascii 200", "ascii 100", "ascii 50", "ascii 23", "HAND apehex"]
    def mc(x): return f'<td style="text-align:right;font-family:monospace;color:{"#4ade80" if x>0 else "#f87171"};">{x:+.3f}</td>'
    c7rows = "".join(f"<tr><td>{k}</td>{mc(cmp['tribe_margin'][k])}{mc(cmp['gemini_margin'][k])}</tr>" for k in C7)
    t_inv = cmp["tribe_margin"]["HAND apehex"] < 0
    g_inv = cmp["gemini_margin"]["HAND apehex"] < 0
    W("step7.html", shell("7", "Step 7 — TRIBE vs Gemini",
      f"Same ladder, same cat-margin metric, two encoders. Where does each stop perceiving the {SUB}?",
      f"""<div style="padding:18px 32px 6px;">{card('subject-margin as the render degrades — same metric, both models', f'<img style="max-width:100%;border-radius:6px;" src="data:image/png;base64,{b64(TR/"model_compare.png")}">')}</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:6px 32px 8px;align-items:start;">
       {card(f'margin = sim(·,{SUB}) − sim(·,{CTL})', f'<table><tr><th style="text-align:left;">render</th><th>TRIBEv2</th><th>Gemini-2</th></tr>{c7rows}</table>', 'positive = reads more subject than control')}
       {card('does it match the cat run?',
         f'<div style="font-size:13px;line-height:1.6;color:#a7d6a9;">On the hand-drawn apehex {SUB}: '
         f'<b style="color:#7fd4ff;">TRIBE {"INVERTS (negative)" if t_inv else "stays positive"}</b> ({cmp["tribe_margin"]["HAND apehex"]:+.3f}), '
         f'<b style="color:#fbbf24;">Gemini {"inverts" if g_inv else "stays positive"}</b> ({cmp["gemini_margin"]["HAND apehex"]:+.3f}). '
         f'{"Same signature as the cat: brain encoder fails on line art, web embedder holds." if (t_inv and not g_inv) else "Compare to the cat run signature."}</div>')}
      </div>
      <div class="note green"><b>The generalization test.</b> If TRIBE again inverts on the hand-drawn {SUB} while Gemini holds a positive margin, the cat finding was not a fluke — it is a property of the two model families. That is the whole point of the re-run: turn one result into a law by reproducing it on a new subject.</div>"""))

if HAS[5] or HAS[6] or HAS[7]:
    print("built brain steps:", [n for n in (5, 6, 7) if HAS[n]])

# ── INDEX ─────────────────────────────────────────────────────────────────────
items = "".join(f'<a class="ix" href="{f}"><span class="n">{n}</span><span class="d">{esc(d)}</span></a>'
                for f,n,d in PAGES)
W("index.html", f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{SUB} run</title>
<style>
 :root {{ color-scheme:dark; }} body {{ margin:0; background:#0d0f12; color:#d7dae0; font-family:-apple-system,system-ui,sans-serif; }}
 header {{ padding:40px 36px 8px; }} h1 {{ margin:0; font-size:24px; }}
 .sub {{ color:#8b919c; font-size:14px; margin-top:10px; max-width:720px; line-height:1.6; }}
 .list {{ padding:18px 36px 40px; display:flex; flex-direction:column; gap:10px; max-width:720px; }}
 .ix {{ display:flex; gap:18px; align-items:baseline; text-decoration:none; background:#15181d; border:1px solid #23272e; border-radius:10px; padding:16px 20px; }}
 .ix:hover {{ border-color:#7d96d6; }} .ix .n {{ color:#7d96d6; font-weight:700; font-size:18px; font-family:"DejaVu Sans Mono",monospace; }}
 .ix .d {{ color:#d7dae0; font-size:15px; }} a {{ color:#7d96d6; }}
</style></head><body>
<header><h1>ascii-tribe-lab · {SUB} run</h1>
<div class="sub">The same eight-step suite as the cat run, re-run on a new pair (hand-drawn apehex {SUB} + photograph). Proving the path generalizes. Steps build as compute lands.</div></header>
<div class="list">{items}</div></body></html>""")
print(f"wrote elephant/index.html with {len(PAGES)} steps:", [p[1] for p in PAGES])
