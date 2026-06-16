"""generate/embed_assembly.py — what is the RIGHT way to feed ASCII to Gemini
Embedding 2 (our proxy for a web-scale visual system)?

Gemini Embedding 2 is multimodal; the lab's working hypothesis is that an IMAGE
of the ASCII (the way a human sees it) embeds far more faithfully than the raw
character stream (the amoeba lesson: text-native ASCII embeds weakly). But "send
an image" hides choices — foreground/background colour, glyph size, antialiasing,
aspect — and we have never measured which assembly the model reads best.

This ablation answers it. For a few concepts with several real corpus drawings
each, we embed every drawing under each assembly and score how well the embedding
SEPARATES concepts:

  separation = mean cos(same-concept pair) − mean cos(different-concept pair)
  1-NN acc   = fraction of drawings whose nearest neighbour shares its concept

Higher = the embedding carries the concept, i.e. the model is "seeing" the art.
The winning assembly becomes the standard renderer for every coherence module.

Every vector is cached (coherence.embed_cached) so this is a one-time cost.

  HF_HUB_OFFLINE=1 python3 generate/embed_assembly.py
"""
from __future__ import annotations
import hashlib, io, json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import critic
import coherence as CO
from PIL import Image, ImageDraw, ImageFont

REPORT = LAB / "generate" / "embed_assembly.html"
SCORES = LAB / "generate" / "embed_assembly.json"
LABELS = ["a cat", "a heart", "a tree", "a fish"]
K = 3                                   # real drawings per concept
FONT = CO.FONT


def render(art: str, fg, bg, size: int, supersample: int = 1, pad: int = 10) -> bytes:
    """Rasterise ASCII to a PNG, cells sized from real font metrics. supersample
    renders larger then downsamples (antialiased glyph edges)."""
    lines = art.split("\n") or [""]
    ss = supersample
    try:
        font = ImageFont.truetype(FONT, size * ss)
    except Exception:
        font = ImageFont.load_default()
    asc, desc = font.getmetrics()
    ch = asc + desc
    try:
        cw = font.getlength("M")
    except Exception:
        cw = size * ss * 0.6
    ncols = max((len(l) for l in lines), default=1)
    W = int(math.ceil(ncols * cw)) + 2 * pad * ss
    H = len(lines) * ch + 2 * pad * ss
    img = Image.new("RGB", (max(W, 8), max(H, 8)), bg)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((pad * ss, pad * ss + i * ch), line, fill=fg, font=font)
    if ss > 1:
        img = img.resize((max(W // ss, 8), max(H // ss, 8)), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()


WHITE, BLACK, GREEN = (255, 255, 255), (0, 0, 0), (215, 255, 208)

# name -> (is_image, payload-builder). text is the baseline (raw char stream).
ASSEMBLIES = {
    "text_raw":          (False, lambda a: a),
    "img_green_on_black":(True,  lambda a: render(a, GREEN, BLACK, 14)),
    "img_white_on_black":(True,  lambda a: render(a, WHITE, BLACK, 14)),
    "img_black_on_white":(True,  lambda a: render(a, BLACK, WHITE, 14)),
    "img_hires_aa_wob":  (True,  lambda a: render(a, WHITE, BLACK, 22, supersample=2)),
}


def embed(art: str, name: str, is_img: bool, build) -> np.ndarray:
    key = f"asm_{name}_" + hashlib.sha1(art.encode('utf-8', 'replace')).hexdigest()[:16]
    if is_img:
        from google.genai import types
        contents = [types.Part.from_bytes(data=build(art), mime_type="image/png")]
    else:
        contents = [build(art)]
    return CO.embed_cached(contents, key)


def corpus_set():
    rb = critic.RetrievalBaseline()
    arts, concepts = [], []
    for lab in LABELS:
        for e in rb.exemplars(lab, k=K):
            if e["art"].strip():
                arts.append(e["art"]); concepts.append(lab)
    return arts, concepts


def separability(E: np.ndarray, concepts: list[str]):
    """E rows are L2-normalised. Returns (separation, nn_accuracy)."""
    S = E @ E.T
    n = len(concepts)
    same, diff = [], []
    correct = 0
    for i in range(n):
        order = np.argsort(-S[i])
        nn = next(j for j in order if j != i)
        correct += (concepts[nn] == concepts[i])
        for j in range(i + 1, n):
            (same if concepts[i] == concepts[j] else diff).append(S[i, j])
    sep = float(np.mean(same) - np.mean(diff)) if same and diff else 0.0
    return sep, correct / n


def run():
    arts, concepts = corpus_set()
    print(f"{len(arts)} drawings · {len(set(concepts))} concepts · {len(ASSEMBLIES)} assemblies")
    rows = []
    for name, (is_img, build) in ASSEMBLIES.items():
        E = np.stack([embed(a, name, is_img, build) for a in arts])
        sep, acc = separability(E, concepts)
        rows.append({"assembly": name, "is_image": is_img,
                     "separation": sep, "nn_acc": acc})
        print(f"  {name:20} image={is_img!s:5}  separation {sep:+.4f}  1-NN {acc*100:4.0f}%")
    rows.sort(key=lambda r: -r["separation"])
    return arts, concepts, rows


def build_html(arts, concepts, rows):
    import html as H
    best = rows[0]
    txt = next(r for r in rows if r["assembly"] == "text_raw")
    bar_max = max(abs(r["separation"]) for r in rows) or 1.0
    bars = ""
    for r in rows:
        w = abs(r["separation"]) / bar_max * 60
        pos = r["separation"] >= 0
        win = " ★" if r is best else ""
        bars += (f"<div class=row><div class=nm>{H.escape(r['assembly'])}{win}</div>"
                 f"<div class=track><div class='bar {'pos' if pos else 'neg'}' style='width:{w:.0f}%'></div></div>"
                 f"<div class=val>sep {r['separation']:+.4f} · 1-NN {r['nn_acc']*100:.0f}%</div></div>")
    # show the winning render of one drawing
    is_img, build = ASSEMBLIES[best["assembly"]]
    sample_html = ""
    if is_img:
        import base64
        png = build(arts[0])
        b64 = base64.b64encode(png).decode()
        sample_html = f"<img src='data:image/png;base64,{b64}' style='max-width:420px;border:1px solid #23262e;border-radius:6px'>"
    lift = best["separation"] - txt["separation"]
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>embedding assembly ablation</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:860px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:780px;margin-bottom:16px;line-height:1.6}}
 .verdict{{padding:11px 14px;border-radius:8px;margin-bottom:18px;font-weight:600;
   background:#13301f;border:1px solid #2a6b48;color:#5fd39a}}
 .row{{display:flex;align-items:center;gap:12px;margin:7px 0}} .nm{{width:190px;color:#cdd2da}}
 .track{{flex:1;background:#14161b;border:1px solid #23262e;border-radius:6px;height:20px;overflow:hidden}}
 .bar{{height:100%;border-radius:5px}} .pos{{background:#3ddc84}} .neg{{background:#c8566a}}
 .val{{width:200px;color:#7d828c;font-size:11px;text-align:right}} code{{color:#f5c451}}
 h2{{font-size:13px;color:#8a90a0;margin:22px 0 8px}}
</style></head><body>
<h1>embedding assembly — how should ASCII be fed to Gemini Embedding 2?</h1>
<div class=sub>{len(arts)} real corpus drawings across {len(set(concepts))} concepts, embedded under each assembly with
<code>{CO.MODEL}</code>. <b>separation</b> = mean cosine of same-concept pairs − different-concept pairs (how much the
embedding carries the concept); <b>1-NN</b> = nearest-neighbour shares concept. Higher = the model is really
seeing the art. All vectors cached.</div>
<div class=verdict>★ best assembly: <b>{H.escape(best['assembly'])}</b> (separation {best['separation']:+.4f}, 1-NN {best['nn_acc']*100:.0f}%)
 — {'+' if lift>=0 else ''}{lift:.4f} over raw text. {'Image beats text — feed the model pictures, not the char stream.' if best['is_image'] else 'Text won (unexpected).'}</div>
{bars}
<h2>winning render (one drawing)</h2>
{sample_html}
</body></html>"""
    REPORT.write_text(page)


def main():
    arts, concepts, rows = run()
    best = rows[0]
    print(f"\nbest assembly: {best['assembly']} (sep {best['separation']:+.4f}, 1-NN {best['nn_acc']*100:.0f}%)")
    SCORES.write_text(json.dumps({"k": K, "labels": LABELS, "rows": rows}, indent=2))
    build_html(arts, concepts, rows)
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
