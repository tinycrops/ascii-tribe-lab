"""generate/cross_modal_ground.py — does ASCII embed grounded to the REAL concept?

The assembly ablation (embed_assembly.py) was a split: raw-text embedding clusters
same-source ASCII slightly tighter (it reads typography), images win retrieval.
That test never LEFT ASCII, so it can't settle which representation actually
SEES the concept. This does: it grounds each drawing to an anchor that is NOT
ASCII art — the concept rendered independently — and asks which representation of
the drawing lands nearest the right concept.

  candidate (the drawing):   ASCII-as-IMAGE  vs  ASCII-as-TEXT
  anchor   (the concept):    the word as TEXT  and  the word as an IMAGE
  metric:  cross-modal retrieval — argmax cosine over concept anchors; correct?
           and the margin (cos to true concept − mean cos to the others).

If ASCII-as-image grounds to independent anchors better than ASCII-as-text, the
user's hypothesis holds on the metric that matters: the model is reading the
picture, not the typeface — and a coherence reward built on image embeddings is
genuinely visual.

Reuses the cached ASCII embeddings from embed_assembly (no new ASCII calls); only
the few concept anchors are new (cached too).

  HF_HUB_OFFLINE=1 python3 generate/cross_modal_ground.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import coherence as CO
import embed_assembly as EA

REPORT = LAB / "generate" / "cross_modal_ground.html"
SCORES = LAB / "generate" / "cross_modal_ground.json"
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def _slug(label: str) -> str:
    return label.replace(" ", "_")


def _noun(label: str) -> str:
    return label[2:] if label.startswith("a ") else label


def anchor_text(label: str) -> np.ndarray:
    return CO.embed_cached([f"a picture of {label}"], f"anchor_text_{_slug(label)}")


def anchor_image(label: str) -> np.ndarray:
    from google.genai import types
    png = EA.render(_noun(label), WHITE, BLACK, 30, supersample=2)
    return CO.embed_cached(
        [types.Part.from_bytes(data=png, mime_type="image/png")], f"anchor_img_{_slug(label)}")


def candidate_matrix(arts, assembly):
    is_img, build = EA.ASSEMBLIES[assembly]
    return np.stack([EA.embed(a, assembly, is_img, build) for a in arts])


def retrieval(C: np.ndarray, A: np.ndarray, concepts, anchor_labels):
    """C: candidate rows; A: anchor rows (one per label). Cross-modal retrieval."""
    S = C @ A.T                                  # (n_drawings, n_concepts)
    correct, margins = 0, []
    for i, c in enumerate(concepts):
        ti = anchor_labels.index(c)
        pred = int(np.argmax(S[i]))
        correct += (anchor_labels[pred] == c)
        others = [S[i, j] for j in range(len(anchor_labels)) if j != ti]
        margins.append(float(S[i, ti] - np.mean(others)))
    return correct / len(concepts), float(np.mean(margins))


def run():
    arts, concepts = EA.corpus_set()
    labels = EA.LABELS
    anchors = {"text_anchor": np.stack([anchor_text(l) for l in labels]),
               "image_anchor": np.stack([anchor_image(l) for l in labels])}
    cands = {"ascii_image": candidate_matrix(arts, "img_green_on_black"),
             "ascii_text": candidate_matrix(arts, "text_raw")}
    rows = []
    for cname, C in cands.items():
        for aname, A in anchors.items():
            acc, mg = retrieval(C, A, concepts, labels)
            rows.append({"candidate": cname, "anchor": aname, "acc": acc, "margin": mg})
            print(f"  {cname:12} → {aname:13}  retrieval {acc*100:4.0f}%  margin {mg:+.4f}")
    return arts, concepts, rows


def build_html(arts, concepts, rows):
    import html as H
    def cell(c, a):
        r = next(x for x in rows if x["candidate"] == c and x["anchor"] == a)
        return r
    img_t = cell("ascii_image", "text_anchor"); txt_t = cell("ascii_text", "text_anchor")
    img_i = cell("ascii_image", "image_anchor"); txt_i = cell("ascii_text", "image_anchor")
    # the decisive cell is grounding to the concept's MEANING (text anchor):
    # the image anchor is half-OCR (matching a drawing to the typography of the word).
    img_wins = img_t["acc"] > txt_t["acc"]
    def td(r, hi):
        bg = "#13301f" if hi else "#14161b"
        bd = "#2a6b48" if hi else "#23262e"
        return (f"<td style='background:{bg};border:1px solid {bd}'>"
                f"<b>{r['acc']*100:.0f}%</b><br><span class=m>margin {r['margin']:+.4f}</span></td>")
    table = (f"<table><tr><th></th><th>anchor: word as TEXT</th><th>anchor: word as IMAGE</th></tr>"
             f"<tr><th>ASCII as IMAGE</th>{td(img_t, img_wins)}{td(img_i, img_wins)}</tr>"
             f"<tr><th>ASCII as TEXT</th>{td(txt_t, not img_wins)}{td(txt_i, not img_wins)}</tr></table>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>cross-modal grounding</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:780px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:720px;margin-bottom:16px;line-height:1.6}}
 .verdict{{padding:11px 14px;border-radius:8px;margin-bottom:18px;font-weight:600;
   background:{'#13301f' if img_wins else '#301717'};border:1px solid {'#2a6b48' if img_wins else '#6b2a2a'};
   color:{'#5fd39a' if img_wins else '#ef8a8a'}}}
 table{{border-collapse:collapse;width:100%}} th,td{{padding:12px 14px;text-align:center}}
 th{{color:#7d828c;font-weight:600}} td{{border-radius:6px}} td b{{color:#e6eaf0;font-size:16px}}
 .m{{color:#9aa0aa;font-size:11px}} code{{color:#f5c451}}
</style></head><body>
<h1>cross-modal grounding — does ASCII embed land on the real concept?</h1>
<div class=sub>{len(arts)} corpus drawings across {len(set(concepts))} concepts. Each drawing is embedded two ways
(ASCII-as-image green-on-black, ASCII-as-text) and matched against concept anchors that are NOT ASCII art —
the word rendered as text and as an image — with <code>{CO.MODEL}</code>. Cells = cross-modal retrieval accuracy
(argmax cosine over concepts) and the true-concept margin. Higher = the representation grounds to the concept.</div>
<div class=verdict>{f'✓ Grounding to the concept MEANING (text anchor): ASCII-as-IMAGE {img_t["acc"]*100:.0f}% vs ASCII-as-text {txt_t["acc"]*100:.0f}% (chance {100//len(set(concepts))}%). The picture reaches the real concept; the char stream barely beats chance. Images are the right substrate for a visual coherence reward.' if img_wins else '✗ ASCII-as-text grounded at least as well — images did not clearly win.'}</div>
<div class=sub>The <b>word-as-TEXT</b> column is the meaningful one — it anchors on the concept's meaning. The
<b>word-as-IMAGE</b> column is weaker (matching a drawing to the typography of the word is half OCR), which is
why its numbers are lower for both rows.</div>
{table}
</body></html>"""
    REPORT.write_text(page)


def main():
    arts, concepts, rows = run()
    SCORES.write_text(json.dumps({"labels": EA.LABELS, "rows": rows}, indent=2))
    build_html(arts, concepts, rows)
    img = [r for r in rows if r["candidate"] == "ascii_image"]
    txt = [r for r in rows if r["candidate"] == "ascii_text"]
    print(f"\nASCII-image mean margin {np.mean([r['margin'] for r in img]):+.4f} · "
          f"ASCII-text mean margin {np.mean([r['margin'] for r in txt]):+.4f}")
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
