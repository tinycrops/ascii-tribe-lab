"""world/animal_recognition.py — does the agent's eye generalize beyond the cat?

Everything so far is cat-centric (cat-vs-dog anchors, touch-the-cat, confusion-cat).
Before building a Canvas generator whose reward is "does the agent see it", we must
check the agent's eye works across ANIMALS — otherwise the eval/reward is overfit.

For a set of animals we load the richest real corpus drawing, embed its IMAGE with
Gemini (the validated visual direction), and score it against every animal's TEXT
anchor ("a picture of an X"). Two readings of the same matrix M[art_i, anchor_j]:

  classification (row argmax)  — "what is this drawing?"  → does art_i read as i?
  retrieval / touch-the-X (col argmax) — "which drawing is the X?" → the agent task

High diagonal in both = recognition generalizes; the touch eval and confusion
reward are not cat-only.

  HF_HUB_OFFLINE=1 python3 world/animal_recognition.py
"""
from __future__ import annotations
import json, os, sys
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

REPORT = LAB / "world" / "animal_recognition.html"
SCORES = LAB / "world" / "animal_recognition.json"
ANIMALS = ["a cat", "a dog", "a fish", "a bird", "a horse", "a rabbit"]


def build_matrix(animals=ANIMALS):
    arts = {a: objects.load(a) for a in animals}
    embs = {a: CO.gembed(arts[a].to_text()) for a in animals}
    anchors = {a: X.anchor_text(a) for a in animals}
    M = np.array([[float(embs[i] @ anchors[j]) for j in animals] for i in animals])
    return arts, M


def scores(M, animals=ANIMALS):
    n = len(animals)
    row_correct = sum(int(np.argmax(M[i]) == i) for i in range(n))      # what is this?
    col_correct = sum(int(np.argmax(M[:, j]) == j) for j in range(n))   # which is the X?
    # per-row margin: own anchor minus best other
    margins = []
    for i in range(n):
        others = [M[i, j] for j in range(n) if j != i]
        margins.append(float(M[i, i] - max(others)))
    return {"classification_acc": row_correct / n, "retrieval_acc": col_correct / n,
            "mean_diag_margin": float(np.mean(margins)),
            "row_pred": [animals[int(np.argmax(M[i]))] for i in range(n)],
            "col_pred": [animals[int(np.argmax(M[:, j]))] for j in range(n)]}


def build_html(arts, M, s, animals=ANIMALS):
    import html as H
    n = len(animals)
    lo, hi = float(M.min()), float(M.max()); span = (hi - lo) or 1.0
    def cell(v, on_diag, is_pred):
        t = (v - lo) / span
        g = int(40 + 150 * t)
        bg = f"rgb({int(20+30*t)},{g},{int(40+40*t)})"
        ring = "box-shadow:inset 0 0 0 2px #7fd0ff;" if is_pred else ""
        bd = "border:1px solid #3ddc84;" if on_diag else "border:1px solid #23262e;"
        return f"<td style='background:{bg};{bd}{ring}color:#dfe;font-size:10px'>{v:+.3f}</td>"
    head = "<tr><th></th>" + "".join(f"<th class=anc>{H.escape(a)}</th>" for a in animals) + "</tr>"
    rows = ""
    for i, a in enumerate(animals):
        cells = "".join(cell(M[i, j], i == j, int(np.argmax(M[i])) == j) for j in range(n))
        rows += f"<tr><th class=art>{H.escape(a)}</th>{cells}</tr>"
    thumbs = "".join(
        f"<div class=th><div class=tl>{H.escape(a)} {arts[a].w}x{arts[a].h}</div><pre>{H.escape(arts[a].to_text()[:600])}</pre></div>"
        for a in animals)
    ok = s["classification_acc"] >= 0.7 and s["retrieval_acc"] >= 0.7
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>animal recognition matrix</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1000px}}
 h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:13px;color:#8a90a0;margin:22px 0 8px}}
 .sub{{color:#7d828c;max-width:840px;margin-bottom:14px;line-height:1.6}} code{{color:#f5c451}}
 .verdict{{padding:11px 14px;border-radius:8px;margin:8px 0 16px;font-weight:600;
   background:{'#13301f' if ok else '#2a230f'};border:1px solid {'#2a6b48' if ok else '#6b5a2a'};color:{'#5fd39a' if ok else '#e7c87a'}}}
 table{{border-collapse:collapse;margin:8px 0}} td,th{{padding:7px 9px;text-align:center}}
 th.anc,th.art{{color:#7fd0ff;font-size:11px}} th.art{{text-align:right}}
 .leg{{color:#7d828c;font-size:11px;margin:6px 0}} .leg b{{color:#3ddc84}}
 .thumbs{{display:flex;gap:10px;flex-wrap:wrap}} .th{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:8px;width:300px}}
 .tl{{color:#7d828c;font-size:10px;margin-bottom:4px}} pre{{margin:0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:8px;line-height:1.0;white-space:pre;overflow:auto;max-height:160px}}
</style></head><body>
<h1>animal recognition — does the agent's eye generalize past the cat?</h1>
<div class=sub>Richest real corpus drawing per animal, image-embedded with <code>{CO.MODEL}</code>, scored against each
animal's text anchor. Rows = drawings, cols = anchors. <b>Classification</b> = row argmax (what is this drawing?);
<b>retrieval / touch-the-X</b> = col argmax (which drawing is the X? — the agent's task). Green border = correct
diagonal; blue ring = the row's prediction.</div>
<div class=verdict>classification {s['classification_acc']*100:.0f}% · retrieval (touch-the-X) {s['retrieval_acc']*100:.0f}% ·
 mean diagonal margin {s['mean_diag_margin']:+.3f} — {'recognition generalizes across animals; the eval & reward are not cat-only.' if ok else 'partial: some animals confuse — the eye is uneven across species (see off-diagonal).'}</div>
<table>{head}{rows}</table>
<div class=leg>diagonal hits — classification: {', '.join(a for i,a in enumerate(ANIMALS) if s['row_pred'][i]==a)} · retrieval: {', '.join(a for j,a in enumerate(ANIMALS) if s['col_pred'][j]==a)}</div>
<h2>the drawings</h2><div class=thumbs>{thumbs}</div>
</body></html>"""
    REPORT.write_text(page)


def main():
    print(f"animal recognition matrix · {len(ANIMALS)} animals · {CO.MODEL}")
    arts, M = build_matrix()
    s = scores(M)
    hdr = "        " + " ".join(f"{a.split()[-1][:5]:>6}" for a in ANIMALS)
    print(hdr)
    for i, a in enumerate(ANIMALS):
        mark = "" if s["row_pred"][i] == a else f"  → reads as {s['row_pred'][i]}"
        print(f"{a.split()[-1][:7]:>7} " + " ".join(f"{M[i,j]:+6.3f}" for j in range(len(ANIMALS))) + mark)
    print(f"\nclassification (what is this?) {s['classification_acc']*100:.0f}%  ·  "
          f"retrieval (which is the X?) {s['retrieval_acc']*100:.0f}%  ·  diag margin {s['mean_diag_margin']:+.3f}")
    SCORES.write_text(json.dumps({"animals": ANIMALS, "matrix": M.tolist(), **s}, indent=2))
    build_html(arts, M, s)
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
