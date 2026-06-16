"""generate/evaluate.py — close the loop: generate, score, compare, show.

For a set of held-out labels, produce art three ways and score each with the
index-as-critic (critic.reads_as):

  model        one sample from the trained char-GPT
  model best-N N samples, keep the one the critic likes best (the index selecting
               the most label-aligned generation — "intelligent" sampling)
  retrieval    the nearest real corpus art (the legibility bar)

Writes generate/gallery.html (label → the three side by side, with scores) and
prints mean scores so we can see whether learning + critic-selection closes the
gap to real art.

  python3 generate/evaluate.py                 # default eval labels
  python3 generate/evaluate.py --labels "a cat" "a dragon" --n 8
"""
from __future__ import annotations
import argparse, html, sys
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic

OUT = LAB / "generate" / "gallery.html"
EVAL_LABELS = ["a cat", "a dog", "a fish", "a dragon", "a sword", "a heart",
               "a tree", "a star", "a flower", "a skull", "a house", "a bird"]


def best_of_n(model, stoi, itos, dev, label, n=8, temperature=0.9):
    samples = [charlm.generate(model, stoi, itos, dev, label, temperature=temperature)
               for _ in range(n)]
    samples = [s for s in samples if s.strip()] or samples
    scores = critic.reads_as_batch(samples, label)
    i = int(np.argmax(scores))
    return samples[i], float(scores[i]), samples[0], float(scores[0])


def run(labels, n=8):
    model, stoi, itos, dev = charlm.load_model()
    rb = critic.RetrievalBaseline()
    rows = []
    for lab in labels:
        best, best_s, first, first_s = best_of_n(model, stoi, itos, dev, lab, n=n)
        g = rb.generate(lab)
        retr_art = g["art"] if g else ""
        retr_s = critic.reads_as(retr_art, lab) if retr_art else 0.0
        rows.append({"label": lab, "model": first, "model_s": first_s,
                     "best": best, "best_s": best_s,
                     "retr": retr_art, "retr_s": retr_s, "retr_hit": g["label_hit"] if g else ""})
        print(f"  {lab:14}  model {first_s:.3f}  best-of-{n} {best_s:.3f}  retrieval {retr_s:.3f}")
    mm = np.mean([r["model_s"] for r in rows]); mb = np.mean([r["best_s"] for r in rows])
    mr = np.mean([r["retr_s"] for r in rows])
    print(f"  MEAN          model {mm:.3f}  best-of-{n} {mb:.3f}  retrieval {mr:.3f}")
    return rows, (mm, mb, mr)


def build_html(rows, means, n, out: Path):
    def cell(art, score, sub=""):
        a = html.escape((art or "·")[:1200])
        return (f"<td><div class=s>{score:.3f}</div><pre>{a}</pre>"
                f"<div class=sub>{html.escape(sub)}</div></td>")
    trs = ""
    for r in rows:
        trs += (f"<tr><th>{html.escape(r['label'])}</th>"
                + cell(r["model"], r["model_s"])
                + cell(r["best"], r["best_s"], f"best-of-{n}")
                + cell(r["retr"], r["retr_s"], f"↦ {r['retr_hit']}") + "</tr>")
    mm, mb, mr = means
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>ascii generation loop</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.4 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1180px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub0{{color:#7d828c;margin-bottom:14px;max-width:820px;line-height:1.5}}
 .kpi{{display:flex;gap:16px;margin:12px 0 18px}} .kpi div{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:11px 15px}}
 .kpi b{{font-size:19px;color:#e6eaf0;display:block}} .kpi span{{color:#7d828c;font-size:11px}}
 table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #1b1d22;padding:8px;vertical-align:top}}
 thead th{{color:#7d828c;font-weight:600}} tbody th{{color:#9fe6c0;text-align:left;white-space:nowrap;font-weight:600}}
 pre{{margin:4px 0 0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:10px;line-height:1.05;
      white-space:pre;overflow:auto;max-height:200px}}
 .s{{color:#7fd0ff;font-weight:700;font-size:12px}} .sub{{color:#7d828c;font-size:10px;margin-top:3px}}
</style></head><body>
<h1>ASCII generation loop — label → art, scored by the index</h1>
<div class=sub0>A tiny char-GPT trained on the corpus generates ASCII from a label; the embedding index
(critic.py) scores whether each generation reads as that label. <b>best-of-{n}</b> = the index selecting the
most label-aligned of {n} samples. <b>retrieval</b> = the nearest real corpus art (the bar). Scores are
cosine(art, label) in the shared embedding space.</div>
<div class=kpi>
 <div><b>{mm:.3f}</b><span>model (1 sample)</span></div>
 <div><b>{mb:.3f}</b><span>model best-of-{n} (critic-selected)</span></div>
 <div><b>{mr:.3f}</b><span>retrieval (real art)</span></div>
</div>
<table><thead><tr><th>label</th><th>model</th><th>best-of-{n}</th><th>retrieval (real)</th></tr></thead>
<tbody>{trs}</tbody></table>
</body></html>"""
    out.write_text(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=EVAL_LABELS)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    rows, means = run(a.labels, n=a.n)
    build_html(rows, means, a.n, OUT)
    print(f"wrote {OUT.relative_to(LAB)}")


if __name__ == "__main__":
    main()
