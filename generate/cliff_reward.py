"""generate/cliff_reward.py — a CLIFF-TARGETED platonic-coherence reward, wired
into the generator's selection.

world/coherence_journey.py found that real line-art stays coherent through the
resolution cliff (cols 200→100) while the generator collapses through it — and
that cliff gap IS the training signal. This turns that gap into a reward the
generator can climb.

The reward scores a candidate AT cliff resolution: render its art to an image,
re-rasterise it at the fragile column counts (the cliff band), embed each view
with Gemini Embedding 2, and compare to a CLIFF prototype — real corpus art for
the concept, rendered the SAME way (so there is no style/scale pedestal, unlike
comparing engine-rendered views to clean text-art). Averaged over the band:

  cliff_coherence(art, label) = mean_{cols in CLIFF_COLS}
        cos(g(view(art,cols)), proto_cliff[label]) − cos(g(view), control[label])

High = this drawing still reads as its concept exactly where recognition is most
fragile. We do NOT distil a proxy yet (cached Gemini = hard-coded for now), so
the cost-correct wiring is the CASCADE already in coherence_search: cheap MiniLM
preselect → Gemini cliff-score only the finalists → keep the best. This is the
selection step; graduating to RFT (generate/rft.py) is a drop-in once it moves.

  HF_HUB_OFFLINE=1 python3 generate/cliff_reward.py
"""
from __future__ import annotations
import io, json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
sys.path.insert(0, str(LAB / "world"))
from PIL import Image
import critic
import coherence as CO
import coherence_search as CS
import engine as E

REPORT = LAB / "generate" / "cliff_reward.html"
SCORES = LAB / "generate" / "cliff_reward.json"
LABELS = ["a cat", "a heart", "a tree", "a fish"]
CLIFF_COLS = [100, 150]            # the fragile dropoff band (step6: 200→100)


def render_at(art: str, cols: int) -> str:
    """View an ASCII drawing AT a given resolution: text → image → re-asciify at
    `cols`. The agent's 'how legible is this figure at the cliff' operation."""
    if not art.strip():
        return ""
    img = Image.open(io.BytesIO(CO.render_png(art))).convert("L")
    return "\n".join(E.sprite(img, cols))


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _cliff_embed(art: str) -> dict:
    """Gemini embedding of the art viewed at each cliff resolution (cached)."""
    return {c: CO.gembed(render_at(art, c)) for c in CLIFF_COLS}


def build_cliff_scorer(labels=LABELS, proto_k=3):
    """Returns (coh, holdout, labels). proto_cliff[label] = mean Gemini embedding
    of k real corpus arts for the label, each viewed at the cliff resolutions;
    control = mean of other labels' cliff prototypes. coh(art,label) is the
    cliff-band-averaged image-to-image margin — same pipeline both sides."""
    rb = critic.RetrievalBaseline()
    proto, holdout = {}, {}
    for label in labels:
        ex = rb.exemplars(label, k=proto_k + 1)
        if len(ex) < 2:
            continue
        per_col = {c: [] for c in CLIFF_COLS}
        for e in ex[:proto_k]:
            emb = _cliff_embed(e["art"])
            for c in CLIFF_COLS:
                per_col[c].append(emb[c])
        # prototype is itself per-cliff-resolution, then we score per-resolution
        proto[label] = {c: _unit(np.mean(per_col[c], axis=0)) for c in CLIFF_COLS}
        holdout[label] = ex[-1]["art"]
    labels = [l for l in labels if l in proto]
    control = {l: {c: _unit(np.mean([proto[o][c] for o in labels if o != l], axis=0))
                   for c in CLIFF_COLS} for l in labels}

    def coh(art, label):
        emb = _cliff_embed(art)
        vals = [float(emb[c] @ proto[label][c] - emb[c] @ control[label][c]) for c in CLIFF_COLS]
        return float(np.mean(vals))

    return coh, holdout, labels


def cliff_reward_batch(arts, label, scorer):
    """RFT drop-in (mirrors critic.reads_as_batch): cliff-coherence per art."""
    return np.asarray([scorer(a, label) for a in arts], dtype=np.float32)


def run(labels=LABELS, seed=0):
    coh, holdout, labels = build_cliff_scorer(labels)
    rows = CS.search(labels=labels, scorer=coh, holdout=holdout, seed=seed)
    return rows


def build_html(rows):
    import html as H
    cards = ""
    for r in rows:
        view = render_at(r["best_art"], CLIFF_COLS[-1])
        cards += (f"<div class=card><div class=lab>{H.escape(r['label'])} "
                  f"<span class=s>cliff-coherence <b>{r['best_coh']:+.3f}</b> @ t={r['best_temp']}</span></div>"
                  f"<div class=meta>lift vs random {r['lift_vs_rand']:+.3f}"
                  f"{' · vs pool-mean %+.3f' % r['lift_vs_mean'] if r['lift_vs_mean'] is not None else ''}"
                  f" · real art {r['real_coh']:+.3f} · {r['gemini_calls']} finalists × {len(CLIFF_COLS)} cliff cols</div>"
                  f"<div class=two><div><div class=cap>generated</div><pre>{H.escape(r['best_art'][:700])}</pre></div>"
                  f"<div><div class=cap>viewed at cliff (cols {CLIFF_COLS[-1]})</div><pre>{H.escape(view[:700])}</pre></div></div></div>")
    lifts = [r["lift_vs_rand"] for r in rows]
    mean_lift = float(np.mean(lifts)) if lifts else 0.0
    wins = sum(1 for l in lifts if l > 0)
    reals = [r["real_coh"] for r in rows if r["real_coh"] is not None]
    bests = [r["best_coh"] for r in rows]
    gap = (float(np.mean(reals)) - float(np.mean(bests))) if reals else None
    ok = mean_lift > 0
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>cliff-targeted coherence reward</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1100px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:880px;margin-bottom:14px;line-height:1.6}}
 .verdict{{padding:11px 14px;border-radius:8px;margin-bottom:18px;font-weight:600;
   background:{'#13301f' if ok else '#301717'};border:1px solid {'#2a6b48' if ok else '#6b2a2a'};color:{'#5fd39a' if ok else '#ef8a8a'}}}
 .card{{background:#14161b;border:1px solid #23262e;border-radius:9px;padding:12px 14px;margin:0 0 13px}}
 .lab{{color:#7fd0ff;font-weight:700}} .s{{color:#9aa0aa;font-weight:400;font-size:12px}} .s b{{color:#e6eaf0}}
 .meta{{color:#7d828c;font-size:11px;margin:5px 0 7px}}
 .two{{display:flex;gap:12px}} .two>div{{flex:1}} .cap{{color:#7d828c;font-size:10px;margin-bottom:3px}}
 pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:9px;line-height:1.05;white-space:pre;overflow:auto;max-height:240px}}
 code{{color:#f5c451}}
</style></head><body>
<h1>cliff-targeted coherence reward — selection over the generator</h1>
<div class=sub>The reward scores each candidate AT the resolution cliff (cols {CLIFF_COLS}): render its art to an
image, re-rasterise at the fragile column counts, embed with <code>{CO.MODEL}</code>, and take the image-to-image
margin to a cliff-rendered real-art prototype (same pipeline both sides — no style pedestal). Cascade:
MiniLM preselect → Gemini cliff-score the {CS.M_FINALISTS} finalists → keep the best. Right side shows the winner
viewed at the cliff — what survives the dropoff.</div>
<div class=verdict>{'✓' if ok else '✗'} cliff-coherence selection lifts {mean_lift:+.3f} over a random pool pick
 ({wins}/{len(rows)} labels improved){' · winners still trail real art by %+.3f (the gap RFT must close)' % gap if gap is not None else ''}.</div>
{cards}
</body></html>"""
    REPORT.write_text(page)


def main():
    print(f"cliff-targeted coherence reward (cols {CLIFF_COLS}) via cascade selection:")
    rows = run()
    if not rows:
        print("no rows"); return
    mean_lift = float(np.mean([r["lift_vs_rand"] for r in rows]))
    wins = sum(1 for r in rows if r["lift_vs_rand"] > 0)
    print(f"\nmean cliff-coherence lift vs random pick {mean_lift:+.3f} · {wins}/{len(rows)} labels improved")
    SCORES.write_text(json.dumps([{k: r[k] for k in r if k != "best_art"} for r in rows], indent=2))
    build_html(rows)
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
