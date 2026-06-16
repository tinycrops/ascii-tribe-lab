"""generate/confusion_reward.py — the AGENT is the generator's reward model.

User's idea (the synthesis): give the "touch the cat" agent a choice between a
clear img2ascii cat (real) and our generator's cat (+ a distractor). The
generator is doing well exactly when the agent CONFUSES its output for the real
one. And the falsifiable calibration: if we DEGRADE the real img2ascii's platonic
coherence, the agent should predictably flip to preferring the model's output.

This is a discriminator reward with no trained discriminator — the frozen Gemini
visual system + the agent's choice are the judge:

  cat-read(x) = cos(img(x), "a cat") − cos(img(x), "a dog")      (the agent's eye)
  agent touches argmax cat-read among the candidates.
  confusion_reward(model) = cat-read(model) − cat-read(real@best)   (→ 0 as the
                            model becomes as cat-like as a clean img2ascii)

Calibration sweep: render the real cat at decreasing img2ascii resolution (its
coherence walks down the cliff); find the crossover where the model overtakes it
— the agent flips real→model. A monotone, predictable crossover confirms the
reward is causal and trainable.

  HF_HUB_OFFLINE=1 python3 generate/confusion_reward.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
sys.path.insert(0, str(LAB / "world"))
from PIL import Image
import charlm, coherence as CO
import cross_modal_ground as X
import objects
from canvas import Canvas

REPORT = LAB / "generate" / "confusion_reward.html"
SCORES = LAB / "generate" / "confusion_reward.json"
REAL_IMG = LAB / "tribe" / "hand_cat.png"
DISTRACTOR = "a dog"
REAL_COLS = [200, 120, 80, 50, 30, 18]      # img2ascii quality: clear → degraded
N_MODEL = 4                                 # the agent sees the model's best try


def cat_read(text: str, a_cat, a_dog) -> float:
    v = CO.gembed(text)
    return float(v @ a_cat - v @ a_dog)


def run():
    a_cat, a_dog = X.anchor_text("a cat"), X.anchor_text(DISTRACTOR)
    # real img2ascii cat at descending resolution (coherence walking down the cliff)
    img = Image.open(REAL_IMG)
    real = {k: {"art": Canvas.from_image(img, cols=k).to_text()} for k in REAL_COLS}
    for k in REAL_COLS:
        real[k]["read"] = cat_read(real[k]["art"], a_cat, a_dog)
    # the model's best cat (what the agent would actually be shown)
    model, stoi, itos, dev = charlm.load_model()
    cands = [charlm.generate(model, stoi, itos, dev, "a cat", temperature=t, max_new=420)
             for t in (0.7, 0.8, 0.9, 1.0)[:N_MODEL]]
    cands = [c for c in cands if c.strip()]
    mreads = [(cat_read(c, a_cat, a_dog), c) for c in cands]
    model_read, model_art = max(mreads)
    distractor = objects.load(DISTRACTOR).to_text()
    distractor_read = cat_read(distractor, a_cat, a_dog)
    return {"real": real, "model_read": model_read, "model_art": model_art,
            "distractor_read": distractor_read}


def analyze(out):
    real = out["real"]; m = out["model_read"]
    # agent's pick at each real-degradation level (distractor always loses if < both)
    flips = {}
    for k in REAL_COLS:
        flips[k] = "model" if m > real[k]["read"] else "real"
    # crossover: highest cols where the model already wins (agent prefers model)
    win_cols = [k for k in REAL_COLS if flips[k] == "model"]
    crossover = max(win_cols) if win_cols else None
    best_real = max(real[k]["read"] for k in REAL_COLS)
    return {"flips": flips, "crossover_cols": crossover,
            "confusion_reward": out["model_read"] - best_real,
            "best_real_read": best_real,
            # monotone check: real coherence should fall as img2ascii degrades
            "real_monotone": all(real[REAL_COLS[i]]["read"] >= real[REAL_COLS[i+1]]["read"] - 0.01
                                 for i in range(len(REAL_COLS) - 1))}


def build_html(out, a):
    import html as H
    real = out["real"]; m = out["model_read"]; d = out["distractor_read"]
    reads = [real[k]["read"] for k in REAL_COLS] + [m, d]
    lo, hi = min(reads), max(reads); span = (hi - lo) or 1.0
    W, Hh, pad = 560, 250, 40
    xs = list(range(len(REAL_COLS)))
    def px(i): return pad + (W - pad - 14) * i / (len(REAL_COLS) - 1)
    def py(v): return 14 + (Hh - 14 - pad) * (1 - (v - lo) / span)
    real_path = " ".join(("M" if i == 0 else "L") + f"{px(i):.0f},{py(real[k]['read']):.0f}"
                         for i, k in enumerate(REAL_COLS))
    dots = "".join(f"<circle cx='{px(i):.0f}' cy='{py(real[k]['read']):.0f}' r='3' fill='#3ddc84'/>"
                   for i, k in enumerate(REAL_COLS))
    mline = f"<line x1='{pad}' y1='{py(m):.0f}' x2='{W-14}' y2='{py(m):.0f}' stroke='#7fd0ff' stroke-width='2'/><text x='{W-16}' y='{py(m)-4:.0f}' fill='#7fd0ff' font-size='10' text-anchor='end'>model {m:+.3f}</text>"
    dline = f"<line x1='{pad}' y1='{py(d):.0f}' x2='{W-14}' y2='{py(d):.0f}' stroke='#e0a13a' stroke-dasharray='3,3'/><text x='{W-16}' y='{py(d)-4:.0f}' fill='#e0a13a' font-size='10' text-anchor='end'>dog {d:+.3f}</text>"
    cross = ""
    if a["crossover_cols"] is not None:
        i = REAL_COLS.index(a["crossover_cols"])
        cross = f"<line x1='{px(i):.0f}' y1='14' x2='{px(i):.0f}' y2='{Hh-pad}' stroke='#ef8a8a' stroke-dasharray='2,3'/><text x='{px(i):.0f}' y='12' fill='#ef8a8a' font-size='10' text-anchor='middle'>flip → model</text>"
    xticks = "".join(f"<text x='{px(i):.0f}' y='{Hh-pad+15}' fill='#7d828c' font-size='10' text-anchor='middle'>{k}</text>" for i, k in enumerate(REAL_COLS))
    svg = (f"<svg viewBox='0 0 {W} {Hh}' width='100%' style='max-width:{W}px'>{cross}"
           f"<path d='{real_path}' fill='none' stroke='#3ddc84' stroke-width='2'/>{dots}{mline}{dline}{xticks}"
           f"<text x='{pad}' y='{Hh-6}' fill='#7d828c' font-size='10'>real img2ascii resolution (cols) · clear → degraded →</text></svg>")
    ok = a["crossover_cols"] is not None and a["real_monotone"]
    verdict = (f"As the real img2ascii degrades, the agent flips real→model at <b>cols {a['crossover_cols']}</b> "
               f"— the prediction holds: lowering the real's coherence predictably makes the agent choose the model."
               if a["crossover_cols"] is not None else
               "The model never overtakes the real, even fully degraded — the generator is below the cliff floor; "
               "the reward says push cat-read up until a crossover appears.")
    real_best = max(REAL_COLS, key=lambda k: real[k]["read"])
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>confusion reward — the agent judges the generator</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:920px}}
 h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:13px;color:#8a90a0;margin:22px 0 8px}}
 .sub{{color:#7d828c;max-width:820px;margin-bottom:14px;line-height:1.6}} code{{color:#f5c451}}
 .verdict{{padding:11px 14px;border-radius:8px;margin:8px 0 16px;font-weight:600;
   background:{'#13301f' if ok else '#2a230f'};border:1px solid {'#2a6b48' if ok else '#6b5a2a'};color:{'#5fd39a' if ok else '#e7c87a'}}}
 .leg span{{margin-right:16px;font-size:11px}} .sw{{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:middle;margin-right:4px}}
 .cols{{display:flex;gap:18px;flex-wrap:wrap}} pre{{background:#000;padding:8px;border-radius:5px;color:#9fe6c0;font-size:8px;line-height:1.0;white-space:pre;overflow:auto;max-height:240px}}
 b{{color:#cdd2da}}
</style></head><body>
<h1>confusion reward — the agent is the generator's reward model</h1>
<div class=sub>The “touch the cat” agent chooses among a clear <b>img2ascii cat</b>, our <b>generator's cat</b>, and a
<b>distractor</b> by <code>cat-read = cos(img,"a cat") − cos(img,"a dog")</code>. The generator wins when the agent
<b>confuses</b> its output for the real cat. Calibration: degrade the real img2ascii (walk it down the resolution
cliff) and watch the agent flip to the model — a causal, trainable signal.</div>
<div class=verdict>{verdict}<br>confusion reward (model − best real) = <b>{a['confusion_reward']:+.3f}</b>
 · model {out['model_read']:+.3f} vs best real {a['best_real_read']:+.3f} (cols {real_best}) · dog {out['distractor_read']:+.3f}.</div>
<div class=leg><span><i class=sw style='background:#3ddc84'></i>real img2ascii (degrading)</span>
<span><i class=sw style='background:#7fd0ff'></i>model's best cat</span><span><i class=sw style='background:#e0a13a'></i>distractor (dog)</span></div>
{svg}
<h2>the candidates</h2>
<div class=cols>
 <div><div class=sub>real img2ascii @cols {real_best}</div><pre>{H.escape(real[real_best]['art'][:1400])}</pre></div>
 <div><div class=sub>model's best cat (read {out['model_read']:+.3f})</div><pre>{H.escape(out['model_art'][:1400])}</pre></div>
</div>
</body></html>"""
    REPORT.write_text(page)


def main():
    print("confusion reward — agent judges generator vs img2ascii (cached Gemini):")
    out = run()
    a = analyze(out)
    print(f"  model best cat-read {out['model_read']:+.3f} · distractor {out['distractor_read']:+.3f}")
    for k in REAL_COLS:
        print(f"   real@cols {k:3} read {out['real'][k]['read']:+.3f}  → agent picks {a['flips'][k]}")
    print(f"\n  crossover (agent flips real→model) at cols {a['crossover_cols']}"
          f" · confusion reward {a['confusion_reward']:+.3f} · real monotone {a['real_monotone']}")
    SCORES.write_text(json.dumps({
        "model_read": out["model_read"], "distractor_read": out["distractor_read"],
        "real": {k: out["real"][k]["read"] for k in REAL_COLS}, **a}, indent=2))
    build_html(out, a)
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
