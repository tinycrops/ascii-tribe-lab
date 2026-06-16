"""generate/rft_confusion.py — train the generator against the CONFUSION reward.

The agent is the reward model (generate/confusion_reward.py): a cat is good when
the "touch the cat" agent confuses it for a real img2ascii cat. The per-candidate
reward is the agent's eye:

  cat_read(art) = cos(img(art), "a cat") − cos(img(art), "a dog")

We rejection-sample fine-tune on the model's highest cat_read output, so it learns
to push its cats up toward (and past) a clean img2ascii cat's read (+0.032 @cols
200, the calibration reference). Cost-correct cascade: cheap MiniLM preselect →
Gemini cat_read on the finalists only. Reward-hacking guard: accepted-art glyph
diversity (a degenerate dense blob would game a weak reward — but the Gemini image
judge already scores blobs below real, so collapse shows as diversity crash).

Starts from base ckpt.pt → saves ckpt_rft_confusion.pt. Tracks the model's OWN
single-sample cat_read and its confusion reward (model − clean real) per round.

  HF_HUB_OFFLINE=1 python3 generate/rft_confusion.py --rounds 3
"""
from __future__ import annotations
import argparse, json, sys, time, html
from pathlib import Path
import numpy as np
import torch

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
sys.path.insert(0, str(LAB / "world"))
import charlm, critic, rft
import coherence as CO
import cross_modal_ground as X
from PIL import Image
from canvas import Canvas

REPORT = LAB / "generate" / "rft_confusion_report.html"
CKPT_OUT = LAB / "generate" / "ckpt_rft_confusion.pt"
REAL_IMG = LAB / "tribe" / "hand_cat.png"
TARGET, CONTROL = "a cat", "a dog"
TEMPS = [0.7, 0.85, 1.0]

_A = {}
def anchors():
    if not _A:
        _A["cat"], _A["dog"] = X.anchor_text(TARGET), X.anchor_text(CONTROL)
    return _A["cat"], _A["dog"]


def cat_read(art: str) -> float:
    a_cat, a_dog = anchors()
    v = CO.gembed(art)
    return float(v @ a_cat - v @ a_dog)


def clean_real_read(cols: int = 200) -> float:
    return cat_read(Canvas.from_image(Image.open(REAL_IMG), cols=cols).to_text())


def collect(model, stoi, itos, dev, n, m, keep, floor):
    pool = [charlm.generate(model, stoi, itos, dev, TARGET, temperature=t, max_new=420)
            for t in TEMPS for _ in range(max(1, n // len(TEMPS)))]
    pool = [a for a in pool if a.strip()]
    if not pool:
        return [], [], [], 0
    ml = critic.reads_as_batch(pool, TARGET)                 # cheap preselect
    fin = list(np.argsort(-ml)[:m])
    scored = sorted(((cat_read(pool[i]), pool[i]) for i in fin), reverse=True, key=lambda z: z[0])
    accepted, ascores, divs = [], [], []
    for s, a in scored[:keep]:
        if s >= floor:
            accepted.append((TARGET, a)); ascores.append(float(s)); divs.append(rft.diversity(a))
    return accepted, ascores, divs, len(fin)


def eval_read(model, stoi, itos, dev, samples):
    arts = [charlm.generate(model, stoi, itos, dev, TARGET, temperature=0.85, max_new=420)
            for _ in range(samples)]
    return float(np.mean([cat_read(a) for a in arts])), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--floor", type=float, default=-1.0)
    ap.add_argument("--eval-samples", type=int, default=3)
    ap.add_argument("--ft-steps", type=int, default=150)
    a = ap.parse_args()

    real = clean_real_read()
    model, stoi, itos, dev = charlm.load_model()
    calls = 1
    print(f"confusion-RFT · reward = cat_read (cos'a cat' − cos'a dog') · device {dev}")
    print(f"  clean img2ascii reference (cols 200) cat_read {real:+.4f} — the bar to cross")

    base, c = eval_read(model, stoi, itos, dev, a.eval_samples); calls += c
    print(f"round 0 (base)   cat_read {base:+.4f}  (confusion reward {base-real:+.4f})")
    hist = [{"round": 0, "read": base, "conf": base - real, "accepted": 0, "acc": None, "div": None}]
    shown = []

    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        accepted, ascores, divs, c = collect(model, stoi, itos, dev, a.n, a.m, a.keep, a.floor); calls += c
        rft.finetune(model, stoi, accepted, a.ft_steps, dev, block=256)
        ev, c = eval_read(model, stoi, itos, dev, a.eval_samples); calls += c
        rec = {"round": rnd, "read": ev, "conf": ev - real, "accepted": len(accepted),
               "acc": float(np.mean(ascores)) if ascores else None,
               "div": float(np.mean(divs)) if divs else None}
        hist.append(rec)
        print(f"round {rnd}   cat_read {ev:+.4f} (conf {ev-real:+.4f}) | accepted {len(accepted)} "
              f"(mean {rec['acc']:+.4f}, div {rec['div']:.1f}) | {time.time()-t0:.0f}s")
        if accepted:
            top = max(zip(accepted, ascores), key=lambda z: z[1])
            shown.append({"round": rnd, "art": top[0][1], "read": top[1]})

    torch.save({"model": model.state_dict(), "cfg": rft.model_cfg(model), "stoi": stoi, "itos": itos}, CKPT_OUT)
    build_report(hist, shown, real, calls)
    d0, dn = hist[0]["read"], hist[-1]["read"]
    crossed = dn >= real
    print(f"\ncat_read {d0:+.4f} → {dn:+.4f} ({'+' if dn>=d0 else ''}{dn-d0:.4f}); "
          f"{'CROSSED the clean-real bar — agent would confuse the model for a clean img2ascii' if crossed else f'still {real-dn:+.4f} below the clean-real bar'}")
    print(f"~{calls} Gemini cat_read calls · saved {CKPT_OUT.relative_to(LAB)} · report {REPORT.relative_to(LAB)}")


def build_report(hist, shown, real, calls):
    reads = [h["read"] for h in hist] + [real]
    lo, hi = min(reads), max(reads); span = (hi - lo) or 1.0
    W, Hh, pad = 540, 220, 38
    def px(i): return pad + (W - pad - 14) * i / max(len(hist) - 1, 1)
    def py(v): return 12 + (Hh - 12 - pad) * (1 - (v - lo) / span)
    path = " ".join(("M" if i == 0 else "L") + f"{px(i):.0f},{py(h['read']):.0f}" for i, h in enumerate(hist))
    dots = "".join(f"<circle cx='{px(i):.0f}' cy='{py(h['read']):.0f}' r='3.5' fill='#3ddc84'/>" for i, h in enumerate(hist))
    realline = f"<line x1='{pad}' y1='{py(real):.0f}' x2='{W-14}' y2='{py(real):.0f}' stroke='#7fd0ff' stroke-dasharray='4,3'/><text x='{W-16}' y='{py(real)-4:.0f}' fill='#7fd0ff' font-size='10' text-anchor='end'>clean img2ascii {real:+.3f}</text>"
    xt = "".join(f"<text x='{px(i):.0f}' y='{Hh-pad+15}' fill='#7d828c' font-size='10' text-anchor='middle'>r{h['round']}</text>" for i, h in enumerate(hist))
    svg = (f"<svg viewBox='0 0 {W} {Hh}' width='100%' style='max-width:{W}px'>{realline}"
           f"<path d='{path}' fill='none' stroke='#3ddc84' stroke-width='2'/>{dots}{xt}"
           f"<text x='{pad}' y='{Hh-6}' fill='#7d828c' font-size='10'>round · model's own single-sample cat_read</text></svg>")
    cards = "".join(
        f"<div class=card><div class=ct>round {s['round']} · cat_read {s['read']:+.4f}</div><pre>{html.escape(s['art'][:800])}</pre></div>"
        for s in shown)
    d0, dn = hist[0]["read"], hist[-1]["read"]; trend = dn - d0
    crossed = dn >= real
    ok = trend > 0
    verdict = (f"cat_read rose {d0:+.4f}→{dn:+.4f}. " +
               ("It CROSSED the clean img2ascii bar — the agent would now confuse the model's cat for a real one."
                if crossed else f"Still {real-dn:+.4f} short of the clean-real bar ({real:+.3f}); the reward points the right way but needs more rounds/budget.")
               if ok else f"cat_read did not rise ({d0:+.4f}→{dn:+.4f}); at this budget confusion-RFT did not move the model (check diversity for hacking).")
    divs = [h["div"] for h in hist if h["div"] is not None]
    divnote = f" Accepted-art diversity {divs[0]:.1f}→{divs[-1]:.1f} glyphs (guard)." if len(divs) >= 2 else ""
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>confusion-RFT</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:940px}}
 h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:13px;color:#8a90a0;margin:22px 0 8px}}
 .sub{{color:#7d828c;max-width:840px;margin-bottom:14px;line-height:1.6}} code{{color:#f5c451}}
 .verdict{{padding:11px 14px;border-radius:8px;margin:8px 0 16px;font-weight:600;
   background:{'#13301f' if ok else '#301717'};border:1px solid {'#2a6b48' if ok else '#6b2a2a'};color:{'#5fd39a' if ok else '#ef8a8a'}}}
 .cards{{display:flex;gap:10px;flex-wrap:wrap}} .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:9px;width:300px}}
 .ct{{color:#7fd0ff;font-size:11px;margin-bottom:5px}} pre{{margin:0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:9px;line-height:1.05;white-space:pre;overflow:auto;max-height:200px}}
</style></head><body>
<h1>confusion-RFT — training the generator on the agent's eye</h1>
<div class=sub>Reward = <code>cat_read = cos(img,"a cat") − cos(img,"a dog")</code> (the “touch the cat” agent's judge),
cascade-selected (MiniLM preselect → Gemini on finalists). The bar is a clean img2ascii cat's read; crossing it
means the agent would confuse the model for a real cat. ~{calls} Gemini calls. base ckpt.pt → ckpt_rft_confusion.pt.</div>
<div class=verdict>{verdict}{divnote}</div>
{svg}
<h2>best accepted cat per round</h2>
<div class=cards>{cards}</div>
</body></html>"""
    REPORT.write_text(page)


if __name__ == "__main__":
    main()
