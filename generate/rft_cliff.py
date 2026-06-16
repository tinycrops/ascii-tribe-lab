"""generate/rft_cliff.py — rejection-sampling fine-tuning with the CLIFF reward.

The graduation step: generic RFT (generate/rft.py) accepts samples by the cheap
MiniLM `reads_as`. Here the acceptance reward is the Gemini-grounded
cliff-coherence (generate/cliff_reward.py) — "does this drawing still read as its
concept at the resolution dropoff (cols 100–150)?" — so the model is fine-tuned on
its own output that survives the cliff.

  each round:
    1. generate a POOL per label
    2. cascade: MiniLM preselect top-M  →  Gemini cliff-score those finalists  [cost-correct]
    3. keep the top-K by cliff-coherence as the expert set
    4. fine-tune the model on the accepted (label, art) pairs
    5. re-measure SINGLE-SAMPLE cliff-coherence (the model itself, not the selector)

Starts from the base generator (ckpt.pt), saves to ckpt_rft_cliff.pt (the
reads_as RFT ckpt_rft.pt is left untouched). Reward-hacking guard: accepted-art
glyph diversity is tracked alongside the score. Gemini keys rotate on quota
(coherence.gembed). Costs real API per round.

  HF_HUB_OFFLINE=1 python3 generate/rft_cliff.py --rounds 2 --n 8 --keep 2
"""
from __future__ import annotations
import argparse, json, sys, time, html
from pathlib import Path
import numpy as np
import torch

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic, rft
import cliff_reward as CR

REPORT = LAB / "generate" / "rft_cliff_report.html"
CKPT_OUT = LAB / "generate" / "ckpt_rft_cliff.pt"
LABELS = CR.LABELS                       # concepts with cached cliff prototypes
TEMPS = [0.8, 1.0]


def collect_cliff(model, stoi, itos, dev, labels, coh, n, m, keep, floor):
    """Cascade acceptance: pool → MiniLM preselect M → Gemini cliff-score → keep K."""
    accepted, ascores, divs, calls = [], [], [], 0
    per_t = max(1, n // len(TEMPS))
    for lab in labels:
        pool = [charlm.generate(model, stoi, itos, dev, lab, temperature=t, max_new=420)
                for t in TEMPS for _ in range(per_t)]
        pool = [a for a in pool if a.strip()]
        if not pool:
            continue
        ml = critic.reads_as_batch(pool, lab)
        fin = list(np.argsort(-ml)[:m])
        scored = sorted(((coh(pool[i], lab), pool[i]) for i in fin), reverse=True, key=lambda z: z[0])
        calls += len(fin)
        for s, a in scored[:keep]:
            if s >= floor:
                accepted.append((lab, a)); ascores.append(float(s)); divs.append(rft.diversity(a))
    return accepted, ascores, divs, calls


def eval_cliff(model, stoi, itos, dev, labels, coh, samples, temperature=0.85):
    """Mean SINGLE-SAMPLE cliff-coherence over labels — the model itself."""
    vals, calls = [], 0
    for lab in labels:
        arts = [charlm.generate(model, stoi, itos, dev, lab, temperature=temperature, max_new=420)
                for _ in range(samples)]
        vals.append(float(np.mean([coh(a, lab) for a in arts]))); calls += len(arts)
    return float(np.mean(vals)), calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n", type=int, default=8)        # pool per label
    ap.add_argument("--m", type=int, default=3)        # MiniLM finalists (Gemini-scored)
    ap.add_argument("--keep", type=int, default=2)     # accepted per label
    ap.add_argument("--floor", type=float, default=-1.0)
    ap.add_argument("--eval-samples", type=int, default=2)
    ap.add_argument("--ft-steps", type=int, default=150)
    a = ap.parse_args()

    coh, holdout, labels = CR.build_cliff_scorer(LABELS)
    model, stoi, itos, dev = charlm.load_model()
    total_calls = 0
    print(f"cliff-RFT · {len(labels)} labels · device {dev} · reward = Gemini cliff-coherence (cols {CR.CLIFF_COLS})")
    print(f"  labels: {', '.join(labels)}")

    base, c = eval_cliff(model, stoi, itos, dev, labels, coh, a.eval_samples)
    total_calls += c
    print(f"round 0 (base)   single-sample cliff-coherence {base:+.4f}")
    hist = [{"round": 0, "cliff": base, "accepted": 0, "acc_score": None, "diversity": None}]
    shown = []

    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        accepted, ascores, divs, c = collect_cliff(model, stoi, itos, dev, labels, coh, a.n, a.m, a.keep, a.floor)
        total_calls += c
        rft.finetune(model, stoi, accepted, a.ft_steps, dev, block=320)
        ev, c = eval_cliff(model, stoi, itos, dev, labels, coh, a.eval_samples)
        total_calls += c
        rec = {"round": rnd, "cliff": ev, "accepted": len(accepted),
               "acc_score": float(np.mean(ascores)) if ascores else None,
               "diversity": float(np.mean(divs)) if divs else None}
        hist.append(rec)
        print(f"round {rnd}   cliff-coherence {ev:+.4f}  | accepted {len(accepted)} "
              f"(mean {rec['acc_score']:+.4f}, div {rec['diversity']:.1f} glyphs)  | {time.time()-t0:.0f}s")
        if accepted:
            top = max(zip(accepted, ascores), key=lambda z: z[1])
            shown.append({"round": rnd, "label": top[0][0], "art": top[0][1], "score": top[1]})

    torch.save({"model": model.state_dict(), "cfg": rft.model_cfg(model), "stoi": stoi, "itos": itos}, CKPT_OUT)
    build_report(hist, shown, a, total_calls)
    d0, dn = hist[0]["cliff"], hist[-1]["cliff"]
    print(f"\nsingle-sample cliff-coherence: {d0:+.4f} → {dn:+.4f}  ({'+' if dn>=d0 else ''}{dn-d0:.4f})")
    print(f"Gemini calls this run: ~{total_calls} coh-scores (×{len(CR.CLIFF_COLS)} embeds each, cached)")
    print(f"saved {CKPT_OUT.relative_to(LAB)}  ·  report {REPORT.relative_to(LAB)}")


def build_report(hist, shown, a, calls):
    cl = [h["cliff"] for h in hist]
    lo, hi = min(cl), max(cl)
    span = (hi - lo) or 1.0
    bars = ""
    for h in hist:
        frac = (h["cliff"] - lo) / span
        meta = "" if h["acc_score"] is None else f"acc {h['acc_score']:+.4f} · div {h['diversity']:.1f}"
        bars += (f"<div class=row><div class=rl>round {h['round']}</div>"
                 f"<div class=track><div class=fill style='width:{12+frac*78:.0f}%'>{h['cliff']:+.4f}</div></div>"
                 f"<div class=meta>{meta}</div></div>")
    cards = "".join(
        f"<div class=card><div class=ct>round {s['round']} · {html.escape(s['label'])} · {s['score']:+.4f}</div>"
        f"<div class=two><div><div class=cap>generated</div><pre>{html.escape(s['art'][:700])}</pre></div>"
        f"<div><div class=cap>at cliff (cols {CR.CLIFF_COLS[-1]})</div><pre>{html.escape(CR.render_at(s['art'], CR.CLIFF_COLS[-1])[:700])}</pre></div></div></div>"
        for s in shown)
    trend = cl[-1] - cl[0]
    ok = trend > 0
    verdict = ("the model's OWN single-sample cliff-coherence rose — fine-tuning on cliff-selected "
               "output moved the base generator toward the dropoff" if ok else
               "single-sample cliff-coherence flat/down — at this budget cliff-RFT did not move the "
               "model (check the diversity column for reward-hacking, or raise rounds/pool)")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>cliff-RFT trajectory</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.55 ui-monospace,Menlo,monospace;margin:0;padding:30px;max-width:1000px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;margin-bottom:18px;max-width:860px;line-height:1.6}}
 .row{{display:flex;align-items:center;gap:12px;margin:7px 0}} .rl{{width:70px;color:#9aa0aa}}
 .track{{flex:1;background:#14161b;border:1px solid #23262e;border-radius:6px;height:24px;overflow:hidden}}
 .fill{{background:linear-gradient(90deg,#1b3a2a,#3ddc84);height:100%;color:#04110a;font-weight:700;
        display:flex;align-items:center;justify-content:flex-end;padding-right:8px;border-radius:6px;font-size:11px}}
 .meta{{width:200px;color:#7d828c;font-size:11px}}
 .verdict{{margin:16px 0;padding:12px 14px;border-radius:8px;
   background:{'#13301f' if ok else '#301717'};border:1px solid {'#2a6b48' if ok else '#6b2a2a'};color:{'#5fd39a' if ok else '#ef8a8a'}}}
 h2{{font-size:14px;color:#8a90a0;margin:24px 0 10px}}
 .cards{{display:flex;gap:10px;flex-wrap:wrap}} .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:9px;width:330px}}
 .ct{{color:#7fd0ff;font-size:11px;margin-bottom:5px}} .two{{display:flex;gap:8px}} .two>div{{flex:1}}
 .cap{{color:#7d828c;font-size:10px;margin-bottom:3px}}
 pre{{margin:0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:8px;line-height:1.0;white-space:pre;overflow:auto;max-height:200px}}
 code{{color:#f5c451}}
</style></head><body>
<h1>cliff-RFT — fine-tuning the generator on cliff-coherent output</h1>
<div class=sub>Reward = Gemini Embedding 2 cliff-coherence (<code>generate/cliff_reward.py</code>, cols {CR.CLIFF_COLS}) via the
cascade (MiniLM preselect → Gemini score finalists). Bars are <b>single-sample</b> cliff-coherence of the model
itself (not best-of-n), over {len(LABELS)} concepts. <b>div</b> = mean glyphs in accepted art (reward-hacking guard).
~{calls} Gemini coh-scores this run. Started from ckpt.pt → saved ckpt_rft_cliff.pt.</div>
{bars}
<div class=verdict><b>Verdict:</b> {verdict}. Cliff-coherence {cl[0]:+.4f} → {cl[-1]:+.4f} ({'+' if trend>=0 else ''}{trend:.4f}).</div>
<h2>best accepted sample per round</h2>
<div class=cards>{cards}</div>
</body></html>"""
    REPORT.write_text(page)


if __name__ == "__main__":
    main()
