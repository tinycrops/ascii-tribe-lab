"""generate/rft.py — rejection-sampling fine-tuning (expert iteration).

Bootstrap the generator with its own best output, judged by the index-critic:

  each round:
    1. generate N samples per training label
    2. score them with critic.reads_as (art↔label-prototype)
    3. keep the top samples per label above a floor   ← the "expert" data
    4. fine-tune the model on those accepted (label, art) pairs
    5. evaluate on a HELD-OUT label set (different phrasing) to measure real gain

The reward can be hacked — rejection sampling will happily collapse onto a
degenerate pattern that pleases the critic. So we guard: alongside the held-out
score we track a diversity proxy (mean distinct glyphs in accepted art). If score
climbs while diversity craters, that's reward-hacking, not learning — reported, not
hidden.

  python3 generate/rft.py --rounds 3 --labels 28 --n 6
"""
from __future__ import annotations
import argparse, json, math, time, sys, html
from pathlib import Path
from collections import Counter
import numpy as np
import torch

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic
from charlm import SOL, SEP, EOA

REPORT = LAB / "generate" / "rft_report.html"
HELDOUT = ["a cat", "a dog", "a fish", "a dragon", "a sword", "a heart",
           "a tree", "a star", "a flower", "a skull", "a house", "a bird"]


def training_labels(n_labels, min_count=5):
    """Labels the model has signal for: repeated apehex subject tags (mrzjy labels
    are unique sentences, so count>=min_count selects the clean repeated subjects)."""
    c = Counter()
    for ex in charlm.load_examples():
        c[ex[1:].split(SEP, 1)[0]] += 1
    junk = {"other", "one line", "miscellaneous"}
    labs = [l for l, k in c.most_common()
            if k >= min_count and 2 <= len(l) <= 22 and l.lower() not in junk]
    return labs[:n_labels]


def diversity(art: str) -> int:
    return len(set(c for c in art if c not in " \n"))


def heldout_score(model, stoi, itos, dev, labels=HELDOUT, samples=3, temperature=0.85):
    """Mean reads_as over held-out labels, a few samples each (single-sample
    quality, NOT best-of-n — measures the model itself, not the selector)."""
    vals = []
    for lab in labels:
        arts = [charlm.generate(model, stoi, itos, dev, lab, temperature=temperature, max_new=420)
                for _ in range(samples)]
        vals.append(float(np.mean(critic.reads_as_batch(arts, lab))))
    return float(np.mean(vals))


def collect(model, stoi, itos, dev, labels, n, keep, floor, temperature=1.0):
    accepted, accepted_scores, divs = [], [], []
    for lab in labels:
        samples = [charlm.generate(model, stoi, itos, dev, lab, temperature=temperature, max_new=420)
                   for _ in range(n)]
        scores = critic.reads_as_batch(samples, lab)
        order = np.argsort(-scores)
        for i in order[:keep]:
            if scores[i] >= floor and samples[i].strip():
                accepted.append((lab, samples[i]))
                accepted_scores.append(float(scores[i]))
                divs.append(diversity(samples[i]))
    return accepted, accepted_scores, divs


def finetune(model, stoi, accepted, steps, dev, lr=1.2e-4, bs=24, block=576):
    text = "".join(SOL + lab + SEP + art + EOA for lab, art in accepted)
    data = torch.tensor([stoi[c] for c in text if c in stoi], dtype=torch.long)
    if len(data) < block + 2:
        print("  (too little accepted data to fine-tune this round)"); return
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    model.train()
    last = 0.0
    for step in range(steps):
        x, y = charlm.get_batch(data, block, bs, dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        last = loss.item()
    model.eval()
    print(f"  fine-tuned {steps} steps on {len(accepted)} accepted · ft-loss {last:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--labels", type=int, default=28)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--floor", type=float, default=0.45)
    ap.add_argument("--ft-steps", type=int, default=250)
    a = ap.parse_args()

    model, stoi, itos, dev = charlm.load_model()
    labels = training_labels(a.labels)
    print(f"RFT · {len(labels)} train labels · device {dev}")
    print(f"  labels: {', '.join(labels[:12])}{' …' if len(labels)>12 else ''}")

    hist = []
    base = heldout_score(model, stoi, itos, dev)
    print(f"round 0 (base)   held-out reads_as {base:.3f}")
    hist.append({"round": 0, "heldout": base, "accepted": 0, "acc_score": None, "diversity": None})
    samples_shown = []

    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        accepted, ascores, divs = collect(model, stoi, itos, dev, labels, a.n, a.keep, a.floor)
        finetune(model, stoi, accepted, a.ft_steps, dev)
        ho = heldout_score(model, stoi, itos, dev)
        rec = {"round": rnd, "heldout": ho, "accepted": len(accepted),
               "acc_score": float(np.mean(ascores)) if ascores else None,
               "diversity": float(np.mean(divs)) if divs else None}
        hist.append(rec)
        print(f"round {rnd}   held-out reads_as {ho:.3f}  | accepted {len(accepted)} "
              f"(mean {rec['acc_score']:.3f}, diversity {rec['diversity']:.1f} glyphs)  "
              f"| {time.time()-t0:.0f}s")
        if accepted:
            top = max(zip(accepted, ascores), key=lambda z: z[1])
            samples_shown.append({"round": rnd, "label": top[0][0], "art": top[0][1], "score": top[1]})

    torch.save({"model": model.state_dict(), "cfg": model_cfg(model), "stoi": stoi, "itos": itos},
               LAB / "generate" / "ckpt_rft.pt")
    build_report(hist, samples_shown, a)
    d0, dn = hist[0]["heldout"], hist[-1]["heldout"]
    print(f"\nheld-out reads_as: {d0:.3f} → {dn:.3f}  ({'+' if dn>=d0 else ''}{dn-d0:.3f})")
    print(f"saved generate/ckpt_rft.pt  ·  report generate/rft_report.html")


def model_cfg(model):
    return dict(vocab=model.tok.num_embeddings, n_embd=model.tok.embedding_dim,
                n_head=4, n_layer=len(model.blocks), block=model.block, drop=0.1)


def build_report(hist, samples, a):
    rounds = [h["round"] for h in hist]
    ho = [h["heldout"] for h in hist]
    lo, hi = min(ho), max(ho)
    span = (hi - lo) or 1.0
    bars = ""
    for h in hist:
        frac = (h["heldout"] - lo) / span
        acc = "" if h["acc_score"] is None else f"acc {h['acc_score']:.3f} · div {h['diversity']:.1f}"
        bars += (f"<div class=row><div class=rl>round {h['round']}</div>"
                 f"<div class=track><div class=fill style='width:{12+frac*78:.0f}%'>"
                 f"{h['heldout']:.3f}</div></div><div class=meta>{acc}</div></div>")
    cards = "".join(
        f"<div class=card><div class=ct>round {s['round']} · {html.escape(s['label'])} · {s['score']:.3f}</div>"
        f"<pre>{html.escape(s['art'][:1000])}</pre></div>" for s in samples)
    trend = ho[-1] - ho[0]
    verdict = ("held-out score rose — the model learned from its own critic-selected output"
               if trend > 0.005 else
               "held-out score flat/down — at this budget RFT did not improve the model "
               "(or the critic is being hacked; check the diversity column)")
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>RFT trajectory</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:30px;max-width:980px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;margin-bottom:18px;max-width:820px;line-height:1.5}}
 .row{{display:flex;align-items:center;gap:12px;margin:7px 0}} .rl{{width:70px;color:#9aa0aa}}
 .track{{flex:1;background:#14161b;border:1px solid #23262e;border-radius:6px;height:24px;overflow:hidden}}
 .fill{{background:linear-gradient(90deg,#1b3a2a,#3ddc84);height:100%;color:#04110a;font-weight:700;
        display:flex;align-items:center;justify-content:flex-end;padding-right:8px;border-radius:6px;font-size:11px}}
 .meta{{width:170px;color:#7d828c;font-size:11px}}
 .verdict{{margin:16px 0;padding:12px 14px;background:#14161b;border:1px solid #23262e;border-radius:8px;color:#cdd2da}}
 h2{{font-size:14px;color:#8a90a0;margin:24px 0 10px}}
 .cards{{display:flex;gap:10px;flex-wrap:wrap}} .card{{background:#14161b;border:1px solid #23262e;border-radius:8px;padding:9px;width:300px}}
 .ct{{color:#7fd0ff;font-size:11px;margin-bottom:5px}} pre{{margin:0;background:#000;padding:6px;border-radius:4px;color:#9fe6c0;font-size:10px;line-height:1.05;white-space:pre;overflow:auto;max-height:200px}}
</style></head><body>
<h1>rejection-sampling fine-tuning — held-out trajectory</h1>
<div class=sub>Each round: generate {a.n}/label, keep the critic's top {a.keep} above {a.floor}, fine-tune {a.ft_steps} steps,
then score on {len(HELDOUT)} <b>held-out</b> labels (different phrasing than training). The bar is single-sample
held-out reads_as — the model itself, not best-of-n. <b>div</b> = mean distinct glyphs in accepted art (the
reward-hacking guard: if score rises while div collapses, the critic is being gamed).</div>
{bars}
<div class=verdict><b>Verdict:</b> {verdict}. Held-out {ho[0]:.3f} → {ho[-1]:.3f} ({'+' if trend>=0 else ''}{trend:.3f}).</div>
<h2>best accepted sample per round</h2>
<div class=cards>{cards}</div>
</body></html>"""
    REPORT.write_text(page)


if __name__ == "__main__":
    main()
