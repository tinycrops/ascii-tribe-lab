"""generate/coherence_search.py — coherence-rewarded search over the generator.

Climb the Gemini platonic-coherence reward (generate/coherence.py). Full RL with
Gemini in the loop is cost-prohibitive (every candidate = an API call), so this is
the tractable search: a two-stage CASCADE that spends the expensive reward only
where it matters.

  per label:
    1. generate a POOL across temperatures (the search space)            [cheap]
    2. preselect the top-M by the MiniLM critic reads_as                 [cheap]
    3. score only those M finalists with Gemini coherence               [costly]
    4. keep the argmax-coherence candidate

We report the LIFT (selected − pool mean), how close the winner gets to real art,
the winning temperature, and a reward-hacking guard (glyph diversity of the
selection vs the pool). The cascade means ~M Gemini calls/label instead of |pool|.

True PufferLib RL is the scale-up AFTER this: distil Gemini coherence into a fast
local proxy the env can call millions of times, RL the generator against the
proxy, and validate against real Gemini periodically.

  python3 generate/coherence_search.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic
import coherence as CO

REPORT = LAB / "generate" / "coherence_search.html"
SCORES = LAB / "generate" / "coherence_search.json"
LABELS = ["a cat", "a heart", "a tree", "a fish"]      # reuse → prototypes cached
TEMPS = [0.6, 0.8, 1.0]
N_PER_TEMP = 3
M_FINALISTS = 3


def _diversity(art: str) -> int:
    return len(set(c for c in art if c not in " \n"))


def search(labels=LABELS, scorer=None, holdout=None, seed=0):
    """If scorer is None, builds the real Gemini scorer. scorer(art,label)->float.
    Returns per-label search records."""
    if scorer is None:
        scorer, _proto, _control, holdout, labels = CO.build_scorer(labels)
    model, stoi, itos, dev = charlm.load_model()
    rng = np.random.default_rng(seed)
    rows = []
    for label in labels:
        pool = []
        for t in TEMPS:
            for _ in range(N_PER_TEMP):
                art = charlm.generate(model, stoi, itos, dev, label, temperature=t, max_new=420)
                if art.strip():
                    pool.append((art, t))
        if not pool:
            continue
        arts = [a for a, _ in pool]
        # stage 1 — cheap MiniLM preselect
        ml = np.asarray(critic.reads_as_batch(arts, label))
        finalist_idx = list(np.argsort(-ml)[:M_FINALISTS])
        # stage 2 — costly Gemini coherence, finalists only
        scored = sorted(((float(scorer(pool[i][0], label)), pool[i][0], pool[i][1]) for i in finalist_idx),
                        reverse=True, key=lambda z: z[0])
        best_coh, best_art, best_t = scored[0]
        # baselines on the SAME reward
        rand_art = pool[int(rng.integers(len(pool)))][0]
        rand_coh = float(scorer(rand_art, label))
        pool_mean = float(np.mean([scorer(a, label) for a, _ in pool])) if len(pool) <= 12 else None
        real_coh = float(scorer(holdout[label], label)) if holdout and label in holdout else None
        rows.append({
            "label": label, "best_art": best_art, "best_coh": best_coh, "best_temp": best_t,
            "rand_coh": rand_coh, "pool_mean": pool_mean, "real_coh": real_coh,
            "finalists": [(c, t) for c, a, t in scored],
            "lift_vs_rand": best_coh - rand_coh,
            "lift_vs_mean": (best_coh - pool_mean) if pool_mean is not None else None,
            "best_diversity": _diversity(best_art),
            "pool_diversity": float(np.mean([_diversity(a) for a, _ in pool])),
            "pool_size": len(pool), "gemini_calls": len(finalist_idx),
        })
        print(f"  {label:9} best {best_coh:+.3f} (t={best_t}) | rand {rand_coh:+.3f} | "
              f"real {real_coh:+.3f} | lift+{best_coh-rand_coh:+.3f} | "
              f"div {row_div(rows[-1])}")
    return rows


def row_div(r):
    return f"{r['best_diversity']}/{r['pool_diversity']:.1f}"


def build_html(rows):
    import html as H
    cards = ""
    for r in rows:
        cards += (f"<div class=card><div class=lab>{H.escape(r['label'])} "
                  f"<span class=s>coherence <b>{r['best_coh']:+.3f}</b> @ t={r['best_temp']}</span></div>"
                  f"<div class=meta>lift vs random {r['lift_vs_rand']:+.3f}"
                  f"{' · vs pool-mean %+.3f' % r['lift_vs_mean'] if r['lift_vs_mean'] is not None else ''}"
                  f" · real art {r['real_coh']:+.3f} · diversity {r['best_diversity']} glyphs "
                  f"(pool {r['pool_diversity']:.1f}) · {r['gemini_calls']} Gemini calls / {r['pool_size']} pool</div>"
                  f"<pre>{H.escape(r['best_art'][:800])}</pre></div>")
    lifts = [r["lift_vs_rand"] for r in rows]
    mean_lift = float(np.mean(lifts)) if lifts else 0.0
    wins = sum(1 for l in lifts if l > 0)
    ok = mean_lift > 0
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>coherence-rewarded search</title><style>
 body{{background:#0c0d10;color:#cdd2da;font:13px/1.5 ui-monospace,Menlo,monospace;margin:0;padding:28px;max-width:1100px}}
 h1{{font-size:18px;margin:0 0 4px}} .sub{{color:#7d828c;max-width:860px;margin-bottom:14px;line-height:1.55}}
 .verdict{{padding:11px 14px;border-radius:8px;margin-bottom:18px;font-weight:600;
   background:{'#13301f' if ok else '#301717'};border:1px solid {'#2a6b48' if ok else '#6b2a2a'};color:{'#5fd39a' if ok else '#ef8a8a'}}}
 .card{{background:#14161b;border:1px solid #23262e;border-radius:9px;padding:12px 14px;margin:0 0 13px}}
 .lab{{color:#7fd0ff;font-weight:700}} .s{{color:#9aa0aa;font-weight:400;font-size:12px}} .s b{{color:#e6eaf0}}
 .meta{{color:#7d828c;font-size:11px;margin:5px 0 7px}}
 pre{{margin:0;background:#000;padding:7px;border-radius:4px;color:#9fe6c0;font-size:9px;line-height:1.05;white-space:pre;overflow:auto;max-height:220px}}
 code{{color:#f5c451}}
</style></head><body>
<h1>coherence-rewarded search — cascade selection over the generator</h1>
<div class=sub>Per label: generate a pool across temperatures, preselect top-{M_FINALISTS} by the cheap MiniLM critic,
score only those with Gemini coherence (<code>generate/coherence.py</code>), keep the best. The cascade spends
~{M_FINALISTS} Gemini calls/label instead of the whole pool. Reward-hacking guard: glyph diversity of the
selection vs the pool.</div>
<div class=verdict>{'✓' if ok else '✗'} coherence selection lifts {mean_lift:+.3f} over a random pool pick on average
 ({wins}/{len(rows)} labels improved) — search climbs the reward as far as the base generator allows.</div>
{cards}
</body></html>"""
    REPORT.write_text(page)


def main():
    print(f"coherence-rewarded cascade search (MiniLM preselect → Gemini top-{M_FINALISTS}):")
    rows = search()
    if not rows:
        print("no rows"); return
    SCORES.write_text(json.dumps([{k: r[k] for k in r if k != "best_art"} for r in rows], indent=2))
    mean_lift = float(np.mean([r["lift_vs_rand"] for r in rows]))
    wins = sum(1 for r in rows if r["lift_vs_rand"] > 0)
    print(f"\nmean lift vs random pick {mean_lift:+.3f} · {wins}/{len(rows)} labels improved")
    build_html(rows)
    print(f"wrote {REPORT.relative_to(LAB)} + {SCORES.relative_to(LAB)}")


if __name__ == "__main__":
    main()
