# generate/ — the label→art generation + conditioning loop (first version)

Closes the pipeline: **label → generate ASCII → score against the label**. A tiny
learnable generator plus the corpus embedding index used as a critic, so generation
has a measurable objective. This is the first end-to-end version, deliberately small;
the durable parts are the loop and the critic, not the model's current quality.

## Pieces
- `charlm.py` — a self-contained nanoGPT-style char-level transformer (~3.3M params,
  no external model deps). Trains on the corpus's small arts (`h≤12, w≤40, glyphs≥8`,
  ~16.6k examples) as framed `<SOL>label<SEP>art<EOA>` sequences; primes with
  `<SOL>label<SEP>` to generate. CLI: `train` (time-boxed) / `sample`.
- `critic.py` — **the index is the objective.** `reads_as(art, label)` = cosine of the
  art-as-text and the label in the MiniLM space (`../corpus/embed_index.py`).
  `margin(art,label,control)` = discriminative score. `RetrievalBaseline` returns the
  nearest real corpus art (the bar) and `.exemplars()` (few-shot conditioning context).
- `evaluate.py` — for held-out labels, compares **model**, **model best-of-N**
  (critic selects the most label-aligned of N samples), and **retrieval**; scores all
  with the critic; writes `gallery.html` + mean scores.
- `test_generate.py` — smoke tests (framing, critic discrimination, model generates).

## Run
```bash
python3 generate/charlm.py train --max-steps 2500 --max-minutes 18    # → ckpt.pt (GPU)
python3 generate/charlm.py sample --label "a dragon"
HF_HUB_OFFLINE=1 python3 generate/evaluate.py                         # → gallery.html
HF_HUB_OFFLINE=1 python3 generate/test_generate.py
```
GPU note: the GTX 1060 has 6 GB. Training and the MiniLM critic both use it — run them
sequentially, not at once, to avoid OOM. Always `HF_HUB_OFFLINE=1` for the critic.

## The idea that makes this "intelligent"
A weak generator + a strong critic is still useful: **best-of-N** uses the index to pick
the most label-aligned sample, so the index trained earlier becomes the selector/reward.
The same `reads_as` can later be a training reward (RL / rejection-sampling fine-tune) and
the `RetrievalBaseline.exemplars` are the few-shot context for a conditioned generator.

## RFT — rejection-sampling fine-tuning (`rft.py`)
Bootstraps the generator on its own critic-selected output (expert iteration). Each round:
generate N/label → score with the critic → keep top-`keep` above `floor` → fine-tune on the
accepted (label, art) → evaluate on a **held-out** label set (different phrasing). Loads
`ckpt.pt`, writes `ckpt_rft.pt` + `rft_report.html` (held-out trajectory).
```bash
HF_HUB_OFFLINE=1 python3 generate/rft.py --rounds 3 --labels 24 --n 6 --keep 2 --ft-steps 250
```
**Reward-hacking guard:** the report tracks a diversity proxy (mean distinct glyphs in accepted
art) next to the score. Rejection sampling can collapse onto a degenerate critic-pleasing
pattern — if held-out score climbs while diversity craters, that's hacking, not learning. The
held-out eval uses single samples (not best-of-n) so it measures the *model*, not the selector.

## Honest status / next
- The char-GPT is tiny and briefly trained — expect blocky, often-illegible output; the
  point is the loop closes and is measurable. Scale model/steps to improve.
- Next: condition generation on retrieved exemplars (in-context via `critic.RetrievalBaseline.
  exemplars`); harden the critic (it can be gamed — add a legibility term); feed accepted
  frames into `../world/` to animate; condition multi-frame output on `../corpus/sequences.jsonl`.
