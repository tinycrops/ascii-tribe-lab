# corpus/ — unified labeled ASCII-art corpus

The training substrate for a model that generates (and eventually animates) ASCII art.
"A lot more than just amoeba": **150,422 labeled (label → ASCII) depictions** unified from
three datasets, plus **295 animation-relevant sequences**.

## Why
The labels already existed — scattered across three incompatible schemas. This folder
normalizes them into one streamable JSONL so they can feed a model. The amoeba sheet showed
that ASCII meaning below the perceptual cliff is carried by *labels/convention*; this scales
that insight from 1 subject to ~150k.

## Two tiers
- **depictions** (`ascii_corpus.jsonl`, ~150k) — flat (label → art). Record:
  `{id, source, art, label, prompt, style, w, h, n_glyphs, charset, charset_size, density}`.
  - `apehex` 5,287 — human-drawn; `label`=subject tag (435 of them), `style`=category, `prompt`=caption.
  - `mrzjy` 138,941 — instruction pairs; `label`/`prompt`=the NL drawing request.
  - `jdpressman` 6,194 — diffusion→ASCII; `label`=subject, `style`=style, `prompt`=description.
- **sequences** (`sequences.jsonl`, 295) — multiple labeled states/views of ONE subject:
  `{subject, kind, source, n, frames:[...]}`. `kind`=`state-sheet` (amoeba, a true 25-frame
  pose sequence) or `variation` (294 apehex subjects with ≥4 depictions = a sampled shape-space).
  This is the bridge from static labels to animation.

## Build / browse / test
```bash
python3 corpus/build_corpus.py                      # all sources → ascii_corpus.jsonl + manifest.json
python3 corpus/build_corpus.py --sources apehex --limit 2000   # subset (fast)
python3 corpus/build_sequences.py                   # → sequences.jsonl
python3 corpus/browse.py                            # → index.html (observable sample)
python3 corpus/test_corpus.py                       # smoke test
```
Full rebuild is ~25 s. `ascii_corpus.jsonl` is ~161 MB (not committed; regenerate).

## Notes / honesty
- Genuine inline per-glyph labeling (amoeba's `<-- caption`) is **unique to amoeba** in apehex;
  the other `<--` "sheets" are drawing elements (arrows), not labels. Don't try to mine more sheets.
- `mrzjy` art is often sparse/low-density (LLM-generated); `apehex` is the clean human signal;
  `jdpressman` is abstract (ASCII from diffusion). Filter by `source`/`density` for your use.
- `variation` clusters are NOT smooth animations — they're independent depictions of one concept.
  Treat them as a shape-space to interpolate, not pre-made frames.

## Embedding index (built) — `corpus/index/`
`embed_index.py` embeds every record's **label-key** (`"{label}. {prompt}"`) and **art-as-text**
into one shared 384-d space with `sentence-transformers/all-MiniLM-L6-v2` (local, GPU, mean-pool +
L2-norm). So the corpus is addressable by meaning: a NL label query reaches both similar labels and
similar drawings, across all three sources at once.
```
corpus/index/info.json   model/dim/n/fields      emb_key.f16.npy  (150422,384) L2-norm
corpus/index/ids.json    record ids (row order)  emb_art.f16.npy  (150422,384) L2-norm
corpus/index/meta.jsonl  {id,source,label,prompt,w,h} per row
```
```bash
python3 corpus/embed_index.py                    # build full (≈36 min on GPU, art pass dominates)
python3 corpus/embed_index.py --limit 3000       # quick subset
python3 corpus/embed_index.py --query "a dragon" # search; --field key|art --source apehex
python3 corpus/retrieve_demo.py                  # → retrieval.html (NL query → top ASCII hits)
python3 corpus/test_index.py                     # smoke test (HF_HUB_OFFLINE=1)
```
`from embed_index import search; search("a castle", k=8, field="key", source=None)`.
Validated quality: fish 0.90, castle 0.87, sword 0.83, dragon 0.81, cat 0.76. Arrays are fp16
(~111 MB each), not committed — regenerate. Run with `HF_HUB_OFFLINE=1` to avoid network.

## Next
- Use `../world/` to turn any static depiction into a depth/walk animation with a stable label.
- Train a label→art model on the depictions tier; condition on retrieved few-shot art from the index;
  condition animation on the sequences tier.
- Optional: re-embed a high-value slice with Gemini (multimodal, image-native) via `../trace_store.py`
  for quality comparison against MiniLM-on-text.
