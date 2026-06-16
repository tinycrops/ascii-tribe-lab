# RUNBOOK — reproducing an ascii-tribe-lab subject run

End-to-end steps to take ONE subject (hand-drawn apehex ASCII + a photo) through
the full 8-step experiment and produce a self-contained multipage HTML report.
The cat run (`build_pages.py` + top-level pages) and the elephant run
(`elephant/`) are the two worked examples. This is how to make a third.

## What each step proves (the arc)
0 first pairing · 1 common medium · 2 figure/ground · 3 pose & delta ·
4 SAM3 segmentation · 5 Tribev2 brain space (2×2) · 6 resolution journey ·
7 TRIBE vs Gemini. Steps 0–4 establish that pixel/character metrics cannot
bridge a line drawing and a photo. Steps 5–7 measure the same gap in two model
spaces and find: a naturalistic-video brain encoder (TRIBE) **inverts** on
low-res/line-art ASCII, while a web-scale semantic embedder (Gemini) holds a
correct read. See `elephant/index.html` and the top-level `index.html`.

## Machine dependencies (NOT on this box)
- **ath-ms-7a72** — runs both SAM3 and TRIBE (GPU: Quadro P4000, sm_61).
  - SAM3: official repo `~/sam3`, venv `~/sam3/.venv` (torch 2.7.1+cu126).
    The P4000 needs the Pascal fused-op fallback — apply `scripts/sam3_pascal_fused.patch`
    to `~/sam3/sam3/perflib/fused.py` if missing. HF gate for facebook/sam3 accepted.
  - TRIBE: `~/tribe-local/.venv` (torch 2.6.0+cu124). Ingests a video, emits
    `(T,20484)`. NOTE the box also has a system torch 2.11 that does NOT support
    the P4000 — always use the venvs above.
- **lil-blue** — Parakeet ASR worker; must be up (`TRIBE_PARAKEET_HOST=lil-blue`).
- **Gemini Embedding 2** — runs locally; needs `GEMINI_API_KEY` in env + google-genai.
- Local: ffmpeg, nilearn (Destrieux atlas), PIL, pandas, matplotlib.

## Procedure (≈1 h, dominated by ~7 TRIBE runs at ~6 min each)

```bash
SUB=elephant ; RUN=elephant ; mkdir -p $RUN/tribe $RUN/sam

# 1. artifacts: drawing render + photo + img2ascii ladder + 6s videos
#    (pick a clean apehex drawing index; control reuses the cat run's house)
python3 scripts/make_artifacts.py --out $RUN/tribe --subject $SUB \
  --drawing-parquet /media/ath/video/ascii-datasets/apehex-ascii-art/asciiart/train/animals.parquet \
  --drawing-index 367 \
  --photo-url "https://upload.wikimedia.org/wikipedia/commons/thumb/3/37/African_Bush_Elephant.jpg/500px-African_Bush_Elephant.jpg" \
  --control-from tribe

# 2. SAM3 segmentation (step 4)
scripts/run_sam3.sh $RUN/tribe/photo_${SUB}_full.png $SUB $RUN/sam

# 3. TRIBE on every video (step 5/6 inputs); reuse cat house vectors as control
scripts/run_tribe.sh $RUN/tribe ascii_$SUB photo_$SUB ladder_500 ladder_200 ladder_100 ladder_50 ladder_23
cp tribe/ascii_house_tribe.npy tribe/photo_house_tribe.npy $RUN/tribe/   # control reuse

# 4. Gemini embedding (step 7 input)
python3 scripts/gemini_embed.py --dir $RUN/tribe --subject $SUB --out $RUN/gemini_results.json

# 5. brain-space analysis → tribe_results.json, ladder_results.json,
#    compare_results.json + ladder_journey.png + model_compare.png
python3 $RUN/analyze_brain.py

# 6. build the multipage HTML (auto-includes whatever steps have data)
cd $RUN && python3 build_run.py    # → $RUN/index.html + step0..7.html
```

## File map
- `transforms.py` — image_to_ascii, density/diversity, delta, overlay, fill.
- `scripts/make_artifacts.py` — step-0..6 input artifacts + videos.
- `scripts/run_sam3.sh` + `scripts/sam3_segment.py` + `.patch` — SAM3 (step 4).
- `scripts/run_tribe.sh` — TRIBE inference loop (steps 5/6).
- `scripts/gemini_embed.py` — Gemini margins (step 7).
- `<run>/analyze_brain.py` — 2×2 + journey + compare, writes JSONs + plots.
- `<run>/build_run.py` — parameterized page builder (CONFIG at top).
- Cat run uses the older `build_pages.py` + `analyze_tribe.py` + `analyze_ladder.py`
  (same logic, pre-parameterization). New subjects should follow the `elephant/` pattern.

## Trace store — cached representations for future experiments

Everything expensive is cached under `traces/` so future work (probing,
alternative cortical readouts, aligning V-JEPA2 features with Gemini vectors)
loads instead of recomputing. API in `trace_store.py`.

```
traces/manifest.json                  # index of every (subject, artifact) record
traces/inputs/<subject>/<art>.png     # exact image shown to the encoders
traces/gemini/<subject>/<art>.npy     # 3072-d Gemini Embedding 2 vector
traces/tribe/<subject>/<art>.npz      # pred (T,20484) · fused (1,T,1152)
                                      #   · feat_video (1,L,1408,T) V-JEPA2 ViT-G
```

```python
import trace_store as ts
ts.summary()                          # what's cached
g = ts.load_gemini("elephant", "ascii_elephant")     # (3072,)
t = ts.load_tribe("elephant", "ascii_elephant")      # {'pred','fused','feat_video','meta'}
```

Populate: `scripts/tribe_capture.py` (on 7a72) wraps TRIBE's `aggregate_features`
to dump per-modality features + the fused state alongside predictions, into the
npz the store expects. Silent-image inputs activate only `feat_video` (no
audio/text). After a capture batch, `scripts/finalize_traces.py` re-indexes the
manifest. Each artifact's full trace is ~0.6 MB compressed.

## world/ — embodiment stage (step 8, building block 1)

Turns the measured resolution cliff into a pseudo-3D stage where **depth is
resolution**: an avatar (a hand-drawn apehex ASCII drawing) re-rasterises at a
column count set by its distance, and each frame is tagged with the recognition
band replayed from the committed `*_results.json` (alive / uncanny / dissolved).
Self-contained — no extra deps beyond PIL.

```bash
python3 world/walk.py --subject cat        # → world/walk_cat.html (playable)
python3 world/walk.py --subject elephant   # → world/walk_elephant.html
python3 world/test_world.py                # smoke test
```

`world/engine.py` (renderer) · `world/perception.py` (horizon, data-driven) ·
`world/walk.py` (driver+HTML) · `world/index.html` (landing) · `world/AGENTS.md`
(guide + next building blocks). Linked as step 8 from the top-level `index.html`.

## Caveats baked into the results
- Still-image loops suppress motion (MT+) and speech (STS); compare deltas not absolutes.
- TRIBE predicts the average of 25 training brains, weakest at V1/V2 and subcortex.
- The white-surface figure/ground threshold (step 2) only works on near-uniform
  backgrounds (cat). Natural backgrounds (elephant/savanna) require SAM3 — which
  is why step 4 exists.
