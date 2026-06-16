# world/ — embodied ASCII stage

Building block 1 toward a system that **embodies and animates itself through ASCII
drawings in a pseudo-3D world**. It turns the lab's measured result (a resolution
cliff in TRIBEv2 / Gemini perception of ASCII creatures) into a stage where
**depth is resolution**: an avatar far from the camera gets few character columns,
near it gets many — the same ladder both models were probed on.

## Files
- `engine.py` — pure, inspectable pseudo-3D renderer.
  - `Camera` pinhole projection: `cols_at(z)` (depth→detail), `project(x,z)`→(center_col, feet_row, cols).
  - `sprite(img, cols)` rasterises a source image to a trimmed ASCII sprite (blank=transparent).
  - `Frame` framebuffer with transparent `blit` (sprite bottom = ground contact) + `hline` horizon.
  - `Entity`, `render(cam, entities)` — painter's order (far→near).
- `perception.py` — the recognition horizon, **replayed from measured data** (no invented cliff).
  - `LADDER` holds per-subject ladder points (cols → TRIBE FFA animate-signal, Gemini img_margin),
    pulled from `../ladder_results.json` + `../gemini_results.json` (and `../elephant/...`).
  - `Perceiver(subject).at(cols)` → `Read` with interpolated signals and a `band`:
    `alive` (both perceivers agree) · `uncanny` (Gemini yes, TRIBE no) · `dissolved` (neither).
- `walk.py` — drives an avatar through depth, emits a self-contained playable HTML page.
- `amoeba.py` — parses apehex asciiart animals[7] ("the many faces of amoeba") into a
  variable-resolution classifier (25 glyph→class entries, res 0–32 chars) and tests whether
  Gemini can recover each human label from the glyph. **Finding: resolution is the wrong axis** —
  the embedder decodes shared pictograms (`$`=rich, `z`=sleep, `o.o`=glasses) at 1 char but never
  the artist's private compositions (parade/queue/skateboard). Below the perceptual cliff, meaning
  is carried by *shared-symbol-ness*, not character count. Outputs `amoeba_codebook.json`,
  `amoeba_classify.json`, `amoeba.html`; caches vectors to `../traces/gemini/amoeba/`.
- `index.html` — landing page; `walk_cat.html`, `walk_elephant.html`, `amoeba.html` — the demos.
- `recognition_nav.py` — **the recognition horizon as a navigation primitive.** `cols_at(z)`,
  `NavState`, `step`, `recognition_at(perc, state)→Read`, and `recognition_reward = min(tribe−thr,
  gemini−thr)` whose **zero-contour IS the horizon**. Depth z is both a nav coordinate and a position
  on the Platonic spectrum. Pure (only `perception.py`). Demo `--subject cat` → `recognition_nav.html`
  (cat tips uncanny→alive at z≈4.30, where reward crosses 0). Test `test_recognition_nav.py`.
- `recognition_env.py` — homeostatic RL env: a disturbance drifts the avatar; agent acts to stay in
  the `alive` band. `RecognitionNavCore` (gym-free, tested locally) + `make_gym_env`. Baselines:
  greedy 92% alive vs random 31%. Test `test_recognition_env.py`.
- `train_recognition_ppo.py` + `recognition_ppo.pt` — PPO (adapted from `~/ascii-arena-rl`), trained
  on **lil-blue 🐡** (pufferlib box). **PPO 96% alive (+10.87) > greedy 92% > random 31%.** Run on
  lil-blue: `cd ~/recognition-nav-rl && "$HOME/🐡/bin/python" train_recognition_ppo.py`.

## Regenerate
```bash
python3 world/walk.py --subject cat        # → world/walk_cat.html
python3 world/walk.py --subject elephant   # → world/walk_elephant.html
python3 world/perception.py                # print the measured horizon table
python3 world/test_world.py                # smoke test
```

## What the two walks show
- **cat**: stays *uncanny* almost the whole approach (Gemini always reads "cat"; TRIBE's
  animate signal only clears threshold in the last looming frames). The drawing lives at
  the edge of aliveness.
- **elephant**: *alive* at every depth — its low-res blob raises TRIBE's animate signal
  (the savanna-background confound, kept honest).

## Design rules (inherited from the lab)
- Tiny, observable, one tested function per step. No frame we can't print.
- Don't invent perception numbers — read them from the committed result JSONs. If you add a
  subject, add its ladder to `LADDER` from that subject's `ladder_results.json` / `gemini_results.json`.
- The avatar **is** a hand-drawn apehex ASCII drawing (see `AVATAR` in `walk.py`). Embodiment
  is through the drawing, not a separate sprite sheet.

## Next building blocks (not yet built)
- Pose/articulation: an avatar that changes shape across frames, not just scale.
- Perceiver-in-the-loop: generate a candidate frame, score it against the cached Gemini/TRIBE
  traces in `../traces/` (see `../trace_store.py`), keep the rendering that best reads as the
  creature. This closes a perception–action loop using representations already paid for.
- Multi-entity scenes with real occlusion and a moving camera.
