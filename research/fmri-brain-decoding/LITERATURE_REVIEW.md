# Literature Review: fMRI Visual Brain-Decoding

Paper-by-paper. Each entry: core idea, architecture, what it beats, code/weights
status, and the limitation that matters for follow-up work.

Verified June 2026 via arXiv / official repos. Where a year reads "2026" the
presentation used prospective venue years (e.g. ICLR'26 = preprint Oct 2025).

---

## Part A — The Weizmann (Irani lab) line

These four papers share one backbone idea: **stop treating each subject's brain
as a private, fixed-size feature vector.** Instead group voxels into
functionally-similar clusters that are *shared across all subjects*, so the
model trains jointly on a "crowd of brains."

### A1. The Wisdom of a Crowd of Brains: A Universal Brain Encoder
- arXiv 2406.12179 (Jun 2024); Beliy*, Wasserman*, Zalcher, Irani. CCN 2026.
- **Direction: image -> brain (an *encoder*/forward model).** This is the
  foundation the other three build on.
- **Idea:** learn a unique **voxel-embedding** per brain-voxel. Predict each
  voxel's response to an image by **cross-attention between that voxel's
  embedding and multi-level DINOv2 image features.** The voxel's functional role
  (faces, food, text, places...) *emerges* from where it attends.
- **Why it matters:** one model absorbs many subjects / datasets / scanners
  (3T + 4T + 7T) into a 256-d shared voxel space. Enables fast transfer to a
  new subject with few examples, and lets you *read off brain functional
  organization* by clustering voxel-embeddings.
- **For us:** this is a clean, differentiable **forward world-model** (state ->
  observation). It is the natural thing to invert and to probe causally (see
  BrainCause).

### A2. Brain-IT: Image Reconstruction from fMRI via Brain-Interaction Transformer
- arXiv 2510.25976 (Oct 2025); Beliy, Zalcher, Kogman, Wasserman, Irani.
  ICLR 2026.
- **Direction: brain -> image (a *decoder*).** Current SOTA reconstruction.
- **Architecture:** a **Brain-Interaction Transformer (BIT)** lets functionally-
  similar voxel-*clusters* interact, both within and across brains. Two heads:
  - **high-level head** -> CLIP/semantic features (what the object is),
  - **low-level head** -> coarse spatial/structural guide (where it is),
    using a Deep Image Prior to build a crude layout.
  The low-level reconstruction seeds the diffusion model's **initial noise**;
  the high-level CLIP features **condition** generation. Clusters and all model
  components are shared across subjects.
- **Headline result:** with only **1 hour** of a new subject's fMRI it matches
  prior methods trained on the full **40 hours**; beats SOTA on standard metrics.
- **Limitation:** still reconstruction-quality-driven; depends on NSD-scale data
  to learn the cluster structure.

### A3. Brain-IT-VQA: From Brain Signals to Answers
- arXiv 2605.29588 (2026); Beliy, Cosarinsky, Heinimann, Wasserman, Irani.
- **Visual Question Answering directly on fMRI — no image reconstruction step.**
- **Pipeline:** fMRI -> semantic decoder -> **visual + language tokens** ->
  frozen VLM (**InstructBLIP**) -> text answer.
- **Use:** ask "what color / where / is there text?" about what a subject saw,
  reading semantics straight from cortex. Reconstruction throws away queryable
  structure; this keeps it.
- **Limitation:** answers are only as good as the semantic decoder; spatial
  precision is weaker than pixel reconstruction.

### A4. BrainCause: Causal Exploration of the Brain
- arXiv '26; Golbari, Wasserman, Cosarinsky, Beliy, Oliva, Torralba, Irani,
  Rott-Shaham.
- **Idea:** use the universal *encoder* (A1) as a forward model and feed it
  **counterfactual / perturbed images**, then watch *predicted* voxel changes —
  causal intervention instead of observational correlation. "If I add a face
  here, which voxels move?"
- **For us:** this is exactly the world-model-as-source-of-truth +
  action-effect-prediction loop from `CLAUDE.md`, transplanted to cortex. The
  encoder is the simulator; counterfactual images are the actions; voxel deltas
  are the verified effect.

**Code for A1+A2:** `github.com/WeizmannVision/brainit-fmri` (single repo, both
papers). Conda `env.yml` -> env `brain-it`. Stages: encoder train -> voxel
clustering -> synthetic-fMRI generation -> decoder train (VGG + CLIP-guided) ->
diffusion refine. Inference: `python inference/full_inference.py --run_name ...`.
Pretrained weights are *promised* ("results/saved_models/") — verify presence
before planning around them. Contact: roman.beliy@weizmann.ac.il.

---

## Part B — The baseline lineage (what the talk cites to beat)

### B1. MindEye (1) — Reconstructing the Mind's Eye
- arXiv 2305.18274; Scotti et al.; **NeurIPS 2023**.
- Two parallel submodules off the same fMRI embedding: a **contrastive
  (retrieval)** head and a **diffusion-prior (reconstruction)** head mapping to
  CLIP image space, then an unCLIP/Versatile-Diffusion generator. Per-subject
  models. Set the template the whole field now follows.
- Code: `github.com/MedARC-AI/fMRI-reconstruction-NSD`. HF weights (subj 1).

### B2. MindEye2 — Shared-Subject Models, 1 Hour of Data
- arXiv 2403.11207; Scotti et al.; **ICML 2024**.
- **The key shift to shared-subject training.** Ridge-maps every subject's betas
  into a **shared-subject latent**, one shared nonlinear map to CLIP, then
  fine-tunes **SDXL unCLIP** for pixels. Pretrain on 7 subjects, fine-tune on a
  new subject with as little as **1 hour**. SOTA retrieval + reconstruction at
  the time; best-documented, most-reproducible repo in the field.
- Code: `github.com/MedARC-AI/MindEyeV2`. HF checkpoints (pretrained +
  fine-tuned). **This is our recommended starting baseline.**

### B3. MindBridge — A Cross-Subject Brain Decoding Framework
- CVPR 2024 **Highlight**; Wang et al.
- **One** model for all subjects. Handles different brain/voxel sizes via
  adaptive pooling to a common dim; **cycle reconstruction** synthesizes pseudo-
  fMRI as augmentation for low-data subjects. Competitive with subject-specific
  models using one set of weights.
- Code: `github.com/littlepure2333/MindBridge`. HF checkpoints (subj 1,2,5,7).

### B4. NeuroPictor — Multi-individual Pretraining + Multi-level Modulation
- ECCV 2024; arXiv 2403.18211; Huo et al.
- Instead of only conditioning a frozen diffusion model, it **directly modulates
  the diffusion generation** with fMRI via high- *and* low-level control
  (ControlNet-style). 3 stages: calibrated encoding -> multi-subject pretrain ->
  single-subject refine. Gives finer structural control over output.
- Code + models: project page `jingyanghuo.github.io/neuropictor/`
  (repo `jingyanghuo/NeuroPictor`).

### B5. MindTuner — Visual Fingerprint + Semantic Correction
- AAAI 2025; arXiv 2404.12630; Gong et al.
- Cross-subject with **Skip-LoRAs** to capture each subject's "visual
  fingerprint" on top of a 7-subject base, + an **fMRI->text alignment** that
  uses the image as a pivot modality to correct reconstruction semantics. Beats
  prior cross-subject SOTA on NSD at both 1h and 40h.
- Pivot-through-image alignment is a reusable trick; check repo availability
  (not confirmed in search — treat code as uncertain).

### B6. NeuroVLA / Neuro-Vision to Language
- arXiv 2404.19438; Shen et al.; **NeurIPS 2024**.
- Integrates **3D brain structure (ViT-3D)** with visual semantics, aligns fMRI
  to multi-level visual embeddings, and feeds an **LLM** for *both* visual
  reconstruction *and* language interaction (captioning, QA) in one framework —
  a precursor/cousin to Brain-IT-VQA. Known failure mode (per multigranular-eval
  work): predicts the right *concept* but wrong *scene placement*.
- Code: referenced in paper; direct repo link not confirmed — verify.

---

## Part C — Datasets

### C1. NSD — Natural Scenes Dataset  ★ primary
- 7T, 1.8mm, 1.6s TR. **8 subjects**, each viewed **9k–10k** MS-COCO natural
  scenes over 30–40 weekly sessions (~22.5k–30k trials each).
- Standard split: 9,000 subject-specific train + **1,000 shared test** images.
- Responses = session-wise z-scored single-trial **betas** (GLMSingle).
- Access: **AWS Open Data Registry (`registry.opendata.aws/nsd`)** but gated by
  the **NSD Data Access Agreement form** + terms. Python access: `nsd_access`
  (`github.com/tknapen/nsd_access`). MindEye/MindEye2 ship a preprocessed
  HuggingFace bundle (>100 GB) that *still* requires the signed NSD agreement.

### C2. NSD-Imagery — CVPR 2025
- fMRI paired with **mental imagery** (imagined, not seen). Lower SNR; the hard
  generalization test for whether a decoder learned vision vs. retrieval.
  Companion to NSD; good held-out stressor.

### C3. fMRI-on-ImageNet (Generic Object Decoding / GOD, Horikawa & Kamitani)
- 3T fMRI, ImageNet stimuli. Smaller/older; the talk uses it as a
  cross-dataset / cross-scanner transfer target (the "crowd of brains" payoff).

### C4. Vim-1 (Gallant Lab)
- ~4T fMRI, **grayscale** natural images, ~20-year-old benchmark. The oldest,
  lowest-resolution transfer target — proves universal-encoder generalization
  across scanner generations.

---

## Cross-cutting takeaways

1. **Alignment is the lever.** Every recent win comes from a better shared
   latent (ridge -> shared-subject -> voxel-embeddings -> voxel-cluster
   transformer), not from a fancier generator.
2. **Two-branch (semantic + structural) is now standard.** CLIP for *what*, a
   coarse layout to seed diffusion noise for *where*. Brain-IT and NeuroPictor
   are the cleanest examples.
3. **The field is migrating decode -> read.** Brain-IT-VQA / NeuroVLA skip pixels
   and answer questions, because reconstruction discards queryable structure.
4. **Data, not compute, is the gate.** One signed NSD agreement unlocks ~all of
   it; the rest is downloads + a 24GB+ GPU.
