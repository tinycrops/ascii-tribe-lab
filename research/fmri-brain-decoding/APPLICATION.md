# Application: Runnable Experiments in fMRI Brain-Decoding

Concrete, ablatable experiments we can stand up with **public code + data**,
ordered by effort. Each phase names the repo, the data gate, the GPU it needs,
and the single metric that says "it worked."

The field's standard metrics (use these everywhere for comparability):
- **Reconstruction:** PixCorr, SSIM, AlexNet(2/5), Inception, CLIP, EffNet-B,
  SwAV. (MindEye2 ships the eval script — reuse it, don't reinvent.)
- **Retrieval:** image/brain top-1 over the 1,000 shared-test images.

---

## Phase 0 — Unblock the data (do this first, it's the long pole)

1. Sign the **NSD Data Access Agreement** (naturalscenesdataset.org form).
   Nothing below runs without it. ~1–2 day human turnaround.
2. While waiting, set up the env that needs no data:
   - clone `MedARC-AI/MindEyeV2`, `WeizmannVision/brainit-fmri`,
     `littlepure2333/MindBridge`, `jingyanghuo/NeuroPictor`.
   - create the Brain-IT conda env: `conda env create -f env.yml`.
3. Hardware check: reconstruction fine-tuning wants a **24 GB GPU** (SDXL
   unCLIP). Per the workspace map, `lil-blue` (🐡 puffer box) or the `ath-ms`
   machines are the candidates — confirm VRAM before committing.

**Done when:** NSD HuggingFace bundle (subj 1) downloaded and `nsd_access` reads
betas.

---

## Phase 1 — Reproduce a known-good baseline (MindEye2, subj 1)

- **Repo:** `MedARC-AI/MindEyeV2` with its published HF checkpoint.
- **Do:** run inference only — generate reconstructions for the 1,000 shared
  test images of subject 1, run their eval script.
- **Success:** numbers land within noise of the paper's Table for subj 1. This
  validates our data pipeline + metrics before we change anything.
- **Cost:** inference-only, hours not days.

This is the anchor. Every later result is reported as a delta vs. this.

---

## Phase 2 — SOTA comparison + the 1-hour claim (Brain-IT)

- **Repo:** `WeizmannVision/brainit-fmri`.
- **Do (a):** run Brain-IT inference, compare reconstructions to MindEye2 on the
  same 1,000 images, same metrics. Reproduce the SOTA gap.
- **Do (b) — the interesting ablation:** the **1-hour vs 40-hour** claim. Train
  the shared model on N-1 subjects, then fine-tune on subject K with only ~1h of
  its data. Plot metric vs. fine-tune-minutes (1h, 5h, 40h). This is the
  field's central efficiency question and the cleanest thing to verify
  independently.
- **Success:** Brain-IT > MindEye2 on aggregate metrics; the 1h fine-tune
  recovers most of the 40h quality.
- **Risk:** Brain-IT weights are "promised" not confirmed. If absent, training
  the encoder + clustering from scratch is multi-GPU-day. Fall back to MindBridge
  (B3) which has confirmed multi-subject HF weights.

---

## Phase 3 — The novel direction: encoder-as-simulator + counterfactuals

This is the part most aligned with ASCII Tribe Lab and least saturated by the
baselines. It uses the **universal *encoder*** (image -> voxels), not the
decoder.

- **Build:** the "Wisdom of a Crowd of Brains" forward model (in the same repo).
  Image -> predicted voxel responses, via voxel-embedding × DINOv2 cross-attn.
- **Experiment A — functional atlas:** cluster the learned voxel-embeddings;
  check the emergent clusters (faces / food / places / text) align with known
  category-selective cortex (FFA/PPA/VWFA) *and* align *across* subjects who
  never saw the same images. Metric: cross-subject cluster agreement.
- **Experiment B — BrainCause-style causal probe:** take a base image, apply a
  **controlled counterfactual** (add/remove an object, recolor, move it), feed
  both through the encoder, measure **predicted voxel deltas**. Test:
  "adding a face moves face-selective voxels and not place-selective ones."
  This is a *forward-model intervention*, directly parallel to our
  `(state, action, next_state)` action-effect prediction.
- **Success:** counterfactual edits produce spatially-specific, category-
  consistent voxel deltas — i.e. the encoder behaves as a usable simulator.

---

## Phase 4 — Read instead of reconstruct (VQA / language)

- **Repos:** Neuro-Vision-to-Language (NeurIPS'24); Brain-IT-VQA is the Weizmann
  version (code may follow the main repo).
- **Do:** fMRI -> semantic tokens -> frozen VLM (InstructBLIP) -> answer simple
  queries about the seen image ("what color?", "is there text?", "indoor or
  outdoor?"). Score against COCO ground-truth annotations for the test images.
- **Success:** VQA accuracy beats a reconstruct-then-ask-a-VLM pipeline —
  demonstrating that querying the semantic latent directly preserves structure
  that reconstruction discards.

---

## How this connects back to ASCII Tribe Lab

Not a detour — the same research skeleton in a different substrate:

| ASCII Tribe Lab (`CLAUDE.md`) | fMRI decoding analogue |
|-------------------------------|------------------------|
| World state = source of truth; ASCII = observation | Seen image = truth; betas = observation |
| Glyph/spatial encoders | Universal voxel encoder (DINOv2 cross-attn) |
| Predict causal action effects | **BrainCause** counterfactual voxel deltas |
| Multimodal perceptual/semantic critic | CLIP/VLM semantic decode + VQA |
| Recognize entity across resolution/pose/viewpoint | Decode across subject/scanner/3T-7T |
| Spatial generators (VQ / masked canvas) | Two-branch diffusion (semantic + layout) |
| Record full perception-action traces | Preserve betas, embeddings, recon, seeds |

The transferable methods we should actually steal into the ASCII work:
1. **Voxel-embedding × cross-attention** as a general "many heterogeneous
   sensors -> one shared latent" pattern (maps onto multi-viewpoint glyph
   observers feeding one world latent).
2. **Two-branch semantic+structural generation** (CLIP for identity, coarse
   layout to seed the canvas) — directly relevant to `generative_legibility/`,
   where we currently replace a cat canvas and measure authoritative contact.
3. **Counterfactual forward-model probing** as the disciplined way to verify an
   encoder *understands* rather than memorizes — the same control we want before
   using task success as an RL reward.

## Hard-rule hygiene (mirrors `CLAUDE.md`)

- Keep **privileged** (true stimulus image) strictly separate from what the
  decoder may observe (betas only).
- Always report against **random / retrieval / oracle** baselines, not just the
  prior learned model.
- Preserve exact betas, CLIP embeddings, reconstructions, model revisions,
  seeds — full replayable trace per reconstruction.
- Do not let a better critic (CLIP score) substitute for real reconstruction /
  VQA accuracy.
