# fMRI Visual Brain-Decoding Research Archive

This archive collects the literature, code, datasets, and models behind a talk
by **Michal Irani's group** (Dept. of Computer Science & Applied Math, Weizmann
Institute of Science) on reconstructing and querying seen images directly from
fMRI brain activity — plus the field's standard baselines.

Files:

- `LITERATURE_REVIEW.md`: paper-by-paper findings — the Weizmann line
  (Brain-IT, Wisdom of a Crowd of Brains, Brain-IT-VQA, BrainCause) and the
  baselines (MindEye 1/2, MindBridge, NeuroPictor, MindTuner, NeuroVLA).
- `APPLICATION.md`: concrete, runnable experiments we can stand up with the
  public code + data, plus how this connects back to ASCII Tribe Lab.
- `sources.json`: machine-readable publication / repo / dataset metadata.

## One-screen field map

The whole subfield is one pipeline with swappable parts:

```text
fMRI betas (per-voxel response to a seen image)
    -> [ALIGN]   map heterogeneous voxels -> shared latent  (ridge / MLP / voxel-embeddings / cross-attn)
    -> [DECODE]  shared latent -> CLIP image+text embeddings (the semantic branch)
    -> [STRUCT]  shared latent -> coarse layout / depth      (the low-level branch, optional)
    -> [GEN]     CLIP embeds (+ layout init) -> image        (unCLIP / SDXL / ControlNet)
    -> [READ]    CLIP/visual tokens -> VLM -> text answer     (VQA branch, optional)
```

Every paper here is a different choice of the **ALIGN** and **GEN** boxes.
The current frontier (Brain-IT, MindEye2, MindTuner) is all about ALIGN:
sharing one model across many subjects so a *new* subject needs ~1 hour of scan
time instead of 40.

## What is actually usable today

| Component | Best public code | Weights? | Data gate |
|-----------|------------------|----------|-----------|
| Cross-subject decode (SOTA) | `WeizmannVision/brainit-fmri` (Brain-IT) | promised | NSD agreement |
| Strong, well-documented baseline | `MedARC-AI/MindEyeV2` | HF checkpoints | NSD agreement |
| Single-model multi-subject | `littlepure2333/MindBridge` (CVPR'24) | HF (subj 1,2,5,7) | NSD agreement |
| Diffusion-control decode | `jingyanghuo/NeuroPictor` (ECCV'24) | yes | NSD agreement |
| fMRI -> language (captions/VQA) | Neuro-Vision-to-Language (NeurIPS'24) | partial | NSD agreement |
| Universal encoder (image->voxel) | `WeizmannVision/brainit-fmri` | promised | NSD / GOD / Vim-1 |

**The single blocking step for any experiment is the NSD Data Access
Agreement.** Fill it out first; everything else downloads from AWS open-data or
HuggingFace once you have it. See `APPLICATION.md` Phase 0.

## TL;DR recommendation

Start by reproducing **MindEye2** (most documented, public weights, 1-hour
regime) on NSD subject 1, then swap in **Brain-IT** as the SOTA comparison.
The genuinely novel/under-explored direction for *us* is the **voxel-centric
universal encoder** ("Wisdom of a Crowd of Brains") used as a forward model for
**BrainCause**-style counterfactual probing — it is the part most aligned with
ASCII Tribe Lab's world-model-as-source-of-truth philosophy.
