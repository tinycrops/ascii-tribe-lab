# ASCII Tribe Lab

## Mission

Invent and evaluate a novel assembly of effective machine-learning techniques
for **agentic exploration of a pseudo-3D ASCII world**.

The system should perceive ASCII entities, maintain a persistent world and self
state, navigate through depth and parallax, interact with requested objects,
generate coherent state transitions, reason about goals, and verify success
against exact artifact state.

The clearest near-term benchmark is:

> Place an amoeba on a skateboard and a cat in a pseudo-3D ASCII world. Ask the
> agent to touch the cat. It must recognize the cat across resolution and
> viewpoint changes, navigate to the correct entity, make contact, and verify
> the result from authoritative world state.

ASCII image generation is a solved-enough component problem for this project.
Use the strongest efficient renderer or generator appropriate to the experiment;
do not make static image-to-ASCII conversion the research destination. The
research contribution is the assembly and evaluation of perception, world
modeling, action-conditioned generation, planning, memory, critics, and learning
inside an inspectable ASCII environment.

TRIBE v2 is one useful source of multimodal representations, not the project
itself. Character Transformers, nGPT, spatial VQ models, masked canvas models,
classical glyph classifiers, multimodal embeddings, learned dynamics, model-based
RL, hierarchical planning, and procedural components may all be used where they
are strongest. Compare assemblies empirically rather than forcing every problem
through one architecture.

Do not begin with claims about consciousness. Establish whether multimodal
fusion improves measurable representation and behavior first.

## Primary Research Question

What combination of previously separate or previously untested techniques gives
an agent the strongest ability to understand and control a persistent pseudo-3D
ASCII world?

Candidate assembly:

1. exact symbolic world state as the source of truth
2. a pseudo-3D renderer where depth controls projected character resolution
3. separate glyph-appearance, spatial, language, visual, world, and self streams
4. learned action-conditioned latent dynamics
5. a spatial ASCII generator for coherent observations and animations
6. image-native and text-native critics for entity identity and task semantics
7. task predicates for contact, navigation, placement, and persistence
8. model-based search or reinforcement learning for action selection
9. recursive Harada goal contracts for decomposition and multi-agent routing
10. complete trace capture for replay, diagnosis, and later training

This list is a hypothesis. Ablate components and retain only those that improve
held-out behavior, sample efficiency, robustness, or interpretability.

## Scope Boundary: Rendering Versus Agency

The paper *Evaluating Machine Learning Approaches for ASCII Art Generation*
(arXiv:2503.14375) compares image-to-ASCII tile classifiers. It finds that
moderate methods, especially Random Forest and CNN classifiers, can match or
outperform deeper models on structural and semantic conversion metrics. Deep
models can overmatch small low-dimensional tiles and lose spatial precision.

Project implications:

- Treat efficient structure-preserving image-to-ASCII conversion as a renderer
  or observation adapter.
- Keep simple classical methods as serious baselines.
- Do not equate tile-classification accuracy with scene intelligence.
- Evaluate generated frames by downstream recognition and task utility, not
  only local glyph accuracy, SSIM, or visual appeal.
- Concentrate novel research on persistent state, temporal coherence, semantic
  control, exploration, interaction, planning, and recovery.

Paper:

`https://arxiv.org/abs/2503.14375`

## Non-Negotiable Architecture Boundaries

- **Do not hard-code ASCII artwork.** World entities, avatars, targets,
  distractors, and training examples must come from provenance-carrying corpus
  records. Start with high-quality hand-drawn Apehex art. Procedural geometry
  may be used for debugging only and must be labeled as such; it cannot stand in
  for corpus art in a reported benchmark.
- **World state is authoritative.** ASCII frames are observations and
  expressions of state, not the state itself.
- **Identity must persist.** Entities retain IDs across motion, occlusion,
  rerendering, and changes in resolution.
- **Actions have causal effects.** Every transition records the prior state,
  action, next state, rendered frame, and success predicates.
- **Generation is conditioned on state.** A beautiful but physically incorrect
  frame is a failed transition.
- **Critics are instruments, not truth.** Calibrate TRIBE, Gemini, retrieval,
  and learned rewards against controls, exact predicates, and human judgment.
- **Planning is grounded.** Goal attainment must be supported by actual artifact
  or world-state changes.
- **The assembly must be ablatable.** Each specialist stream and learned module
  needs a simpler baseline.
- **Outputs remain observable.** Every substantial run produces a replay or
  animation with parameter notes and machine-readable traces.

## Evaluation Ladder

Prioritize these capabilities in order:

1. recognize a requested ASCII entity against distractors
2. preserve identity across depth, pose, and viewpoint changes
3. predict the next world state after an action
4. navigate across the measured recognition horizon
5. touch, avoid, follow, carry, or place the correct entity
6. maintain coherent recurrent animation during interaction
7. execute novel multi-entity language instructions
8. plan, detect failure, and recover
9. coordinate recursive goals across bounded-context agents

Report task success, predicate satisfaction, world-model error, identity
consistency, contact correctness, environment steps, model calls, communication
cost, recovery rate, critic disagreement, and human recognizability. Attractive
samples without task evidence are demonstrations, not successful evaluations.

## Generative Legibility Loop

Treat embodied recognition as an external evaluation of generator checkpoints:

`generator -> ASCII entity canvas -> fixed perceiver/policy -> world interaction -> exact predicate`

Hold world seeds, distractors, actions, success predicates, and the evaluation
perceiver fixed while changing only the generated canvas or model checkpoint.
Sweep controlled degradation of a high-quality Apehex reference alongside model
outputs. Report both perceptual scores and actual task success.

The first strict identity assay lives in `world/generative_legibility/`. With 20
seeds, the untouched Apehex cat reaches 85% contact success while every
downsampled variant and both current char-LM checkpoints reach 0% under the
calibrated `0.999` template policy. This establishes wiring and a hard floor; it
does not measure general cat semantics. Do not lower the template threshold and
call resulting gains better art: initial tests showed distractor commitment and
resampling aliases. The next evaluator must be a learned spatial semantic
perceiver trained on many provenance-carrying Apehex cats, dogs, and negatives,
with the benchmark artworks held out and localization tested separately.

## Key Architectural Finding

TRIBE v2 does not merely combine final answers from several models. It consumes
selected hidden-layer feature tensors from frozen specialist encoders:

- video: V-JEPA2 ViT-G
- audio: Wav2Vec-BERT 2.0
- language: Llama 3.2 3B

The streams are aligned at 2 Hz. Each modality receives a learned projector.
The projected channels are concatenated into a shared 1152-dimensional state,
processed by an 8-layer temporal Transformer, compressed through a low-rank
head, and mapped to 20,484 fsaverage5 cortical vertices.

Missing modalities become zero-valued channels. Training uses modality dropout.

The transferable principle is:

> Preserve distinct specialist representations, align them, and train a
> smaller shared model to develop new dynamics over their joint state.

Canonical implementation:

- `/media/ath/video/tribe-local/tribev2/model.py`
- `/media/ath/video/tribe-local/tribev2/grids/defaults.py`

Relevant sections:

- `FmriEncoderModel.__init__`: per-modality projectors and shared dimensions
- `FmriEncoderModel.aggregate_features`: missing channels, layer aggregation,
  projection, modality dropout, and concatenation
- `FmriEncoderModel.transformer_forward`: shared temporal Transformer

## Canonical TRIBE TPU Work

Durable project:

`/media/ath/video/tribe-kaggle-tpu-kernel/`

Best verified three-modality run as of June 12, 2026:

- Kaggle kernel: `athviii/tribe-tpu-3modality`
- version: v9
- eight TPU workers
- all workers executed video, audio, and text extraction
- each output is finite `float32`, shape `(2, 20484)`
- application result: `multicore_smoke_pass`

Start with:

- `/media/ath/video/tribe-kaggle-tpu-kernel/AGENTS.md`
- `/media/ath/video/tribe-kaggle-tpu-kernel/three-modality/AGENTS.md`
- `/media/ath/video/tribe-kaggle-tpu-kernel/EXPERIMENT_HISTORY.md`
- `/media/ath/video/tribe-kaggle-tpu-kernel/TPU_KERNEL_PLAYBOOK.md`
- `/media/ath/video/tribe-kaggle-tpu-kernel/three-modality/experiments/v9-complete-2026-06-12/ANALYSIS.md`

Immutable v9 source:

`/media/ath/video/tribe-kaggle-tpu-kernel/three-modality/experiments/v9-complete-2026-06-12/source/tribe-tpu-3modality.py`

Do not treat terminal success or output shape alone as proof that every modality
ran. The earlier work found false-positive runs where audio and text extractors
were silently removed because only a Video event was supplied. Require explicit
model-load and execution evidence for each modality.

## Existing TRIBE Outputs and Viewer

Video-only outputs:

`/media/ath/video/tribe-kaggle-tpu-kernel/experiments/tribe-tpu-v12-output/npy/`

Three-modality outputs:

`/media/ath/video/tribe-kaggle-tpu-kernel/three-modality/experiments/v9-complete-2026-06-12/npy/`

A region-level comparison and Q&A application already exists:

`/media/ath/video/tribe-kaggle-tpu-kernel/tribe-brain-qa/`

Its backend commonly runs on port `8042`. It summarizes final cortical outputs,
not the upstream hidden states needed for this project.

## ASCII Epicure Work

Current experimental workspace:

`/media/ath/video/personality-compressor/ascii_epicure/`

Important artifacts:

- `ascii_epicure_emb.npz`: 94-glyph specialist embeddings
- `glyph_graphs.npz`: spatial co-occurrence and font-bitmap contexts
- `grids.npz`: 80,000 printable-ASCII 32x32 crops
- `seq_data.npz`: 58.6M character-level sequence tokens
- `samples_nGPT.txt`: generated examples
- `ascii_epicure_results.json`: representation-probe results
- `partb_curves.json`: GPT versus nGPT experiment
- `jepa_judge.py`: spatial-JEPA coherence experiment

Specialist glyph representations:

- `E_chem`: glyph visual appearance from font bitmap cells
- `E_cooc`: glyph spatial behavior from corpus co-occurrence
- `E_core`: blended representation

Measured result:

- `E_chem` is strongest on visual LOOK probes.
- `E_cooc` is strongest on contextual probes.
- A small visual admixture helps some categorical behavior.
- Collapsing the streams too early may discard useful specialization.

This makes `E_chem` and `E_cooc` natural ASCII analogues of distinct TRIBE
modalities.

Prior architecture proposal and runnable fusion scaffold:

- `/media/ath/video/personality-compressor/ascii_epicure/TRIBEV2_ASCII_ARCHITECTURE.md`
- `/media/ath/video/personality-compressor/ascii_epicure/tribe_ascii_model.py`

The scaffold independently projects appearance, spatial, language, and
self-state streams, handles missing modalities, applies modality dropout, and
predicts glyphs plus persistent state. Its smoke test passes.

## What the Current ASCII Inputs Actually Are

The current `grids.npz` does not contain 80,000 complete artworks.

It contains:

- one seeded random 32x32 crop per accepted source item
- up to four crop attempts
- a minimum 10% non-space occupancy
- only codepoints 32 through 126
- unsupported Unicode collapsed to spaces before selection
- no stored source row ID or crop coordinates

Density across the 80,000 crops:

- minimum: `0.1006`
- mean: `0.2850`
- median: `0.2490`
- maximum: `1.0`

Many crops are local textures or partial forms and cannot be assigned a reliable
semantic description without seeing the complete source artwork. Others contain
recognizable objects or scenes. These must not be treated as one homogeneous
stimulus family.

Audit artifacts:

- `/media/ath/video/personality-compressor/ascii_epicure/tribe_input_audit/contact_sheet.png`
- `/media/ath/video/personality-compressor/ascii_epicure/tribe_input_audit/samples.txt`
- `/media/ath/video/personality-compressor/ascii_epicure/tribe_input_audit/manifest.json`
- `/media/ath/video/personality-compressor/ascii_epicure/inspect_tribe_inputs.py`

The auditor can attempt deterministic source reconstruction with
`--with-sources`, but the 2.7 GB SQLite gallery lives on an external drive and
exact replay is slow. Future dataset builders must store source IDs, source
hashes, and crop coordinates directly in the output artifact.

## Source ASCII Corpus

Normalized gallery:

`/media/ath/video/ascii-datasets/gallery/gallery.db`

The database contains approximately 219,995 artworks from:

- Apehex ASCII Art
- JD Pressman Retro ASCII Art v1
- mrzjy ASCII Art Generation 140k

Schema and normalization:

`/media/ath/video/ascii-datasets/scripts/build_gallery_db.py`

Available source metadata includes:

- dataset and split
- category and variant
- title
- original prompt
- labels
- character sets and character types
- width and height
- source reference
- full content

Corpus census:

- about 2.45 billion glyph instances
- 3,557 distinct codepoints
- printable ASCII: about 84.6% of instances
- Braille patterns: about 3.8%
- 15 glyphs cover 90% of usage
- 100 glyphs cover 99%
- 262 glyphs cover 99.9%

The current printable-ASCII projection therefore removes a substantial and
visually meaningful Braille/Unicode channel.

## First Stimulus Families

Keep these separate in all initial analysis.

### Complete artwork

Preserve source dimensions and Unicode. Render the entire artwork into a fixed
video canvas without changing its character-grid aspect ratio.

This is the preferred family for semantic-description experiments.

### Existing 32x32 crop

Use the exact glyph arrays from `grids.npz`.

This matches the current ASCII Epicure training distribution and is useful for
local texture and structural experiments. Do not assume a crop retains the
source artwork's subject.

### Unicode-preserving crop

Rebuild crops from source content while retaining Braille, box drawing, block
elements, and other supported glyphs. Store provenance at creation time.

This separates crop-size effects from alphabet-loss effects.

## Tri-Modal Representation

For every immutable ASCII artifact create synchronized:

1. **Visual input**
   A rendered static or animated video.
2. **Language input**
   Timed Word events describing the same artifact.
3. **Audio input**
   Speech generated from the selected language condition.

Possible language conditions:

- `none`
- `metadata`: original title, prompt, and labels
- `literal`: dimensions, density, glyphs, symmetry, and layout
- `semantic`: generated depiction-level description
- `combined`: literal plus semantic
- `generic_control`
- `shuffled_control`: length-matched text from another artwork

Metadata is useful but not neutral. For generated datasets it may reveal the
intended subject more directly than the artwork does.

Possible audio conditions:

- silence
- speech waveform with no Word events
- Word events with silence
- matched speech and Word events
- shuffled speech from another artifact
- spectrally matched nonspeech

Matched text and speech are redundant encodings of one sentence. Treat their
combination as a testable intervention, not automatically as two independent
sources of semantic evidence.

## Minimal Factorial Experiment

Begin with 32 complete artworks, stratified by:

- source dataset
- dimensions
- ink density
- alphabet family
- human recognizability from the visual alone

For each artifact run:

1. visual only
2. visual plus literal text, silent audio
3. visual plus metadata text, silent audio
4. visual plus semantic text, silent audio
5. visual plus spoken semantic description, no Word events
6. visual plus semantic text and matched speech
7. visual plus semantic text and mismatched speech
8. text plus speech with the visual blanked

Run the existing 32x32 crop family separately after the complete-artwork
baseline works.

Primary contrasts:

- complete artwork minus crop
- Unicode-preserving minus printable-only
- semantic description minus literal description
- matched description minus shuffled description
- speech plus text minus either alone
- all modalities minus visual only

## Visual Controls to Record

- source ID and content SHA-256
- complete artwork or crop
- crop origin and crop seed
- Unicode policy
- exact font file and SHA-256
- font size, weight, line spacing, and cell dimensions
- foreground and background colors
- antialiasing
- canvas resolution
- scale and padding
- frame rate, duration, and codec
- static versus reveal animation
- reveal direction and speed
- scrolling, cursor, blinking, or camera motion
- luminance, contrast, and compression artifacts

The first visual baseline should be static, centered, monochrome, and long
enough to produce multiple TRIBE time samples. A row-by-row reveal is a useful
second condition because it adds real temporal structure without changing the
finished artwork.

## Preserve Intermediate Representations

Do not save only the final `(T, 20484)` cortical prediction.

Capture:

- selected V-JEPA2 hidden layers
- selected Wav2Vec-BERT hidden layers
- selected Llama hidden layers
- each learned modality projection
- concatenated pre-Transformer state
- output of every shared Transformer layer
- low-rank head representation
- final cortical output

The shared latent trajectory is likely more useful for downstream ASCII
generation than the final brain-shaped prediction.

Store tensor shape, dtype, layer identity, time base, model revision, and source
stimulus hash with every output.

## Validation Requirements

- all expected modality extractors explicitly load and execute
- deterministic reruns are equal or within a declared tolerance
- blank and shuffled controls differ from matched conditions
- conditions use identical visual duration and feature sampling
- text and audio timing remain inside the visual presentation window
- rendered crops round-trip to the original glyph arrays
- every transformation is represented in a machine-readable manifest
- report per-artifact results before averaging
- never interpret a global activation increase alone as better representation

## Proposed Project Layout

Use this structure as the project grows:

```text
ascii-tribe-lab/
  AGENTS.md
  CLAUDE.md
  VISION.md
  README.md
  configs/
  manifests/
  corpus/
  generate/
  world/
    envs/
    tasks/
    policies/
    replays/
  agents/
    perception/
    dynamics/
    planning/
    critics/
  prototypes/
  traces/
  evals/
  stimuli/
    complete/
    crops-ascii/
    crops-unicode/
  descriptions/
  audio/
  tribe-inputs/
  outputs/
    backbones/
    projectors/
    transformer/
    cortical/
  analysis/
  scripts/
```

Large generated media and tensors should remain out of Git unless explicitly
using Git LFS or another artifact store.

## Next Concrete Step

Build the first reproducible embodied benchmark around **touch the cat**:

1. Define authoritative world state for an agent, cat, amoeba on skateboard,
   distractor, camera, depth, orientation, and contact.
2. Render observations with the existing pseudo-3D depth-to-resolution system.
3. Supply a language goal and expose only the observation available to the
   tested agent.
4. Implement random, greedy/oracle-perception, and learned-policy baselines.
5. Test recognition, navigation, contact, perturbation recovery, and held-out
   layouts.
6. Add one learned world-model or model-based planning arm.
7. Record every state, observation, action, critic score, and predicate.
8. Produce a shareable annotated animation and an HTML report comparing all
   policies.

The benchmark must distinguish:

- exact task success from perceptual critic scores
- procedural rendering from learned rendering
- privileged world state from agent-visible observations
- navigation quality from image-generation quality

After the benchmark is trustworthy, test whether multimodal fusion and learned
ASCII generation improve control over the strongest simple baseline.


