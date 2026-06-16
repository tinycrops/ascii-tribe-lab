# ASCII Tribe Vision

## North Star

Build a model that can intelligently inhabit, understand, generate, and control
an ASCII world.

The model should not treat ASCII art as decorative text or as a low-quality
photograph. It should understand a drawing simultaneously as:

- a grid of exact characters
- a visual composition
- a depiction of entities, poses, surfaces, and relationships
- a persistent world state that can change over time
- a body through which an agent can perceive and act
- a communicative object that can be described, requested, and evaluated in language

The clearest demonstration is an embodied task:

> Place an amoeba on a skateboard and a cat in a pseudo-3D ASCII world. Ask the
> agent to touch the cat. The agent must recognize the cat across scale and
> viewpoint, navigate to it, act on the correct entity, and verify success.

The long-term result is not just an ASCII generator. It is an agentic world
model whose visible body, environment, memory, actions, and imagination can all
be expressed and inspected as ASCII.

## Why ASCII

ASCII is an unusually useful medium for grounded machine intelligence:

- It is both language and image.
- Every rendered state has an exact symbolic representation.
- Scenes are compact enough to inspect, diff, edit, and replay.
- Geometry, identity, style, and semantics can be varied independently.
- Model errors remain visible instead of disappearing inside a high-dimensional
  renderer.
- A complete perception-action trajectory can be preserved as human-readable
  artifacts.

Leading language models are fluent in prose but remain unreliable at constructing
and maintaining coherent ASCII drawings. That gap makes ASCII a demanding test
of whether textual intelligence can cross into spatial creation, embodiment,
and persistent world control.

## The Project Thesis

ASCII intelligence will not come from next-character prediction alone.

The working architecture preserves several specialist representations and lets
a smaller shared system learn dynamics over their joint state:

1. **Glyph appearance**: what each character looks like.
2. **Spatial structure**: where glyphs occur and how they compose shapes.
3. **Language and concept**: what the scene or requested action means.
4. **Visual perception**: what rendered ASCII looks like to an image-native
   encoder.
5. **World state**: entities, depth, pose, visibility, contact, and persistence.
6. **Self state**: the agent's body, viewpoint, intention, uncertainty, and
   recent actions.
7. **Temporal dynamics**: how actions transform the world and its rendering.

This follows the useful principle recovered from TRIBE v2: retain distinct
specialist streams, align them, and train shared dynamics over the fused state.
The project should compare this approach against simpler baselines rather than
assume it is necessary.

## The Perception-Action Loop

The intended system repeatedly performs:

```text
observe ASCII + rendered view + language request
    -> infer entities, geometry, identity, and uncertainty
    -> select a goal and action
    -> update persistent world and self state
    -> generate the next coherent ASCII frame
    -> score recognition, continuity, and task progress
    -> preserve the trace and repeat
```

Generation and understanding are therefore coupled. A frame is good when it is
beautiful and structurally coherent, but also when the intended entity remains
recognizable, its state change is correct, and the frame supports the next
action.

## Platonic Coherence

The project's internal working term **Platonic coherence** means the degree to
which an artifact preserves a concept across changes in representation,
resolution, pose, distance, and rendering.

It is not currently a validated scientific quantity. It is a bundle of
measurable questions:

- Does the artifact retrieve the intended label over controls?
- Can a visual encoder distinguish the intended entity?
- Does recognition survive a change in resolution or viewpoint?
- Does identity remain stable across animation frames?
- Can an agent use the representation to complete a task?
- Do independent critics agree?
- Does a human recognize the same object and action?

The measured resolution drop-off in the cat experiment is useful because it
turns depth into an experimentally grounded variable. As an entity recedes in
the pseudo-3D world, it receives fewer character columns and may cross a
recognition horizon. Distance and parallax can then become both navigation
variables and controlled perceptual interventions.

TRIBE, Gemini embeddings, corpus retrieval, and future critics are instruments,
not ground truth. Their scores must be calibrated against controls, human
judgment, and downstream behavior.

## World Model

The world should contain explicit, queryable state:

- entities with stable identity
- position, depth, orientation, pose, and scale
- body parts or articulation where needed
- surfaces, occlusion, containment, and contact
- camera position and field of view
- agent body and action affordances
- task goals and completion predicates
- observation and action history

ASCII frames are observations and expressions of this state, not the state
itself. This distinction prevents the model from confusing visual resemblance
with physical truth.

The learned pseudo-3D renderer and dynamics prototype establishes that a neural
model can predict action-conditioned state and render frames without scripted
glyph placement. The next challenge is semantic control: preserving entity
identity, pose, interaction, and task-relevant geometry during recurrent
rollouts.

### Factorized associative scene memory

Oscillator associative memories, resonator networks, vector-symbolic binding,
and residue-number cognitive maps suggest an ablatable agent-side memory:
factor observations into entity identity, pose, bearing, depth, visibility, and
context; bind those factors into a distributed scene code; update periodic
position modules from actions; and use attractor dynamics to recover a
self-consistent belief from noisy or partial views.

This memory must not replace authoritative world state or receive privileged
coordinates. Its value is empirical: whether it preserves identity across the
recognition horizon, reduces path-integration drift, recovers after occlusion,
and improves exact `touch the cat` success over explicit filters, retrieval,
template matching, and learned recurrent baselines.

Research review and experiment specification:

`research/oscillator-associative-memory/`

## Goal and Reasoning System

The Harada chart supplies a recursive address space for goals:

- the active objective occupies the local center
- eight surrounding nodes are immediate subgoals
- each subgoal can become the center of its own chart
- exact path identities remain authoritative
- learned vectors support retrieval, analogy, and transfer

Each goal node should have a contract:

- objective
- success predicate
- relevant world-state scope
- available actions
- parent and child paths
- budget or stopping condition
- current status and confidence
- artifact evidence for attainment

The reasoning engine selects and decomposes goals. Executors act in the world.
Critics re-probe the resulting artifact and world state. A parent marks a child
complete only when its predicate is supported by durable evidence.

This framework is recursively extensible, but not literally infinite in
operation. Compute, communication, context, and error propagation remain finite.
Its useful promise is bounded-context coordination over a goal space much larger
than any one agent can inspect at once.

## Learning System

Learning should progress from controlled supervision to closed-loop behavior:

1. Learn glyph, layout, label, and complete-art representations.
2. Learn label-conditioned static ASCII generation.
3. Learn spatial latent codes that preserve the two-dimensional canvas.
4. Learn action-conditioned transitions and multi-frame continuity.
5. Train critics for identity, pose, contact, legibility, and temporal stability.
6. Use best-of-N search and rejection fine-tuning before high-variance RL.
7. Train agents on explicit world tasks with critic and task rewards.
8. Distill successful trajectories only after the evaluation loop is trustworthy.

The generator architecture is an experimental choice, not an ideology. Character
Transformers, nGPT, spatial VQ models, masked canvas models, diffusion-like
decoders, and hybrids should compete under the same evaluations. Existing
results already show that an elegant mathematical modification is not useful
merely because it resembles the geometry of the problem.

## Data Strategy

The three source datasets must remain distinguishable:

- **apehex**: high-value human-drawn structure and labels
- **mrzjy**: large instruction-oriented but often mechanically weak signal
- **jdpressman**: diffusion-image conversions useful for some transformations,
  but not equivalent to hand-drawn ASCII

Complete artwork, existing printable 32x32 crops, and Unicode-preserving crops
are separate stimulus families. Dataset source, crop origin, font, rendering,
resolution, and transformation history must never be silently collapsed.

Training records should preserve:

- exact characters and dimensions
- source ID, source family, and content hash
- labels, prompts, and descriptions
- character set and Unicode policy
- rendered image and rendering parameters
- segmentation, pose, and transformation metadata
- sequence membership and temporal order
- critic embeddings and model intermediates

## Evaluation

Progress is demonstrated by behavior, not by attractive samples alone.

### Core benchmark ladder

1. **Recognize**: identify a complete ASCII entity against hard controls.
2. **Preserve**: retain identity through resolution, pose, and viewpoint changes.
3. **Predict**: forecast the next state after a known action.
4. **Generate**: create a recognizable entity from a held-out label.
5. **Animate**: maintain identity, geometry, and motion over a recurrent rollout.
6. **Navigate**: approach a requested object across the recognition horizon.
7. **Interact**: touch, avoid, follow, carry, or place the correct entity.
8. **Compose**: satisfy a multi-entity language instruction in a novel scene.
9. **Plan**: decompose a longer task, execute it, detect failure, and recover.
10. **Coordinate**: complete recursive goals with multiple bounded-context agents.

### Required metrics

- task success and predicate satisfaction
- recognition margin against matched controls
- entity identity and pose consistency
- contact and collision correctness
- world-state prediction error
- temporal flicker and topology changes
- held-out label and composition generalization
- environment steps, model calls, and communication cost
- invalid actions and delegation errors
- recovery after perturbation
- human recognizability and preference
- critic disagreement and reward-hacking indicators

Every learned component needs a simple baseline: retrieval, procedural rendering,
random actions, greedy control, flat search, or nearest-neighbor continuation.

## Research Method

The project's working style is part of the vision:

- Advance one observable transformation at a time.
- Use a tiny experimental substrate until the mechanism is understood.
- Prefer one clear page over a large opaque pipeline.
- Preserve intermediate tensors, embeddings, samples, parameters, and failures.
- Turn successful one-off work into a reproducible path, then rerun it on a new
  subject while the reasoning is fresh.
- Distinguish what looks right to a human from what a proxy metric rewards.
- Do not let a convenient metric replace the phenomenon it was meant to measure.
- Use GPUs and the intended environment when the experiment requires them.
- Never infer modality execution from output shape alone.
- Report per-artifact behavior before aggregate claims.

Each meaningful experiment should leave behind:

1. an immutable manifest
2. exact inputs and outputs
3. machine-readable metrics
4. cached model traces
5. a simple human-readable page or animation
6. a command that reproduces the result
7. a note stating what was learned and what remains uncertain

## Milestones

### 1. Perceptual substrate

Build provenance-preserving paired stimuli and establish which encoders perceive
identity, pose, and structure across image, rendered ASCII, and character input.

### 2. Static semantic generation

Produce held-out labeled drawings that outperform retrieval and simple
character-model baselines on recognition without collapsing diversity.

### 3. Coherent animation

Generate multi-frame motion in which identity, topology, and intended action
remain legible. Parameter notes and critic trajectories stay visible in every
sample gallery.

### 4. Embodied interaction

Pass the “touch the cat” benchmark in scenes containing distractors, variable
depth, occlusion, and perturbations. Success is determined from world state and
verified by rendered evidence.

### 5. Recursive agency

Use artifact-grounded Harada goal contracts to plan and execute multi-step tasks.
Compare hierarchical routing with flat planning and random hierarchies.

### 6. Multimodal shared dynamics

Train a recurrent fusion model over glyph, spatial, language, visual, world, and
self-state streams. Test whether fusion improves held-out understanding and
control over the strongest single-stream alternatives.

## What Success Looks Like

A successful system can be given a novel instruction and an unfamiliar ASCII
scene, construct a grounded internal state, move through the scene, manipulate
the correct entities, render each transition coherently, explain what changed,
and produce a replay whose claims can be checked against exact artifact state.

Its intelligence is visible in the continuity between words, drawings, goals,
actions, and consequences.

Its beauty is not separate from its intelligence. Beauty is the disciplined
preservation of meaningful form while the world moves.

## Provenance

This document distills the user's intent from the canonical Claude session:

`57cc40ba-8aeb-47ac-b99b-33d5291cffc8`

Session title: `Research ASCII art to image models and build dataset`

Canonical transcript:

`/home/ath/.claude/projects/-media-ath-video-ascii-tribe-lab/57cc40ba-8aeb-47ac-b99b-33d5291cffc8.jsonl`

The interpretation was checked against durable project artifacts in `corpus/`,
`generate/`, `traces/`, `world/`, `prototypes/ascii-3d-world-model/`, and
`prototypes/harada-state-space/`.
