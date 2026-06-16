# ASCII Tribe Lab: Agent Brief

Read `AGENTS.md` and `VISION.md` before substantial work.

## Project Goal

Build and evaluate a novel assembly of effective machine-learning techniques for
agentic exploration of a persistent pseudo-3D ASCII world.

The project is not primarily about discovering how to convert images into ASCII.
Strong enough image-to-ASCII techniques already exist, and arXiv:2503.14375
shows that efficient Random Forest and CNN tile classifiers can preserve
structure as well as or better than deeper classifiers. Use those methods as
renderers, adapters, or baselines where useful.

The research target is an embodied system that can:

- recognize ASCII entities across resolution, depth, pose, and viewpoint
- maintain explicit world and self state over time
- predict causal action effects
- navigate and interact with requested entities
- generate coherent ASCII observations and animations from state
- plan through grounded goals and verify attainment
- learn from complete, replayable perception-action traces

## North-Star Benchmark

Put an amoeba on a skateboard and a cat in the world. Ask the agent to touch the
cat.

The agent must identify the cat among distractors, cross the recognition horizon,
navigate, make contact, and verify success from authoritative world state. Vary
layout, distance, scale, viewpoint, occlusion, and disturbance. Preserve an
annotated animation and full trace for every policy.

## Preferred Assembly

Treat this as an empirical systems-research problem. Combine and ablate:

- exact symbolic world state
- pseudo-3D projection and depth-dependent ASCII resolution
- glyph appearance and spatial encoders
- visual and language specialist encoders
- recurrent action-conditioned world dynamics
- spatial ASCII generators such as VQ or masked-canvas models
- multimodal semantic and perceptual critics
- model-based planning and reinforcement learning
- Harada recursive goal contracts and artifact-grounded attainment
- persistent memory and event-sourced traces

No named model is mandatory. TRIBE, Gemini, nGPT, PufferLib, VQ models, classical
classifiers, and procedural components are tools. Prefer the smallest assembly
that wins controlled held-out evaluations.

## Hard Rules

1. Do not hard-code ASCII artwork. Load world objects and examples from
   provenance-carrying corpus records, beginning with high-quality hand-drawn
   Apehex art. Debug geometry must be labeled and must not become benchmark art.
2. World state is the source of truth; rendered ASCII is an observation.
3. Keep entity identity stable across frames and transformations.
4. Record `(state, observation, action, next_state, predicates, scores)` for
   every transition.
5. Separate privileged information from what the policy can observe.
6. Compare learned methods with random, procedural, retrieval, greedy, and
   oracle baselines.
7. Do not substitute critic improvement for real task success.
8. Preserve exact inputs, intermediates, model revisions, parameters, and seeds.
9. Produce observable progress: annotated animation, HTML report, metrics, and
   reproduction command.
10. Keep complete art, crops, Unicode policy, and dataset sources distinct.
11. Advance in small tested increments and rerun successful paths on new scenes.

## Current Priority

Turn `world/` and `prototypes/ascii-3d-world-model/` into a controlled
interaction benchmark. Establish “touch the cat” with simple baselines first,
then add learned perception, dynamics, generation, planning, and recursive
multi-agent goal execution one component at a time.

Static generation work is relevant when it improves the embodied benchmark:
recognition, continuity, controllability, planning, or task success.

Current generative assay: `world/generative_legibility/`. It counterfactually
replaces only the cat canvas and measures authoritative contact. The calibrated
strict-identity result is Apehex native 85% versus 0% for degraded and current
generated canvases over 20 seeds. Preserve this control. Next, build a held-out
Apehex-trained spatial semantic detector before using task success as an RL
reward for general cat generation.
