# Literature Review

## Executive Finding

The strongest project-relevant idea is not "use oscillators everywhere." It is
to represent a scene as a product of separately interpretable factors, then use
recurrent associative dynamics to recover a mutually consistent combination
from a partial or noisy observation.

That directly targets the failure mode in `touch the cat`: the cat changes
resolution and projected appearance with depth, may leave the field of view,
and competes with distractors. A factorized memory can preserve an identity
hypothesis while independently updating bearing, depth, pose, and visibility.

Residue codes are especially attractive for path integration because action
updates can be applied independently to periodic modules without carry.
Resonator networks and FOAM are candidate inference procedures for reconciling
the modules with sensory evidence. These are hypotheses to test against simpler
filters, template matching, retrieval, and learned recurrent baselines.

## Corrections To The Slide Notes

- Plate's widely cited archival HRR paper is from 1995. The 1991 citation refers
  to earlier HRR work in Plate's thesis-era lineage.
- Kymn et al.'s residue-number paper appeared as arXiv:2311.04872 in 2023 and
  was published in *Neural Computation* 37(1), 2025. It is not volume 35(10).
- The exact talk-era citation "Kent, Bybee, ... (2020), Oscillator associative
  memories" does not resolve to a distinct archival paper in the sources
  checked. The relevant line runs through Noest's phasor memory, the two 2020
  resonator papers, higher-order oscillator Ising work, and the 2025 FOAM paper.
- The NeurIPS title uses "hippocampal-entorhinal," not
  "hippocampo-entorhinal." Its published author list is Kymn, Mazelet, Thomas,
  Kleyko, Frady, Sommer, and Olshausen.

## Paper Findings

### Adelson (2000): lightness as factorization

Observed intensity confounds surface reflectance with illumination. Adelson's
examples establish the general inverse-problem framing: useful perception must
infer latent causes rather than classify raw measurements.

**Project use:** separate glyph identity and object identity from rendering
conditions such as scale, font rasterization, occlusion, camera projection, and
contrast. This motivates the factorization but does not specify the memory
algorithm.

### Stensola et al. (2012): modular grid scales

Recordings showed grid cells clustering into discrete modules with distinct
scales and other response properties. Modules could respond somewhat
independently to environmental changes.

**Project use:** maintain multiple periodic position codes at different scales.
The biological result supports modularity; it does not prove that an RNS is the
brain's implementation.

### Gardner et al. (2022): toroidal population topology

Large simultaneous recordings showed that activity in a grid-cell module lies
on a toroidal manifold, consistent with a two-dimensional continuous attractor.
The internal torus persisted across environments and sleep.

**Project use:** test whether learned navigation state forms stable rings or
tori under action updates. A software implementation can use explicit complex
phases without claiming anatomical fidelity.

### Fiete, Burak, and Brookings (2008)

The paper analyzes the information carried by modular, periodic grid codes and
how their combined scales can represent location over a range much larger than
one module's period.

**Project use:** multi-scale periodic coordinates can compactly represent
agent-relative bearing and distance. The relevant benefit is large coding range
from several small modules.

### Sreenivasan and Fiete (2011)

The authors show that grid-like modular codes can provide analog error
correction, allowing precise recovery despite neural noise.

**Project use:** evaluate recovery after action noise, missed observations,
occlusion, and deliberately corrupted phase modules. Error correction must be
measured against exact environment coordinates.

### Plate (1995) and Kanerva (1996)

Holographic Reduced Representations and Binary Spatter Codes show how fixed-size
distributed vectors can encode compositional structures through binding,
superposition, and approximate unbinding. Binding preserves vector width but
retrieval becomes noisy as more structures are superposed.

**Project use:** bind `identity x pose x bearing x depth x context` into an
inspectable scene-memory vector. Use complex-valued FHRR-style binding when
phase arithmetic is needed; keep binary and concatenation baselines.

### Noest (1987): phasor neural networks

Noest introduced unit-length two-dimensional, equivalently complex-phase,
neural states and analyzed associative memories built from them. Limit-cycle
oscillators were identified as a possible physical realization.

**Project use:** this is the conceptual bridge between complex vector binding
and continuous oscillator dynamics. Software experiments only need numerical
phase integration; special hardware is not required.

### Frady et al. (2020): Resonator Networks 1

Resonator networks alternate two operations: unbind the current estimates of
the other factors, then clean up the remaining estimate with an associative
codebook. They decoded products of high-dimensional vectors in examples
including compositional visual scenes.

**Project use:** infer the most consistent cat identity, pose, scale, and
location from an observation embedding without enumerating every Cartesian
product combination.

### Kent et al. (2020): Resonator Networks 2

The companion analysis compares resonator dynamics with alternating least
squares and gradient methods. Resonators often solve substantially larger
factorization problems by "searching in superposition," but convergence is not
guaranteed and capacity has a sharp operating regime.

**Project use:** log convergence, restarts, cycles, confidence, codebook load,
and failure boundaries. Never treat a settled state as correct merely because
the dynamics converged.

### Kymn et al. (2025): residue numbers in high dimensions

This work represents residues with high-dimensional phasor codes, retaining
modular arithmetic and useful similarity kernels. Addition is component-wise,
and the representation supports applications including subset sum.

**Project use:** update position belief by binding an action displacement into
each module. Compare exact integer RNS, complex phasor RNS, Fourier features,
and a learned recurrent position state.

### Kymn et al. (NeurIPS 2024): compositional cognitive maps

The model binds residue modules into a conjunctive place representation and
uses modular attractor dynamics to enforce self-consistency. It reports coding
range, noise robustness, path integration, and association with sensory
contexts.

**Project use:** this is the closest direct template for an ASCII agent:
periodic path-integration modules plus a sensory-bound place/object memory.
The project's world is two-dimensional in authoritative state even though its
observation is pseudo-3D, so both allocentric and agent-relative tests are easy
to score exactly.

### Wang et al. (2021): oscillator Ising machines

Coupled nonlinear oscillator phases can implement continuous relaxations of
Ising objectives and have been demonstrated in simulation and hardware.

**Project use:** motivation for phase-based optimization, not the first
implementation target. Navigation should first use ordinary software dynamics
and compare compute-normalized results with standard search.

### Bybee et al. (2023): higher-order Ising machines

Higher-order interactions can encode constraints such as k-SAT more directly
than reducing everything to pairwise terms. In the reported benchmark,
oscillator implementations found better solutions than second-order variants.

**Project use:** multi-way scene constraints are naturally higher-order:
`cat identity x plausible pose x projected scale x depth x temporal continuity`.
This suggests scoring whole factor combinations rather than only pairwise
compatibilities.

### Kymn et al. (2025): FOAM

Factorizing Oscillator Associative Memory replaces discrete resonator updates
with continuous-time phase dynamics. The workshop paper reports improved
factorization capacity, interpretable convergence diagnostics, and subset-sum
results relative to the tested discrete-time approach.

**Project use:** FOAM is the experimental arm after a discrete resonator works.
The claim to test is narrower than "continuous time is better": at matched
codebooks, dimensions, initialization, restart budget, and wall-clock compute,
does FOAM recover scene factors more often and improve navigation?

## Synthesis For ASCII Tribe Lab

The literature supplies four separable mechanisms:

1. **Factorization:** distinguish entity identity, pose, location, depth, and
   rendering conditions.
2. **Binding:** compose those variables into a fixed-width distributed memory.
3. **Modular path integration:** update position using periodic, carry-free
   coordinates.
4. **Attractor inference:** reconcile noisy sensory evidence with codebooks and
   temporal predictions.

They fit `VISION.md` at the boundary between perception, persistent agent-side
memory, and action-conditioned dynamics. They should not replace the exact
world state, renderer, task predicate, or policy baselines.

## Main Risks

- Similarity-preserving binding can also preserve the wrong nuisance features.
- Superposition capacity falls as more entities and factors are stored.
- Resonator and FOAM dynamics can converge to spurious or inconsistent states.
- Periodic codes alias outside their designed range and become brittle when
  moduli or phase codebooks are poorly chosen.
- A hand-designed factor vocabulary may make the benchmark artificially easy.
- Biological plausibility and oscillator hardware efficiency are irrelevant
  unless the software method first improves held-out agent behavior.

The archive therefore treats all capacity and robustness claims as conditions
to reproduce on this project's data, not as inherited guarantees.

