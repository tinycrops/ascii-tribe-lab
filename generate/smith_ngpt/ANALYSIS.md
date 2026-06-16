# Smith-chart residual experiment

## Question

Does replacing nGPT's normalized linear residual interpolation with complex
unit-disk Mobius geodesic interpolation improve the conditional ASCII
character model?

## Controlled comparison

Both arms used:

- 16,591 labeled ASCII artworks
- 4,529,263 characters and a 109-character vocabulary
- 3,180,253 parameters
- dimension 256, depth 4, four 64-dimensional heads
- context 576 and batch size 12
- Adam, peak learning rate `3e-3`, warmup plus cosine decay
- 1,000 updates on a Quadro P4000
- identical initialization seed
- identical ordered training minibatch starts
- identical ordered validation minibatch starts

The only architectural change was the residual rule. Hidden dimensions were
paired as complex coordinates. The Smith arm moved between the current and
branch states using unit-disk Mobius addition and scalar multiplication, then
used the same global L2 retraction as nGPT.

## Result

On 200 new paired held-out batches:

| Model | Mean loss | Perplexity |
|---|---:|---:|
| nGPT | 1.07639 | 2.9341 |
| Smith-Mobius nGPT | 1.08065 | 2.9466 |

The paired Smith-minus-nGPT loss was `+0.00426`. Its normal-approximation 95%
interval was `[+0.00353, +0.00499]`. Smith had lower loss on 20.5% of batches.

Training took 238 seconds for nGPT and 373 seconds for Smith, making this
straightforward complex implementation 1.57 times slower.

## Why it likely did not help

The learned states occupied the center of each complex disk:

- mean pair radius at step 1,000: 0.0761 nGPT, 0.0765 Smith
- 95th percentile radius: 0.1583 nGPT, 0.1578 Smith
- maximum observed radius: 0.4247 nGPT, 0.4345 Smith
- fraction above radius 0.9: zero in both models

Mobius geometry approaches ordinary Euclidean geometry near the disk origin.
The experiment therefore paid for complex nonlinear operations while using
very little of the region where Smith/Poincare curvature is distinctive.

The samples do not show an obvious semantic or structural advantage for the
Smith arm. Both models learn increasingly coherent textures and silhouettes,
but neither reliably binds the requested label to a recognizable drawing at
1,000 steps.

## Useful finding

Applying a Smith chart independently to arbitrary pairs of normalized hidden
dimensions is not a useful drop-in replacement for nGPT's residual update at
this scale.

The stronger idea is to reserve a small, explicitly supervised complex state
for variables with genuine polar meaning:

- entity bearing as phase
- confidence, visibility, or mismatch as radius
- camera rotation as phase multiplication
- approach and retreat as radial motion
- composition of actions as learned Mobius transforms

That state could coexist with the ordinary nGPT semantic hypersphere instead of
forcing all language features through Smith geometry. A synthetic navigation
task with known position, bearing, and occlusion targets would test that idea
more directly than next-character loss.
