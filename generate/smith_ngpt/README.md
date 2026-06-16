# Smith-chart nGPT experiment

This isolated ablation asks whether Smith-chart-like geometry contributes
anything useful to the ASCII character model.

The standard variant uses nGPT's normalized linear residual interpolation. The
Smith variant pairs hidden dimensions into complex coordinates, treats each
pair as a point inside the unit disk, and replaces the residual update with
Poincare/Mobius geodesic interpolation:

```text
delta = (-z) (+)_M branch(z)
z'    = z (+)_M (alpha (*)_M delta)
```

It then applies the same global L2 retraction as nGPT. Attention, feed-forward
layers, parameter normalization, corpus, initialization seed, minibatch starts,
validation windows, optimizer, and learning-rate schedule are matched.

Run in the isolated nGPT environment:

```bash
python train_compare.py --steps 1000
python evaluate_paired.py --batches 200
python render_comparison.py
```

The follow-up frequency and factorization sweep is:

```bash
python resonance_sweep.py --steps 350
python evaluate_resonance_replicates.py \
  --runs RUN1 RUN2 RUN3 --out resonance-replicates.json
```

See `RESONANCE_ANALYSIS.md` for the result. Harmonic period 30 did not reliably
improve art loss across seeds, but end-of-art timing improved in all three
replications.

Interpretation depends on both held-out loss and the disk diagnostics. If pair
radii remain near zero, Mobius geometry is operating in its nearly Euclidean
regime and a negligible difference is expected.
