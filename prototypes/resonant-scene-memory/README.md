# Resonant Factorized Scene Memory

This prototype tests the first application proposed in
`research/oscillator-associative-memory/`.

The observation-only policy receives the same input as the existing
`touch_the_cat` template policy:

- goal text
- first-person `100x42` ASCII frame
- previous action

It does not receive coordinates, entity IDs, contact state, or success state.
The known entity drawings come from the same provenance-carrying Apehex assets
used by the benchmark.

The visual front end proposes identity, bearing, and projected-width factors.
Complex phasor codebooks bind those factors into candidate scene codes. A
discrete resonator alternates unbinding and codebook cleanup, initialized by the
language goal and the previous spatial belief. The controller acts on the
decoded cat bearing and preserves a bounded target lock through missing views.

This is a first mechanism test, not yet a claim for FOAM or RNS superiority.
The explicit filter baseline uses the same relaxed visual evidence without
phasor binding.

Run:

```bash
python3 prototypes/resonant-scene-memory/tests.py
python3 prototypes/resonant-scene-memory/evaluate.py
python3 prototypes/resonant-scene-memory/render.py
```

Artifacts are written to `artifacts/`.

Measured results and the preserved negative first attempt are documented in
`ANALYSIS.md`.
