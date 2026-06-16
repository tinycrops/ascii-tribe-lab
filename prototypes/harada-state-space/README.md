# Harada Goal State Space

This prototype treats the Harada chart as a recursive graph rather than merely
an image embedded in Euclidean space.

The eight equalities supplied by the chart identify the eight cells around
`E5` with the centers of the eight surrounding 3x3 blocks. The quotient graph
therefore contains:

- one main goal
- eight subgoals
- eight actions under each subgoal
- 73 semantic nodes represented by 81 chart positions

`HaradaVectors` encodes a leaf as a normalized composition of main-goal,
parent-subgoal, and local-action vectors. Retrieval can first select one of
eight parents and then one of eight local actions. This takes 16 cosine
comparisons instead of a flat scan over 64 leaves.

In the seeded 256-dimensional smoke test, both methods retained 100% retrieval
accuracy through noise level 1.5. At noise level 3.0, flat retrieval scored
92.28% and hierarchical retrieval scored 92.22%, while the latter still used
only one quarter as many comparisons. This establishes the computational
mechanism, not yet an advantage on learned world-model behavior.

This is the useful connection to the Smith-chart intuition: both systems use a
coordinate transform to put the active objective at a meaningful reference
point. The Harada chart contributes discrete recursive factorization; it does
not require Smith/Poincare geometry for arbitrary hidden-state dimensions.

Run:

```bash
cd prototypes/harada-state-space
python3 experiment.py
python3 render_demo.py
PYTHONPATH=. pytest -q
```

Artifacts are written to `artifacts/`.
