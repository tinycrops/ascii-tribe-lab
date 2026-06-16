# Learned ASCII Pseudo-3D World

This isolated prototype trains two neural networks:

1. An action-conditioned dynamics model that predicts the next pseudo-3D state.
2. A conditional neural renderer that predicts a `32x64` ASCII glyph grid from
   actor position/orientation and camera orientation.

The procedural renderer is used only to create supervised training examples and
held-out metrics. The demonstration GIF rolls forward using learned dynamics
and renders every frame using the neural model.

```bash
pytest -q
python3 train.py
python3 verify_rollouts.py
python3 animate.py
```

Outputs are written under `artifacts/`.

## Verified result

The current checkpoint was trained on 12,000 randomized scenes for 5,000
gradient steps. Held-out one-step metrics are stored in `artifacts/metrics.json`;
unseen 20-step recurrent evaluation is stored in
`artifacts/rollout_metrics.json`.

The final GIF uses neither teacher frames nor scripted glyph placement. Each
frame is generated from the neural renderer after the learned dynamics model
updates its latent world state.
