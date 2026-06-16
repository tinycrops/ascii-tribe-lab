# Touch The Cat V2

This is the first strict embodied benchmark for the project.

The policy receives:

- the language goal `touch the cat`
- a first-person `100x42` ASCII observation
- its previous action and step number

It does **not** receive entity labels, IDs, coordinates, distances, collision
state, or success state. Those remain in the authoritative environment and are
saved in the trace for evaluation.

Entities:

- Apehex `animals/232` cat, target ID `cat-01`
- skateboarding state parsed from Apehex `animals/7`, distractor ID `amoeba-01`
- Apehex `animals/331` dog, distractor ID `dog-01`

No artwork is hard-coded. Every entity trace includes its source record,
caption, labels, dimensions, and content SHA-256.

Baselines:

- `random`: ASCII observation only
- `ascii_template`: non-learned projected-template vision over the ASCII frame
- `oracle`: privileged target coordinates, establishing the control ceiling

Run:

```bash
python3 -m world.touch_cat.tests
python3 -m world.touch_cat.evaluate
python3 -m world.touch_cat.render
```

Artifacts are written to `world/touch_cat/artifacts/`.
