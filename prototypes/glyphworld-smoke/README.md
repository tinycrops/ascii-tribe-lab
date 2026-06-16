# GlyphWorld Smoke Prototype

An isolated proof of the minimum closed loop proposed for GlyphWorld:

```text
ASCII observation -> entity state -> language action -> predicted transition
-> updated state -> ASCII render -> state/canvas validation
```

Run:

```bash
python3 run_smoke.py
pytest -q
python3 make_animation.py
```

The animation is written to `artifacts/glyphworld_demo.gif`.

The smoke world supports:

- parsing a cat, table, door, and window from a native 2D ASCII canvas
- planning a small set of natural-language commands
- moving the cat relative to the table
- opening and closing the door
- querying state and recent changes
- transactional undo
- rejecting transitions that do not round-trip between state and canvas

This prototype validates the embodiment interface, not learned intelligence.
The language planner and transition model are deterministic. Their boundaries
are intentionally separate so learned language, grid, JEPA, and policy modules
can replace them without changing the world-state contract.
