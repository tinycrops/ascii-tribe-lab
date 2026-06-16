"""world/oscillon_blender_export.py — dump the 3-D Oscillon space-curves for Blender.

Blender ships its own Python without numpy/PIL, so we compute the curves here (the
exact same `oscillon.Oscillon.curve` the ASCII gallery uses) and hand Blender a
plain JSON of points. One source of truth for the geometry; the ASCII renders and
the Blender render are literally the same curves.

Hues are an homage to Laposky's motorized rotating COLOUR FILTERS — phosphor-green
dominant with a few accent beams.

  python3 world/oscillon_blender_export.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

_HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(_HERE))
import oscillon as OSC

OUT = _HERE / "oscillon_points.json"

# (name, rgb hue, scale, ring position) — composition of the constellation.
PALETTE = {
    "Oscillon I · Lissajous knot":        ((0.05, 1.00, 0.25), 0.95),
    "Oscillon II · pendulum rose":        ((0.05, 0.75, 1.00), 0.95),
    "Oscillon III · modulated weave":     ((0.30, 1.00, 0.20), 1.30),   # hero
    "Oscillon IV · standing lattice":     ((0.85, 0.15, 1.00), 0.95),
    "Oscillon V · decaying spiral star":  ((1.00, 0.55, 0.05), 0.95),
}


def main(samples: int = 5000):
    items = []
    for osc in OSC.CATALOG:
        X, Y, Z = osc.curve(phase=0.0, samples=samples)
        hue, scale = PALETTE.get(osc.name, ((0.2, 1.0, 0.4), 1.0))
        items.append({
            "name": osc.name,
            "note": osc.note,
            "hue": hue,
            "scale": scale,
            "points": [[round(float(x), 5), round(float(y), 5), round(float(z), 5)]
                       for x, y, z in zip(X, Y, Z)],
        })
    OUT.write_text(json.dumps({"oscillons": items}))
    print(f"wrote {OUT.relative_to(_HERE.parent)}  "
          f"({len(items)} curves × {samples} pts)")


if __name__ == "__main__":
    main()
