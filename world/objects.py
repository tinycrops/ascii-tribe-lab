"""world/objects.py — real, high-quality ASCII art objects for the 3D world.

Discipline (learned the hard way): only RICH, REAL corpus art belongs in this
world. Hand-typed doodles are both ugly and below the recognition floor (Gemini
can't tell a 3-line cat from a 3-line blob). This loader pulls the richest corpus
drawing for a label and caches it to world/objects.json so the world is
reproducible and pure (no MiniLM needed after first load).
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from canvas import Canvas

CACHE = Path(_HERE) / "objects.json"


def _load_cache() -> dict:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def load(label: str, refresh: bool = False) -> Canvas:
    """The richest real corpus drawing for `label`, as a Canvas (cached)."""
    cache = _load_cache()
    if label in cache and not refresh:
        return Canvas.from_text(cache[label])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(Path(_HERE).parent / "generate"))
    import critic
    exs = critic.RetrievalBaseline().exemplars(label, k=8)
    art = max(exs, key=lambda e: len(e["art"]))["art"]    # richest = most legible
    cache[label] = art
    CACHE.write_text(json.dumps(cache, indent=2))
    return Canvas.from_text(art)


if __name__ == "__main__":
    for lab in ("a cat", "a dog"):
        c = load(lab)
        print(f"=== {lab}  {c.w}x{c.h} ===\n{c.to_text()}\n")
