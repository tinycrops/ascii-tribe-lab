"""generate/test_coherence_search.py — cascade selection logic (no Gemini API).
Uses a deterministic fake scorer so the test is free/offline.
Run: HF_HUB_OFFLINE=1 python3 generate/test_coherence_search.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coherence_search as CS


def fake_scorer(art, label):
    # deterministic per-art score, no API
    return (len(set(art)) % 7) / 7.0


def test_cascade_selects_argmax():
    CS.TEMPS = [0.8]; CS.N_PER_TEMP = 4          # small pool for speed
    rows = CS.search(labels=["a cat"], scorer=fake_scorer,
                     holdout={"a cat": " .#\n.#.\n#.."}, seed=1)
    assert rows, "no rows produced"
    r = rows[0]
    # only finalists are scored by the (expensive) reward
    assert r["gemini_calls"] <= CS.M_FINALISTS, r["gemini_calls"]
    # selection is the argmax coherence among finalists
    assert abs(r["best_coh"] - max(c for c, t in r["finalists"])) < 1e-9
    # lift bookkeeping is consistent
    assert abs(r["lift_vs_rand"] - (r["best_coh"] - r["rand_coh"])) < 1e-9
    assert r["best_diversity"] >= 1 and r["pool_size"] >= 1
    print(f"ok  cascade selects argmax of {len(r['finalists'])} finalists "
          f"({r['gemini_calls']} reward calls / {r['pool_size']} pool)")


if __name__ == "__main__":
    test_cascade_selects_argmax()
    print("coherence_search tests done")
