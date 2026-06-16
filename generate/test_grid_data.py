"""generate/test_grid_data.py — grid tokenizer fidelity (uses cached vocab).
Run: HF_HUB_OFFLINE=1 python3 generate/test_grid_data.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "world"))
import numpy as np
import grid_data as G


def test_vocab_loads():
    glyphs, stoi, gh, gw = G.load_vocab()
    assert glyphs[0] == G.UNK, "index 0 must be UNK"
    assert stoi[" "] >= 1, "space must be a real glyph"
    assert (gh, gw) == (G.GH, G.GW)
    print(f"ok  vocab {len(glyphs)} glyphs, grid {gh}x{gw}")


def test_grid_shape_and_oov():
    glyphs, stoi, gh, gw = G.load_vocab()
    g = G.to_grid("ab\ncd", stoi)
    assert g.shape == (gh, gw) and g.dtype == np.int64
    g2 = G.to_grid("☃", stoi)        # snowman: out of vocab → UNK(0)
    assert (g2 == 0).any() or G.from_grid(g2, glyphs).find("?") >= 0
    print(f"ok  grid shape {g.shape}, OOV maps to UNK")


def test_exact_roundtrip():
    glyphs, stoi, gh, gw = G.load_vocab()
    import objects
    for art in [objects.load("a cat").to_text(), objects.load("a dog").to_text(),
                " /\\_/\\\n( o.o )\n > ^ <"]:
        if G._fits(art):
            back = G.from_grid(G.to_grid(art, stoi), glyphs)
            assert back == G.canon(art), f"roundtrip mismatch:\n{back}\n!=\n{G.canon(art)}"
    print("ok  exact (position-invariant) roundtrip on cat, dog, toy")


if __name__ == "__main__":
    test_vocab_loads()
    test_grid_shape_and_oov()
    test_exact_roundtrip()
    print("grid_data tests done")
