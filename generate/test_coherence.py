"""generate/test_coherence.py — coherence scoring logic (no API calls).
Run: HF_HUB_OFFLINE=1 python3 generate/test_coherence.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coherence as C


def test_verdict_logic():
    out = {"x": {"real": {"coherence": 0.10}, "generator": {"coherence": -0.03}, "blob": {"coherence": -0.01}}}
    v = C.verdict(out)
    assert v["real_separates"] is True          # real clearly above the rest
    assert v["generator_below_blob"] is True     # gen worse than noise
    assert v["ranks_real_gt_gen_gt_blob"] is False
    print("ok  verdict: real separates, generator below blob, strict ranking false")


def test_render_png_is_png():
    b = C.render_png("o.o\n/|\\")
    assert b[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    print(f"ok  render_png produces a PNG ({len(b)} bytes)")


def test_random_blob_shape():
    blob = C.random_blob(6, 20, seed=1)
    rows = blob.split("\n")
    assert len(rows) == 6 and all(len(r) == 20 for r in rows)
    print("ok  random blob has requested shape")


if __name__ == "__main__":
    test_verdict_logic()
    test_render_png_is_png()
    test_random_blob_shape()
    print("coherence tests done")
