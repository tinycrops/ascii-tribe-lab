"""corpus/test_index.py — smoke tests for the embedding index. Run: python3 corpus/test_index.py

Set HF_HUB_OFFLINE=1 to avoid network. Requires the index built (embed_index.py).
"""
import os, sys
import numpy as np
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "corpus"))
import embed_index as E


def test_embed_shape_and_norm():
    v = E.embed(["a cat", "a dragon"])
    assert v.shape == (2, 384), v.shape
    norms = np.linalg.norm(v, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), norms
    # distinct texts → distinct vectors
    assert v[0] @ v[1] < 0.999
    print("ok  embed shape (N,384) + L2-normalized")


def test_index_present():
    info = LAB / "corpus" / "index" / "info.json"
    if not info.exists():
        print("skip index tests (run embed_index.py first)"); return False
    import json
    n = json.loads(info.read_text())["n"]
    for name in ("emb_key.f16.npy", "emb_art.f16.npy"):
        a = np.load(LAB / "corpus" / "index" / name)
        assert a.shape == (n, 384), (name, a.shape)
    print(f"ok  index arrays present + shaped ({n} records)")
    return True


def test_retrieval_is_sane():
    # the label query 'a cat' should surface a cat-labeled record near the top
    res = E.search("a cat", k=10, field="key")
    assert res, "no results"
    assert res[0]["score"] >= res[-1]["score"], "not sorted by score"
    labels = " ".join(r["label"].lower() for r in res)
    assert "cat" in labels, f"no cat in top-10: {[r['label'] for r in res]}"
    print(f"ok  retrieval sane ('a cat' top: {res[0]['label']} {res[0]['score']:.2f})")


if __name__ == "__main__":
    test_embed_shape_and_norm()
    if test_index_present():
        test_retrieval_is_sane()
    print("index tests done")
