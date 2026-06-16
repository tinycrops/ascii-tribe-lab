"""corpus/test_corpus.py — smoke tests for the labeled corpus. Run: python3 corpus/test_corpus.py"""
import json, sys, os
from pathlib import Path
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "corpus"))
import build_corpus as B

REQUIRED = {"id", "source", "art", "label", "prompt", "style",
            "w", "h", "n_glyphs", "charset", "charset_size", "density"}


def test_record_schema():
    r = B.rec("test", "0", "  .#\n#. ", label="thing", prompt="a thing", style="s")
    assert REQUIRED <= set(r), f"missing fields: {REQUIRED - set(r)}"
    assert r["id"] == "test:0" and r["source"] == "test"
    assert r["w"] == 4 and r["h"] == 2, (r["w"], r["h"])
    assert "#" in r["charset"] and " " not in r["charset"]
    print("ok  record schema + metrics")


def test_normalizers_yield_labeled_art():
    # each available normalizer must yield non-empty art with a label
    for name, fn in (("apehex", B.from_apehex), ("jdpressman", B.from_jdpressman)):
        got = next(fn(limit=1), None)
        assert got is not None, f"{name} yielded nothing"
        assert got["art"].strip(), f"{name} empty art"
        assert isinstance(got["label"], str), f"{name} label not str"
        assert got["source"] == name
    print("ok  apehex + jdpressman normalizers yield labeled art")


def test_corpus_file_integrity():
    fp = LAB / "corpus" / "ascii_corpus.jsonl"
    if not fp.exists():
        print("skip corpus file (run build_corpus.py first)"); return
    n, srcs = 0, set()
    with fp.open() as f:
        for line in f:
            r = json.loads(line)
            assert REQUIRED <= set(r)
            srcs.add(r["source"])
            n += 1
            if n >= 5000:
                break
    assert n > 0 and srcs, "corpus empty"
    print(f"ok  corpus integrity ({n} checked, sources: {sorted(srcs)})")


def test_sequences_have_multiple_frames():
    fp = LAB / "corpus" / "sequences.jsonl"
    if not fp.exists():
        print("skip sequences (run build_sequences.py first)"); return
    seqs = [json.loads(l) for l in fp.open()]
    assert any(s["kind"] == "state-sheet" and s["subject"] == "amoeba" for s in seqs)
    assert all(s["n"] == len(s["frames"]) >= 2 for s in seqs), "a sequence has <2 frames"
    print(f"ok  sequences ({len(seqs)} sequences, all multi-frame)")


if __name__ == "__main__":
    test_record_schema()
    test_normalizers_yield_labeled_art()
    test_corpus_file_integrity()
    test_sequences_have_multiple_frames()
    print("all corpus tests passed")
