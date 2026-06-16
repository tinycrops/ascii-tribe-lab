"""generate/critic.py — score ASCII art against a label, and a retrieval baseline.

The generation loop needs an objective. We already have one: the corpus embedding
index (../corpus/embed_index.py). But a lesson from the amoeba experiment applies —
raw ASCII embedded *as text* does NOT align with a natural-language label in the
MiniLM space (the cross-direction is weak; a cat drawing can sit nearer "sword").
So we use only MiniLM's strong directions:

  1. label↔label retrieval (which works: "a cat" → Cats) to gather the real arts
     for a label, then
  2. art↔art comparison against that set's centroid (an "art prototype").

  reads_as(art, label)        -> cosine(candidate art, label's art-prototype)
                                 i.e. does this drawing look like real art for the label
  margin(art, label, control) -> reads_as(label) - reads_as(control)
  RetrievalBaseline(label)    -> nearest real corpus art (the legibility bar)

This makes generation measurable and gives the loop a reward (rank/filter best-of-n,
or a fine-tuning signal) grounded in real exemplars rather than a weak text match.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "corpus"))
import embed_index as E                       # reuse the MiniLM embedder + index

PROTO_K = 12                                  # exemplars averaged into a label prototype
_PROTO = {}
_ROW = {}


def _row_of():
    if not _ROW:
        for i, _id in enumerate(E._load()["ids"]):
            _ROW[_id] = i
    return _ROW


def prototype(label: str, k=PROTO_K) -> np.ndarray:
    """The label's location in ART space = mean art-embedding of its top-k
    retrieved real arts (retrieval via the strong label↔label direction)."""
    if label in _PROTO:
        return _PROTO[label]
    art_emb = E._load()["art"]                 # (N,384), L2-normalized
    rows = [_row_of()[h["id"]] for h in E.search(label, k=k, field="key")]
    v = art_emb[rows].mean(0)
    v = v / (np.linalg.norm(v) + 1e-9)
    _PROTO[label] = v
    return v


def reads_as(art: str, label: str) -> float:
    """Cosine of the candidate art (art-space) to the label's art-prototype."""
    va = E.embed([art])[0]
    return float(va @ prototype(label))


def reads_as_batch(arts: list[str], label: str) -> np.ndarray:
    p = prototype(label)
    return E.embed(arts) @ p


def margin(art: str, label: str, control: str) -> float:
    """How much more the art looks like real `label` art than real `control` art."""
    va = E.embed([art])[0]
    return float(va @ prototype(label) - va @ prototype(control))


class RetrievalBaseline:
    """Non-learned generator: return the nearest real corpus art for a label.
    Copies rather than creates, but sets the legibility bar (and supplies the
    few-shot exemplars a conditioned learned generator would be given)."""

    def __init__(self, field="key"):
        self.field = field

    def generate(self, label: str, exclude_self=True):
        hits = E.search(label, k=5, field=self.field)
        if not hits:
            return None
        top = hits[0]
        art = _fetch_one(top["id"])
        return {"art": art, "id": top["id"], "label_hit": top["label"],
                "source": top["source"], "retrieve_score": top["score"]}

    def exemplars(self, label: str, k=3):
        """k nearest arts — the conditioning context for a learned generator."""
        out = []
        for h in E.search(label, k=k, field=self.field):
            out.append({"label": h["label"], "art": _fetch_one(h["id"]), "id": h["id"]})
        return out


_ART = {}


def _fetch_one(rec_id: str) -> str:
    if not _ART:                                # lazy: index id→art once
        import json
        corpus = LAB / "corpus" / "ascii_corpus.jsonl"
        ids = set(E._load()["ids"])
        with corpus.open() as f:
            for line in f:
                r = __import__("json").loads(line)
                if r["id"] in ids:
                    _ART[r["id"]] = r["art"]
    return _ART.get(rec_id, "")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-file", type=Path, help="file containing candidate ASCII")
    ap.add_argument("--label", required=True)
    ap.add_argument("--control", default=None)
    a = ap.parse_args()
    if a.art_file:
        art = a.art_file.read_text()
        print(f"reads_as({a.label!r}) = {reads_as(art, a.label):.3f}")
        if a.control:
            print(f"margin vs {a.control!r} = {margin(art, a.label, a.control):.3f}")
    else:
        rb = RetrievalBaseline()
        g = rb.generate(a.label)
        print(f"retrieval baseline for {a.label!r}: hit={g['label_hit']} ({g['source']}, {g['retrieve_score']:.2f})")
        print(g["art"])
