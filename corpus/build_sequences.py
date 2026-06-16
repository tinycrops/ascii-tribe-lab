"""corpus/build_sequences.py — the animation-relevant tier of the corpus.

A generation model learns *what things look like* from the flat depictions tier
(build_corpus.py). To learn *animation* it needs multiple labeled states or views
of the SAME subject. Two kinds exist in the data:

  state-sheet     one subject deliberately drawn in many labeled states. Rare —
                  apehex animals[7] "the many faces of amoeba" is the exemplar
                  (25 states, each a named pose). These are true frame sequences.
  variation       many independent depictions of one subject tag (e.g. 86 Cats,
                  70 Dragons). Not a smooth animation, but a sampled shape-space
                  the model can learn to move through / interpolate between.

Output corpus/sequences.jsonl, one record per sequence:
  {subject, kind, source, n, frames:[{label, art, ...}]}

  python3 corpus/build_sequences.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from collections import defaultdict

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "world"))
sys.path.insert(0, str(LAB))
import amoeba as A                                  # the state-sheet parser
import transforms as T

CORPUS = LAB / "corpus" / "ascii_corpus.jsonl"
OUT = LAB / "corpus" / "sequences.jsonl"
MIN_CLUSTER = 4          # apehex subject needs >=4 depictions to be a shape-space
MAX_FRAMES = 16          # cap frames per variation cluster for browsability


def amoeba_sequence() -> dict:
    entries = A.parse(A.load_content())
    frames = [{"label": e["modifier"], "art": e["figure"],
               "resolution": e["resolution"], "rows": e["rows"]} for e in entries]
    return {"subject": "amoeba", "kind": "state-sheet",
            "source": "apehex:animals/7", "n": len(frames), "frames": frames}


def apehex_variation_clusters() -> list[dict]:
    by_subj = defaultdict(list)
    if not CORPUS.exists():
        return []
    with CORPUS.open() as f:
        for line in f:
            r = json.loads(line)
            if r["source"] != "apehex":
                continue
            lab = r["label"]
            if lab and lab.lower() != "other":      # 'Other' is a junk bucket
                by_subj[lab].append(r)
    seqs = []
    for subj, recs in sorted(by_subj.items(), key=lambda kv: -len(kv[1])):
        if len(recs) < MIN_CLUSTER:
            continue
        # prefer compact, varied frames: sort by size so the cluster reads as a range
        recs = sorted(recs, key=lambda r: (r["h"], r["w"]))[:MAX_FRAMES]
        frames = [{"label": subj, "art": r["art"], "id": r["id"],
                   "w": r["w"], "h": r["h"]} for r in recs]
        seqs.append({"subject": subj, "kind": "variation",
                     "source": "apehex", "n": len(frames), "frames": frames})
    return seqs


def main():
    seqs = [amoeba_sequence()] + apehex_variation_clusters()
    with OUT.open("w") as f:
        for s in seqs:
            f.write(json.dumps(s) + "\n")
    state = sum(1 for s in seqs if s["kind"] == "state-sheet")
    var = sum(1 for s in seqs if s["kind"] == "variation")
    total_frames = sum(s["n"] for s in seqs)
    print(f"{len(seqs)} sequences  ({state} state-sheet, {var} variation)  "
          f"{total_frames} frames → {OUT.relative_to(LAB)}")
    print("top variation clusters:")
    for s in sorted(seqs, key=lambda s: -s["n"])[:12]:
        print(f"  {s['subject']:22} {s['kind']:11} {s['n']:3} frames")
    return seqs


if __name__ == "__main__":
    main()
