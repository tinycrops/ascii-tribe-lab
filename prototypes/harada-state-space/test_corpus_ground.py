"""test_corpus_ground.py — the grounded node vectors are real and route sensibly.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=. python3 test_corpus_ground.py"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
from harada import DIRECTIONS, GoalNode, offset_name
import reason as R
import corpus_ground as CG

_GV = None
def gv():
    global _GV
    if _GV is None:
        _GV = CG.GroundedHaradaVectors()
    return _GV


def test_vectors_are_measured():
    v = gv().encode(GoalNode("main"))
    assert v.shape == (384,), v.shape                       # MiniLM dim, not 256
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-3       # L2-normalized
    # distinct goals must have distinct (non-random) vectors that still cohere:
    a = gv().encode(GoalNode("subgoal", (1, 0)))            # east: RL
    b = gv().encode(GoalNode("subgoal", (0, 1)))            # north: corpus
    assert float(a @ b) < 0.999, "subgoal vectors collapsed"
    print(f"ok  grounded vectors are 384-d, normalized, distinct (east·north={float(a@b):+.3f})")


def test_self_routing():
    # embedding a subgoal's own text must route the reasoner to that subgoal
    hits = 0
    for d in DIRECTIONS:
        text = CG.SUBGOALS[offset_name(d)]
        t = R.reason(gv(), gv().embed_state(text))
        hits += int(t["active"].parent == d)
        assert t["subgoal_margin"] >= 0
    assert hits >= 7, f"only {hits}/8 subgoals self-routed"
    print(f"ok  self-routing: {hits}/8 subgoals route to themselves")


def test_known_query_routes():
    # a clear situation routes to the expected workstream
    t = R.reason(gv(), gv().embed_state(
        "the brain encoder and the embedder disagree about whether the drawing is alive"))
    assert offset_name(t["active"].parent) == "southwest", offset_name(t["active"].parent)
    assert t["subgoal_margin"] > 0.05, t["subgoal_margin"]
    print(f"ok  'brain vs embedder disagree' → recognition horizon "
          f"(margin {t['subgoal_margin']:+.3f}, measured)")


def test_margins_are_real_cosines():
    t = R.reason(gv(), gv().embed_state("train an agent to stay recognizable"))
    for r in t["subgoals"]:
        assert -1.0 <= r.score <= 1.0, r.score              # real cosines, not random dots
    print(f"ok  margins are real cosines in [-1,1] (top {t['subgoals'][0].score:+.3f})")


if __name__ == "__main__":
    test_vectors_are_measured()
    test_self_routing()
    test_known_query_routes()
    test_margins_are_real_cosines()
    print("corpus_ground tests done")
