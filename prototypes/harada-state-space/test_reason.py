"""test_reason.py — the reasoning traversal is well-formed and recovers goals.
Run: PYTHONPATH=. python3 test_reason.py"""
import numpy as np
from harada import DIRECTIONS, GoalNode, HaradaVectors, aliases
import reason as R


def test_trace_structure():
    v = HaradaVectors()
    state = v.encode(GoalNode("task", (1, 0), (0, 1)))
    t = R.reason(v, state)
    assert len(t["subgoals"]) == 8 and len(t["tasks"]) == 8
    assert t["comparisons"] == 16, t["comparisons"]
    assert t["path"][0] == "E5" and len(t["path"]) == 3
    # rankings sorted descending
    assert all(t["subgoals"][i].score >= t["subgoals"][i+1].score for i in range(7))
    print(f"ok  trace structure (16 comparisons, path {' → '.join(t['path'])})")


def test_clean_recovery():
    v = HaradaVectors()
    target = GoalNode("task", (-1, 1), (1, -1))
    t = R.reason(v, v.encode(target))      # noiseless
    assert t["chosen"] == target, "failed to recover noiseless target"
    assert t["subgoal_margin"] > 0 and t["task_margin"] > 0, "winner must clear the field"
    print(f"ok  clean recovery (margins +{t['subgoal_margin']:.3f}/+{t['task_margin']:.3f})")


def test_margin_is_decision_horizon():
    # margin > 0 must coincide with the winner actually being on top (the
    # 'above the decision horizon' framing must be self-consistent)
    v = HaradaVectors()
    rng = np.random.default_rng(0)
    for _ in range(200):
        tgt = GoalNode("task", DIRECTIONS[rng.integers(8)], DIRECTIONS[rng.integers(8)])
        state = v.noisy_query(tgt, 1.0, rng)
        t = R.reason(v, state)
        assert t["subgoal_margin"] >= 0 and t["task_margin"] >= 0  # winner-runnerup
    print("ok  decision margin is always ≥0 for the chosen node (horizon framing consistent)")


def test_parent_recovery_robust():
    # like the README's finding: the coarse (parent) level should be robust
    v = HaradaVectors()
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(500):
        tgt = GoalNode("task", DIRECTIONS[rng.integers(8)], DIRECTIONS[rng.integers(8)])
        t = R.reason(v, v.noisy_query(tgt, 1.0, rng))
        hits += int(t["active"].parent == tgt.parent)
    assert hits / 500 > 0.95, hits / 500
    print(f"ok  coarse (subgoal) recovery robust at noise 1.0 ({hits/500:.1%})")


if __name__ == "__main__":
    test_trace_structure()
    test_clean_recovery()
    test_margin_is_decision_horizon()
    test_parent_recovery_robust()
    print("reason tests done")
