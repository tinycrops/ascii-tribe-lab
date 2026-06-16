"""test_executor.py — the executor acts (curated only) and re-probes reality.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=. python3 test_executor.py"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import attainment as A
import executor as X


def test_actions_are_curated():
    for (name, idx), cmd in X.ACTIONS.items():
        assert cmd[0] == "python3", cmd
        assert all((";" not in c and "|" not in c and "&" not in c) for c in cmd), "shell metachars"
        assert (X.LAB / cmd[1]).exists(), f"action script missing: {cmd[1]}"
    print(f"ok  {len(X.ACTIONS)} action(s) curated, no shell metachars, scripts exist")


def test_pick_action_routes_to_legibility():
    rep = A.report()
    ch = X.pick_action("make the output less blobby and more legible", rep)
    assert ch is not None, "no actionable recommendation"
    name, idx, phrase, cos, cmd = ch
    assert phrase == "keep the output legible instead of blobby", phrase
    print(f"ok  pick_action → {phrase!r} via {' '.join(cmd)}")


def test_act_and_reprobe_moves_state():
    d = X.act_and_reprobe("make the creatures sharper and more lifelike", reset=True)
    assert d is not None
    assert d["after"] > d["before"], (d["before"], d["after"])
    assert d["overall_after"] >= d["overall_before"]
    print(f"ok  act→reprobe: task {d['before']:.0%}→{d['after']:.0%}, "
          f"overall {d['overall_before']:.1%}→{d['overall_after']:.1%}")


if __name__ == "__main__":
    test_actions_are_curated()
    test_pick_action_routes_to_legibility()
    test_act_and_reprobe_moves_state()
    print("executor tests done")
