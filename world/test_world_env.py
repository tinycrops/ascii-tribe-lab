"""Tests for world/world_env.py — the first-person find-the-cat RL environment."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import world_env as WE


def test_spaces_and_step():
    core = WE.WorldCore(seed=0)
    obs, _ = core.reset(seed=0)
    assert obs.shape == (WE.OBS_DIM,)
    obs, r, done, info = core.step(2)
    assert obs.shape == (WE.OBS_DIM,) and isinstance(r, float)
    assert set(("touched", "dist", "cat_seen", "steps")) <= set(info)


def test_recognition_is_gated_not_free():
    # at spawn the (far) cat must not already be recognized in the observation
    seen = 0
    for s in range(40):
        core = WE.WorldCore(seed=s)
        core.reset(seed=s)
        seen += int(core.goal_recognized())
    assert seen <= 4                       # only occasionally spawns already-close


def test_baseline_ordering():
    rnd = WE.rollout(WE.random_policy, episodes=120)
    rec = WE.rollout(WE.recognizer_policy, episodes=120)
    orc = WE.rollout(WE.oracle_policy, episodes=120)
    assert orc["success"] > rec["success"] > rnd["success"]
    assert orc["success"] > 0.9 and rnd["success"] < 0.2


def test_oracle_touches_and_terminates():
    core = WE.WorldCore(episode_len=70, seed=3)
    obs, _ = core.reset(seed=3)
    done = False
    while not done:
        obs, r, done, info = core.step(WE.oracle_policy(core, obs))
    assert info["steps"] <= 70             # always terminates within the budget


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all world_env tests passed")
