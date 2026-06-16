"""world/test_recognition_env.py — the homeostatic env is well-formed and learnable.
Run: python3 world/test_recognition_env.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recognition_env as RE


def test_obs_and_step_shapes():
    env = RE.RecognitionNavCore(seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (RE.OBS_DIM,) and obs.dtype == np.float32
    obs, r, done, info = env.step(0)
    assert obs.shape == (RE.OBS_DIM,)
    assert isinstance(r, float) and "band" in info
    print(f"ok  obs {obs.shape}, reward {r:+.3f}, band {info['band']}")


def test_episode_terminates():
    env = RE.RecognitionNavCore(episode_len=16, seed=1)
    env.reset(seed=1)
    steps, done = 0, False
    while not done:
        _, _, done, _ = env.step(4)   # hold
        steps += 1
    assert steps == 16, steps
    print(f"ok  episode terminates at episode_len ({steps})")


def test_disturbance_moves_state():
    # holding still, the world disturbance must still move the avatar (drift)
    env = RE.RecognitionNavCore(seed=2)
    env.reset(seed=2)
    z0 = env.s.z
    for _ in range(5):
        env.step(RE.RN.ACTIONS.index("hold"))
    assert env.s.z != z0, "disturbance did not move depth"
    print("ok  world disturbance drifts the avatar")


def test_greedy_beats_random():
    # the env must have a learnable gradient: a sensible rule must beat random
    rr, ra = RE.rollout(RE.random_policy, episodes=40, seed=0)
    gr, ga = RE.rollout(RE.greedy_policy, episodes=40, seed=0)
    assert gr > rr, f"greedy {gr:.3f} !> random {rr:.3f} (no learnable signal)"
    assert ga > ra, f"greedy alive {ga:.2f} !> random alive {ra:.2f}"
    print(f"ok  greedy beats random (return {gr:+.3f} vs {rr:+.3f}; "
          f"alive {ga:.0%} vs {ra:.0%}) — there is something for PPO to learn")


if __name__ == "__main__":
    test_obs_and_step_shapes()
    test_episode_terminates()
    test_disturbance_moves_state()
    test_greedy_beats_random()
    print("recognition_env tests done")
