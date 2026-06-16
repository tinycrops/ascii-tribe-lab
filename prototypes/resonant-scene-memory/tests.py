from __future__ import annotations

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from core import ResonantPolicy  # noqa: E402
from world.touch_cat.env import TouchCatEnv  # noqa: E402


def test_resonant_policy_observation_contract() -> None:
    env = TouchCatEnv(seed=2)
    obs = env.reset(2)
    policy = ResonantPolicy(env)
    policy.reset()
    for _ in range(90):
        action = policy.act(obs)
        assert action in ("turn_left", "turn_right", "forward", "backward", "wait")
        assert policy.last_belief is not None
        obs, _, done, _ = env.step(action)
        if done:
            break
    assert env.success
    assert env.touched_id == "cat-01"


def main() -> None:
    test_resonant_policy_observation_contract()
    print("resonant scene memory tests passed")


if __name__ == "__main__":
    main()

