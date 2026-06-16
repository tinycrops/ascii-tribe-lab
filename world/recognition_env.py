"""world/recognition_env.py — homeostatic recognition-nav RL environment.

Task (chosen 2026-06-14): STAY RECOGNIZABLE. A disturbance drifts the avatar in
depth and laterally each step; the agent picks navigation actions to keep itself
in the 'alive' band — embodiment as holding oneself across the recognition
horizon (world/recognition_nav.py).

  reward = recognition_reward (horizon margin)        ← dominant: be alive
           + alive_bonus  if band == 'alive'
           - centering cost (|x|, drifting out of frame loses framing)
           - energy cost   per non-'hold' move

The core (`RecognitionNavCore`) has NO gym/torch dependency so it runs and is
tested here on the dev box; `make_gym_env()` wraps it as a gymnasium.Env on the
puffer box (lil-blue 🐡, pufferlib 4.0) for PPO. Obs/act match across both.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recognition_nav as RN
from perception import Perceiver

OBS_DIM = 6
N_ACTIONS = len(RN.ACTIONS)          # approach, retreat, left, right, hold

# reward shaping coefficients (margin dominates; the rest break ties)
ALIVE_BONUS = 0.05
CENTER_COST = 0.02
ENERGY_COST = 0.01
DRIFT_Z = 0.35                        # std of per-step depth disturbance
DRIFT_X = 0.25                        # std of per-step lateral disturbance


class RecognitionNavCore:
    """Pure homeostatic env: reset() / step(action_idx) -> (obs, reward, done, info)."""

    def __init__(self, subject="cat", episode_len=128, seed=None):
        self.perc = Perceiver(subject)
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)
        self.subject = subject
        self.s = None
        self.t = 0

    # ── observation ───────────────────────────────────────────────────────────
    def _obs(self) -> np.ndarray:
        r = RN.recognition_at(self.perc, self.s)
        zspan = RN.Z_FAR - RN.Z_NEAR
        cols_max = RN.DETAIL / RN.Z_NEAR
        return np.array([
            self.s.x / RN.X_LIM,
            (self.s.z - RN.Z_NEAR) / zspan,
            r.cols / cols_max,
            r.tribe,
            r.gemini,
            RN.recognition_reward(self.perc, r),
        ], dtype=np.float32)

    # ── episode ───────────────────────────────────────────────────────────────
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # start somewhere on the spectrum (often not alive, so there is work to do)
        self.s = RN.NavState(x=float(self.rng.uniform(-RN.X_LIM, RN.X_LIM)),
                             z=float(self.rng.uniform(RN.Z_NEAR, RN.Z_FAR)))
        self.t = 0
        return self._obs(), {}

    def step(self, action_idx: int):
        action = RN.ACTIONS[int(action_idx)]
        self.s = RN.step(self.s, action)                      # agent acts
        # world disturbance drifts the avatar, then re-clip to bounds
        zx = RN._clip(self.s.z + float(self.rng.normal(0, DRIFT_Z)), RN.Z_NEAR, RN.Z_FAR)
        xx = RN._clip(self.s.x + float(self.rng.normal(0, DRIFT_X)), -RN.X_LIM, RN.X_LIM)
        self.s = RN.NavState(x=xx, z=zx)

        read = RN.recognition_at(self.perc, self.s)
        margin = RN.recognition_reward(self.perc, read)
        reward = margin
        reward += ALIVE_BONUS if read.band == "alive" else 0.0
        reward -= CENTER_COST * abs(self.s.x) / RN.X_LIM
        reward -= ENERGY_COST if action != "hold" else 0.0

        self.t += 1
        done = self.t >= self.episode_len
        info = {"band": read.band, "alive": read.band == "alive", "z": self.s.z, "cols": read.cols}
        return self._obs(), float(reward), done, info


# ── baseline policies (no learning — the bar PPO must beat) ────────────────────
def random_policy(obs, rng):
    return int(rng.integers(N_ACTIONS))


def greedy_policy(obs, rng=None):
    """Hand rule: if not alive, approach; else recentre; else hold."""
    margin = obs[5]
    x_norm = obs[0]
    if margin < 0:
        return RN.ACTIONS.index("approach")
    if abs(x_norm) > 0.15:
        return RN.ACTIONS.index("left" if x_norm > 0 else "right")
    return RN.ACTIONS.index("hold")


def rollout(policy, episodes=50, subject="cat", seed=0):
    env = RecognitionNavCore(subject=subject, seed=seed)
    rng = np.random.default_rng(seed + 1)
    rets, alive_frac = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 100 + ep)
        ret, alive = 0.0, 0
        done = False
        while not done:
            a = policy(obs, rng)
            obs, r, done, info = env.step(a)
            ret += r
            alive += int(info["alive"])
        rets.append(ret)
        alive_frac.append(alive / env.episode_len)
    return float(np.mean(rets)), float(np.mean(alive_frac))


# ── optional gymnasium wrapper (used on the puffer box) ────────────────────────
def make_gym_env(subject="cat", episode_len=128, seed=None):
    import gymnasium
    from gymnasium import spaces

    class RecognitionNavEnv(gymnasium.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.core = RecognitionNavCore(subject, episode_len, seed)
            self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
            self.action_space = spaces.Discrete(N_ACTIONS)

        def reset(self, seed=None, options=None):
            return self.core.reset(seed=seed)

        def step(self, action):
            obs, reward, done, info = self.core.step(action)
            return obs, reward, done, False, info       # gymnasium: terminated, truncated

    return RecognitionNavEnv()


if __name__ == "__main__":
    for name, pol in (("random", random_policy), ("greedy", greedy_policy)):
        ret, alive = rollout(pol, episodes=50)
        print(f"{name:7}  mean return {ret:+7.3f}   alive fraction {alive:5.1%}")
