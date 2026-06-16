"""world/world_env.py — the first-person ASCII world as an RL environment.

The rewritten goal (2026-06-15): a LEARNED agent explores the world, observing only
what it can resolve (depth = resolution → identity is recognition-gated), rewarded
for finding and touching the cat, measured against random / greedy / oracle
baselines. This is that environment — same geometry, projection and recognition
rule as explore.py, but exposed as a fast reset()/step() Core (no per-step ASCII
string rendering) so PPO can run millions of steps.

What the policy may observe (the honest, recognition-gated part — hard rule 5):
the field of view is split into K angular bins; each bin reports the nearest thing
in it as [occupied, how-resolved (0..1), is-the-cat (only once resolved)]. So the
agent sees "something is over there, this close, and I do/don't recognize it as the
cat" — never the privileged true layout. Layouts are RANDOMISED every episode, so a
high success rate means it learned to FIND cats, not memorise one.

  python3 world/world_env.py          # print baseline success rates
"""
from __future__ import annotations
import math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import explore as EX

K_BINS = 12
OBS_DIM = K_BINS * 3 + 1                  # per-bin [occ, detail, goal] + time
N_ACTIONS = 3                            # 0 turn-left, 1 turn-right, 2 forward
ACTIONS = ["turn-left", "turn-right", "forward"]

TURN = math.radians(15)
STEP = 1.7
CONTACT = 3.2
NEAR = 1.2

# native avatar widths decide each thing's recognition horizon (loaded once).
_CANVAS_W = {}


def _native_w(label: str) -> int:
    if label not in _CANVAS_W:
        if label == "a cat":
            _CANVAS_W[label] = EX.hero_cat().w
        elif label.startswith("Oscillon") or label == "__osc__":
            _CANVAS_W[label] = 88
        else:
            _CANVAS_W[label] = EX.load_clean(label).w
    return _CANVAS_W[label]


# warm the cache (cat + the creatures/oscillon scenery used below)
for _l in ("a cat", "a dog", "a horse", "__osc__"):
    _native_w(_l)


class WorldCore:
    """Pure first-person find-and-touch-the-cat env. reset()/step() -> obs,r,done,info."""

    def __init__(self, episode_len=70, n_distractors=2, n_oscillons=2, seed=None):
        self.cam = EX.E.Camera(w=104, h=40, focal=30, horizon=0.40, detail=900.0)
        self.episode_len = episode_len
        self.n_distractors = n_distractors
        self.n_oscillons = n_oscillons
        self.rng = np.random.default_rng(seed)
        self.things = []          # list of dicts: label, x, z, native, goal
        self.pose = None
        self.t = 0
        self.cat_seen = False

    # ── layout ────────────────────────────────────────────────────────────────
    def _place(self, label, goal=False):
        return {"label": label, "native": _native_w(label), "goal": goal,
                "x": float(self.rng.uniform(-13, 13)),
                "z": float(self.rng.uniform(14, 40))}

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.things = []
        # the cat: placed far enough that there is real work to do
        while True:
            cat = self._place("a cat", goal=True)
            if math.hypot(cat["x"], cat["z"]) > 12:
                break
        self.things.append(cat)
        creatures = ["a dog", "a horse"]
        for i in range(self.n_distractors):
            self.things.append(self._place(creatures[i % len(creatures)]))
        for _ in range(self.n_oscillons):
            self.things.append(self._place("__osc__"))
        self.pose = EX.Pose(0.0, 0.0, float(self.rng.uniform(-math.pi, math.pi)))
        self.t = 0
        self.cat_seen = False
        self.prev_dist = self._goal_dist()
        return self._obs(), {}

    # ── geometry / recognition (matches explore.render_fpv, as features) ───────
    def _visible(self):
        cam = self.cam
        out = []
        for th in self.things:
            right, forward = EX.camera_relative(self.pose, th["x"], th["z"])
            if forward <= NEAR:
                continue
            cc = cam.w / 2 + cam.focal * right / forward
            if not (0 <= cc < cam.w):
                continue
            req = cam.cols_at(forward)
            detail = min(1.0, req / th["native"])               # 0..1 how resolved
            resolved = req >= EX.RECOG_FRACTION * th["native"]
            out.append((th, cc, forward, detail, resolved))
        return out

    def _obs(self):
        cam = self.cam
        bins = np.zeros((K_BINS, 3), dtype=np.float32)
        nearest = [math.inf] * K_BINS
        for th, cc, forward, detail, resolved in self._visible():
            b = min(K_BINS - 1, int(cc / cam.w * K_BINS))
            if forward < nearest[b]:
                nearest[b] = forward
                bins[b, 0] = 1.0
                bins[b, 1] = detail
                bins[b, 2] = 1.0 if (resolved and th["goal"]) else 0.0
        return np.concatenate([bins.reshape(-1),
                               [self.t / self.episode_len]]).astype(np.float32)

    def _goal_dist(self):
        g = self.things[0]
        return math.hypot(g["x"] - self.pose.x, g["z"] - self.pose.z)

    def goal_recognized(self):
        for th, cc, forward, detail, resolved in self._visible():
            if th["goal"] and resolved:
                return True
        return False

    # ── step ────────────────────────────────────────────────────────────────
    def step(self, action_idx):
        a = ACTIONS[int(action_idx)]
        if a == "turn-left":
            self.pose.yaw -= TURN
        elif a == "turn-right":
            self.pose.yaw += TURN
        else:
            self.pose.x += math.sin(self.pose.yaw) * STEP
            self.pose.z += math.cos(self.pose.yaw) * STEP

        dist = self._goal_dist()
        touched = dist <= CONTACT
        reward = -0.01                                   # time cost
        reward += 0.10 * (self.prev_dist - dist)         # progress toward the cat
        self.prev_dist = dist
        if not self.cat_seen and self.goal_recognized():
            self.cat_seen = True
            reward += 0.25                               # discovery bonus
        if touched:
            reward += 1.0
        self.t += 1
        done = touched or self.t >= self.episode_len
        info = {"touched": touched, "dist": dist, "cat_seen": self.cat_seen,
                "steps": self.t}
        return self._obs(), float(reward), done, info


# ── baseline policies (the bar PPO must clear) ────────────────────────────────
def random_policy(core, obs, rng):
    return int(rng.integers(N_ACTIONS))


def oracle_policy(core, obs, rng=None):
    """Privileged upper bound: knows the cat's true position, walks to it."""
    g = core.things[0]
    b = EX.bearing_to(core.pose, g["x"], g["z"])
    return 1 if b > TURN else 0 if b < -TURN else 2


def recognizer_policy(core, obs, rng=None):
    """Hand rule on the OBSERVATION only (the explore.py logic, recognition-gated):
    if the cat is recognized in some bin, steer to that bin; else approach the
    nearest visible thing; else sweep."""
    bins = obs[:K_BINS * 3].reshape(K_BINS, 3)
    centre = (K_BINS - 1) / 2
    goal_bins = np.where(bins[:, 2] > 0.5)[0]
    if len(goal_bins):
        b = goal_bins[int(np.argmax(bins[goal_bins, 1]))]    # most-resolved goal bin
        return 2 if abs(b - centre) < 1.0 else (1 if b > centre else 0)
    occ = np.where(bins[:, 0] > 0.5)[0]
    if len(occ):
        b = occ[int(np.argmax(bins[occ, 1]))]                # nearest/most-resolved thing
        return 2 if abs(b - centre) < 1.0 else (1 if b > centre else 0)
    return 1                                                 # nothing in view → sweep


def rollout(policy, episodes=200, seed=0, **kw):
    core = WorldCore(seed=seed, **kw)
    rng = np.random.default_rng(seed + 1)
    succ, rets, steps = [], [], []
    for ep in range(episodes):
        obs, _ = core.reset(seed=seed + 1000 + ep)
        ret, done = 0.0, False
        while not done:
            obs, r, done, info = core.step(policy(core, obs, rng))
            ret += r
        succ.append(int(info["touched"]))
        rets.append(ret)
        if info["touched"]:
            steps.append(info["steps"])
    return {"success": float(np.mean(succ)), "return": float(np.mean(rets)),
            "steps_to_touch": float(np.mean(steps)) if steps else float("nan")}


def make_gym_env(episode_len=70, seed=None, **kw):
    import gymnasium
    from gymnasium import spaces

    class WorldEnv(gymnasium.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.core = WorldCore(episode_len=episode_len, seed=seed, **kw)
            self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
            self.action_space = spaces.Discrete(N_ACTIONS)

        def reset(self, seed=None, options=None):
            return self.core.reset(seed=seed)

        def step(self, action):
            obs, reward, done, info = self.core.step(action)
            return obs, reward, done, False, info

    return WorldEnv()


if __name__ == "__main__":
    print(f"OBS_DIM={OBS_DIM}  N_ACTIONS={N_ACTIONS}  native widths={_CANVAS_W}")
    for name, pol in (("random", random_policy), ("recognizer", recognizer_policy),
                      ("oracle", oracle_policy)):
        m = rollout(pol, episodes=300)
        print(f"{name:11}  success {m['success']*100:5.1f}%   return {m['return']:+6.2f}   "
              f"steps→touch {m['steps_to_touch']:.1f}")
