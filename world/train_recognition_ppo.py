#!/usr/bin/env python3
"""PPO for the homeostatic recognition-nav task (runs on lil-blue 🐡).

Adapted from ~/ascii-arena-rl/train_arena_ppo.py (the "swap the env" template).
The agent learns to keep its avatar in the 'alive' band against a depth/lateral
disturbance — embodiment as staying recognizable. Headline metric: alive
fraction (= fraction of steps with recognition margin obs[5] > 0).

  ~/🐡/bin/python train_recognition_ppo.py --steps 2000000 --envs 32
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.vector import SyncVectorEnv

import recognition_env as RE


def make_env_fn(subject, ep_len, seed):
    def _f():
        return RE.make_gym_env(subject=subject, episode_len=ep_len, seed=seed)
    return _f


class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.actor(h), self.critic(h).squeeze(-1)


@torch.no_grad()
def eval_policy(policy, dev, subject, ep_len, episodes=50):
    """Greedy (argmax) rollout in the pure core env; return (mean_ret, alive_frac)."""
    rets, alive = [], []
    for ep in range(episodes):
        env = RE.RecognitionNavCore(subject=subject, episode_len=ep_len, seed=1000 + ep)
        obs, _ = env.reset(seed=1000 + ep)
        ret, al, done = 0.0, 0, False
        while not done:
            logits, _ = policy(torch.tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0))
            a = int(logits.argmax(-1).item())
            obs, r, done, info = env.step(a)
            ret += r; al += int(info["alive"])
        rets.append(ret); alive.append(al / ep_len)
    return float(np.mean(rets)), float(np.mean(alive))


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}  envs={args.envs}  horizon={args.horizon}  steps={args.steps:,}", flush=True)
    envs = SyncVectorEnv([make_env_fn(args.subject, args.ep_len, i) for i in range(args.envs)])
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.n
    print(f"obs_dim={obs_dim}  act_dim={act_dim}", flush=True)

    policy = Policy(obs_dim, act_dim, args.hidden).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    H, N = args.horizon, args.envs
    obs_buf = torch.zeros(H, N, obs_dim, device=dev)
    act_buf = torch.zeros(H, N, dtype=torch.long, device=dev)
    logp_buf = torch.zeros(H, N, device=dev)
    rew_buf = torch.zeros(H, N, device=dev)
    done_buf = torch.zeros(H, N, device=dev)
    val_buf = torch.zeros(H, N, device=dev)

    obs_np, _ = envs.reset()
    obs = torch.tensor(obs_np, dtype=torch.float32, device=dev)
    total_steps, update = 0, 0
    ep_returns, running_ret = [], np.zeros(N)
    t0 = time.time()

    while total_steps < args.steps:
        for h in range(H):
            with torch.no_grad():
                logits, vals = policy(obs)
                dist = torch.distributions.Categorical(logits=logits)
                acts = dist.sample(); logps = dist.log_prob(acts)
            obs_buf[h] = obs; act_buf[h] = acts; logp_buf[h] = logps; val_buf[h] = vals
            obs_np, rews, term, trunc, infos = envs.step(acts.cpu().numpy())
            dones = term | trunc
            rew_buf[h] = torch.tensor(rews, dtype=torch.float32, device=dev)
            done_buf[h] = torch.tensor(dones, dtype=torch.float32, device=dev)
            obs = torch.tensor(obs_np, dtype=torch.float32, device=dev)
            running_ret += rews
            for i, d in enumerate(dones):
                if d:
                    ep_returns.append(float(running_ret[i])); running_ret[i] = 0.0
        total_steps += H * N; update += 1

        with torch.no_grad():
            _, last_val = policy(obs)
        adv = torch.zeros_like(rew_buf); last_gae = torch.zeros(N, device=dev)
        for h in reversed(range(H)):
            nv = last_val if h == H - 1 else val_buf[h + 1]
            nnt = 1.0 - done_buf[h]
            delta = rew_buf[h] + args.gamma * nv * nnt - val_buf[h]
            last_gae = delta + args.gamma * args.lam * nnt * last_gae
            adv[h] = last_gae
        returns = adv + val_buf

        flat_obs = obs_buf.reshape(-1, obs_dim); flat_acts = act_buf.reshape(-1)
        flat_logp = logp_buf.reshape(-1); flat_adv = adv.reshape(-1); flat_ret = returns.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(H * N, device=dev)
            for start in range(0, H * N, args.minibatch):
                idx = perm[start:start + args.minibatch]
                logits, vals = policy(flat_obs[idx])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(flat_acts[idx])
                ratio = (new_logp - flat_logp[idx]).exp()
                pg = -torch.min(ratio * flat_adv[idx],
                                ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef) * flat_adv[idx]).mean()
                vf = 0.5 * F.mse_loss(vals, flat_ret[idx])
                ent = -dist.entropy().mean()
                loss = pg + args.vf_coef * vf + args.ent_coef * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5); opt.step()

        if update % args.log_every == 0:
            alive_frac = (obs_buf[..., 5] > 0).float().mean().item()
            recent = ep_returns[-200:] if ep_returns else [0.0]
            sps = total_steps / (time.time() - t0)
            print(f"step {total_steps:>9,}  ep_ret {np.mean(recent):+8.3f}  "
                  f"alive {alive_frac*100:5.1f}%  sps {sps:.0f}", flush=True)

    envs.close()
    # final comparison against the non-learned baselines
    lr_ret, lr_alive = eval_policy(policy, dev, args.subject, args.ep_len)
    rr, ra = RE.rollout(RE.random_policy, episodes=50, subject=args.subject)
    gr, ga = RE.rollout(RE.greedy_policy, episodes=50, subject=args.subject)
    print("\n=== eval (50 episodes) ===", flush=True)
    print(f"random   ret {rr:+8.3f}  alive {ra*100:5.1f}%", flush=True)
    print(f"greedy   ret {gr:+8.3f}  alive {ga*100:5.1f}%", flush=True)
    print(f"PPO      ret {lr_ret:+8.3f}  alive {lr_alive*100:5.1f}%", flush=True)
    torch.save({"policy": policy.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "hidden": args.hidden, "eval": {"ppo": [lr_ret, lr_alive],
                "random": [rr, ra], "greedy": [gr, ga]}}, args.out)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="cat")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--ep_len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_coef", type=float, default=0.2)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--out", default="recognition_ppo.pt")
    train(ap.parse_args())
