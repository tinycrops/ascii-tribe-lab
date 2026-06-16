#!/usr/bin/env python3
"""PPO for the first-person find-and-touch-the-cat world (world_env.py).

Adapted from train_recognition_ppo.py (the "swap the env" template). The agent
learns to EXPLORE a randomised ASCII world and touch the cat from a
recognition-gated observation. Headline metric: touch SUCCESS RATE, compared
against random / scripted-recognizer / oracle baselines.

  python3 world/train_world_ppo.py --steps 2000000 --envs 32
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import world_env as WE


class VecWorld:
    """Minimal synchronous vector env over the pure WorldCore (no gymnasium dep):
    auto-resets a finished episode to a fresh RANDOM layout and reports the
    terminal info so success can be tracked."""

    def __init__(self, n, ep_len):
        self.cores = [WE.WorldCore(episode_len=ep_len, seed=1234 + i) for i in range(n)]

    def reset(self):
        return np.stack([c.reset(seed=4321 + i)[0] for i, c in enumerate(self.cores)])

    def step(self, acts):
        obs, rews, dones, finals = [], [], [], []
        for c, a in zip(self.cores, acts):
            o, r, d, info = c.step(int(a))
            finals.append(info if d else None)
            if d:
                o, _ = c.reset()                 # fresh random layout
            obs.append(o); rews.append(r); dones.append(d)
        return (np.stack(obs), np.array(rews, np.float32),
                np.array(dones, np.float32), finals)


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
def eval_policy(policy, dev, ep_len, episodes=300):
    rets, succ, steps = [], [], []
    for ep in range(episodes):
        core = WE.WorldCore(episode_len=ep_len, seed=1000 + ep)
        obs, _ = core.reset(seed=1000 + ep)
        ret, done = 0.0, False
        while not done:
            logits, _ = policy(torch.tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0))
            obs, r, done, info = core.step(int(logits.argmax(-1).item()))
            ret += r
        rets.append(ret); succ.append(int(info["touched"]))
        if info["touched"]:
            steps.append(info["steps"])
    return {"success": float(np.mean(succ)), "return": float(np.mean(rets)),
            "steps_to_touch": float(np.mean(steps)) if steps else float("nan")}


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}  envs={args.envs}  horizon={args.horizon}  steps={args.steps:,}", flush=True)
    envs = VecWorld(args.envs, args.ep_len)
    obs_dim = WE.OBS_DIM
    act_dim = WE.N_ACTIONS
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

    obs_np = envs.reset()
    obs = torch.tensor(obs_np, dtype=torch.float32, device=dev)
    total_steps, update = 0, 0
    ep_returns, ep_success, running_ret = [], [], np.zeros(N)
    curve = []
    t0 = time.time()

    while total_steps < args.steps:
        for h in range(H):
            with torch.no_grad():
                logits, vals = policy(obs)
                dist = torch.distributions.Categorical(logits=logits)
                acts = dist.sample(); logps = dist.log_prob(acts)
            obs_buf[h] = obs; act_buf[h] = acts; logp_buf[h] = logps; val_buf[h] = vals
            obs_np, rews, dones, finals = envs.step(acts.cpu().numpy())
            rew_buf[h] = torch.tensor(rews, dtype=torch.float32, device=dev)
            done_buf[h] = torch.tensor(dones, dtype=torch.float32, device=dev)
            obs = torch.tensor(obs_np, dtype=torch.float32, device=dev)
            running_ret += rews
            for i, fin in enumerate(finals):
                if fin is not None:
                    ep_returns.append(float(running_ret[i])); running_ret[i] = 0.0
                    ep_success.append(int(fin.get("touched", False)))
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
            recent_r = ep_returns[-200:] if ep_returns else [0.0]
            recent_s = ep_success[-200:] if ep_success else [0]
            sps = total_steps / (time.time() - t0)
            curve.append({"step": total_steps, "success": float(np.mean(recent_s)),
                          "return": float(np.mean(recent_r))})
            print(f"step {total_steps:>9,}  ep_ret {np.mean(recent_r):+7.2f}  "
                  f"success {np.mean(recent_s)*100:5.1f}%  sps {sps:.0f}", flush=True)

    ppo = eval_policy(policy, dev, args.ep_len)
    rnd = WE.rollout(WE.random_policy, episodes=300)
    rec = WE.rollout(WE.recognizer_policy, episodes=300)
    orc = WE.rollout(WE.oracle_policy, episodes=300)
    print("\n=== eval (300 random layouts, argmax) ===", flush=True)
    for n, m in (("random", rnd), ("recognizer", rec), ("PPO", ppo), ("oracle", orc)):
        print(f"{n:11} success {m['success']*100:5.1f}%  return {m['return']:+6.2f}  "
              f"steps→touch {m['steps_to_touch']:.1f}", flush=True)
    torch.save({"policy": policy.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "hidden": args.hidden,
                "eval": {"random": rnd, "recognizer": rec, "PPO": ppo, "oracle": orc}},
               args.out)
    json.dump({"random": rnd, "recognizer": rec, "PPO": ppo, "oracle": orc},
              open(args.out.replace(".pt", "_scoreboard.json"), "w"), indent=2)
    json.dump(curve, open(args.out.replace(".pt", "_curve.json"), "w"))
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--ep_len", type=int, default=70)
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
    ap.add_argument("--out", default="world_ppo.pt")
    train(ap.parse_args())
