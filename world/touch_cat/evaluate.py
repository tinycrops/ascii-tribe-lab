"""Run baseline policies and preserve complete touch-the-cat traces."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from .env import TouchCatEnv
from .policies import OraclePolicy, RandomPolicy, TemplatePolicy


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


def run_episode(policy_name: str, seed: int) -> dict:
    env = TouchCatEnv(seed=seed)
    obs = env.reset(seed)
    if policy_name == "random":
        policy = RandomPolicy(seed + 991)
    elif policy_name == "oracle":
        policy = OraclePolicy(env)
    elif policy_name == "ascii_template":
        policy = TemplatePolicy(env)
    else:
        raise ValueError(policy_name)
    policy.reset()

    while not env.done:
        action = policy.act(obs)
        obs, _, _, _ = env.step(action)
    return {
        "policy": policy_name,
        "observation_only": policy.observation_only,
        "seed": seed,
        "success": env.success,
        "steps": env.step_count,
        "touched_id": env.touched_id,
        "trace": env.trace,
    }


def evaluate(seeds: int = 40) -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    episodes = []
    summary = {}
    for policy in ("random", "ascii_template", "oracle"):
        rows = [run_episode(policy, seed) for seed in range(seeds)]
        episodes.extend(rows)
        successes = [row for row in rows if row["success"]]
        summary[policy] = {
            "episodes": seeds,
            "success_rate": len(successes) / seeds,
            "mean_steps_success": mean(row["steps"] for row in successes) if successes else None,
            "observation_only": rows[0]["observation_only"],
        }
    result = {
        "benchmark": "touch the cat v2",
        "observation_contract": "goal text + first-person ASCII frame only",
        "success_predicate": "first contacted entity has label=cat in authoritative state",
        "summary": summary,
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(result, indent=2))
    for policy in ("random", "ascii_template", "oracle"):
        candidates = [e for e in episodes if e["policy"] == policy and e["success"]]
        if candidates:
            ordered = sorted(candidates, key=lambda e: e["steps"])
            chosen = ordered[len(ordered) // 2]
        else:
            chosen = next(e for e in episodes if e["policy"] == policy)
        (ARTIFACTS / f"trace_{policy}.json").write_text(json.dumps(chosen, indent=2))
    return result


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result["summary"], indent=2))
