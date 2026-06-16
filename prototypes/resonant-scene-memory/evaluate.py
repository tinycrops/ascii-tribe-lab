"""Evaluate resonant memory against matched touch-cat baselines."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from world.touch_cat.env import TouchCatEnv  # noqa: E402
from world.touch_cat.policies import TemplatePolicy  # noqa: E402

from core import ExplicitFilterPolicy, ResonantPolicy  # noqa: E402


ARTIFACTS = HERE / "artifacts"
DEV_SEEDS = tuple(range(40))
HELD_OUT_SEEDS = tuple(range(40, 80))


def make_policy(name: str, env: TouchCatEnv):
    if name == "ascii_template":
        return TemplatePolicy(env)
    if name == "explicit_filter":
        return ExplicitFilterPolicy(env)
    if name == "resonant_factorized":
        return ResonantPolicy(env)
    raise ValueError(name)


def run_episode(name: str, seed: int, keep_trace: bool = False) -> dict:
    env = TouchCatEnv(seed=seed)
    obs = env.reset(seed)
    policy = make_policy(name, env)
    policy.reset()
    beliefs = []
    while not env.done:
        action = policy.act(obs)
        belief = getattr(policy, "last_belief", None)
        if belief is not None:
            beliefs.append({"t": env.step_count, "action": action, **belief.to_dict()})
        obs, _, _, _ = env.step(action)
    row = {
        "policy": name,
        "seed": seed,
        "success": env.success,
        "steps": env.step_count,
        "touched_id": env.touched_id,
        "final_event": env.trace[-1]["event"],
    }
    if keep_trace:
        row["trace"] = env.trace
        row["beliefs"] = beliefs
    return row


def summarize(rows: list[dict]) -> dict:
    successes = [row for row in rows if row["success"]]
    return {
        "episodes": len(rows),
        "successes": len(successes),
        "success_rate": len(successes) / len(rows),
        "mean_steps_success": mean(row["steps"] for row in successes) if successes else None,
        "timeouts": sum(row["final_event"] == "timeout" for row in rows),
        "wrong_contacts": sum(row["final_event"] == "touched_distractor" for row in rows),
    }


def evaluate() -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    policies = ("ascii_template", "explicit_filter", "resonant_factorized")
    result = {
        "experiment": "resonant factorized scene memory v1",
        "observation_contract": "goal text + first-person ASCII frame + previous action",
        "development_seeds": list(DEV_SEEDS),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "parameters": {
            "visual_threshold": 0.945,
            "memory_lock_steps": 14,
            "phasor_dimension": 384,
            "bearing_bins": 13,
            "projected_widths": [8, 65],
            "resonator_max_iterations": 12,
        },
        "splits": {},
    }
    all_rows = {}
    for split, seeds in (("development", DEV_SEEDS), ("held_out", HELD_OUT_SEEDS)):
        result["splits"][split] = {}
        for policy in policies:
            rows = [run_episode(policy, seed) for seed in seeds]
            all_rows[(split, policy)] = rows
            result["splits"][split][policy] = summarize(rows)

    # Seed 2 is a declared development failure of the exact template baseline.
    # It is used for a diagnostic animation, never for held-out reporting.
    replay = {
        policy: run_episode(policy, 2, keep_trace=True)
        for policy in policies
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(result, indent=2))
    (ARTIFACTS / "episodes.json").write_text(json.dumps(
        {
            f"{split}:{policy}": rows
            for (split, policy), rows in all_rows.items()
        },
        indent=2,
    ))
    (ARTIFACTS / "replay_seed_2.json").write_text(json.dumps(replay, indent=2))
    print(json.dumps(result["splits"], indent=2))
    return result


if __name__ == "__main__":
    evaluate()
