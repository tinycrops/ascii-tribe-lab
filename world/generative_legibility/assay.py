"""Run generated/degraded cat canvases through an embodied contact assay."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

from world.touch_cat.env import TouchCatEnv
from world.touch_cat.policies import TemplatePolicy

from .variants import CatVariant, assay_variants


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"


class VariantEnv(TouchCatEnv):
    def __init__(self, variant: CatVariant, seed: int):
        self.variant = variant
        super().__init__(seed=seed)

    def _make_scene(self):
        entities = list(super()._make_scene())
        for index, entity in enumerate(entities):
            if entity.label == "cat":
                entities[index] = replace(
                    entity,
                    canvas=self.variant.canvas,
                    provenance=self.variant.provenance,
                )
        return tuple(entities)


def run_episode(
    variant: CatVariant,
    seed: int,
) -> dict:
    env = VariantEnv(variant, seed)
    observation = env.reset(seed)
    # Build the policy's fixed reference bank from the pristine Apehex world,
    # then apply it to the counterfactual target rendering.
    reference_env = TouchCatEnv(seed=seed)
    reference_env.reset(seed)
    policy = TemplatePolicy(reference_env)
    policy.reset()
    while not env.done:
        observation, _, _, _ = env.step(policy.act(observation))
    return {
        "variant": variant.name,
        "family": variant.family,
        "seed": seed,
        "success": env.success,
        "steps": env.step_count,
        "touched_id": env.touched_id,
        "trace": env.trace,
    }


def evaluate(seeds: int = 40) -> dict:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    variants = assay_variants()
    rows = []
    summary = {}
    for variant in variants:
        episodes = [
            run_episode(variant, seed)
            for seed in range(seeds)
        ]
        rows.extend(episodes)
        successes = [episode for episode in episodes if episode["success"]]
        summary[variant.name] = {
            "family": variant.family,
            "episodes": seeds,
            "success_rate": len(successes) / seeds,
            "mean_steps_success": (
                mean(episode["steps"] for episode in successes) if successes else None
            ),
            "canvas_width": variant.canvas.w,
            "canvas_height": variant.canvas.h,
            "provenance": variant.provenance,
        }
        candidates = successes or episodes
        selected = sorted(candidates, key=lambda row: row["steps"])[len(candidates) // 2]
        (ARTIFACTS / f"trace_{variant.name}.json").write_text(
            json.dumps(selected, indent=2)
        )
    result = {
        "benchmark": "generative legibility contact assay v1",
        "policy": "frozen pristine-Apehex projected-template controller",
        "measurement_scope": "strict identity-preserving legibility, not open-category catness",
        "observation_contract": "goal text + first-person ASCII frame only",
        "success_predicate": "first contacted entity has label=cat in authoritative state",
        "summary": summary,
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    output = evaluate()
    print(json.dumps(output["summary"], indent=2))
