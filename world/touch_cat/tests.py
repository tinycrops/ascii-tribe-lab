"""Smoke tests for the first-person touch-the-cat benchmark."""
from __future__ import annotations

import math

from .env import ACTIONS, TouchCatEnv
from .evaluate import run_episode
from .policies import TemplatePolicy


def test_observation_boundary() -> None:
    env = TouchCatEnv(seed=3)
    obs = env.reset()
    assert obs.goal == "touch the cat"
    assert len(obs.frame.splitlines()) == env.camera.h
    assert not hasattr(obs, "entities")
    assert "cat-01" not in obs.frame


def test_stable_ids_and_contact() -> None:
    env = TouchCatEnv(seed=4)
    env.reset()
    ids = [e.entity_id for e in env.entities]
    assert len(ids) == len(set(ids)) == 3
    cat = next(e for e in env.entities if e.label == "cat")
    env.agent = env.agent.__class__(cat.x, cat.z, env.agent.heading)
    assert env._contact().entity_id == "cat-01"


def test_actions_change_pose() -> None:
    env = TouchCatEnv(seed=5)
    env.reset()
    h0 = env.agent.heading
    env.step("turn_right")
    assert not math.isclose(env.agent.heading, h0)
    x0, z0 = env.agent.x, env.agent.z
    env.step("forward")
    assert not (math.isclose(env.agent.x, x0) and math.isclose(env.agent.z, z0))
    assert set(ACTIONS) == {"turn_left", "turn_right", "forward", "backward", "wait"}


def test_template_policy_only_needs_observation() -> None:
    env = TouchCatEnv(seed=6)
    obs = env.reset()
    policy = TemplatePolicy(env)
    action = policy.act(obs)
    assert action in ACTIONS
    assert policy.observation_only


def test_oracle_ceiling() -> None:
    rows = [run_episode("oracle", seed) for seed in range(12)]
    assert sum(r["success"] for r in rows) >= 11


def test_apehex_provenance() -> None:
    env = TouchCatEnv(seed=7)
    env.reset()
    for entity in env.entities:
        assert entity.provenance["dataset"] == "apehex-ascii-art"
        assert entity.provenance["content_sha256"]
        assert entity.provenance["source_id"].startswith("apehex:animals/")


def run() -> None:
    tests = [
        test_observation_boundary,
        test_stable_ids_and_contact,
        test_actions_change_pose,
        test_template_policy_only_needs_observation,
        test_oracle_ceiling,
        test_apehex_provenance,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    run()
