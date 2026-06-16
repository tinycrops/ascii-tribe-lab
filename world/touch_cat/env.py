"""Authoritative first-person pseudo-3D environment for "touch the cat".

Policies receive only an ASCII frame and the language goal. The environment
keeps entity IDs, labels, positions, collision radii, and success predicates in
privileged state. Every transition can therefore be replayed and audited.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORLD = HERE.parent
ROOT = WORLD.parent
sys.path.insert(0, str(WORLD))

import engine as E  # noqa: E402
from canvas import Canvas  # noqa: E402

from .apehex_assets import benchmark_assets


ACTIONS = ("turn_left", "turn_right", "forward", "backward", "wait")
TURN = math.radians(15)
MOVE = 0.65
MAX_STEPS = 90
AGENT_RADIUS = 0.35
WORLD_LIMIT = 14.0
FOV_TAN = 1.65

@dataclass(frozen=True)
class Pose:
    x: float
    z: float
    heading: float


@dataclass(frozen=True)
class WorldEntity:
    entity_id: str
    label: str
    canvas: Canvas
    x: float
    z: float
    radius: float
    provenance: dict


@dataclass(frozen=True)
class Observation:
    goal: str
    frame: str
    step: int
    last_action: str | None


def angle_wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TouchCatEnv:
    """Pure benchmark core with an explicit privileged/observable boundary."""

    def __init__(self, seed: int = 0, max_steps: int = MAX_STEPS):
        self.seed = seed
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.camera = E.Camera(w=100, h=42, focal=34, horizon=0.34, detail=330)
        self.agent = Pose(0.0, 0.0, 0.0)
        self.entities: tuple[WorldEntity, ...] = ()
        self.step_count = 0
        self.done = False
        self.success = False
        self.touched_id: str | None = None
        self.last_action: str | None = None
        self.trace: list[dict] = []

    def _sample_point(self, r_lo: float = 5.5, r_hi: float = 12.0) -> tuple[float, float]:
        angle = self.rng.uniform(-math.pi, math.pi)
        radius = self.rng.uniform(r_lo, r_hi)
        return radius * math.sin(angle), radius * math.cos(angle)

    def _make_scene(self) -> tuple[WorldEntity, ...]:
        assets = benchmark_assets()
        specs = (
            ("cat-01", "cat", assets["cat"], 0.85),
            ("amoeba-01", "amoeba on skateboard", assets["amoeba on skateboard"], 0.55),
            ("dog-01", "dog", assets["dog"], 0.9),
        )
        placed: list[WorldEntity] = []
        for entity_id, label, asset, radius in specs:
            for _ in range(1000):
                x, z = self._sample_point()
                if all(math.hypot(x - e.x, z - e.z) >= radius + e.radius + 2.2 for e in placed):
                    placed.append(WorldEntity(
                        entity_id, label, asset.canvas, x, z, radius,
                        asset.provenance(),
                    ))
                    break
            else:
                raise RuntimeError("could not place separated entities")
        return tuple(placed)

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.seed = seed
            self.rng = random.Random(seed)
        self.entities = self._make_scene()
        self.agent = Pose(0.0, 0.0, self.rng.uniform(-math.pi, math.pi))
        self.step_count = 0
        self.done = False
        self.success = False
        self.touched_id = None
        self.last_action = None
        self.trace = []
        obs = self.observe()
        self._record(obs, reward=0.0, event="reset")
        return obs

    def _relative(self, entity: WorldEntity) -> tuple[float, float]:
        dx = entity.x - self.agent.x
        dz = entity.z - self.agent.z
        s, c = math.sin(self.agent.heading), math.cos(self.agent.heading)
        lateral = c * dx - s * dz
        forward = s * dx + c * dz
        return lateral, forward

    def observe(self) -> Observation:
        visible = []
        for entity in self.entities:
            lateral, forward = self._relative(entity)
            if forward <= 0.8 or abs(lateral / forward) > FOV_TAN:
                continue
            visible.append(E.Entity(entity.entity_id, entity.canvas, lateral, forward))
        frame = E.render(self.camera, visible)
        return Observation(
            goal="touch the cat",
            frame=frame,
            step=self.step_count,
            last_action=self.last_action,
        )

    def _contact(self) -> WorldEntity | None:
        touched = [
            e for e in self.entities
            if math.hypot(e.x - self.agent.x, e.z - self.agent.z)
            <= e.radius + AGENT_RADIUS
        ]
        if not touched:
            return None
        return min(
            touched,
            key=lambda e: math.hypot(e.x - self.agent.x, e.z - self.agent.z),
        )

    def step(self, action: str) -> tuple[Observation, float, bool, dict]:
        if self.done:
            raise RuntimeError("episode is done")
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")

        x, z, heading = self.agent.x, self.agent.z, self.agent.heading
        if action == "turn_left":
            heading = angle_wrap(heading - TURN)
        elif action == "turn_right":
            heading = angle_wrap(heading + TURN)
        elif action in ("forward", "backward"):
            sign = 1.0 if action == "forward" else -1.0
            x += sign * MOVE * math.sin(heading)
            z += sign * MOVE * math.cos(heading)
            radius = math.hypot(x, z)
            if radius > WORLD_LIMIT:
                x *= WORLD_LIMIT / radius
                z *= WORLD_LIMIT / radius

        self.agent = Pose(x, z, heading)
        self.step_count += 1
        self.last_action = action
        contact = self._contact()
        event = "move"
        reward = -0.01
        if contact is not None:
            self.touched_id = contact.entity_id
            self.success = contact.label == "cat"
            self.done = True
            event = "touched_target" if self.success else "touched_distractor"
            reward = 1.0 if self.success else -1.0
        elif self.step_count >= self.max_steps:
            self.done = True
            event = "timeout"
            reward = -0.25

        obs = self.observe()
        info = self.info(event)
        self._record(obs, reward, event)
        return obs, reward, self.done, info

    def info(self, event: str = "observe") -> dict:
        return {
            "event": event,
            "success": self.success,
            "touched_id": self.touched_id,
            "step": self.step_count,
        }

    def privileged_state(self) -> dict:
        return {
            "seed": self.seed,
            "agent": asdict(self.agent),
            "entities": [
                {
                    "entity_id": e.entity_id,
                    "label": e.label,
                    "x": e.x,
                    "z": e.z,
                    "radius": e.radius,
                    "provenance": e.provenance,
                }
                for e in self.entities
            ],
            "success": self.success,
            "touched_id": self.touched_id,
            "done": self.done,
        }

    def _record(self, obs: Observation, reward: float, event: str) -> None:
        self.trace.append({
            "t": self.step_count,
            "action": self.last_action,
            "reward": reward,
            "event": event,
            "observation": {
                "goal": obs.goal,
                "frame": obs.frame,
            },
            "privileged_state": self.privileged_state(),
        })
