"""Procedural pseudo-3D teacher used to train the neural renderer.

The teacher owns geometry only during data generation. At demonstration time,
the animation is produced by learned state dynamics and a learned renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np


WIDTH = 64
HEIGHT = 32
GLYPHS = " .,:-+=/\\|#@oA"
GID = {glyph: index for index, glyph in enumerate(GLYPHS)}
ACTIONS = ("forward", "backward", "turn_left", "turn_right", "orbit_left", "orbit_right")


@dataclass(frozen=True)
class SceneState:
    actor_x: float
    actor_z: float
    actor_yaw: float
    camera_yaw: float

    def vector(self) -> np.ndarray:
        return np.array(
            [
                self.actor_x / 4.5,
                (self.actor_z - 6.5) / 4.5,
                math.sin(self.actor_yaw),
                math.cos(self.actor_yaw),
                math.sin(self.camera_yaw),
                math.cos(self.camera_yaw),
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_vector(cls, vector: np.ndarray) -> "SceneState":
        actor_yaw = math.atan2(float(vector[2]), float(vector[3]))
        camera_yaw = math.atan2(float(vector[4]), float(vector[5]))
        return cls(
            actor_x=float(np.clip(vector[0] * 4.5, -4.5, 4.5)),
            actor_z=float(np.clip(vector[1] * 4.5 + 6.5, 2.2, 11.0)),
            actor_yaw=actor_yaw,
            camera_yaw=camera_yaw,
        )


def random_state(rng: random.Random) -> SceneState:
    return SceneState(
        actor_x=rng.uniform(-4.2, 4.2),
        actor_z=rng.uniform(2.7, 10.2),
        actor_yaw=rng.uniform(-math.pi, math.pi),
        camera_yaw=rng.uniform(-0.42, 0.42),
    )


def apply_action(state: SceneState, action: str) -> SceneState:
    step = 0.55
    turn = 0.30
    camera_turn = 0.16
    x, z, yaw, camera_yaw = (
        state.actor_x,
        state.actor_z,
        state.actor_yaw,
        state.camera_yaw,
    )
    if action == "forward":
        x += math.sin(yaw) * step
        z += math.cos(yaw) * step
    elif action == "backward":
        x -= math.sin(yaw) * step
        z -= math.cos(yaw) * step
    elif action == "turn_left":
        yaw -= turn
    elif action == "turn_right":
        yaw += turn
    elif action == "orbit_left":
        camera_yaw -= camera_turn
    elif action == "orbit_right":
        camera_yaw += camera_turn
    else:
        raise ValueError(f"Unknown action: {action}")
    return SceneState(
        actor_x=float(np.clip(x, -4.5, 4.5)),
        actor_z=float(np.clip(z, 2.3, 10.8)),
        actor_yaw=((yaw + math.pi) % (2 * math.pi)) - math.pi,
        camera_yaw=float(np.clip(camera_yaw, -0.48, 0.48)),
    )


class Raster:
    def __init__(self):
        self.ids = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.depth = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)

    def put(self, x: int, y: int, depth: float, glyph: str) -> None:
        if 0 <= x < WIDTH and 0 <= y < HEIGHT and depth < self.depth[y, x]:
            self.ids[y, x] = GID[glyph]
            self.depth[y, x] = depth

    def line(self, a, b, glyph: str, thickness: int = 1) -> None:
        x0, y0, d0 = a
        x1, y1, d1 = b
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for index in range(steps + 1):
            t = index / steps
            x = round(x0 + (x1 - x0) * t)
            y = round(y0 + (y1 - y0) * t)
            depth = d0 + (d1 - d0) * t
            for oy in range(-(thickness - 1), thickness):
                for ox in range(-(thickness - 1), thickness):
                    self.put(x + ox, y + oy, depth, glyph)


def _camera(point, camera_yaw):
    x, y, z = point
    camera_x = -math.sin(camera_yaw) * 8.0
    camera_z = -math.cos(camera_yaw) * 8.0
    dx, dz = x - camera_x, z - camera_z
    c, s = math.cos(-camera_yaw), math.sin(-camera_yaw)
    return c * dx - s * dz, y - 2.8, s * dx + c * dz


def _project(point, camera_yaw):
    x, y, z = _camera(point, camera_yaw)
    if z <= 0.4:
        return None
    focal_x, focal_y = 48.0, 31.0
    sx = round(WIDTH / 2 + focal_x * x / z)
    sy = round(HEIGHT * 0.43 - focal_y * y / z)
    return sx, sy, z


def _segment(raster, a, b, camera_yaw, glyph, thickness=1):
    pa, pb = _project(a, camera_yaw), _project(b, camera_yaw)
    if pa is not None and pb is not None:
        raster.line(pa, pb, glyph, thickness)


def _box(raster, center, size, camera_yaw, glyph="#"):
    cx, cy, cz = center
    sx, sy, sz = size
    vertices = [
        (cx + dx * sx / 2, cy + dy * sy / 2, cz + dz * sz / 2)
        for dx, dy, dz in (
            (-1, -1, -1),
            (1, -1, -1),
            (1, -1, 1),
            (-1, -1, 1),
            (-1, 1, -1),
            (1, 1, -1),
            (1, 1, 1),
            (-1, 1, 1),
        )
    ]
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    for left, right in edges:
        _segment(raster, vertices[left], vertices[right], camera_yaw, glyph)


def _actor(raster, state: SceneState):
    x, z, yaw = state.actor_x, state.actor_z, state.actor_yaw
    c, s = math.cos(yaw), math.sin(yaw)

    def local(dx, y, dz):
        return x + c * dx + s * dz, y, z - s * dx + c * dz

    feet_l, feet_r = local(-0.42, 0.0, 0), local(0.42, 0.0, 0)
    hip_l, hip_r = local(-0.30, 0.8, 0), local(0.30, 0.8, 0)
    shoulder_l, shoulder_r = local(-0.48, 1.65, 0), local(0.48, 1.65, 0)
    head = local(0, 2.25, 0)
    nose = local(0, 2.12, 0.42)
    for a, b, glyph in (
        (feet_l, hip_l, "/"),
        (feet_r, hip_r, "\\"),
        (hip_l, shoulder_l, "|"),
        (hip_r, shoulder_r, "|"),
        (hip_l, hip_r, "-"),
        (shoulder_l, shoulder_r, "="),
        (shoulder_l, head, "/"),
        (shoulder_r, head, "\\"),
        (head, nose, "-"),
    ):
        _segment(raster, a, b, state.camera_yaw, glyph, thickness=1)
    projected_head = _project(head, state.camera_yaw)
    projected_nose = _project(nose, state.camera_yaw)
    if projected_head:
        raster.put(*projected_head, "A")
    if projected_nose:
        raster.put(*projected_nose, "o")


def render(state: SceneState) -> np.ndarray:
    raster = Raster()
    yaw = state.camera_yaw

    # Perspective ground grid.
    for x in np.linspace(-7, 7, 15):
        glyph = "." if abs(x) % 2 else ":"
        _segment(raster, (x, 0, 0.5), (x, 0, 16), yaw, glyph)
    for z in np.arange(1.5, 16.0, 1.5):
        _segment(raster, (-7, 0, z), (7, 0, z), yaw, "." if z > 7 else ",")

    # A fixed tower supplies depth and occlusion structure.
    _box(raster, (2.2, 1.65, 7.2), (2.2, 3.3, 2.2), yaw, "#")
    _box(raster, (-2.7, 0.65, 11.0), (1.4, 1.3, 1.4), yaw, "+")
    _actor(raster, state)
    return raster.ids


def decode(ids: np.ndarray) -> str:
    return "\n".join("".join(GLYPHS[int(value)] for value in row) for row in ids)
