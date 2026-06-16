"""Baselines for the touch-the-cat benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np

from .env import ACTIONS, Observation, TURN, TouchCatEnv


class RandomPolicy:
    name = "random"
    observation_only = True

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> str:
        return self.rng.choice(ACTIONS)


class OraclePolicy:
    """Ceiling baseline. Deliberately reads privileged target coordinates."""

    name = "oracle"
    observation_only = False

    def __init__(self, env: TouchCatEnv):
        self.env = env

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> str:
        target = next(e for e in self.env.entities if e.label == "cat")
        desired = math.atan2(target.x - self.env.agent.x, target.z - self.env.agent.z)
        delta = (desired - self.env.agent.heading + math.pi) % (2 * math.pi) - math.pi
        if delta < -TURN * 0.55:
            return "turn_left"
        if delta > TURN * 0.55:
            return "turn_right"
        return "forward"


def _nonspace(row: str) -> list[tuple[int, str]]:
    return [(i, ch) for i, ch in enumerate(row) if ch != " "]


def _glyph_tensor(rows: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Encode ink and glyph identity as two image channels."""
    h = len(rows)
    w = max(map(len, rows), default=0)
    tensor = np.zeros((h, w, 2), dtype=np.float32)
    mask = np.zeros((h, w, 2), dtype=np.uint8)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in (" ", "·"):
                continue
            tensor[y, x, 0] = 1.0
            tensor[y, x, 1] = (ord(ch) & 0x7F) / 127.0
            mask[y, x, :] = 255
    return tensor, mask


@dataclass(frozen=True)
class Detection:
    center: float
    score: float
    width: int


class TemplatePolicy:
    """Non-learned visual baseline that consumes only the ASCII frame.

    It searches the frame for projected versions of the known cat drawing. The
    detector has no entity positions, labels, depth, or collision information.
    If no credible cat is visible it rotates to explore.
    """

    name = "ascii_template"
    observation_only = True

    def __init__(self, env: TouchCatEnv):
        target = next(e for e in env.entities if e.label == "cat")
        self.templates = []
        for width in range(8, 66):
            rows = target.canvas.at_sprite(width)
            tensor, mask = _glyph_tensor(rows)
            self.templates.append((width, tensor, mask))
        self.scan_direction = 1
        self.forward_streak = 0
        self.locked = False
        self.missed_after_lock = 0

    def reset(self) -> None:
        self.scan_direction = 1
        self.forward_streak = 0
        self.locked = False
        self.missed_after_lock = 0

    def detect(self, frame: str) -> Detection | None:
        screen = frame.splitlines()
        height = len(screen)
        width_screen = max(map(len, screen), default=0)
        frame_tensor, _ = _glyph_tensor([row.ljust(width_screen) for row in screen])
        best: Detection | None = None
        for width, template, mask in self.templates:
            sprite_h, sprite_w = template.shape[:2]
            if sprite_h > height or sprite_w > width_screen or not np.any(mask):
                continue
            scores = cv2.matchTemplate(frame_tensor, template, cv2.TM_SQDIFF_NORMED)
            error, _, location, _ = cv2.minMaxLoc(scores)
            score = 1.0 - error
            det = Detection(location[0] + sprite_w / 2, float(score), width)
            if best is None or det.score > best.score:
                best = det
        return best if best is not None and math.isfinite(best.score) and best.score >= 0.999 else None

    def act(self, obs: Observation) -> str:
        det = self.detect(obs.frame)
        screen_w = max(map(len, obs.frame.splitlines()), default=100)
        if det is None:
            if self.locked and self.missed_after_lock < 10:
                self.missed_after_lock += 1
                return "forward"
            self.locked = False
            self.forward_streak = 0
            return "turn_right" if self.scan_direction > 0 else "turn_left"

        self.locked = True
        self.missed_after_lock = 0
        error = (det.center - screen_w / 2) / max(screen_w / 2, 1)
        if error < -0.12:
            self.forward_streak = 0
            return "turn_left"
        if error > 0.12:
            self.forward_streak = 0
            return "turn_right"
        self.forward_streak += 1
        return "forward"
