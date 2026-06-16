"""Harada chart as a recursive goal graph and compositional vector space."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


CENTER = (4, 4)
DIRECTIONS = tuple(
    (dx, dy)
    for dy in (1, 0, -1)
    for dx in (-1, 0, 1)
    if (dx, dy) != (0, 0)
)


def label_to_xy(label: str) -> tuple[int, int]:
    if len(label) != 2 or label[0] not in "ABCDEFGHI" or label[1] not in "123456789":
        raise ValueError(f"Invalid Harada cell: {label!r}")
    return ord(label[0]) - ord("A"), int(label[1]) - 1


def xy_to_label(x: int, y: int) -> str:
    if not (0 <= x < 9 and 0 <= y < 9):
        raise ValueError(f"Coordinate outside chart: {(x, y)}")
    return f"{chr(ord('A') + x)}{y + 1}"


def offset_name(offset: tuple[int, int]) -> str:
    names = {
        (-1, 1): "northwest",
        (0, 1): "north",
        (1, 1): "northeast",
        (-1, 0): "west",
        (1, 0): "east",
        (-1, -1): "southwest",
        (0, -1): "south",
        (1, -1): "southeast",
    }
    return names[offset]


def subgoal_inner_label(offset: tuple[int, int]) -> str:
    dx, dy = offset
    return xy_to_label(CENTER[0] + dx, CENTER[1] + dy)


def subgoal_outer_label(offset: tuple[int, int]) -> str:
    dx, dy = offset
    return xy_to_label(CENTER[0] + 3 * dx, CENTER[1] + 3 * dy)


@dataclass(frozen=True)
class GoalNode:
    """A semantic node after duplicate chart positions are identified."""

    kind: str
    parent: tuple[int, int] | None = None
    local: tuple[int, int] | None = None

    @property
    def key(self) -> str:
        if self.kind == "main":
            return "main"
        if self.kind == "subgoal":
            return f"subgoal:{self.parent}"
        return f"task:{self.parent}:{self.local}"


def node_at(label: str) -> GoalNode:
    """Map one of the 81 display cells onto one of 73 semantic goal nodes."""
    x, y = label_to_xy(label)
    dx, dy = x - CENTER[0], y - CENTER[1]

    if abs(dx) <= 1 and abs(dy) <= 1:
        if (dx, dy) == (0, 0):
            return GoalNode("main")
        return GoalNode("subgoal", (dx, dy))

    parent = ((x // 3) - 1, (y // 3) - 1)
    local = ((x % 3) - 1, (y % 3) - 1)
    if local == (0, 0):
        return GoalNode("subgoal", parent)
    return GoalNode("task", parent, local)


def aliases(node: GoalNode) -> tuple[str, ...]:
    if node.kind == "main":
        return ("E5",)
    if node.kind == "subgoal":
        assert node.parent is not None
        return (subgoal_inner_label(node.parent), subgoal_outer_label(node.parent))
    assert node.parent is not None and node.local is not None
    px, py = node.parent
    lx, ly = node.local
    return (xy_to_label(CENTER[0] + 3 * px + lx, CENTER[1] + 3 * py + ly),)


def semantic_nodes() -> tuple[GoalNode, ...]:
    nodes = {node_at(xy_to_label(x, y)) for y in range(9) for x in range(9)}
    return tuple(sorted(nodes, key=lambda node: node.key))


def children(node: GoalNode) -> tuple[GoalNode, ...]:
    if node.kind == "main":
        return tuple(GoalNode("subgoal", direction) for direction in DIRECTIONS)
    if node.kind == "subgoal":
        return tuple(GoalNode("task", node.parent, direction) for direction in DIRECTIONS)
    return ()


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


class HaradaVectors:
    """Recursive hypervectors that preserve parent and local goal identity."""

    def __init__(self, dimensions: int = 256, seed: int = 20260614, parent_weight: float = 1.35):
        if dimensions < 16:
            raise ValueError("Use at least 16 dimensions")
        self.dimensions = dimensions
        self.parent_weight = parent_weight
        rng = np.random.default_rng(seed)
        self.main = unit(rng.normal(size=dimensions))
        self.parent = {direction: unit(rng.normal(size=dimensions)) for direction in DIRECTIONS}
        self.local = {direction: unit(rng.normal(size=dimensions)) for direction in DIRECTIONS}

    def encode(self, node: GoalNode) -> np.ndarray:
        if node.kind == "main":
            return self.main
        assert node.parent is not None
        if node.kind == "subgoal":
            return unit(self.main + self.parent_weight * self.parent[node.parent])
        assert node.local is not None
        return unit(
            0.35 * self.main
            + self.parent_weight * self.parent[node.parent]
            + self.local[node.local]
        )

    @staticmethod
    def nearest(query: np.ndarray, candidates: Iterable[GoalNode], encode) -> GoalNode:
        return max(candidates, key=lambda node: float(query @ encode(node)))

    def retrieve_flat(self, query: np.ndarray) -> tuple[GoalNode, int]:
        leaves = tuple(
            GoalNode("task", parent, local)
            for parent in DIRECTIONS
            for local in DIRECTIONS
        )
        return self.nearest(query, leaves, self.encode), len(leaves)

    def retrieve_hierarchical(self, query: np.ndarray) -> tuple[GoalNode, int]:
        parents = tuple(GoalNode("subgoal", parent) for parent in DIRECTIONS)
        parent = self.nearest(query, parents, self.encode)
        leaves = children(parent)
        return self.nearest(query, leaves, self.encode), len(parents) + len(leaves)

    def noisy_query(
        self, node: GoalNode, noise: float, rng: np.random.Generator
    ) -> np.ndarray:
        return unit(self.encode(node) + rng.normal(scale=noise / math.sqrt(self.dimensions), size=self.dimensions))

