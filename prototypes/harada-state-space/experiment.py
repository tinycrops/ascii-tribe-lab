"""Measure the retrieval shortcut supplied by the Harada hierarchy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from harada import DIRECTIONS, GoalNode, HaradaVectors, aliases, semantic_nodes


def run(dimensions: int, trials: int, seed: int) -> dict:
    vectors = HaradaVectors(dimensions=dimensions, seed=seed)
    rng = np.random.default_rng(seed + 1)
    leaves = [
        GoalNode("task", parent, local)
        for parent in DIRECTIONS
        for local in DIRECTIONS
    ]
    rows = []
    for noise in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        flat_correct = 0
        hierarchical_correct = 0
        parent_correct = 0
        for _ in range(trials):
            target = leaves[int(rng.integers(len(leaves)))]
            query = vectors.noisy_query(target, noise, rng)
            flat, flat_cost = vectors.retrieve_flat(query)
            hierarchical, hierarchical_cost = vectors.retrieve_hierarchical(query)
            flat_correct += flat == target
            hierarchical_correct += hierarchical == target
            parent_correct += hierarchical.parent == target.parent
        rows.append(
            {
                "noise": noise,
                "flat_accuracy": flat_correct / trials,
                "hierarchical_accuracy": hierarchical_correct / trials,
                "hierarchical_parent_accuracy": parent_correct / trials,
                "flat_comparisons": flat_cost,
                "hierarchical_comparisons": hierarchical_cost,
            }
        )
    nodes = semantic_nodes()
    duplicate_nodes = [node for node in nodes if len(aliases(node)) == 2]
    return {
        "parameters": {
            "dimensions": dimensions,
            "trials_per_noise": trials,
            "seed": seed,
            "parent_weight": vectors.parent_weight,
        },
        "chart_positions": 81,
        "semantic_nodes": len(nodes),
        "alias_pairs": {node.key: aliases(node) for node in duplicate_nodes},
        "retrieval": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimensions", type=int, default=256)
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--out", type=Path, default=Path("artifacts/results.json"))
    args = parser.parse_args()
    result = run(args.dimensions, args.trials, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

