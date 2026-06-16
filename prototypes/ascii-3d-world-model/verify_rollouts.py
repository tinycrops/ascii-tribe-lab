#!/usr/bin/env python3
"""Evaluate learned dynamics + renderer over unseen recurrent action rollouts."""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from ascii3d.models import AsciiRenderer, DynamicsModel
from ascii3d.scene import ACTIONS, apply_action, random_state, render


ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"


def main():
    rng = random.Random(991)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        ART / "ascii3d_model.pt", map_location=device, weights_only=True
    )
    renderer = AsciiRenderer().to(device)
    dynamics = DynamicsModel().to(device)
    renderer.load_state_dict(checkpoint["renderer"])
    dynamics.load_state_dict(checkpoint["dynamics"])
    renderer.eval()
    dynamics.eval()

    exact_cells = total_cells = 0
    exact_ink = total_ink = 0
    intersection = union = 0
    state_squared_error = 0.0
    state_values = 0

    with torch.no_grad():
        for _ in range(128):
            truth = random_state(rng)
            predicted = torch.from_numpy(truth.vector())[None].to(device)
            for _ in range(20):
                action_index = rng.randrange(len(ACTIONS))
                action = ACTIONS[action_index]
                truth = apply_action(truth, action)
                predicted = dynamics(
                    predicted, torch.tensor([action_index], device=device)
                )
                target = torch.from_numpy(render(truth).astype(np.int64)).to(device)
                glyphs = renderer(predicted).argmax(1)[0]
                occupied = target != 0
                exact = glyphs == target
                exact_cells += int(exact.sum())
                total_cells += target.numel()
                exact_ink += int((exact & occupied).sum())
                total_ink += int(occupied.sum())
                predicted_ink = glyphs != 0
                intersection += int((predicted_ink & occupied).sum())
                union += int((predicted_ink | occupied).sum())
                truth_vector = torch.from_numpy(truth.vector()).to(device)
                state_squared_error += float(
                    (predicted[0] - truth_vector).square().sum()
                )
                state_values += truth_vector.numel()

    metrics = {
        "sequences": 128,
        "steps_per_sequence": 20,
        "end_to_end_cell_accuracy": exact_cells / total_cells,
        "end_to_end_nonspace_accuracy": exact_ink / total_ink,
        "end_to_end_occupancy_iou": intersection / union,
        "recurrent_state_mse": state_squared_error / state_values,
    }
    (ART / "rollout_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
