#!/usr/bin/env python3
"""Train learned pseudo-3D dynamics and an ASCII neural renderer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from ascii3d.models import AsciiRenderer, DynamicsModel
from ascii3d.scene import ACTIONS, GLYPHS, apply_action, random_state, render


ROOT = Path(__file__).resolve().parent


def make_dataset(count: int, seed: int):
    rng = random.Random(seed)
    states = []
    targets = []
    next_states = []
    actions = []
    for _ in range(count):
        state = random_state(rng)
        action_index = rng.randrange(len(ACTIONS))
        states.append(state.vector())
        targets.append(render(state))
        actions.append(action_index)
        next_states.append(apply_action(state, ACTIONS[action_index]).vector())
    return (
        torch.from_numpy(np.stack(states)),
        torch.from_numpy(np.stack(targets).astype(np.int64)),
        torch.tensor(actions, dtype=torch.long),
        torch.from_numpy(np.stack(next_states)),
    )


@torch.no_grad()
def evaluate(renderer, dynamics, data, device):
    states, targets, actions, next_states = [x.to(device) for x in data]
    renderer.eval()
    dynamics.eval()
    logits = renderer(states)
    pred = logits.argmax(1)
    occupied = targets != 0
    exact = (pred == targets).float()
    cell_acc = exact.mean().item()
    ink_acc = exact[occupied].mean().item()
    union = (pred != 0) | occupied
    ink_iou = (((pred != 0) & occupied).sum() / union.sum().clamp_min(1)).item()
    dynamics_mse = nn.functional.mse_loss(
        dynamics(states, actions), next_states
    ).item()
    return {
        "cell_accuracy": cell_acc,
        "nonspace_accuracy": ink_acc,
        "occupancy_iou": ink_iou,
        "dynamics_mse": dynamics_mse,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--train-count", type=int, default=12000)
    parser.add_argument("--val-count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    print("building procedural training set")
    train = make_dataset(args.train_count, args.seed)
    val = make_dataset(args.val_count, args.seed + 1)

    renderer = AsciiRenderer().to(device)
    dynamics = DynamicsModel().to(device)
    optimizer = torch.optim.AdamW(
        list(renderer.parameters()) + list(dynamics.parameters()),
        lr=2e-3,
        weight_decay=1e-4,
    )
    counts = torch.bincount(train[1].flatten(), minlength=len(GLYPHS)).float()
    weights = torch.sqrt(counts.sum() / counts.clamp_min(1))
    weights = (weights / weights.mean()).clamp(0.35, 4.0).to(device)
    states, targets, actions, next_states = train
    rng = torch.Generator().manual_seed(args.seed)
    history = []
    started = time.time()

    renderer.train()
    dynamics.train()
    for step in range(1, args.steps + 1):
        index = torch.randint(
            len(states), (args.batch,), generator=rng
        )
        state = states[index].to(device)
        target = targets[index].to(device)
        action = actions[index].to(device)
        next_state = next_states[index].to(device)

        logits = renderer(state)
        render_loss = nn.functional.cross_entropy(logits, target, weight=weights)
        predicted_next = dynamics(state, action)
        dynamics_loss = nn.functional.mse_loss(predicted_next, next_state)
        loss = render_loss + 5.0 * dynamics_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(renderer.parameters()) + list(dynamics.parameters()), 1.0
        )
        optimizer.step()

        if step == 1 or step % 250 == 0:
            metrics = evaluate(renderer, dynamics, val, device)
            elapsed = time.time() - started
            row = {
                "step": step,
                "loss": float(loss.item()),
                "render_loss": float(render_loss.item()),
                "dynamics_loss": float(dynamics_loss.item()),
                "elapsed_seconds": elapsed,
                **metrics,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            renderer.train()
            dynamics.train()

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    checkpoint = {
        "renderer": renderer.state_dict(),
        "dynamics": dynamics.state_dict(),
        "config": vars(args),
        "metrics": evaluate(renderer, dynamics, val, device),
    }
    torch.save(checkpoint, artifacts / "ascii3d_model.pt")
    (artifacts / "training_history.json").write_text(json.dumps(history, indent=2))
    (artifacts / "metrics.json").write_text(
        json.dumps(checkpoint["metrics"], indent=2)
    )
    print("saved", artifacts / "ascii3d_model.pt")


if __name__ == "__main__":
    main()
