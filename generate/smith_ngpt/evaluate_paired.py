"""Paired held-out evaluation for trained nGPT and Smith residual checkpoints."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import train_compare as experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260615)
    return parser.parse_args()


@torch.no_grad()
def losses_for(
    model,
    data: torch.Tensor,
    starts: torch.Tensor,
    block: int,
    device: str,
) -> list[float]:
    model.eval()
    return [
        model(experiment.batch_at(data, row, block, device), return_loss=True).item()
        for row in starts
    ]


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    examples = experiment.charlm.load_examples()
    data, _, _ = experiment.charlm.build_stream(examples)
    split = int(len(data) * 0.95)
    val_data = data[split:]

    checkpoints = {
        variant: torch.load(
            args.artifacts / variant / "model.pt",
            map_location=device,
            weights_only=False,
        )
        for variant in ("ngpt", "smith")
    }
    block = checkpoints["ngpt"]["config"].get("block", 576)
    starts = experiment.fixed_starts(
        len(val_data),
        block,
        (args.batches, args.batch_size),
        args.seed,
    )
    losses = {}
    for variant, checkpoint in checkpoints.items():
        model = experiment.make_model(checkpoint["config"], variant, device)
        model.load_state_dict(checkpoint["model"])
        losses[variant] = losses_for(model, val_data, starts, block, device)

    differences = [
        smith - ngpt for smith, ngpt in zip(losses["smith"], losses["ngpt"])
    ]
    mean_difference = sum(differences) / len(differences)
    variance = sum((value - mean_difference) ** 2 for value in differences) / (
        len(differences) - 1
    )
    standard_error = math.sqrt(variance / len(differences))
    result = {
        "batches": args.batches,
        "batch_size": args.batch_size,
        "tokens_per_batch": args.batch_size * block,
        "seed": args.seed,
        "ngpt_mean_loss": sum(losses["ngpt"]) / len(losses["ngpt"]),
        "smith_mean_loss": sum(losses["smith"]) / len(losses["smith"]),
        "smith_minus_ngpt_mean": mean_difference,
        "paired_standard_error": standard_error,
        "normal_95_percent_interval": [
            mean_difference - 1.96 * standard_error,
            mean_difference + 1.96 * standard_error,
        ],
        "smith_lower_loss_batch_fraction": sum(value < 0 for value in differences)
        / len(differences),
        "per_batch": [
            {"ngpt": ngpt, "smith": smith, "difference": smith - ngpt}
            for ngpt, smith in zip(losses["ngpt"], losses["smith"])
        ],
    }
    (args.artifacts / "paired_evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "per_batch"}, indent=2))


if __name__ == "__main__":
    main()
