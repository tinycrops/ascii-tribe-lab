"""Generate fixed-seed samples from resonance replication checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import resonance_sweep as sweep
import train_compare as common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []

    for run_dir in args.runs:
        record = {"run": run_dir.name, "models": {}}
        for name in ("standard_g1", "harmonic30_g1"):
            checkpoint = torch.load(
                run_dir / name / "model.pt",
                map_location=device,
                weights_only=False,
            )
            model = sweep.make_model(
                checkpoint["config"], checkpoint["profile"], device
            )
            model.load_state_dict(checkpoint["model"])
            record["models"][name] = {
                "profile": checkpoint["profile"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "samples": {
                    label: common.sample_from(
                        model,
                        checkpoint["stoi"],
                        {value: key for key, value in checkpoint["stoi"].items()},
                        device,
                        label,
                        576,
                        280,
                        30_000 + index,
                    )
                    for index, label in enumerate(
                        ("a cat", "a dragon", "a castle", "a robot")
                    )
                },
            }
        records.append(record)
    args.out.write_text(json.dumps(records, indent=2))
    print(f"wrote {len(records)} paired sample sets")


if __name__ == "__main__":
    main()
