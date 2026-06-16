"""Evaluate both resonance candidates across independently trained seeds."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "generate"))

import charlm  # noqa: E402
import resonance_sweep as sweep  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-examples", type=int, default=400)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    examples = charlm.load_examples()
    train_end = int(len(examples) * 0.90)
    tune_end = int(len(examples) * 0.95)
    train_examples = examples[:train_end]
    confirm_raw = examples[tune_end:][: args.eval_examples]
    _, stoi, _ = charlm.build_stream(train_examples)
    confirm_examples = sweep.encode_examples(confirm_raw, stoi)

    runs = []
    for run_dir in args.runs:
        metrics = {}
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
            metrics[name] = sweep.structured_metrics(
                model, confirm_examples, stoi, device
            )
        deltas = {
            metric: metrics["harmonic30_g1"][metric]
            - metrics["standard_g1"][metric]
            for metric in ("all_loss", "art_loss", "glyph_loss", "newline_loss", "eoa_loss")
        }
        runs.append({"run": run_dir.name, "metrics": metrics, "deltas": deltas})

    aggregate = {}
    for metric in ("all_loss", "art_loss", "glyph_loss", "newline_loss", "eoa_loss"):
        values = [run["deltas"][metric] for run in runs]
        aggregate[metric] = {
            "mean_delta": statistics.mean(values),
            "median_delta": statistics.median(values),
            "min_delta": min(values),
            "max_delta": max(values),
            "harmonic_wins": sum(value < 0 for value in values),
            "runs": len(values),
        }
    report = {
        "interpretation": "negative delta favors harmonic30",
        "runs": runs,
        "aggregate": aggregate,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
